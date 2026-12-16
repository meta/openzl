// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/device/cuda_decode_status.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/cuda_launch.cuh"
#include "contrib/gpu/src/common/failure_report.hpp"

namespace openzl::gpu {
namespace {

constexpr unsigned kResetThreads = 256;
constexpr size_t kMaxResetBlocks = 256;
// A launch passes its seeds by value, in at most 4 KiB of kernel arguments.
constexpr unsigned kSeedBatchSize = 480;
// A memset of 0xFF bytes clears the report state of a call whose frames all
// planned.
static_assert(
        failure_report::kNoReport == ~uint64_t{ 0 }
        && failure_report::kEveryFramePlanned == ~uint64_t{ 0 });
constexpr unsigned kFinishThreads = 1024;

struct StatusSeed {
    uint32_t frame;
    uint32_t status;
};

struct StatusSeeds {
    StatusSeed entries[kSeedBatchSize];
};
static_assert(
        sizeof(StatusSeeds) + sizeof(uint32_t*) + sizeof(unsigned) <= 4096);

/**
 * Clears the statuses of a call, and, if @p reports is not null, its report
 * state, whose mode word gets @p planningFailure. Without report state, thread
 * 0 sets the word to @p planningFailure if it holds 0; with it, the end of the
 * call sets the word.
 */
__global__ void resetStatuses(
        uint32_t* frameStatuses,
        size_t frameCount,
        uint64_t* failure,
        uint64_t planningFailure,
        uint64_t* reports)
{
    const size_t thread = size_t{ blockIdx.x } * blockDim.x + threadIdx.x;
    if (thread == 0) {
        if (reports != nullptr) {
            reports[failure_report::kModeWord] = planningFailure;
        } else if (planningFailure != 0) {
            atomicCAS(
                    reinterpret_cast<unsigned long long*>(failure),
                    0ULL,
                    static_cast<unsigned long long>(planningFailure));
        }
    }
    const size_t stride = size_t{ blockDim.x } * gridDim.x;
    for (size_t i = thread; i < frameCount; i += stride) {
        frameStatuses[i] = 0;
        if (reports != nullptr) {
            reports[failure_report::kFirstReportWord + i] =
                    failure_report::kNoReport;
        }
    }
}

/**
 * Writes the statuses and the word of a call from its report state: the code
 * of each frame's report, 0 for a frame without one when every frame planned,
 * and the report of the lowest failed frame, if the word holds 0. It runs
 * after all other work of the call, in stream order, in one block.
 */
__global__ void finishStatuses(
        uint32_t* frameStatuses,
        size_t frameCount,
        uint64_t* failure,
        const uint64_t* reports)
{
    using failure_report::codeOf;
    using failure_report::finalWord;
    using failure_report::kEveryFramePlanned;
    using failure_report::kFirstReportWord;
    using failure_report::kModeWord;
    using failure_report::kNoReport;
    __shared__ unsigned long long firstFrame;
    if (threadIdx.x == 0) {
        firstFrame = kNoReport;
    }
    __syncthreads();
    const uint64_t mode = reports[kModeWord];
    for (size_t i = threadIdx.x; i < frameCount; i += blockDim.x) {
        const uint64_t report = reports[kFirstReportWord + i];
        if (report != kNoReport) {
            frameStatuses[i] = codeOf(report);
            atomicMin(&firstFrame, static_cast<unsigned long long>(i));
        } else if (mode == kEveryFramePlanned) {
            frameStatuses[i] = 0;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint64_t value = finalWord(
                mode,
                firstFrame,
                firstFrame == kNoReport
                        ? kNoReport
                        : reports[kFirstReportWord + firstFrame]);
        if (value != 0) {
            atomicCAS(
                    reinterpret_cast<unsigned long long*>(failure),
                    0ULL,
                    static_cast<unsigned long long>(value));
        }
    }
}

__global__ void
seedStatuses(uint32_t* frameStatuses, StatusSeeds seeds, unsigned count)
{
    if (threadIdx.x < count) {
        const StatusSeed seed     = seeds.entries[threadIdx.x];
        frameStatuses[seed.frame] = seed.status;
    }
}

} // namespace

cudaError_t initializeCudaDecodeStatuses(
        uint32_t* frameStatuses_d,
        const uint32_t* frameStatuses_h,
        size_t frameCount,
        uint64_t* failure_d,
        uint64_t planningFailure,
        uint64_t* reports_d,
        cudaStream_t stream)
{
    if (frameStatuses_d == nullptr || frameCount == 0) {
        return cudaSuccess;
    }
    // When every frame is planned, a memset takes less time than a launch of
    // resetStatuses.
    const bool everyFramePlanned = planningFailure == 0
            && (frameStatuses_h == nullptr
                || std::all_of(
                        frameStatuses_h,
                        frameStatuses_h + frameCount,
                        [](uint32_t status) { return status == 0; }));
    // With report state, the end of the call writes every status, so a call
    // whose frames all planned clears only that state.
    if (everyFramePlanned && reports_d != nullptr) {
        return cudaMemsetAsync(
                reports_d,
                0xFF,
                reportsWordsOf(frameCount) * sizeof(uint64_t),
                stream);
    }
    if (everyFramePlanned) {
        return cudaMemsetAsync(
                frameStatuses_d, 0, frameCount * sizeof(uint32_t), stream);
    }

    const auto blocks = static_cast<unsigned>(
            std::min(1 + (frameCount - 1) / kResetThreads, kMaxResetBlocks));
    cudaError_t result = launchKernel(
            resetStatuses,
            blocks,
            kResetThreads,
            0,
            stream,
            frameStatuses_d,
            frameCount,
            failure_d,
            planningFailure,
            reports_d);
    if (result != cudaSuccess || frameStatuses_h == nullptr) {
        return result;
    }

    // CUDA copies by-value kernel arguments before returning from the launch.
    // The stream never reads the original host statuses or this batch buffer.
    StatusSeeds seeds{};
    unsigned count         = 0;
    const auto launchSeeds = [&] {
        return launchKernel(
                seedStatuses,
                1,
                kSeedBatchSize,
                0,
                stream,
                frameStatuses_d,
                seeds,
                count);
    };
    for (size_t frame = 0; frame < frameCount; ++frame) {
        const uint32_t status = frameStatuses_h[frame];
        if (status == 0) {
            continue;
        }
        // Stream::initializeDecodeStatuses takes at most UINT32_MAX frames.
        seeds.entries[count++] = { static_cast<uint32_t>(frame), status };
        if (count == kSeedBatchSize) {
            result = launchSeeds();
            if (result != cudaSuccess) {
                return result;
            }
            count = 0;
        }
    }
    return count == 0 ? cudaSuccess : launchSeeds();
}

cudaError_t finishCudaDecodeStatuses(
        uint32_t* frameStatuses_d,
        size_t frameCount,
        uint64_t* failure_d,
        const uint64_t* reports_d,
        cudaStream_t stream)
{
    if (reports_d == nullptr || frameCount == 0) {
        return cudaSuccess;
    }
    return launchKernel(
            finishStatuses,
            1,
            kFinishThreads,
            0,
            stream,
            frameStatuses_d,
            frameCount,
            failure_d,
            reports_d);
}

} // namespace openzl::gpu
