// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/device/cuda_decode_status.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "contrib/gpu/src/common/cuda_launch.cuh"

namespace openzl::gpu {
namespace {

constexpr unsigned kResetThreads = 256;
constexpr size_t kMaxResetBlocks = 256;
// A launch passes its seeds by value, in at most 4 KiB of kernel arguments.
constexpr unsigned kSeedBatchSize = 480;

struct StatusSeed {
    uint32_t frame;
    uint32_t status;
};

struct StatusSeeds {
    StatusSeed entries[kSeedBatchSize];
};
static_assert(
        sizeof(StatusSeeds) + sizeof(uint32_t*) + sizeof(unsigned) <= 4096);

__global__ void resetStatuses(
        uint32_t* frameStatuses,
        size_t frameCount,
        uint64_t* failure,
        uint64_t planningFailure)
{
    const size_t thread = size_t{ blockIdx.x } * blockDim.x + threadIdx.x;
    if (thread == 0 && planningFailure != 0) {
        atomicCAS(
                reinterpret_cast<unsigned long long*>(failure),
                0ULL,
                static_cast<unsigned long long>(planningFailure));
    }
    const size_t stride = size_t{ blockDim.x } * gridDim.x;
    for (size_t i = thread; i < frameCount; i += stride) {
        frameStatuses[i] = 0;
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
        cudaStream_t stream)
{
    if (frameStatuses_d == nullptr || frameCount == 0) {
        return cudaSuccess;
    }
    // When every frame is planned, a memset takes less time than a launch of
    // resetStatuses.
    if (planningFailure == 0
        && (frameStatuses_h == nullptr
            || std::all_of(
                    frameStatuses_h,
                    frameStatuses_h + frameCount,
                    [](uint32_t status) { return status == 0; }))) {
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
            planningFailure);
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

} // namespace openzl::gpu
