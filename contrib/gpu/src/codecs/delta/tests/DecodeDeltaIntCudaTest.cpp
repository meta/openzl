// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/delta/decode_delta_int_cuda.hpp"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/common/tests/unread_frame_statuses.h"
#include "contrib/gpu/src/device/cuda_device.hpp"
#include "contrib/gpu/testkit/launch_runs.h"
#include "openzl/codecs/delta/decode_delta_kernel.h"
#include "openzl/common/wire_format.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

constexpr size_t kWidths[] = { 1, 2, 4, 8 };
/// The byte that fills the output buffer before a decode.
constexpr uint8_t kGuard = 0xA5;

/// A failure word in device memory that holds 0 before any later work starts.
DevicePtr<uint64_t> clearedFailureWord()
{
    DevicePtr<uint64_t> failure_d = deviceAlloc<uint64_t>(1);
    ZL_CUDA_CHECK(cudaMemset(failure_d.get(), 0, sizeof(uint64_t)));
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    return failure_d;
}

/// The value of the failure word at @p failure_d, after the device is idle.
uint64_t failureWordOf(const DevicePtr<uint64_t>& failure_d)
{
    uint64_t failure = 0;
    ZL_CUDA_CHECK(cudaMemcpy(
            &failure,
            failure_d.get(),
            sizeof(failure),
            cudaMemcpyDeviceToHost));
    return failure;
}

/// The outputs of one run: the first value and one more for each delta, or
/// nothing for a run with an empty header.
struct RunSpec {
    size_t numInts;
};

/// The host data of one run. The run's spans point into it, so it must not
/// move once a batch takes its address.
struct HostRun {
    std::vector<uint8_t> deltas;
    std::vector<std::byte> header;
    size_t numInts  = 0;
    size_t inputAt  = 0;
    size_t outputAt = 0;
    InputStreamInfo inputInfo{};
    OutputStreamInfo outputInfo{};
    BoundInputStream input{};
    BoundOutputStream output{};
};

/**
 * Runs of @p width-byte elements, with random deltas and first values over the
 * whole width, so most sums wrap around. Each run's deltas start @p inputSkew
 * bytes past a 16-byte boundary of one device buffer, and its output
 * @p outputSkew bytes past one in another buffer.
 */
class DeltaBatch {
   public:
    DeltaBatch(
            size_t width,
            const std::vector<RunSpec>& specs,
            size_t inputSkew,
            size_t outputSkew,
            uint64_t seed)
            : width_{ width }, runs_(specs.size())
    {
        std::mt19937_64 rng{ seed };
        size_t inputBytes  = 0;
        size_t outputBytes = 0;
        for (size_t r = 0; r < specs.size(); ++r) {
            HostRun& run        = runs_[r];
            run.numInts         = specs[r].numInts;
            const size_t deltas = run.numInts == 0 ? 0 : run.numInts - 1;
            run.deltas.resize(deltas * width);
            for (uint8_t& b : run.deltas) {
                b = (uint8_t)rng();
            }
            if (run.numInts != 0) {
                run.header.resize(width);
                for (std::byte& b : run.header) {
                    b = std::byte{ (uint8_t)rng() };
                }
            }
            run.inputAt  = (inputBytes + 15) / 16 * 16 + inputSkew;
            run.outputAt = (outputBytes + 15) / 16 * 16 + outputSkew;
            inputBytes   = run.inputAt + run.deltas.size();
            outputBytes  = run.outputAt + run.numInts * width;
        }
        input_d_  = deviceAlloc<uint8_t>(inputBytes + 1);
        output_d_ = deviceAlloc<uint8_t>(outputBytes + 1);
        ZL_CUDA_CHECK(cudaMemset(output_d_.get(), kGuard, outputBytes + 1));
        outputBufferBytes_ = outputBytes + 1;
        for (HostRun& run : runs_) {
            ZL_CUDA_CHECK(cudaMemcpy(
                    input_d_.get() + run.inputAt,
                    run.deltas.data(),
                    run.deltas.size(),
                    cudaMemcpyHostToDevice));
            const size_t deltas = run.deltas.size() / width;
            run.inputInfo       = {
                      .shape            = { ZL_Type_numeric, deltas, width },
                      .availableStorage = { run.deltas.size(), 0 },
            };
            run.outputInfo = {
                .shape       = { ZL_Type_numeric, run.numInts, width },
                .storageSize = { run.numInts * width, 0 },
            };
            run.input  = { .data_d = input_d_.get() + run.inputAt };
            run.output = { .data_d = output_d_.get() + run.outputAt };
            bound_.push_back(
                    {
                            .info    = { .transform = { trt_standard,
                                                        ZL_StandardTransformID_delta_int },
                                         .frameFormatVersion =
                                                 ZL_MAX_FORMAT_VERSION,
                                         .codecHeader_h = run.header,
                                         .inputs        = { &run.inputInfo, 1 },
                                         .outputs       = { &run.outputInfo, 1 } },
                            .inputs  = { &run.input, 1 },
                            .outputs = { &run.output, 1 },
                    });
        }
    }

    DeltaBatch(const DeltaBatch&)            = delete;
    DeltaBatch& operator=(const DeltaBatch&) = delete;

    /**
     * Decodes the batch with the one CUDA kernel that accepts its runs, and
     * checks each output against core's ZS_deltaDecode.
     */
    void expectDecodesAsCore() const
    {
        const DecodeKernel* kernel = nullptr;
        size_t accepting           = 0;
        for (const DecodeKernel& k : deltaIntCudaKernels()) {
            if (k.accepts(bound_.front().info)) {
                kernel = &k;
                ++accepting;
            }
        }
        ASSERT_EQ(accepting, 1) << width_ << " bytes";
        const std::unique_ptr<Device> device = makeCurrentCudaDevice();

        const DevicePtr<uint64_t> failure_d = clearedFailureWord();

        const ZL_Report result = testkit::launchRuns(
                device->defaultStream(),
                *kernel,
                bound_,
                testkit::withUnreadFrameStatuses(failure_d.get()));
        ZL_CUDA_CHECK(cudaDeviceSynchronize());

        // Every delta decodes, so the kernel reports no failure.
        EXPECT_EQ(failureWordOf(failure_d), 0u) << width_ << " bytes";

        ASSERT_FALSE(ZL_isError(result))
                << width_
                << " bytes: " << ZL_ErrorCode_toString(ZL_errorCode(result));
        for (size_t r = 0; r < runs_.size(); ++r) {
            const HostRun& run = runs_[r];
            std::vector<uint8_t> expected(run.numInts * width_);
            ZS_deltaDecode(
                    expected.data(),
                    run.header.data(),
                    run.deltas.data(),
                    run.numInts,
                    width_);
            std::vector<uint8_t> decoded(expected.size());
            ZL_CUDA_CHECK(cudaMemcpy(
                    decoded.data(),
                    output_d_.get() + run.outputAt,
                    decoded.size(),
                    cudaMemcpyDeviceToHost));
            EXPECT_EQ(decoded, expected) << width_ << " bytes, run " << r
                                         << " of " << run.numInts << " values";
        }
        // A store past a run's last value changes padding or the guard byte.
        std::vector<uint8_t> buffer(outputBufferBytes_);
        ZL_CUDA_CHECK(cudaMemcpy(
                buffer.data(),
                output_d_.get(),
                buffer.size(),
                cudaMemcpyDeviceToHost));
        std::vector<bool> written(buffer.size(), false);
        for (const HostRun& run : runs_) {
            for (size_t b = 0; b < run.numInts * width_; ++b) {
                written[run.outputAt + b] = true;
            }
        }
        size_t changed = 0;
        for (size_t b = 0; b < buffer.size(); ++b) {
            changed += !written[b] && buffer[b] != kGuard ? 1 : 0;
        }
        EXPECT_EQ(changed, 0) << width_ << " bytes";
    }

   private:
    size_t width_;
    std::vector<HostRun> runs_;
    std::vector<BoundCodecRun> bound_;
    DevicePtr<uint8_t> input_d_;
    DevicePtr<uint8_t> output_d_;
    size_t outputBufferBytes_ = 0;
};

TEST(DecodeDeltaIntCudaTest, DecodesRunsOfEveryLengthAsCoreDoes)
{
    // One batch per width mixes empty runs, runs of one and two values, runs
    // at and past the 2048- and 4096-value boundaries, and a run of 10
    // million values that spans thousands of blocks. This fails if a sum
    // wraps differently from core, if a tile misses the sum of the earlier
    // tiles of its run, or if a tile adds the sum of another run.
    const std::vector<RunSpec> specs{
        { 0 },    { 1 },        { 2 },    { 255 }, { 2048 },   { 2049 }, { 0 },
        { 4096 }, { 10000019 }, { 4097 }, { 1 },   { 300001 }, { 8193 }, { 2 },
    };
    for (const size_t width : kWidths) {
        const DeltaBatch batch{ width, specs, 0, 0, width };
        batch.expectDecodesAsCore();
    }
}

TEST(DecodeDeltaIntCudaTest, DecodesManySmallRunsInOneLaunch)
{
    // A call can hold tens of thousands of short runs, each one tile. This
    // fails if a short run adds another run's sum, or if its outputs land in
    // another run's output.
    std::mt19937_64 rng{ 7 };
    std::vector<RunSpec> specs(20000);
    for (RunSpec& spec : specs) {
        spec.numInts = rng() % 300;
    }
    for (const size_t width : { 1, 4 }) {
        const DeltaBatch batch{ width, specs, 0, 0, 100 + width };
        batch.expectDecodesAsCore();
    }
}

TEST(DecodeDeltaIntCudaTest, DecodesUnalignedDeltasAsCoreDoes)
{
    // A stored input can start at any byte, and a later chunk's output at any
    // multiple of its width. This fails if a delta load assumes an aligned
    // input.
    const std::vector<RunSpec> specs{ { 1 }, { 2 }, { 4097 }, { 100003 } };
    for (const size_t width : kWidths) {
        const DeltaBatch batch{ width, specs, 1, width, 200 + width };
        batch.expectDecodesAsCore();
    }
}

} // namespace
} // namespace openzl::gpu
