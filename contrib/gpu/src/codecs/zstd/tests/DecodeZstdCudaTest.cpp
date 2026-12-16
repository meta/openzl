// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "contrib/gpu/src/codecs/zstd/decode_zstd_cuda.hpp"
#include "contrib/gpu/src/codecs/zstd/plan_zstd_output.hpp"
#include "contrib/gpu/src/codecs/zstd/tests/zstd_test_frames.h"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/common/tests/unread_frame_statuses.h"
#include "contrib/gpu/src/device/cuda_device.hpp"
#include "contrib/gpu/testkit/launch_runs.h"
#include "openzl/common/errors_internal.h"
#include "openzl/common/wire_format.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

/// One zstd run whose input and output live in device memory.
struct DeviceZstdRun {
    DeviceZstdRun(const DeviceZstdRun&)            = delete;
    DeviceZstdRun& operator=(const DeviceZstdRun&) = delete;
    DeviceZstdRun(DeviceZstdRun&&)                 = delete;
    DeviceZstdRun& operator=(DeviceZstdRun&&)      = delete;

    DeviceZstdRun(const std::string& values, unsigned level)
            : stream_h(test::encodeZstdStream(values, static_cast<int>(level))),
              expected(values),
              src_d(deviceAlloc<uint8_t>(stream_h.size())),
              dst_d(deviceAlloc<uint8_t>(values.size()))
    {
        ZL_CUDA_CHECK(cudaMemcpy(
                src_d.get(),
                stream_h.data(),
                stream_h.size(),
                cudaMemcpyHostToDevice));
        ZL_CUDA_CHECK(cudaMemset(dst_d.get(), 0xA5, values.size()));
        inputInfo = {
            .shape            = { .type     = ZL_Type_serial,
                                  .numElts  = stream_h.size(),
                                  .eltWidth = 1 },
            .availableStorage = { .dataBytes = stream_h.size() },
            .planningPrefix_h = { reinterpret_cast<const std::byte*>(
                                          stream_h.data()),
                                  std::min(
                                          stream_h.size(),
                                          zstdPlanningBytes()) },
        };
        outputInfo = {
            .shape       = { .type     = ZL_Type_serial,
                             .numElts  = values.size(),
                             .eltWidth = 1 },
            .storageSize = { .dataBytes = values.size() },
        };
        input  = { .data_d = src_d.get() };
        output = { .data_d = dst_d.get() };
        run    = {
               .info    = { .transform          = { trt_standard,
                                                    ZL_StandardTransformID_zstd },
                            .frameFormatVersion = ZL_MAX_FORMAT_VERSION,
                            .inputs             = { &inputInfo, 1 },
                            .outputs            = { &outputInfo, 1 } },
               .inputs  = { &input, 1 },
               .outputs = { &output, 1 },
        };
    }

    std::string decoded() const
    {
        std::string bytes(expected.size(), '\0');
        ZL_CUDA_CHECK(cudaMemcpy(
                bytes.data(),
                output.data_d,
                bytes.size(),
                cudaMemcpyDeviceToHost));
        return bytes;
    }

    std::vector<uint8_t> stream_h;
    std::string expected;
    DevicePtr<uint8_t> src_d;
    DevicePtr<uint8_t> dst_d;
    InputStreamInfo inputInfo{};
    OutputStreamInfo outputInfo{};
    BoundInputStream input{};
    BoundOutputStream output{};
    BoundCodecRun run{};
};

/// Decodes @p runs as one batch on the current device's default stream, and
/// waits. Each run must be valid: the function checks that the failure word
/// stays 0.
ZL_Report decodeBatch(
        const DecodeKernel& kernel,
        poly::span<const BoundCodecRun> runs)
{
    const std::unique_ptr<Device> device = makeCurrentCudaDevice();
    const DevicePtr<uint64_t> failure_d  = deviceAlloc<uint64_t>(1);
    ZL_CUDA_CHECK(cudaMemset(failure_d.get(), 0, sizeof(uint64_t)));
    ZL_Report const result = testkit::launchRuns(
            device->defaultStream(),
            kernel,
            runs,
            testkit::withUnreadFrameStatuses(failure_d.get()));
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    uint64_t failure = 0;
    ZL_CUDA_CHECK(cudaMemcpy(
            &failure,
            failure_d.get(),
            sizeof(failure),
            cudaMemcpyDeviceToHost));
    EXPECT_EQ(failure, 0u);
    return result;
}

void expectDecodesUnevenBatch(const DecodeKernel& kernel)
{
    std::vector<std::unique_ptr<DeviceZstdRun>> runs;
    const size_t sizes[]    = { 300000, 1, 70000, 1234567 };
    const unsigned levels[] = { 3, 1, 19, 5 };
    std::vector<BoundCodecRun> batch;
    for (size_t i = 0; i < std::size(sizes); ++i) {
        runs.push_back(
                std::make_unique<DeviceZstdRun>(
                        test::makeCompressibleBytes(
                                sizes[i], static_cast<unsigned>(i)),
                        levels[i]));
        ASSERT_TRUE(kernel.accepts(runs.back()->run.info)) << "run " << i;
        batch.push_back(runs.back()->run);
    }

    ZL_Report const result = decodeBatch(kernel, batch);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    for (size_t i = 0; i < runs.size(); ++i) {
        EXPECT_EQ(runs[i]->decoded(), runs[i]->expected) << "run " << i;
    }
}

/**
 * The scratch of each shard of one merged batch of @p kernel, as the executor
 * sizes it: from the shard's measure.
 */
std::vector<ShardScratch> partScratch(
        const DecodeKernel& kernel,
        const std::vector<std::vector<CodecRunInfo>>& parts)
{
    std::vector<ShardMeasure> measures(parts.size());
    for (size_t p = 0; p < parts.size(); ++p) {
        EXPECT_FALSE(ZL_isError(kernel.measure(parts[p], measures[p])));
    }
    BatchChoices choices;
    EXPECT_FALSE(ZL_isError(kernel.choose(measures, choices)));
    std::vector<ShardScratch> scratch;
    for (const ShardMeasure& measure : measures) {
        scratch.push_back(measure.scratch);
    }
    return scratch;
}

TEST(DecodeZstdCudaTest, EachPartTakesTheScratchOfItsOwnFrames)
{
    // Protects the per-frame scratch rule of zstd.cuda: a part of a merged
    // batch takes the scratch of its own frames, whatever the other parts
    // hold. The test fails if the kernel gives every frame of the merged
    // batch the budget of its largest frame, which makes each 1000-byte
    // frame here take the scratch of a 2 MiB frame.
    const DeviceZstdRun large{ test::makeCompressibleBytes(2 << 20, 0), 3 };
    std::vector<std::unique_ptr<DeviceZstdRun>> small;
    std::vector<CodecRunInfo> smallInfo;
    for (unsigned i = 0; i < 63; ++i) {
        small.push_back(
                std::make_unique<DeviceZstdRun>(
                        test::makeCompressibleBytes(1000, i + 1), 3));
        smallInfo.push_back(small.back()->run.info);
    }
    // The device's kernel for zstd runs, which lives as long as the device.
    const std::unique_ptr<Device> device = makeCurrentCudaDevice();
    std::vector<DecodeShard> batches;
    ASSERT_FALSE(ZL_isError(
            device->chooseDecodeShards({ &large.run.info, 1 }, batches)));
    const DecodeKernel& kernel = *batches.at(0).kernel;

    std::vector<CodecRunInfo> combined;
    combined.push_back(large.run.info);
    combined.insert(combined.end(), smallInfo.begin(), smallInfo.end());
    const std::vector<ShardScratch> whole = partScratch(kernel, { combined });
    const std::vector<ShardScratch> onlyLarge =
            partScratch(kernel, { { large.run.info } });
    const std::vector<ShardScratch> onlySmall =
            partScratch(kernel, { smallInfo });

    // A 64-frame batch of 1 large + 63 small frames must take no more scratch
    // than the sum of the two parts, and far less than 64 large frames.
    EXPECT_LE(
            whole.at(0).extraBytes,
            onlyLarge.at(0).extraBytes + onlySmall.at(0).extraBytes);
    EXPECT_LT(whole.at(0).extraBytes, 4 * onlyLarge.at(0).extraBytes);
}

TEST(DecodeZstdCudaTest, CudaComesFirstAndDecodesAnUnevenBatch)
{
    ASSERT_FALSE(zstdCudaKernels().empty());
    EXPECT_EQ(std::string{ zstdCudaKernels().front().name }, "zstd.cuda");
    expectDecodesUnevenBatch(zstdCudaKernels().front());
}

} // namespace
} // namespace openzl::gpu
