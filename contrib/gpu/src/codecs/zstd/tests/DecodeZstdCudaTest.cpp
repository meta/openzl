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
#include "contrib/gpu/src/codecs/zstd/zstd_decode_cuda.hpp"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/common/tests/unread_frame_statuses.h"
#include "contrib/gpu/src/device/cuda_backend.hpp"
#include "contrib/gpu/src/device/cuda_kernel_table.hpp"
#include "contrib/gpu/src/device/decode_dispatch.hpp"
#include "contrib/gpu/testkit/cuda_test_device.h"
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
    const std::unique_ptr<Device> device = testkit::makeCurrentCudaTestDevice();
    const DevicePtr<uint64_t> failure_d  = deviceAlloc<uint64_t>(1);
    ZL_CUDA_CHECK(cudaMemset(failure_d.get(), 0, sizeof(uint64_t)));
    ZL_Report const result = testkit::launchRuns(
            device->unboundStream(),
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
    // 16383 and 16384 bytes: just below and at kZstdPointerJumpMinBytes.
    const size_t sizes[]    = { 300000, 1, 70000, 1234567, 16383, 16384 };
    const unsigned levels[] = { 3, 1, 19, 5, 3, 3 };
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
    const std::unique_ptr<Device> device = testkit::makeCurrentCudaTestDevice();
    std::vector<DecodeShard> batches;
    ASSERT_FALSE(ZL_isError(chooseDecodeShards(
            device->kernelTable(), { &large.run.info, 1 }, batches)));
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

TEST(DecodeZstdCudaTest,
     AShardOfSerialFramesReservesItsPartOfThePointerJumpState)
{
    // Protects the scratch of a merged batch with pointer jumping: the shards
    // of a merged batch reserve at least the scratch of the whole batch, also
    // when every frame of one shard is below kZstdPointerJumpMinBytes, so
    // that it takes no jump positions. The test fails if such a shard
    // reserves no pointer-jump state, while the merged batch takes the repeat
    // offsets of its blocks and a base for each of its frames.
    std::vector<std::unique_ptr<DeviceZstdRun>> runs;
    std::vector<CodecRunInfo> serial;
    for (unsigned i = 0; i < 64; ++i) {
        runs.push_back(
                std::make_unique<DeviceZstdRun>(
                        i % 2 == 0 ? std::string{}
                                   : test::makeCompressibleBytes(1000, i),
                        3));
        serial.push_back(runs.back()->run.info);
    }
    const DeviceZstdRun jumping{
        test::makeCompressibleBytes(kZstdPointerJumpMinBytes, 0), 3
    };
    std::vector<CodecRunInfo> all = serial;
    all.push_back(jumping.run.info);
    const DecodeKernel& cuda =
            zstdCudaKernels(ZstdMatchResolution::pointerJump)[0];

    const std::vector<ShardScratch> parts =
            partScratch(cuda, { serial, { jumping.run.info } });
    const std::vector<ShardScratch> whole = partScratch(cuda, { all });

    EXPECT_GE(
            parts.at(0).extraBytes + parts.at(1).extraBytes,
            whole.at(0).extraBytes);
}

TEST(DecodeZstdCudaTest, CudaComesFirstAndDecodesAnUnevenBatch)
{
    ASSERT_FALSE(zstdCudaKernels().empty());
    EXPECT_EQ(std::string{ zstdCudaKernels().front().name }, "zstd.cuda");
    expectDecodesUnevenBatch(zstdCudaKernels().front());
}

TEST(DecodeZstdCudaTest, EveryMatchResolutionDecodesAnUnevenBatch)
{
    // Protects the match-resolution option of the zstd kernels: each mode
    // decodes a batch of frames of 1 byte to 1.2 MB byte-exact, with frames
    // just below and at kZstdPointerJumpMinBytes. The test fails if a mode
    // decodes in scratch that its measure did not reserve, or decodes a
    // frame to other bytes.
    for (const ZstdMatchResolution resolution :
         { ZstdMatchResolution::serial, ZstdMatchResolution::pointerJump }) {
        const DecodeKernel& cuda = zstdCudaKernels(resolution)[0];
        ASSERT_EQ(std::string{ cuda.name }, "zstd.cuda");
        expectDecodesUnevenBatch(cuda);
    }
}

TEST(DecodeZstdCudaTest, PointerJumpingFromSixteenKiBIsTheDefault)
{
    // Protects the default match resolution: frames of at least 16 KiB
    // resolve their matches by pointer jumping, and smaller frames execute
    // serially. Serial execution stays selectable and reserves no
    // pointer-jump state. The test fails if the default of cudaKernelTable
    // or of zstdCudaKernels changes, if a frame below 16 KiB takes jump
    // positions or a frame of 16 KiB takes none, or if a serial measure
    // reserves the state.
    const DeviceZstdRun run{ test::makeCompressibleBytes(300000, 0), 3 };
    const auto measureOf = [](const DecodeKernel& kernel,
                              const DeviceZstdRun& r) {
        ShardMeasure measure;
        EXPECT_FALSE(ZL_isError(kernel.measure({ &r.run.info, 1 }, measure)));
        return measure;
    };
    const auto extraBytesOf = [&](const DecodeKernel& kernel) {
        return measureOf(kernel, run).scratch.extraBytes;
    };
    const DeviceKernelTable table = cudaKernelTable();
    const DecodeKernel& byDefaultKernel =
            table.decode[ZL_StandardTransformID_zstd].front();
    const DeviceZstdRun below{
        test::makeCompressibleBytes(kZstdPointerJumpMinBytes - 1, 1), 3
    };
    const DeviceZstdRun at{
        test::makeCompressibleBytes(kZstdPointerJumpMinBytes, 2), 3
    };

    const size_t byDefault = extraBytesOf(byDefaultKernel);
    const size_t serial =
            extraBytesOf(zstdCudaKernels(ZstdMatchResolution::serial)[0]);
    const size_t jump =
            extraBytesOf(zstdCudaKernels(ZstdMatchResolution::pointerJump)[0]);

    EXPECT_EQ(byDefault, jump);
    EXPECT_EQ(extraBytesOf(zstdCudaKernels()[0]), jump);
    // values[3] holds the jump positions of the measured frames.
    EXPECT_EQ(measureOf(byDefaultKernel, below).values[3], 0u);
    EXPECT_EQ(
            measureOf(byDefaultKernel, at).values[3], kZstdPointerJumpMinBytes);
    // The decoder scratch without pointer-jump state, and one status.
    EXPECT_EQ(
            serial,
            zstdDecodeDeviceScratchBytes(1, zstdFrameScratchBudget(300000))
                    + sizeof(ZstdFrameStatus));
    // Jump scratch includes a 4-byte pointer per output byte.
    EXPECT_GE(jump, serial + 4 * 300000);
}

} // namespace
} // namespace openzl::gpu
