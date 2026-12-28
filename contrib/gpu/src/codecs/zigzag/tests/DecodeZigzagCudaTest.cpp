// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/zigzag/decode_zigzag_cuda.hpp"
#include "contrib/gpu/src/codecs/zigzag/tests/zigzag_test_frames.h"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/common/tests/unread_frame_statuses.h"
#include "contrib/gpu/src/device/cuda_backend.hpp"
#include "contrib/gpu/testkit/cuda_test_device.h"
#include "contrib/gpu/testkit/launch_runs.h"
#include "openzl/common/wire_format.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

constexpr std::byte kSentinel{ 0xA5 };
constexpr size_t kGuardBytes = 16;

const DecodeKernel& kernelForWidth(size_t eltWidth)
{
    std::string name;
    switch (eltWidth) {
        case 1:
            name = "zigzag.u8.cuda";
            break;
        case 2:
            name = "zigzag.u16.cuda";
            break;
        case 4:
            name = "zigzag.u32.cuda";
            break;
        case 8:
            name = "zigzag.u64.cuda";
            break;
        default:
            throw std::runtime_error("unexpected zigzag width");
    }
    const auto kernels = zigzagCudaKernels();
    for (const DecodeKernel& kernel : kernels) {
        if (kernel.name == name) {
            return kernel;
        }
    }
    throw std::runtime_error("missing kernel " + name);
}

/**
 * One zigzag run staged on the device with configurable byte offsets on both
 * input and output, plus trailing sentinel bytes to detect out-of-bounds
 * writes. Non-movable because BoundCodecRun spans reference members.
 */
struct DeviceZigzagRun {
    DeviceZigzagRun(
            size_t width,
            size_t count,
            unsigned seed,
            size_t inOff,
            size_t outOff)
            : eltWidth{ width },
              numElts{ count },
              inputOffset{ inOff },
              outputOffset{ outOff },
              expected{ test::makeZigzagValues(width, count, seed) }
    {
        const size_t dataBytes = count * width;
        if (count > 0) {
            const std::vector<std::byte> encoded =
                    test::encodeZigzagStream(expected, width);
            if (encoded.size() != dataBytes) {
                throw std::runtime_error(
                        "encoded zigzag stream size mismatch: got "
                        + std::to_string(encoded.size()) + ", expected "
                        + std::to_string(dataBytes));
            }
            src_d = deviceAlloc<std::byte>(inOff + dataBytes);
            ZL_CUDA_CHECK(cudaMemcpy(
                    src_d.get() + inOff,
                    encoded.data(),
                    dataBytes,
                    cudaMemcpyHostToDevice));
            dst_d = deviceAlloc<std::byte>(outOff + dataBytes + kGuardBytes);
            ZL_CUDA_CHECK(cudaMemset(
                    dst_d.get(),
                    std::to_integer<int>(kSentinel),
                    outOff + dataBytes + kGuardBytes));
        }

        inputInfo[0] = {
            .shape            = { ZL_Type_numeric, count, width },
            .availableStorage = { dataBytes, 0 },
        };
        outputInfo[0] = {
            .shape       = { ZL_Type_numeric, count, width },
            .storageSize = { dataBytes, 0 },
        };
        inputs[0]  = { .data_d = count > 0 ? src_d.get() + inOff : nullptr };
        outputs[0] = { .data_d = count > 0 ? dst_d.get() + outOff : nullptr };
        run        = {
                   .info    = { .transform          = { trt_standard,
                                                        ZL_StandardTransformID_zigzag },
                                .frameFormatVersion = ZL_MAX_FORMAT_VERSION,
                                .codecHeader_h      = {},
                                .inputs             = inputInfo,
                                .outputs            = outputInfo },
                   .inputs  = inputs,
                   .outputs = outputs,
        };
    }

    DeviceZigzagRun(const DeviceZigzagRun&)            = delete;
    DeviceZigzagRun& operator=(const DeviceZigzagRun&) = delete;

    void expectDecodedAndGuarded() const
    {
        if (numElts == 0) {
            return;
        }
        const size_t dataBytes  = numElts * eltWidth;
        const size_t totalBytes = outputOffset + dataBytes + kGuardBytes;
        std::vector<std::byte> actual(totalBytes);
        ZL_CUDA_CHECK(cudaMemcpy(
                actual.data(),
                dst_d.get(),
                totalBytes,
                cudaMemcpyDeviceToHost));

        for (size_t i = 0; i < outputOffset; ++i) {
            EXPECT_EQ(actual[i], kSentinel) << "leading guard byte " << i;
        }
        const std::vector<std::byte> payload(
                actual.begin() + static_cast<std::ptrdiff_t>(outputOffset),
                actual.begin()
                        + static_cast<std::ptrdiff_t>(
                                outputOffset + dataBytes));
        EXPECT_EQ(payload, expected)
                << "width=" << eltWidth << " numElts=" << numElts
                << " inOff=" << inputOffset << " outOff=" << outputOffset;
        for (size_t i = 0; i < kGuardBytes; ++i) {
            EXPECT_EQ(actual[outputOffset + dataBytes + i], kSentinel)
                    << "trailing guard byte " << i;
        }
    }

    size_t eltWidth;
    size_t numElts;
    size_t inputOffset;
    size_t outputOffset;
    std::vector<std::byte> expected;
    DevicePtr<std::byte> src_d;
    DevicePtr<std::byte> dst_d;
    std::array<InputStreamInfo, 1> inputInfo{};
    std::array<OutputStreamInfo, 1> outputInfo{};
    std::array<BoundInputStream, 1> inputs{};
    std::array<BoundOutputStream, 1> outputs{};
    BoundCodecRun run{};
};

DevicePtr<uint64_t> clearedFailureWord()
{
    DevicePtr<uint64_t> failure_d = deviceAlloc<uint64_t>(1);
    ZL_CUDA_CHECK(cudaMemset(failure_d.get(), 0, sizeof(uint64_t)));
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    return failure_d;
}

uint64_t failureWordOf(const DevicePtr<uint64_t>& failure_d)
{
    uint64_t value = 0;
    ZL_CUDA_CHECK(cudaMemcpy(
            &value, failure_d.get(), sizeof(value), cudaMemcpyDeviceToHost));
    return value;
}

ZL_Report decodeBatch(
        const DecodeKernel& kernel,
        poly::span<const BoundCodecRun> runs)
{
    const std::unique_ptr<Device> device = testkit::makeCurrentCudaTestDevice();
    const DevicePtr<uint64_t> failure_d  = clearedFailureWord();
    const ZL_Report result               = testkit::launchRuns(
            device->unboundStream(),
            kernel,
            runs,
            testkit::withUnreadFrameStatuses(failure_d.get()));
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    EXPECT_EQ(failureWordOf(failure_d), 0u);
    return result;
}

struct RunSpec {
    size_t numElts;
    size_t inOffset;
    size_t outOffset;
};

void runSpecsBatch(
        size_t width,
        const std::vector<RunSpec>& specs,
        unsigned seedBase)
{
    const DecodeKernel& kernel = kernelForWidth(width);
    std::vector<std::unique_ptr<DeviceZigzagRun>> storage;
    std::vector<BoundCodecRun> runs;
    storage.reserve(specs.size());
    runs.reserve(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) {
        storage.push_back(
                std::make_unique<DeviceZigzagRun>(
                        width,
                        specs[i].numElts,
                        seedBase + static_cast<unsigned>(i),
                        specs[i].inOffset,
                        specs[i].outOffset));
        ASSERT_TRUE(kernel.accepts(storage.back()->run.info))
                << "width=" << width << " run=" << i;
        runs.push_back(storage.back()->run);
    }

    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, runs)))
            << "width=" << width << " runs=" << specs.size();
    for (const auto& deviceRun : storage) {
        deviceRun->expectDecodedAndGuarded();
    }
}

TEST(DecodeZigzagCudaTest, DecodesAllWidthsWithAlignedAndUnalignedOffsets)
{
    // Protects byte-exact decoding across all 4 widths (1, 2, 4, 8 bytes),
    // signed boundaries, all-16-byte-aligned batches (BatchAlign::Aligned16),
    // per-width 2048 B destination-peel boundaries, srcSkew == 0 and max
    // srcSkew == 15 extended lookahead in decodeWarpUnalignedDst, short scalar
    // fallback, empty runs, and arbitrary odd input/output offsets. Fails if
    // any path faults, corrupts boundary values, drops a run, or writes outside
    // output bounds.
    for (const size_t width :
         { size_t{ 1 }, size_t{ 2 }, size_t{ 4 }, size_t{ 8 } }) {
        // 1. All-16-byte-aligned batch -> exercises BatchAlign::Aligned16.
        const std::vector<RunSpec> alignedSpecs{
            { 70000, 0, 0 }, // multi-tile with ragged tail
            { 2048 / width, 0, 0 },
            { 1, 0, 0 }, // single aligned element
            { 0, 0, 0 }, // empty run with null addresses
        };
        runSpecsBatch(width, alignedSpecs, static_cast<unsigned>(width * 100));

        // 2. Mixed aligned and misaligned batch covering peel thresholds,
        // srcSkew == 0 and srcSkew == 15 lookahead, and scalar fallback.
        const size_t kThresholdElts = 2048 / width;
        const std::vector<RunSpec> mixedSpecs{
            { 70000, 0, 0 },
            { 35001, 1, 0 }, // odd input offset, aligned output
            { 35003, 3, 0 }, // odd input offset (+3), aligned output
            { 35005, 0, 1 }, // aligned input, odd output offset (+1)
            { 17007, 0, 3 }, // aligned input, odd output offset (+3)
            { 19999, 5, 7 }, // distinct odd input and output offsets
            { 257, 2, 2 },   // aligned for u16, unaligned for u32/u64
            { 259, 4, 4 },   // aligned for u32, unaligned for u64
            // outOffset == 15 gives elemOff0 == 16 (0 mod 16) for u16/u32/u64:
            // inOffset == 0 hits srcSkew == 0; inOffset == 15 hits srcSkew ==
            // 15 (u16 spill 17 > 16, u32 spill 19 > 16, u64 spill 23 > 20).
            { kThresholdElts - 1, 0, 15 },
            { kThresholdElts, 15, 15 },
            { kThresholdElts + 1, 15, 15 },
            { kThresholdElts + 1, 0, 15 },
            // Stays below elemOff0 + 16 + tailReserve for all widths -> scalar.
            { 2, 9, 3 },
        };
        runSpecsBatch(width, mixedSpecs, static_cast<unsigned>(width * 200));
    }
}

TEST(DecodeZigzagCudaTest, RejectsInvalidRunInDescribeWithoutLaunching)
{
    // Protects describe's validation of bound runs before any device launch.
    // Fails if describe accepts a null destination address for a non-empty run
    // or launches work.
    const DecodeKernel& kernel = kernelForWidth(4);
    DeviceZigzagRun validRun{ 4, 128, 13, 0, 0 };
    const std::array<CodecRunInfo, 1> runInfos{ validRun.run.info };
    ShardMeasure measure{};
    ASSERT_FALSE(ZL_isError(kernel.measure(runInfos, measure)));
    const std::array<ShardMeasure, 1> shards{ measure };
    BatchChoices choices{};
    ASSERT_FALSE(ZL_isError(kernel.choose(shards, choices)));

    validRun.outputs[0].data_d = nullptr;
    const std::array<BoundCodecRun, 1> runs{ validRun.run };
    alignas(64) std::array<std::byte, 256> descriptorBuf{};
    const size_t descriptorBytes =
            measure.scratch.numDescriptors * choices.descriptorSize;
    ASSERT_LE(descriptorBytes, descriptorBuf.size());

    const ZL_Report describeResult = kernel.describe(
            choices,
            runs,
            poly::span<std::byte>{ descriptorBuf.data(), descriptorBytes });
    EXPECT_EQ(ZL_errorCode(describeResult), ZL_ErrorCode_parameter_invalid);

    const ZL_Report launchResult = decodeBatch(kernel, runs);
    EXPECT_EQ(ZL_errorCode(launchResult), ZL_ErrorCode_parameter_invalid);
}

TEST(DecodeZigzagCudaTest, RejectsRunOrTileCountOverUint32MaxInMeasureAndChoose)
{
    // Protects the uint32_t run-count and tile-count launch limits in measure
    // and choose before allocation so the caller can fall back to the CPU
    // cleanly. Fails if measure or choose allows overflow or returns a
    // whole-call error instead of temporaryLibraryLimitation.
    const DecodeKernel& kernel = kernelForWidth(8);
    InputStreamInfo hugeInput{
        .shape            = { ZL_Type_numeric, SIZE_MAX / 8, 8 },
        .availableStorage = { SIZE_MAX, 0 },
    };
    OutputStreamInfo hugeOutput{
        .shape       = { ZL_Type_numeric, SIZE_MAX / 8, 8 },
        .storageSize = { SIZE_MAX, 0 },
    };
    const std::array<InputStreamInfo, 1> inputs{ hugeInput };
    const std::array<OutputStreamInfo, 1> outputs{ hugeOutput };
    const CodecRunInfo hugeRun{
        .transform          = { trt_standard, ZL_StandardTransformID_zigzag },
        .frameFormatVersion = ZL_MAX_FORMAT_VERSION,
        .inputs             = inputs,
        .outputs            = outputs,
    };
    const std::array<CodecRunInfo, 1> hugeRuns{ hugeRun };
    ShardMeasure measure{};
    EXPECT_EQ(
            ZL_errorCode(kernel.measure(hugeRuns, measure)),
            ZL_ErrorCode_temporaryLibraryLimitation);

    // Merged run-count overflow in choose.
    const std::array<ShardMeasure, 2> runOverflowShards{
        ShardMeasure{
                .scratch = { .numDescriptors =
                                     std::numeric_limits<uint32_t>::max() } },
        ShardMeasure{ .scratch = { .numDescriptors = 1 } },
    };
    BatchChoices choices{};
    EXPECT_EQ(
            ZL_errorCode(kernel.choose(runOverflowShards, choices)),
            ZL_ErrorCode_temporaryLibraryLimitation);

    // Merged tile-count overflow in choose: two individually valid 8-byte runs
    // of 2^43 elements (2^31 tiles each with kLargeRunElts = 4096) overflow
    // uint32_t when merged while total run count is only 2.
    constexpr size_t kHalfMaxTileElts = size_t{ 1 } << 43;
    const InputStreamInfo largeTileInput{
        .shape            = { ZL_Type_numeric, kHalfMaxTileElts, 8 },
        .availableStorage = { SIZE_MAX, 0 },
    };
    const OutputStreamInfo largeTileOutput{
        .shape       = { ZL_Type_numeric, kHalfMaxTileElts, 8 },
        .storageSize = { SIZE_MAX, 0 },
    };
    const std::array<InputStreamInfo, 1> largeIn{ largeTileInput };
    const std::array<OutputStreamInfo, 1> largeOut{ largeTileOutput };
    const std::array<CodecRunInfo, 1> largeTileRuns{
        CodecRunInfo{
                .transform = { trt_standard, ZL_StandardTransformID_zigzag },
                .frameFormatVersion = ZL_MAX_FORMAT_VERSION,
                .inputs             = largeIn,
                .outputs            = largeOut,
        },
    };
    ShardMeasure validShard{};
    ASSERT_FALSE(ZL_isError(kernel.measure(largeTileRuns, validShard)));
    const std::array<ShardMeasure, 2> tileOverflowShards{ validShard,
                                                          validShard };
    EXPECT_EQ(
            ZL_errorCode(kernel.choose(tileOverflowShards, choices)),
            ZL_ErrorCode_temporaryLibraryLimitation);
}

TEST(DecodeZigzagCudaTest, PreservesPendingCallerCudaError)
{
    // Protects launchKernel isolation from thread-local pending CUDA errors.
    // Fails if zigzag launch reports the caller's pre-existing error as its own
    // or clears it.
    const DecodeKernel& kernel = kernelForWidth(2);
    DeviceZigzagRun deviceRun{ 2, 1024, 17, 1, 0 };
    const std::array<BoundCodecRun, 1> runs{ deviceRun.run };
    const std::unique_ptr<Device> device = testkit::makeCurrentCudaTestDevice();
    const DevicePtr<uint64_t> failure_d  = clearedFailureWord();

    ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);
    const ZL_Report result = testkit::launchRuns(
            device->unboundStream(),
            kernel,
            runs,
            testkit::withUnreadFrameStatuses(failure_d.get()));

    EXPECT_FALSE(ZL_isError(result));
    EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidDevice);
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    deviceRun.expectDecodedAndGuarded();
    EXPECT_EQ(failureWordOf(failure_d), 0u);
}

TEST(DecodeZigzagCudaTest,
     DecodesSmallUniformAndMixedBatchesAcrossAllDispatchPaths)
{
    // Protects every multi-run dispatch path in ZigzagCudaKernel::launch:
    // warp-per-run small batches (launchWarpsBatch, aligned and unaligned),
    // medium uniform-tiled batches (aligned and unaligned), mixed small + <= 8
    // large inline batches, mixed small + 9..64 large inline batches, and mixed
    // batches with > 64 large runs (device-built tile table). Fails if any
    // dispatch path drops runs, miscomputes tile boundaries, or writes out of
    // bounds.

    // 1. Small warp-per-run batches (> 64 runs, each <= 2048 B ->
    // launchWarpsBatch), both aligned (Aligned16) and unaligned.
    for (const size_t width : { size_t{ 1 }, size_t{ 8 } }) {
        std::vector<RunSpec> alignedSmall;
        std::vector<RunSpec> unalignedSmall;
        for (size_t i = 0; i < 72; ++i) {
            const size_t count = (1024 / width) + (i % 19);
            alignedSmall.push_back({ count, 0, 0 });
            unalignedSmall.push_back({ count, i % 5, (i * 3) % 5 });
        }
        runSpecsBatch(
                width, alignedSmall, 400 + static_cast<unsigned>(width * 10));
        runSpecsBatch(
                width, unalignedSmall, 450 + static_cast<unsigned>(width * 10));
    }

    // 2. Medium uniform-tiled batches (72 runs x 16 KiB -> uniform-tiled path),
    // both aligned (Aligned16) and unaligned.
    for (const size_t width : { size_t{ 1 }, size_t{ 8 } }) {
        std::vector<RunSpec> alignedMed;
        std::vector<RunSpec> unalignedMed;
        for (size_t i = 0; i < 72; ++i) {
            alignedMed.push_back({ 16384 / width, 0, 0 });
            unalignedMed.push_back({ 16384 / width, i % 4, (i * 3) % 4 });
        }
        runSpecsBatch(
                width, alignedMed, 500 + static_cast<unsigned>(width * 10));
        runSpecsBatch(
                width, unalignedMed, 550 + static_cast<unsigned>(width * 10));
    }

    // 3. Mixed small + <= 8 large runs (launchMixedInlineBatch<T, 8>).
    {
        std::vector<RunSpec> specs;
        for (size_t i = 0; i < 70; ++i) {
            specs.push_back({ 64 + (i % 17), 1, 3 });
        }
        specs.push_back({ 16384 + 7, 5, 7 });
        specs.push_back({ 12288 + 3, 1, 0 });
        runSpecsBatch(4, specs, 700);
    }

    // 4. Mixed small + 9..64 large runs (launchMixedInlineBatch<T, 64>).
    {
        std::vector<RunSpec> specs;
        for (size_t i = 0; i < 60; ++i) {
            specs.push_back({ 96 + (i % 13), i % 3, (i + 1) % 3 });
        }
        for (size_t i = 0; i < 12; ++i) {
            specs.push_back({ 10000 + i * 37, (i & 1u) ? 3u : 0u, 5u });
        }
        runSpecsBatch(4, specs, 800);
    }

    // 5. Mixed small + > 64 large runs (device-built tile table path).
    {
        std::vector<RunSpec> specs;
        for (size_t i = 0; i < 70; ++i) {
            specs.push_back({ 128 + i, i % 3, 0 });
            specs.push_back(
                    { 18000 + i, (i & 1u) ? 3u : 0u, (i & 2u) ? 5u : 0u });
        }
        runSpecsBatch(2, specs, 900);
    }
}

} // namespace
} // namespace openzl::gpu
