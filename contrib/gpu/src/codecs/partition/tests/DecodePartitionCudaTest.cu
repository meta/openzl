// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "contrib/gpu/src/codecs/float_deconstruct/tests/bf16_test_frames.h"
#include "contrib/gpu/src/codecs/partition/decode_partition_binding.hpp"
#include "contrib/gpu/src/codecs/partition/decode_partition_cuda.hpp"
#include "contrib/gpu/src/codecs/partition/tests/partition_test_frames.h"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/common/failure_report.hpp"
#include "contrib/gpu/src/common/tests/unread_frame_statuses.h"
#include "contrib/gpu/src/decompress/gpu_decompress_cuda.h"
#include "contrib/gpu/src/decompress/tests/decompress_on_gpu.h"
#include "contrib/gpu/src/device/cuda_device.hpp"
#include "contrib/gpu/src/device/cuda_kernel_table.hpp"
#include "contrib/gpu/testkit/frame_factory.h"
#include "contrib/gpu/testkit/frame_verifier.h"
#include "contrib/gpu/testkit/launch_runs.h"
#include "contrib/gpu/testkit/multichunk_frame.h"
#include "openzl/codecs/partition/common_partition.h"
#include "openzl/codecs/zl_partition.h"
#include "openzl/common/wire_format.h"
#include "openzl/openzl.hpp"
#include "openzl/zl_errors.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

constexpr std::byte kSentinel{ 0xA5 };
constexpr size_t kGuardTailBytes = 16;

struct DevicePartitionRunFixture {
    DevicePartitionRunFixture(
            test::PartitionStreams encoded,
            size_t bucketsOffset,
            size_t offsetsOffset,
            size_t dstOffset,
            uint32_t frameIndex = 0,
            uint64_t reportRank = 0)
            : streams{ std::move(encoded) },
              bucketsOffset{ bucketsOffset },
              offsetsOffset{ offsetsOffset },
              dstOffset{ dstOffset }
    {
        const size_t numElts     = streams.buckets.size();
        const size_t offsetsSize = streams.offsets.size();
        const size_t outBytes    = numElts * streams.eltWidth;

        buckets_d = upload(streams.buckets, bucketsOffset);
        if (offsetsSize != 0 || offsetsOffset != 0) {
            offsets_d = upload(streams.offsets, offsetsOffset);
        }
        const size_t allocBytes = dstOffset + outBytes + kGuardTailBytes;
        output_d                = deviceAlloc<std::byte>(allocBytes);
        ZL_CUDA_CHECK(cudaMemset(
                output_d.get(), std::to_integer<int>(kSentinel), allocBytes));

        inputInfo[0] = {
            .shape            = { ZL_Type_numeric, numElts, 1 },
            .availableStorage = { numElts, 0 },
        };
        inputInfo[1] = {
            .shape            = { ZL_Type_serial, offsetsSize, 1 },
            .availableStorage = { offsetsSize, 0 },
        };
        outputInfo[0] = {
            .shape       = { ZL_Type_numeric, numElts, streams.eltWidth },
            .storageSize = { outBytes, 0 },
        };
        inputs[0]  = { .data_d = numElts == 0
                               ? nullptr
                               : buckets_d.get() + bucketsOffset };
        inputs[1]  = { .data_d = offsetsSize == 0
                               ? nullptr
                               : offsets_d.get() + offsetsOffset };
        outputs[0] = { .data_d = outBytes == 0 ? nullptr
                                               : output_d.get() + dstOffset };

        run = {
            .info    = { .transform          = { trt_standard,
                                                 ZL_StandardTransformID_partition },
                         .frameFormatVersion = ZL_MAX_FORMAT_VERSION,
                         .codecHeader_h      = streams.codecHeader_h,
                         .inputs             = inputInfo,
                         .outputs            = outputInfo,
                         .frameIndex         = frameIndex,
                         .reportRank         = reportRank },
            .inputs  = inputs,
            .outputs = outputs,
        };
    }

    DevicePartitionRunFixture(const DevicePartitionRunFixture&) = delete;
    DevicePartitionRunFixture& operator=(const DevicePartitionRunFixture&) =
            delete;

    std::string downloadBytes() const
    {
        const size_t outBytes   = streams.buckets.size() * streams.eltWidth;
        const size_t totalBytes = dstOffset + outBytes + kGuardTailBytes;
        std::vector<std::byte> buf(totalBytes);
        ZL_CUDA_CHECK(cudaMemcpy(
                buf.data(),
                output_d.get(),
                totalBytes,
                cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < dstOffset; ++i) {
            EXPECT_EQ(buf[i], kSentinel) << "prefix guard overwritten at " << i;
        }
        for (size_t i = dstOffset + outBytes; i < totalBytes; ++i) {
            EXPECT_EQ(buf[i], kSentinel) << "tail guard overwritten at " << i;
        }
        return { reinterpret_cast<const char*>(buf.data() + dstOffset),
                 outBytes };
    }

    test::PartitionStreams streams;
    size_t bucketsOffset;
    size_t offsetsOffset;
    size_t dstOffset;
    DevicePtr<std::byte> buckets_d;
    DevicePtr<std::byte> offsets_d;
    DevicePtr<std::byte> output_d;
    std::array<InputStreamInfo, 2> inputInfo{};
    std::array<OutputStreamInfo, 1> outputInfo{};
    std::array<BoundInputStream, 2> inputs{};
    std::array<BoundOutputStream, 1> outputs{};
    BoundCodecRun run{};

   private:
    static DevicePtr<std::byte> upload(
            const std::vector<uint8_t>& bytes,
            size_t offset)
    {
        const size_t total         = std::max<size_t>(bytes.size() + offset, 1);
        DevicePtr<std::byte> buf_d = deviceAlloc<std::byte>(total);
        if (!bytes.empty()) {
            ZL_CUDA_CHECK(cudaMemcpy(
                    buf_d.get() + offset,
                    bytes.data(),
                    bytes.size(),
                    cudaMemcpyHostToDevice));
        }
        return buf_d;
    }
};

const DecodeKernel& partitionKernel()
{
    const auto kernels = partitionCudaKernels();
    if (kernels.empty()) {
        throw std::runtime_error("no partition CUDA kernel registered");
    }
    return kernels[0];
}

struct LaunchOutcome {
    ZL_Report report;
    uint64_t failureWord = 0;
    std::vector<uint32_t> frameStatuses;
};

LaunchOutcome launchAndReadStatuses(
        const DecodeKernel& kernel,
        poly::span<const BoundCodecRun> runs,
        size_t numFrames)
{
    const std::unique_ptr<Device> device = makeCurrentCudaDevice();
    const DevicePtr<uint64_t> failure_d  = deviceAlloc<uint64_t>(1);
    const DevicePtr<uint32_t> statuses_d =
            deviceAlloc<uint32_t>(std::max<size_t>(numFrames, 1));
    ZL_CUDA_CHECK(cudaMemset(failure_d.get(), 0, sizeof(uint64_t)));
    ZL_CUDA_CHECK(cudaMemset(
            statuses_d.get(),
            0,
            std::max<size_t>(numFrames, 1) * sizeof(uint32_t)));
    ZL_CUDA_CHECK(cudaDeviceSynchronize());

    const FailureOutputs failure{
        .word_d          = failure_d.get(),
        .frameStatuses_d = statuses_d.get(),
    };
    const ZL_Report report =
            testkit::launchRuns(device->defaultStream(), kernel, runs, failure);
    ZL_CUDA_CHECK(cudaDeviceSynchronize());

    LaunchOutcome outcome{ .report = report };
    ZL_CUDA_CHECK(cudaMemcpy(
            &outcome.failureWord,
            failure_d.get(),
            sizeof(outcome.failureWord),
            cudaMemcpyDeviceToHost));
    outcome.frameStatuses.resize(numFrames);
    if (numFrames != 0) {
        ZL_CUDA_CHECK(cudaMemcpy(
                outcome.frameStatuses.data(),
                statuses_d.get(),
                numFrames * sizeof(uint32_t),
                cudaMemcpyDeviceToHost));
    }
    return outcome;
}

TEST(DecodePartitionCudaTest, KernelRegisteredInCudaKernelTable)
{
    // Protects CUDA runtime registration for partition (transform ID 64).
    // Fails if cudaKernelTable omits partition or names the wrong kernel.
    const DeviceKernelTable table = cudaKernelTable();
    const auto& list = table.decode[ZL_StandardTransformID_partition];
    ASSERT_FALSE(list.empty());
    EXPECT_STREQ(list[0].name, "partition.cuda");
}

TEST(DecodePartitionCudaTest, DecodesAllWidthsPresetsAndCustomModesInOneBatch)
{
    // Verifies mixed small + large runs, all widths (1/2/4/8), all 3 built-in
    // presets, custom pow2, custom general varint, 256 partitions, 1-partition
    // non-zero start, 0-bit buckets, and empty runs inside one GPU launch.
    // Fails if any variant, table layout, or tile scan produces wrong bytes.
    const DecodeKernel& kernel = partitionKernel();

    const std::vector<uint8_t> u8Vals =
            test::makePartitionValues<uint8_t>(257, 0, 255, 10);
    const std::vector<uint16_t> u16Small =
            test::makePartitionValues<uint16_t>(1023, 0, 65535, 11);
    const std::vector<uint16_t> u16Large =
            test::makePartitionValues<uint16_t>(20003, 0, 65535, 12);
    const std::vector<uint32_t> u32OffsetsLarge =
            test::makePartitionValues<uint32_t>(33001, 1, 0xFFFFFFFFu, 13);
    const std::vector<uint32_t> u32LengthsSmall =
            test::makePartitionValues<uint32_t>(
                    512, 0, 15, 14); // 0-bit buckets
    const std::vector<uint32_t> u32LengthsLarge =
            test::makePartitionValues<uint32_t>(18500, 0, 5000000, 15);
    const std::vector<uint64_t> u64CustomLarge =
            test::makePartitionValues<uint64_t>(
                    17000, 1000, (uint64_t{ 1 } << 58) + 999, 16);
    const std::vector<uint8_t> u8All256 =
            test::makePartitionValues<uint8_t>(4099, 0, 255, 17);
    const std::vector<uint32_t> u32SinglePart =
            test::makePartitionValues<uint32_t>(300, 1000, 1255, 18);
    const std::vector<uint32_t> u32Empty{};

    std::vector<uint64_t> sizes256(256, 1);

    std::vector<std::unique_ptr<DevicePartitionRunFixture>> fixtures;
    std::vector<std::string> expected;
    auto addRun = [&](test::PartitionStreams streams, std::string expectBytes) {
        fixtures.push_back(
                std::make_unique<DevicePartitionRunFixture>(
                        std::move(streams), 0, 0, 0));
        expected.push_back(std::move(expectBytes));
    };

    addRun(test::encodePartition(
                   u8Vals, nodes::Partition{ 0, { 16, 112, 128 } }),
           test::bytesOfValues(u8Vals));
    addRun(test::encodePartition(
                   u16Small,
                   nodes::Partition{ ZL_PartitionParamsPreset_varbyte16 }),
           test::bytesOfValues(u16Small));
    addRun(test::encodePartition(
                   u16Large,
                   nodes::Partition{ ZL_PartitionParamsPreset_varbyte16 }),
           test::bytesOfValues(u16Large));
    addRun(test::encodePartition(
                   u32OffsetsLarge,
                   nodes::Partition{
                           ZL_PartitionParamsPreset_quantizeOffsets }),
           test::bytesOfValues(u32OffsetsLarge));
    addRun(test::encodePartition(
                   u32LengthsSmall,
                   nodes::Partition{
                           ZL_PartitionParamsPreset_quantizeLengths }),
           test::bytesOfValues(u32LengthsSmall));
    addRun(test::encodePartition(
                   u32LengthsLarge,
                   nodes::Partition{
                           ZL_PartitionParamsPreset_quantizeLengths }),
           test::bytesOfValues(u32LengthsLarge));
    addRun(test::encodePartition(
                   u64CustomLarge,
                   nodes::Partition{ 1000,
                                     { 1ULL << 16, 1ULL << 32, 1ULL << 58 } }),
           test::bytesOfValues(u64CustomLarge));
    addRun(test::encodePartition(u8All256, nodes::Partition{ 0, sizes256 }),
           test::bytesOfValues(u8All256));
    addRun(test::encodePartition(
                   u32SinglePart, nodes::Partition{ 1000, { 256 } }),
           test::bytesOfValues(u32SinglePart));
    addRun(test::encodePartition(
                   u32Empty,
                   nodes::Partition{
                           ZL_PartitionParamsPreset_quantizeOffsets }),
           test::bytesOfValues(u32Empty));

    std::vector<BoundCodecRun> runs;
    for (const auto& f : fixtures) {
        ASSERT_TRUE(kernel.accepts(f->run.info));
        runs.push_back(f->run);
    }

    const LaunchOutcome outcome = launchAndReadStatuses(kernel, runs, 1);
    ASSERT_FALSE(ZL_isError(outcome.report));
    EXPECT_EQ(outcome.failureWord, 0u);
    EXPECT_EQ(outcome.frameStatuses[0], 0u);

    for (size_t i = 0; i < fixtures.size(); ++i) {
        EXPECT_EQ(fixtures[i]->downloadBytes(), expected[i]) << "run " << i;
    }
}

TEST(DecodePartitionCudaTest, DecodesWide64BitOffsetsAndNineByteSpans)
{
    // Exercises 59-, 63-, and 64-bit offsets that cross 9 consecutive bytes in
    // the offset bitstream when bitInByte + nbBits > 64, including the maximum
    // legal 64-bit bucket (startValue=1, size=UINT64_MAX summing to 2^64).
    // Fails if shift masks or 9-byte reads have UB or drop high bits.
    const DecodeKernel& kernel = partitionKernel();

    // Mix 1-bit, 59-bit, and 63-bit buckets so bitInByte hits every residue
    // 0..7.
    const nodes::Partition wideMulti{
        0, { 2, uint64_t{ 1 } << 59, uint64_t{ 1 } << 63 }
    };
    std::vector<uint64_t> wideVals;
    wideVals.reserve(5000);
    for (size_t i = 0; i < 5000; ++i) {
        if (i % 3 == 0) {
            wideVals.push_back(i & 1);
        } else if (i % 3 == 1) {
            wideVals.push_back(
                    2
                    + ((uint64_t{ i } * 0x9E3779B97F4A7C15ULL)
                       & ((1ULL << 59) - 1)));
        } else {
            const uint64_t base = 2 + (1ULL << 59);
            const uint64_t off  = (uint64_t{ i } * 0xBF58476D1CE4E5B9ULL)
                    & ((1ULL << 63) - 1);
            wideVals.push_back(base + off);
        }
    }

    // Single-partition 64-bit offset bucket covering [1, UINT64_MAX], plus
    // mixed 1-bit + 64-bit buckets (small and large) so 64-bit offsets hit
    // every nonzero bitInByte residue (true 9-byte spans).
    const nodes::Partition full64{ 1,
                                   { std::numeric_limits<uint64_t>::max() } };
    std::vector<uint64_t> full64Vals;
    full64Vals.reserve(129);
    for (size_t i = 0; i < 129; ++i) {
        full64Vals.push_back(
                i == 0 ? 1ULL
                       : (i == 1 ? std::numeric_limits<uint64_t>::max()
                                 : (uint64_t{ i } * 0xD6E8FEB86659FD93ULL)
                                          | 1ULL));
    }

    const nodes::Partition mixed64{
        0, { 2, std::numeric_limits<uint64_t>::max() - 1 }
    };
    auto makeMixed64 = [](size_t n) {
        std::vector<uint64_t> v;
        v.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            if ((i & 1u) == 0u) {
                v.push_back((i >> 1) & 1u);
            } else {
                const uint64_t val =
                        (uint64_t{ i } * 0x9E3779B97F4A7C15ULL) | 2ULL;
                v.push_back(
                        i == 1 ? std::numeric_limits<uint64_t>::max() : val);
            }
        }
        return v;
    };
    const std::vector<uint64_t> mixed64Small = makeMixed64(131);
    const std::vector<uint64_t> mixed64Large = makeMixed64(4501);

    DevicePartitionRunFixture wideFix{
        test::encodePartition(wideVals, wideMulti), 1, 3, 5
    };
    DevicePartitionRunFixture fullFix{
        test::encodePartition(full64Vals, full64), 3, 1, 7
    };
    DevicePartitionRunFixture mixedSmallFix{
        test::encodePartition(mixed64Small, mixed64), 1, 1, 3
    };
    DevicePartitionRunFixture mixedLargeFix{
        test::encodePartition(mixed64Large, mixed64), 3, 2, 5
    };
    const std::array<BoundCodecRun, 4> runs{
        wideFix.run, fullFix.run, mixedSmallFix.run, mixedLargeFix.run
    };

    const LaunchOutcome outcome = launchAndReadStatuses(kernel, runs, 1);
    ASSERT_FALSE(ZL_isError(outcome.report));
    EXPECT_EQ(outcome.failureWord, 0u);
    EXPECT_EQ(wideFix.downloadBytes(), test::bytesOfValues(wideVals));
    EXPECT_EQ(fullFix.downloadBytes(), test::bytesOfValues(full64Vals));
    EXPECT_EQ(mixedSmallFix.downloadBytes(), test::bytesOfValues(mixed64Small));
    EXPECT_EQ(mixedLargeFix.downloadBytes(), test::bytesOfValues(mixed64Large));
}

TEST(DecodePartitionCudaTest, DecodesArbitraryOddOffsetsAndTrailingPadding)
{
    // Stored frame streams can start at any byte offset, and CPU DI_partition
    // accepts unused trailing bytes in the serial offsets stream. Fails if odd
    // input/output addresses fault or trailing unused bytes trigger an error.
    const DecodeKernel& kernel = partitionKernel();

    const std::vector<uint16_t> u16Vals =
            test::makePartitionValues<uint16_t>(6000, 0, 65535, 21);
    test::PartitionStreams u16Streams = test::encodePartition(
            u16Vals, nodes::Partition{ ZL_PartitionParamsPreset_varbyte16 });
    u16Streams.offsets.push_back(0xFF);
    u16Streams.offsets.push_back(0xEE);

    const std::vector<uint32_t> u32Vals =
            test::makePartitionValues<uint32_t>(513, 1, 100000, 22);
    test::PartitionStreams u32Streams = test::encodePartition(
            u32Vals,
            nodes::Partition{ ZL_PartitionParamsPreset_quantizeOffsets });
    u32Streams.offsets.push_back(0xAA);

    const std::vector<uint64_t> u64Vals =
            test::makePartitionValues<uint64_t>(4200, 10, 1000000, 23);
    test::PartitionStreams u64Streams = test::encodePartition(
            u64Vals, nodes::Partition{ 10, { 100, 9900, 1000000 } });

    DevicePartitionRunFixture f16{ std::move(u16Streams), 1, 3, 1 };
    DevicePartitionRunFixture f32{ std::move(u32Streams), 3, 1, 3 };
    DevicePartitionRunFixture f64{ std::move(u64Streams), 5, 7, 3 };
    const std::array<BoundCodecRun, 3> runs{ f16.run, f32.run, f64.run };

    const LaunchOutcome outcome = launchAndReadStatuses(kernel, runs, 1);
    ASSERT_FALSE(ZL_isError(outcome.report));
    EXPECT_EQ(outcome.failureWord, 0u);
    EXPECT_EQ(f16.downloadBytes(), test::bytesOfValues(u16Vals));
    EXPECT_EQ(f32.downloadBytes(), test::bytesOfValues(u32Vals));
    EXPECT_EQ(f64.downloadBytes(), test::bytesOfValues(u64Vals));
}

TEST(DecodePartitionCudaTest, ReportsMalformedInputsAndRankPrecedence)
{
    // Verifies device error detection for OOB bucket IDs (corruption) and
    // truncated offset bitstreams (srcSize_tooSmall) on both small and large
    // runs, OOB-over-truncation precedence within one run, lowest-rank winner
    // within one frame, lowest-frame winner in failure_d, and sibling
    // isolation. Fails if bad input is accepted, reports the wrong code/rank,
    // or corrupts a sibling run's output.
    const DecodeKernel& kernel = partitionKernel();

    // Frame 0: good large run (must decode cleanly despite other bad frames).
    const std::vector<uint32_t> goodVals =
            test::makePartitionValues<uint32_t>(5000, 1, 100000, 30);
    DevicePartitionRunFixture goodFix{
        test::encodePartition(
                goodVals,
                nodes::Partition{ ZL_PartitionParamsPreset_quantizeOffsets }),
        0,
        0,
        0,
        /*frameIndex=*/0,
        /*reportRank=*/reportRankOf(0, codecRunStage(0))
    };

    // Frame 1: two runs in one frame — lower rank is OOB bucket (corruption,
    // higher numeric code), higher rank is truncated (srcSize_tooSmall, lower
    // numeric code). Lowest rank (corruption) must beat lower error code.
    test::PartitionStreams oobSmallF1 = test::encodePartition(
            test::makePartitionValues<uint32_t>(100, 1, 1000, 32),
            nodes::Partition{ ZL_PartitionParamsPreset_quantizeOffsets });
    oobSmallF1.buckets[50] = 32; // preset 0 has 32 partitions (0..31)
    DevicePartitionRunFixture f1LowRank{
        std::move(oobSmallF1),
        0,
        0,
        0,
        /*frameIndex=*/1,
        /*reportRank=*/reportRankOf(0, codecRunStage(0))
    };

    test::PartitionStreams truncLarge = test::encodePartition(
            test::makePartitionValues<uint32_t>(5000, 1000, 100000, 31),
            nodes::Partition{ ZL_PartitionParamsPreset_quantizeOffsets });
    ASSERT_GT(truncLarge.offsets.size(), size_t{ 8 });
    truncLarge.offsets.pop_back();
    DevicePartitionRunFixture f1HighRank{
        std::move(truncLarge),
        0,
        0,
        0,
        /*frameIndex=*/1,
        /*reportRank=*/reportRankOf(0, codecRunStage(1))
    };

    // Frame 2: single large run with BOTH OOB bucket and truncated offsets.
    // OOB bucket (corruption) takes precedence over srcSize_tooSmall.
    test::PartitionStreams oobAndTruncLarge = test::encodePartition(
            test::makePartitionValues<uint16_t>(5000, 0, 65535, 33),
            nodes::Partition{ ZL_PartitionParamsPreset_varbyte16 });
    oobAndTruncLarge.buckets[4500] = 16; // varbyte16 has 16 partitions (0..15)
    oobAndTruncLarge.offsets.resize(oobAndTruncLarge.offsets.size() / 2);
    DevicePartitionRunFixture f2Both{
        std::move(oobAndTruncLarge),
        0,
        0,
        0,
        /*frameIndex=*/2,
        /*reportRank=*/reportRankOf(0, codecRunStage(0))
    };

    // Frame 3: short (< 8 B) small run truncated by 1 byte -> srcSize_tooSmall.
    test::PartitionStreams truncShort = test::encodePartition(
            std::vector<uint32_t>{ 100, 200, 300, 400 },
            nodes::Partition{ ZL_PartitionParamsPreset_quantizeOffsets });
    ASSERT_GT(truncShort.offsets.size(), size_t{ 0 });
    ASSERT_LT(truncShort.offsets.size(), size_t{ 8 });
    truncShort.offsets.pop_back();
    DevicePartitionRunFixture f3ShortTrunc{
        std::move(truncShort),
        0,
        0,
        0,
        /*frameIndex=*/3,
        /*reportRank=*/reportRankOf(0, codecRunStage(0))
    };

    // Frame 4: single small run with only an OOB bucket -> corruption.
    test::PartitionStreams oobSmallOnly = test::encodePartition(
            test::makePartitionValues<uint16_t>(200, 0, 65535, 34),
            nodes::Partition{ ZL_PartitionParamsPreset_varbyte16 });
    oobSmallOnly.buckets[150] = 16;
    DevicePartitionRunFixture f4SmallOob{
        std::move(oobSmallOnly),
        0,
        0,
        0,
        /*frameIndex=*/4,
        /*reportRank=*/reportRankOf(0, codecRunStage(0))
    };

    // Frame 5: single large run with only truncated offsets ->
    // srcSize_tooSmall.
    test::PartitionStreams truncLargeOnly = test::encodePartition(
            test::makePartitionValues<uint32_t>(5000, 1000, 100000, 35),
            nodes::Partition{ ZL_PartitionParamsPreset_quantizeOffsets });
    ASSERT_GT(truncLargeOnly.offsets.size(), size_t{ 8 });
    truncLargeOnly.offsets.pop_back();
    DevicePartitionRunFixture f5TruncLarge{
        std::move(truncLargeOnly),
        0,
        0,
        0,
        /*frameIndex=*/5,
        /*reportRank=*/reportRankOf(0, codecRunStage(0))
    };

    const std::array<BoundCodecRun, 7> runs{ goodFix.run,      f1LowRank.run,
                                             f1HighRank.run,   f2Both.run,
                                             f3ShortTrunc.run, f4SmallOob.run,
                                             f5TruncLarge.run };

    const LaunchOutcome outcome = launchAndReadStatuses(kernel, runs, 6);
    ASSERT_FALSE(ZL_isError(outcome.report));
    EXPECT_EQ(goodFix.downloadBytes(), test::bytesOfValues(goodVals));
    EXPECT_EQ(outcome.frameStatuses[0], 0u);
    EXPECT_EQ(
            outcome.frameStatuses[1],
            static_cast<uint32_t>(ZL_ErrorCode_corruption));
    EXPECT_EQ(
            outcome.frameStatuses[2],
            static_cast<uint32_t>(ZL_ErrorCode_corruption));
    EXPECT_EQ(
            outcome.frameStatuses[3],
            static_cast<uint32_t>(ZL_ErrorCode_srcSize_tooSmall));
    EXPECT_EQ(
            outcome.frameStatuses[4],
            static_cast<uint32_t>(ZL_ErrorCode_corruption));
    EXPECT_EQ(
            outcome.frameStatuses[5],
            static_cast<uint32_t>(ZL_ErrorCode_srcSize_tooSmall));
    EXPECT_EQ(
            outcome.failureWord, failureWordValue(ZL_ErrorCode_corruption, 1));
}

TEST(DecodePartitionCudaTest,
     PreservesPendingCallerCudaErrorAndRejectsChooseOverflow)
{
    // Verifies that launch does not clear or attribute a caller's pending CUDA
    // error, and that choose rejects merged shard counts above UINT32_MAX
    // before device allocation. Fails if launch calls cudaGetLastError or
    // choose wraps.
    const DecodeKernel& kernel = partitionKernel();
    const std::vector<uint32_t> vals =
            test::makePartitionValues<uint32_t>(128, 1, 10000, 40);
    DevicePartitionRunFixture fix{
        test::encodePartition(
                vals,
                nodes::Partition{ ZL_PartitionParamsPreset_quantizeOffsets }),
        0,
        0,
        0
    };
    const std::array<BoundCodecRun, 1> runs{ fix.run };
    const std::unique_ptr<Device> device = makeCurrentCudaDevice();
    const DevicePtr<uint64_t> failure_d  = deviceAlloc<uint64_t>(1);
    ZL_CUDA_CHECK(cudaMemset(failure_d.get(), 0, sizeof(uint64_t)));
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);

    const ZL_Report launchRes = testkit::launchRuns(
            device->defaultStream(),
            kernel,
            runs,
            testkit::withUnreadFrameStatuses(failure_d.get()));
    EXPECT_FALSE(ZL_isError(launchRes));
    EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidDevice);
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    EXPECT_EQ(fix.downloadBytes(), test::bytesOfValues(vals));

    const std::array<ShardMeasure, 2> overflowShards{
        ShardMeasure{
                .values = { std::numeric_limits<uint32_t>::max(), 0, 0, 1 } },
        ShardMeasure{ .values = { 1, 0, 0, 1 } },
    };
    BatchChoices choices{};
    EXPECT_EQ(
            ZL_errorCode(kernel.choose(overflowShards, choices)),
            ZL_ErrorCode_temporaryLibraryLimitation);

    // Stream capture must be rejected before enqueuing an async copy from
    // launchBatch's local host metadata buffer (large-run path).
    const std::vector<uint32_t> largeVals =
            test::makePartitionValues<uint32_t>(4500, 1, 10000, 41);
    DevicePartitionRunFixture largeFix{
        test::encodePartition(
                largeVals,
                nodes::Partition{ ZL_PartitionParamsPreset_quantizeOffsets }),
        0,
        0,
        0
    };
    const std::array<CodecRunInfo, 1> capInfos{ largeFix.run.info };
    const std::array<BoundCodecRun, 1> capRuns{ largeFix.run };
    ShardMeasure capMeasure{};
    ASSERT_FALSE(ZL_isError(kernel.measure(capInfos, capMeasure)));
    const std::array<ShardMeasure, 1> capShards{ capMeasure };
    BatchChoices capChoices{};
    ASSERT_FALSE(ZL_isError(kernel.choose(capShards, capChoices)));
    const size_t capDescBytes =
            capMeasure.scratch.numDescriptors * capChoices.descriptorSize;
    std::vector<std::byte> capDescStorage(capDescBytes + capChoices.alignment);
    void* alignedPtr = capDescStorage.data();
    size_t space     = capDescStorage.size();
    ASSERT_NE(
            std::align(capChoices.alignment, capDescBytes, alignedPtr, space),
            nullptr);
    poly::span<std::byte> capDescSpan{ static_cast<std::byte*>(alignedPtr),
                                       capDescBytes };
    ASSERT_FALSE(ZL_isError(kernel.describe(capChoices, capRuns, capDescSpan)));
    const size_t capScratchBytes = extraScratchOffset(capChoices, capDescBytes)
            + capMeasure.scratch.extraBytes;
    const DevicePtr<std::byte> capScratch_d =
            deviceAlloc<std::byte>(capScratchBytes);
    const DevicePtr<uint32_t> capStatuses_d = deviceAlloc<uint32_t>(1);
    const DevicePtr<uint64_t> capReports_d =
            deviceAlloc<uint64_t>(reportsWordsOf(1));
    const FailureOutputs capFailure{
        .word_d          = failure_d.get(),
        .frameStatuses_d = capStatuses_d.get(),
        .reports_d       = capReports_d.get(),
    };
    const CudaStream capStream;
    ZL_CUDA_CHECK(cudaStreamBeginCapture(
            capStream.get(), cudaStreamCaptureModeRelaxed));
    const ZL_Report capRes = kernel.launch(
            capChoices,
            capDescSpan,
            capScratch_d.get(),
            capScratchBytes,
            capFailure,
            capStream.get());
    cudaGraph_t graph = nullptr;
    ZL_CUDA_CHECK(cudaStreamEndCapture(capStream.get(), &graph));
    if (graph != nullptr) {
        ZL_CUDA_CHECK(cudaGraphDestroy(graph));
    }
    EXPECT_EQ(ZL_errorCode(capRes), ZL_ErrorCode_temporaryLibraryLimitation);
}

TEST(DecodePartitionCudaTest,
     EndToEndGpuDecompressMatchesCpuAcrossWidthsAndMultiChunk)
{
    // Proves real GPU dispatch through ZL_CUDA_decompress (no CPU fallback) on
    // single-chunk, multi-chunk, mixed-codec (partition + bf16 + STORE), and
    // host-only frames with checksums enabled, verifying byte-exact CPU parity.
    // Fails if frames fall back to CPU, checksums fail, or output bytes differ.
    const std::vector<uint8_t> u8Vals =
            test::makePartitionValues<uint8_t>(40000, 0, 255, 50);
    const std::vector<uint16_t> u16Vals =
            test::makePartitionValues<uint16_t>(50000, 0, 65535, 51);
    const std::vector<uint32_t> u32Vals =
            test::makePartitionValues<uint32_t>(40000, 1, 10000000, 52);
    const std::vector<uint64_t> u64Vals = test::makePartitionValues<uint64_t>(
            12000, 100, (uint64_t{ 1 } << 44) + 99, 53);
    const std::vector<uint16_t> bf16Vals = test::makeBf16Values(20000, 54);

    const std::string f8 = test::makePartitionSerialFrame(
            u8Vals, nodes::Partition{ 0, { 16, 112, 128 } }, true);
    const std::string f16 = test::makePartitionSerialFrame(
            u16Vals,
            nodes::Partition{ ZL_PartitionParamsPreset_varbyte16 },
            true);
    const std::string f32 = test::makePartitionSerialFrame(
            u32Vals,
            nodes::Partition{ ZL_PartitionParamsPreset_quantizeOffsets },
            true);
    const std::string f64 = test::makePartitionSerialFrame(
            u64Vals,
            nodes::Partition{ 100, { 1ULL << 16, 1ULL << 32, 1ULL << 44 } },
            true);

    // Multi-chunk partition frame (each chunk >= ZL_MIN_CHUNK_SIZE = 32 KiB).
    Compressor mcComp;
    mcComp.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID mcGraph = nodes::ConvertSerialToNumLE32{}(
            mcComp,
            nodes::Partition{ ZL_PartitionParamsPreset_quantizeLengths }(
                    mcComp, graphs::Store{}(), graphs::Store{}()));
    const std::string fMulti = testkit::makeMultiChunkFrame(
            mcComp,
            {
                    testkit::ChunkSpec{ 15000 * sizeof(uint32_t), mcGraph },
                    testkit::ChunkSpec{ 25000 * sizeof(uint32_t), mcGraph },
            },
            Input::refSerial(
                    u32Vals.data(), u32Vals.size() * sizeof(uint32_t)));

    // BF16 frame in the same multi-frame batch to exercise mixed codecs.
    Compressor bfComp;
    bfComp.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID bfGraph = nodes::ConvertSerialToNumLE16{}(
            bfComp,
            bfComp.buildStaticGraph(
                    nodes::BFloat16Deconstruct::node,
                    { graphs::Store{}(), graphs::Store{}() }));
    const std::string fBf16 = testkit::makeFrameWithGraph(
            bfComp,
            bfGraph,
            Input::refSerial(
                    bf16Vals.data(), bf16Vals.size() * sizeof(uint16_t)));

    // Confirm partition actually landed in every partition frame (no STORE
    // escape). Storing the numeric bucket stream inserts convert_num_to_serial.
    for (const std::string* frame : { &f8, &f16, &f32, &f64 }) {
        ASSERT_TRUE(
                testkit::frameHasExactlyCodecs(
                        *frame,
                        { ZL_StandardTransformID_convert_serial_to_num_le,
                          ZL_StandardTransformID_partition,
                          ZL_StandardTransformID_convert_num_to_serial_le }))
                << testkit::decodeGraphSignature(*frame);
    }
    const auto multiCodecs = testkit::standardCodecsPerChunk(fMulti);
    ASSERT_EQ(multiCodecs.size(), size_t{ 2 });
    for (const auto& chunkCodecs : multiCodecs) {
        ASSERT_NE(
                std::find(
                        chunkCodecs.begin(),
                        chunkCodecs.end(),
                        static_cast<uint32_t>(
                                ZL_StandardTransformID_partition)),
                chunkCodecs.end());
    }

    const std::vector<std::string> frames{ f8, f16, f32, f64, fMulti, fBf16 };
    const std::vector<size_t> capacities{
        u8Vals.size() * sizeof(uint8_t),   u16Vals.size() * sizeof(uint16_t),
        u32Vals.size() * sizeof(uint32_t), u64Vals.size() * sizeof(uint64_t),
        u32Vals.size() * sizeof(uint32_t), bf16Vals.size() * sizeof(uint16_t),
    };

    // Device-resident batch decode via ZL_CUDA_decompress.
    ZL_ErrorCode devCode = ZL_ErrorCode_no_error;
    const std::vector<std::string> devDecoded =
            testkit::decompressFramesOnGpu(frames, capacities, devCode);
    ASSERT_EQ(devCode, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(devCode);
    ASSERT_EQ(devDecoded.size(), frames.size());

    // Host-only batch decode via ZL_CUDA_decompress.
    std::vector<std::string_view> hostViews(frames.begin(), frames.end());
    ZL_ErrorCode hostCode = ZL_ErrorCode_no_error;
    const std::vector<std::string> hostDecoded =
            testkit::decompressHostFramesOnGpu(hostViews, capacities, hostCode);
    ASSERT_EQ(hostCode, ZL_ErrorCode_no_error)
            << ZL_ErrorCode_toString(hostCode);
    ASSERT_EQ(hostDecoded.size(), frames.size());

    DCtx cpuDctx;
    for (size_t i = 0; i < frames.size(); ++i) {
        const std::string cpuDecoded = cpuDctx.decompressSerial(frames[i]);
        EXPECT_EQ(devDecoded[i], cpuDecoded) << "device frame " << i;
        EXPECT_EQ(hostDecoded[i], cpuDecoded) << "host frame " << i;
    }
}

TEST(DecodePartitionCudaTest, PartitionBitpackFallsBackToCpuWithoutBreaking)
{
    // bitpack_int (ID 28) has no GPU planner or CUDA decode kernel, so a
    // partition+bitpack frame must report temporaryLibraryLimitation via
    // cpuFallback_h while leaving failure_d clear and decoding sibling
    // partition frames on GPU. Fails if bitpack_int causes a broken-frame
    // status or blocks sibling GPU frames. Update this test to another
    // CPU-only codec if bitpack_int gains a GPU decoder.
    const std::vector<uint16_t> vals =
            test::makePartitionValues<uint16_t>(20000, 0, 65535, 60);
    const std::string standaloneFrame = test::makePartitionSerialFrame(
            vals, nodes::Partition{ ZL_PartitionParamsPreset_varbyte16 }, true);

    Compressor bpComp;
    bpComp.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID bpGraph = nodes::ConvertSerialToNumLE16{}(
            bpComp,
            nodes::Partition{ ZL_PartitionParamsPreset_varbyte16 }(
                    bpComp, graphs::Bitpack{}(), graphs::Store{}()));
    const std::string bitpackFrame = testkit::makeFrameWithGraph(
            bpComp,
            bpGraph,
            Input::refSerial(vals.data(), vals.size() * sizeof(uint16_t)));

    const size_t outBytes             = vals.size() * sizeof(uint16_t);
    const DevicePtr<std::byte> dst0_d = deviceAlloc<std::byte>(outBytes);
    const DevicePtr<std::byte> dst1_d = deviceAlloc<std::byte>(outBytes);
    void* dsts_d[2]                   = { dst0_d.get(), dst1_d.get() };
    const size_t caps[2]              = { outBytes, outBytes };
    size_t sizes[2]                   = { 0, 0 };
    const ZL_GPU_Frame sources[2]     = {
        { .src_d   = nullptr,
              .src_h   = bitpackFrame.data(),
              .srcSize = bitpackFrame.size() },
        { .src_d   = nullptr,
              .src_h   = standaloneFrame.data(),
              .srcSize = standaloneFrame.size() },
    };
    const DevicePtr<uint64_t> failure_d  = deviceAlloc<uint64_t>(1);
    const DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(2);
    const CudaStream stream;
    ZL_CUDA_CHECK(cudaMemsetAsync(
            failure_d.get(), 0, sizeof(uint64_t), stream.get()));
    ZL_CUDA_CHECK(cudaMemsetAsync(
            statuses_d.get(), 0xFF, 2 * sizeof(uint32_t), stream.get()));
    uint32_t cpuFallback_h[2] = { 0, 0 };
    ZL_GPU_DecodeStatus status{
        .failure_d       = failure_d.get(),
        .frameStatuses_d = statuses_d.get(),
        .cpuFallback_h   = cpuFallback_h,
    };

    const ZL_Report res = ZL_CUDA_decompress(
            dsts_d, caps, sizes, sources, 2, &status, stream.get());
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));

    ASSERT_FALSE(ZL_isError(res));
    EXPECT_EQ(ZL_validResult(res), size_t{ 1 });
    EXPECT_EQ(
            cpuFallback_h[0],
            static_cast<uint32_t>(ZL_ErrorCode_temporaryLibraryLimitation));
    EXPECT_EQ(cpuFallback_h[1], 0u);

    uint64_t word = 1;
    uint32_t devStatuses[2]{};
    ZL_CUDA_CHECK(cudaMemcpy(
            &word, failure_d.get(), sizeof(word), cudaMemcpyDeviceToHost));
    ZL_CUDA_CHECK(cudaMemcpy(
            devStatuses,
            statuses_d.get(),
            sizeof(devStatuses),
            cudaMemcpyDeviceToHost));
    EXPECT_EQ(word, 0u);
    EXPECT_EQ(
            devStatuses[0],
            static_cast<uint32_t>(ZL_ErrorCode_temporaryLibraryLimitation));
    EXPECT_EQ(devStatuses[1], 0u);

    std::string gpuOut(sizes[1], '\0');
    ZL_CUDA_CHECK(cudaMemcpy(
            gpuOut.data(), dst1_d.get(), sizes[1], cudaMemcpyDeviceToHost));
    EXPECT_EQ(gpuOut, test::bytesOfValues(vals));
}

TEST(DecodePartitionCudaTest,
     DecodesSpecializedUniformBatchesAndEvenNonWordOffsets)
{
    // Protects uniform-width/preset specialized small and large kernels,
    // 2-byte-aligned (non-4B-aligned) skewed output stores, and custom runs
    // whose extra-bit width exceeds 32 on narrow outputs. Fails if any
    // specialized dispatch path, skewed word store, or compact base table
    // produces wrong output bytes.
    const DecodeKernel& kernel = partitionKernel();

    // Pure-preset small batch (uniform u16 + varbyte16, dst offset 2 mod 4).
    const std::vector<uint16_t> s16a =
            test::makePartitionValues<uint16_t>(513, 0, 65535, 70);
    const std::vector<uint16_t> s16b =
            test::makePartitionValues<uint16_t>(257, 0, 65535, 71);
    DevicePartitionRunFixture fS16a{
        test::encodePartition(
                s16a, nodes::Partition{ ZL_PartitionParamsPreset_varbyte16 }),
        2,
        1,
        2
    };
    DevicePartitionRunFixture fS16b{
        test::encodePartition(
                s16b, nodes::Partition{ ZL_PartitionParamsPreset_varbyte16 }),
        3,
        2,
        6
    };
    {
        const std::array<BoundCodecRun, 2> runs{ fS16a.run, fS16b.run };
        const LaunchOutcome out = launchAndReadStatuses(kernel, runs, 1);
        ASSERT_FALSE(ZL_isError(out.report));
        EXPECT_EQ(out.failureWord, 0u);
        EXPECT_EQ(fS16a.downloadBytes(), test::bytesOfValues(s16a));
        EXPECT_EQ(fS16b.downloadBytes(), test::bytesOfValues(s16b));
    }

    // Pure-preset large batch (uniform u32 + quantizeLengths, dst offset 2).
    const std::vector<uint32_t> l32 =
            test::makePartitionValues<uint32_t>(10003, 0, 1000000, 72);
    DevicePartitionRunFixture fL32{
        test::encodePartition(
                l32,
                nodes::Partition{ ZL_PartitionParamsPreset_quantizeLengths }),
        1,
        2,
        2
    };
    {
        const std::array<BoundCodecRun, 1> runs{ fL32.run };
        const LaunchOutcome out = launchAndReadStatuses(kernel, runs, 1);
        ASSERT_FALSE(ZL_isError(out.report));
        EXPECT_EQ(out.failureWord, 0u);
        EXPECT_EQ(fL32.downloadBytes(), test::bytesOfValues(l32));
    }

    // Uniform u64 custom large batch at dst offset 2 (2 mod 4 skew).
    const std::vector<uint64_t> l64 = test::makePartitionValues<uint64_t>(
            9001, 50, (uint64_t{ 1 } << 40) + 49, 73);
    DevicePartitionRunFixture fL64{
        test::encodePartition(
                l64,
                nodes::Partition{ 50, { 1ULL << 16, 1ULL << 32, 1ULL << 40 } }),
        3,
        2,
        2
    };
    {
        const std::array<BoundCodecRun, 1> runs{ fL64.run };
        const LaunchOutcome out = launchAndReadStatuses(kernel, runs, 1);
        ASSERT_FALSE(ZL_isError(out.report));
        EXPECT_EQ(out.failureWord, 0u);
        EXPECT_EQ(fL64.downloadBytes(), test::bytesOfValues(l64));
    }

    // Coincidental-stride small batch: 2 custom u16 runs with 10 partitions
    // (tableBytes = 30 -> 1 tableSlot, 2 total slots each), then 1 preset run
    // (1 slot), then 1 custom u16 run with 33 partitions (3 total slots) gives
    // totalSlots=8, numSmall=4 (8 % 4 == 0, candidateStride=2) so fallback
    // triggers at smallIdx=2 and exercises the backfill loop for slots 0 and 2.
    std::vector<uint64_t> sizes10(10, 1);
    sizes10.back() = 65536 - 9;
    std::vector<uint64_t> sizes33(33, 1);
    sizes33.back() = 65536 - 32;
    const std::vector<uint16_t> s16d =
            test::makePartitionValues<uint16_t>(200, 0, 65535, 75);
    const std::vector<uint16_t> s16e =
            test::makePartitionValues<uint16_t>(220, 0, 65535, 76);
    const std::vector<uint16_t> s16c =
            test::makePartitionValues<uint16_t>(300, 0, 65535, 74);
    DevicePartitionRunFixture fS16Custom2a{
        test::encodePartition(s16d, nodes::Partition{ 0, sizes10 }), 1, 2, 2
    };
    DevicePartitionRunFixture fS16Custom2b{
        test::encodePartition(s16e, nodes::Partition{ 0, sizes10 }), 2, 1, 6
    };
    DevicePartitionRunFixture fS16PresetFresh{
        test::encodePartition(
                s16a, nodes::Partition{ ZL_PartitionParamsPreset_varbyte16 }),
        2,
        1,
        2
    };
    DevicePartitionRunFixture fS16Custom3{
        test::encodePartition(s16c, nodes::Partition{ 0, sizes33 }), 1, 1, 2
    };
    {
        const std::array<BoundCodecRun, 4> runs{ fS16Custom2a.run,
                                                 fS16Custom2b.run,
                                                 fS16PresetFresh.run,
                                                 fS16Custom3.run };
        const LaunchOutcome out = launchAndReadStatuses(kernel, runs, 1);
        ASSERT_FALSE(ZL_isError(out.report));
        EXPECT_EQ(out.failureWord, 0u);
        EXPECT_EQ(fS16Custom2a.downloadBytes(), test::bytesOfValues(s16d));
        EXPECT_EQ(fS16Custom2b.downloadBytes(), test::bytesOfValues(s16e));
        EXPECT_EQ(fS16PresetFresh.downloadBytes(), test::bytesOfValues(s16a));
        EXPECT_EQ(fS16Custom3.downloadBytes(), test::bytesOfValues(s16c));
    }

    // Narrow-output (u16) custom runs whose bucket width exceeds 32 bits (33
    // extra bits) exercise <uint16_t, false> in both small and large kernels.
    // Keep ~90% of elements in the 0-bit bucket so the frame fits well within
    // ZL_compressBound while still exercising 33-bit offsets across all tiles.
    const nodes::Partition u16Wide{ 0, { 1, uint64_t{ 1 } << 33 } };
    auto makeSparseU16 = [](size_t n) {
        std::vector<uint16_t> v(n, 0);
        for (size_t i = 0; i < n; i += 8) {
            v[i] = static_cast<uint16_t>(1 + ((i * 131u) % 65535u));
        }
        return v;
    };
    const std::vector<uint16_t> u16WideSmall = makeSparseU16(257);
    const std::vector<uint16_t> u16WideLarge = makeSparseU16(4501);
    DevicePartitionRunFixture fU16WideSmall{
        test::encodePartition(u16WideSmall, u16Wide), 1, 2, 2
    };
    DevicePartitionRunFixture fU16WideLarge{
        test::encodePartition(u16WideLarge, u16Wide), 3, 1, 2
    };
    {
        const std::array<BoundCodecRun, 2> runs{ fU16WideSmall.run,
                                                 fU16WideLarge.run };
        const LaunchOutcome out = launchAndReadStatuses(kernel, runs, 1);
        ASSERT_FALSE(ZL_isError(out.report));
        EXPECT_EQ(out.failureWord, 0u);
        EXPECT_EQ(
                fU16WideSmall.downloadBytes(),
                test::bytesOfValues(u16WideSmall));
        EXPECT_EQ(
                fU16WideLarge.downloadBytes(),
                test::bytesOfValues(u16WideLarge));
    }
}

} // namespace
} // namespace openzl::gpu
