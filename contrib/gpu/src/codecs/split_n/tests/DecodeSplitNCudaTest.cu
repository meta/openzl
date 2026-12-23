// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/split_n/decode_split_n_cuda.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/zl_data.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

constexpr PublicTransformInfo kTransform{ trt_standard,
                                          ZL_StandardTransformID_splitn };
constexpr size_t kGuardBytes = 16;
constexpr uint8_t kGuard     = 0xa5;

class DeviceRun {
   public:
    DeviceRun(
            std::initializer_list<size_t> sizes,
            size_t inputOffset,
            size_t outputOffset,
            uint8_t seed)
            : prefix_(kGuardBytes + outputOffset)
    {
        for (const size_t size : sizes) {
            inputs_.push_back(
                    { { ZL_Type_serial, size, 1 }, { size, 0 }, {}, {} });
            if (size == 0) {
                sources_.push_back({});
                continue;
            }
            // No readable suffix padding: memcheck can detect a wide overread.
            auto src_d         = deviceAlloc<uint8_t>(size + inputOffset);
            const size_t start = expected_.size();
            for (size_t i = 0; i < size; ++i) {
                expected_.push_back(
                        static_cast<uint8_t>(
                                (i * 43 + i / 7 + seed + sources_.size() * 31)
                                % 251));
            }
            ZL_CUDA_CHECK(cudaMemcpy(
                    src_d.get() + inputOffset,
                    expected_.data() + start,
                    size,
                    cudaMemcpyHostToDevice));
            sources_.push_back({ src_d.get() + inputOffset });
            allocations_.push_back(std::move(src_d));
        }
        allocateOutput();
    }

    explicit DeviceRun(size_t tinyCopies) : prefix_(kGuardBytes + 1)
    {
        expected_.resize(tinyCopies);
        for (size_t i = 0; i < tinyCopies; ++i) {
            expected_[i] = static_cast<uint8_t>((i * 29 + i / 11) % 251);
        }
        auto src_d = deviceAlloc<uint8_t>(tinyCopies);
        ZL_CUDA_CHECK(cudaMemcpy(
                src_d.get(),
                expected_.data(),
                tinyCopies,
                cudaMemcpyHostToDevice));
        const InputStreamInfo info{
            { ZL_Type_serial, 1, 1 }, { 1, 0 }, {}, {}
        };
        inputs_.assign(tinyCopies, info);
        sources_.reserve(tinyCopies);
        for (size_t i = 0; i < tinyCopies; ++i) {
            sources_.push_back({ src_d.get() + i });
        }
        allocations_.push_back(std::move(src_d));
        allocateOutput();
    }

    BoundCodecRun run() const
    {
        return { { kTransform, ZL_MAX_FORMAT_VERSION, {}, inputs_, outputs_ },
                 sources_,
                 destinations_ };
    }

    void resetOutput(cudaStream_t stream) const
    {
        ZL_CUDA_CHECK(cudaMemsetAsync(
                dst_d_.get(),
                kGuard,
                prefix_ + expected_.size() + kGuardBytes,
                stream));
    }

    void expectBytesAndGuards() const
    {
        std::vector<uint8_t> actual(prefix_ + expected_.size() + kGuardBytes);
        ZL_CUDA_CHECK(cudaMemcpy(
                actual.data(),
                dst_d_.get(),
                actual.size(),
                cudaMemcpyDeviceToHost));
        std::vector<uint8_t> expected(actual.size(), kGuard);
        std::copy(
                expected_.begin(), expected_.end(), expected.begin() + prefix_);
        EXPECT_EQ(actual, expected);
    }

   private:
    void allocateOutput()
    {
        const size_t bytes           = expected_.size();
        const size_t allocationBytes = prefix_ + bytes + kGuardBytes;
        dst_d_                       = deviceAlloc<uint8_t>(allocationBytes);
        ZL_CUDA_CHECK(cudaMemset(dst_d_.get(), kGuard, allocationBytes));
        outputs_[0]      = { { ZL_Type_serial, bytes, 1 }, { bytes, 0 } };
        destinations_[0] = { dst_d_.get() + prefix_ };
    }

    size_t prefix_;
    std::vector<uint8_t> expected_;
    std::vector<InputStreamInfo> inputs_;
    std::array<OutputStreamInfo, 1> outputs_;
    std::vector<BoundInputStream> sources_;
    std::array<BoundOutputStream, 1> destinations_;
    std::vector<DevicePtr<uint8_t>> allocations_;
    DevicePtr<uint8_t> dst_d_;
};

void decodeShards(
        std::initializer_list<const DeviceRun*> fixtures,
        cudaStream_t stream,
        bool expectTiny = false)
{
    const auto kernels = splitNCudaKernels();
    ASSERT_EQ(kernels.size(), 1u);
    const DecodeKernel& kernel = kernels.front();
    std::vector<BoundCodecRun> runs;
    std::vector<ShardMeasure> measured;
    size_t count = 0;
    size_t extra = 0;
    for (const DeviceRun* fixture : fixtures) {
        const auto& run = runs.emplace_back(fixture->run());
        auto& shard     = measured.emplace_back();
        ASSERT_TRUE(kernel.accepts(run.info));
        ASSERT_FALSE(ZL_isError(kernel.measure({ &run.info, 1 }, shard)));
        count += shard.scratch.numDescriptors;
        extra += shard.scratch.extraBytes;
    }
    BatchChoices choices;
    ASSERT_FALSE(ZL_isError(kernel.choose(measured, choices)));
    ASSERT_NE(choices.descriptorSize, 0u);
    ASSERT_NE(choices.alignment, 0u);
    EXPECT_EQ(choices.descriptorSize % choices.alignment, 0u);
    EXPECT_EQ(choices.values[0] != 0, expectTiny); // SplitN's tiny-route flag.

    std::vector<std::byte> descriptors(count * choices.descriptorSize);
    size_t offset = 0;
    for (size_t i = 0; i < runs.size(); ++i) {
        const size_t bytes =
                measured[i].scratch.numDescriptors * choices.descriptorSize;
        ASSERT_FALSE(ZL_isError(kernel.describe(
                choices,
                { &runs[i], 1 },
                { descriptors.data() + offset, bytes })));
        offset += bytes;
    }
    const size_t scratchBytes =
            extraScratchOffset(choices, descriptors.size()) + extra;
    const auto scratch_d  = deviceAlloc<std::byte>(scratchBytes);
    const auto word_d     = deviceAlloc<uint64_t>(1);
    const auto statuses_d = deviceAlloc<uint32_t>(1);
    const auto reports_d  = deviceAlloc<uint64_t>(reportsWordsOf(1));
    const FailureOutputs failure{ word_d.get(),
                                  statuses_d.get(),
                                  reports_d.get() };
    ZL_CUDA_CHECK(cudaMemsetAsync(word_d.get(), 0, sizeof(uint64_t), stream));
    ZL_CUDA_CHECK(
            cudaMemsetAsync(statuses_d.get(), 0, sizeof(uint32_t), stream));
    ZL_CUDA_CHECK(cudaMemsetAsync(
            reports_d.get(),
            0xff,
            reportsWordsOf(1) * sizeof(uint64_t),
            stream));
    EXPECT_TRUE(ZL_isError(kernel.launch(
            choices, descriptors, scratch_d.get(), 1, failure, stream)));
    for (const DeviceRun* fixture : fixtures) {
        fixture->resetOutput(stream);
    }
    const auto launched = kernel.launch(
            choices,
            descriptors,
            scratch_d.get(),
            scratchBytes,
            failure,
            stream);
    ASSERT_FALSE(ZL_isError(launched))
            << ZL_ErrorCode_toString(ZL_errorCode(launched));
    // An ordinary enqueue owns no pointer into the descriptor array.
    std::fill(descriptors.begin(), descriptors.end(), std::byte{ 0 });
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream));
    for (const DeviceRun* fixture : fixtures) {
        fixture->expectBytesAndGuards();
    }
    uint64_t word = 1;
    ZL_CUDA_CHECK(cudaMemcpy(
            &word, word_d.get(), sizeof(word), cudaMemcpyDeviceToHost));
    EXPECT_EQ(word, 0u);
}

void decodeTwoShards(
        const DeviceRun& first,
        const DeviceRun& second,
        cudaStream_t stream)
{
    decodeShards({ &first, &second }, stream);
}

TEST(DecodeSplitNCudaTest, CopiesShortAndLongSegmentsAtIndependentOffsets)
{
    for (const auto& offsets : { std::array<size_t, 2>{ 0, 0 },
                                 std::array<size_t, 2>{ 1, 0 },
                                 std::array<size_t, 2>{ 0, 3 },
                                 std::array<size_t, 2>{ 7, 7 } }) {
        SCOPED_TRACE(testing::Message() << offsets[0] << '/' << offsets[1]);
        const DeviceRun shorts{
            { 1, 0, 31, 33, 255, 256, 1023 }, offsets[0], offsets[1], 3
        };
        const DeviceRun jagged{
            { 131071, 3, 16385, 0, 257 }, offsets[0], offsets[1], 17
        };
        const CudaStream stream;
        decodeTwoShards(shorts, jagged, stream.get());
    }
}

TEST(DecodeSplitNCudaTest, CopiesLargeOnlyAndSmallOnlyOnDefaultStream)
{
    const DeviceRun largeA{ { 2 * 1024 * 1024, 128 * 1024 + 1 }, 0, 0, 43 };
    const DeviceRun largeB{ { 65539, 131073 }, 5, 1, 73 };
    decodeTwoShards(largeA, largeB, nullptr);
    const DeviceRun shortA{ { 1, 2, 3, 31, 0, 32, 33 }, 3, 1, 47 };
    const DeviceRun shortB{ { 19, 51, 255, 257 }, 1, 3, 17 };
    decodeTwoShards(shortA, shortB, nullptr);
}

TEST(DecodeSplitNCudaTest, PreservesExactBoundsAtEveryRelativeByteAlignment)
{
    const CudaStream stream;
    for (size_t skew = 0; skew < 16; ++skew) {
        SCOPED_TRACE(skew);
        const DeviceRun shorts{
            { 15, 16, 17, 31, 32, 33, 511, 512, 513 }, skew, 3, 43
        };
        const DeviceRun tiles{ { 16383, 16384, 16385 }, skew, 5, 89 };
        decodeTwoShards(shorts, tiles, stream.get());
    }
}

TEST(DecodeSplitNCudaTest, CopiesTinyOnlyBatchesWithPartialGroups)
{
    const CudaStream stream;
    const DeviceRun dense(4 * 16384 + 1);
    for (const auto& offsets : { std::array<size_t, 2>{ 0, 0 },
                                 std::array<size_t, 2>{ 1, 3 },
                                 std::array<size_t, 2>{ 7, 7 },
                                 std::array<size_t, 2>{ 4, 0 },
                                 std::array<size_t, 2>{ 8, 0 },
                                 std::array<size_t, 2>{ 0, 4 } }) {
        SCOPED_TRACE(testing::Message() << offsets[0] << '/' << offsets[1]);
        const DeviceRun first{
            { 0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128 },
            offsets[0],
            offsets[1],
            7
        };
        const DeviceRun second{
            { 0, 4, 8, 12, 16, 20, 24, 32, 36, 64, 68, 72, 76, 124, 128 },
            offsets[0],
            offsets[1],
            17
        };
        // Seven descriptors inline, then nine with uploaded scratch.
        decodeTwoShards(first, second, stream.get());
        const DeviceRun third{ { 0,
                                 3,
                                 5,
                                 7,
                                 11,
                                 13,
                                 17,
                                 29,
                                 41,
                                 53,
                                 67,
                                 83,
                                 109,
                                 127,
                                 128,
                                 1,
                                 2,
                                 3,
                                 4 },
                               offsets[1],
                               offsets[0],
                               23 };
        decodeTwoShards(third, second, stream.get());
        // Also cover partial descriptors and blocks in the dense tiny route.
        decodeShards({ &first, &dense, &third }, stream.get(), true);
    }
}

TEST(DecodeSplitNCudaTest, ChoosesTinyCopiesAtTheBatchAndSizeCutoffs)
{
    // One descriptor short of the dense wave cutoff.
    const DeviceRun almostDense(4 * (8192 - 1));
    const DeviceRun atLimit{ { 255, 256 }, 1, 0, 7 };
    const DeviceRun aboveLimit{ { 255, 257 }, 1, 0, 17 };
    const CudaStream stream;
    decodeShards({ &almostDense }, stream.get());
    decodeShards({ &almostDense, &atLimit }, stream.get(), true);
    decodeShards({ &almostDense, &aboveLimit }, stream.get());
}

TEST(DecodeSplitNCudaTest, CopiesExactWordAlignedSegmentsAcrossVectorEdges)
{
    const CudaStream stream;
    for (size_t offset : { 4u, 8u, 12u }) {
        SCOPED_TRACE(offset);
        const DeviceRun first{
            { 16, 20, 24, 28, 32, 36, 48, 508, 512, 516, 2048 }, offset, 0, 11
        };
        const DeviceRun second{
            { 16380, 16384, 16388, 16400, 32772 }, 0, offset, 19
        };
        decodeTwoShards(first, second, stream.get());
    }
}

TEST(DecodeSplitNCudaTest, KeepsLongTilesParallelAcrossTheWarpBoundary)
{
    const DeviceRun mixed{ { 2047, 2048, 2049, 1, 32769 }, 1, 3, 19 };
    const DeviceRun large{ { 16383, 16384, 16385 }, 1, 0, 17 };
    const auto a               = mixed.run();
    const auto b               = large.run();
    const DecodeKernel& kernel = splitNCudaKernels().front();
    std::array<ShardMeasure, 2> measured;
    ASSERT_FALSE(ZL_isError(kernel.measure({ &a.info, 1 }, measured[0])));
    ASSERT_FALSE(ZL_isError(kernel.measure({ &b.info, 1 }, measured[1])));
    EXPECT_EQ(
            measured[0].scratch.numDescriptors, 5u); // 1 warp group and 4 tiles
    EXPECT_EQ(measured[1].scratch.numDescriptors, 4u);
    BatchChoices largeOnly, together;
    ASSERT_FALSE(ZL_isError(kernel.choose({ &measured[1], 1 }, largeOnly)));
    ASSERT_FALSE(ZL_isError(kernel.choose(measured, together)));
    EXPECT_LT(largeOnly.descriptorSize, together.descriptorSize);
    decodeTwoShards(mixed, large, nullptr);
}

TEST(DecodeSplitNCudaTest, KeepsTileRecordsCompactForSingleShortTailPerShard)
{
    const DeviceRun first{ { 2 * 1024 * 1024 - 64, 64 }, 0, 0, 23 };
    const DeviceRun second{ { 7, 131073 }, 1, 3, 31 };
    const DeviceRun large{ { 16384, 32768 }, 0, 0, 37 };
    const auto a               = first.run();
    const auto b               = second.run();
    const auto c               = large.run();
    const DecodeKernel& kernel = splitNCudaKernels().front();
    std::array<ShardMeasure, 3> measured;
    ASSERT_FALSE(ZL_isError(kernel.measure({ &a.info, 1 }, measured[0])));
    ASSERT_FALSE(ZL_isError(kernel.measure({ &b.info, 1 }, measured[1])));
    ASSERT_FALSE(ZL_isError(kernel.measure({ &c.info, 1 }, measured[2])));
    EXPECT_EQ(measured[0].scratch.numDescriptors, 129u);
    EXPECT_EQ(measured[1].scratch.numDescriptors, 10u);
    BatchChoices largeOnly, withTails;
    ASSERT_FALSE(ZL_isError(kernel.choose({ &measured[2], 1 }, largeOnly)));
    ASSERT_FALSE(ZL_isError(kernel.choose(measured, withTails)));
    EXPECT_EQ(largeOnly.descriptorSize, withTails.descriptorSize);
    decodeTwoShards(first, second, nullptr);
}

TEST(DecodeSplitNCudaTest, CopiesMixedBatchesAcrossInlineDescriptorCapacity)
{
    const CudaStream stream;
    for (const size_t warpGroups : { 5u, 6u, 7u }) {
        SCOPED_TRACE(warpGroups);
        const DeviceRun shortSegments(4 * warpGroups);
        // One block tile and a partly filled warp group: 7, 8, or 9 total
        // descriptors exercise both inline and uploaded mixed batches.
        const DeviceRun longTail{ { 2049, 63 }, 1, 3, 31 };
        decodeTwoShards(shortSegments, longTail, stream.get());
    }
}

TEST(DecodeSplitNCudaTest, ReusesWarpStoragePastTheGridCap)
{
    // Four short copies per descriptor; the last descriptors must be copied
    // in a second grid-stride iteration.
    const DeviceRun manyTiny(4 * 16384 + 5);
    const DeviceRun longTail{ { 3, 128 * 1024 + 1 }, 3, 1, 29 };
    const CudaStream stream;
    decodeTwoShards(manyTiny, longTail, stream.get());
}

TEST(DecodeSplitNCudaTest, ReusesTinyStoragePastTheGridCap)
{
    // Four tiny descriptors per block. Force at least one grid-stride
    // iteration and put an exact-size shifted vector in the last group.
    const DeviceRun dense(4 * 4 * 16384 + 1);
    const DeviceRun tail{ { 1, 128, 127 }, 1, 3, 11 };
    const CudaStream stream;
    decodeShards({ &dense, &tail }, stream.get(), true);
}

TEST(DecodeSplitNCudaTest, EmptyBatchDoesNotRequireDeviceBuffers)
{
    const DecodeKernel& kernel = splitNCudaKernels().front();
    const std::array inputs{
        InputStreamInfo{ { ZL_Type_serial, 0, 1 }, { 0, 0 }, {}, {} },
    };
    const std::array outputs{
        OutputStreamInfo{ { ZL_Type_serial, 0, 1 }, { 0, 0 } },
    };
    const std::array sources{ BoundInputStream{} };
    const std::array destinations{ BoundOutputStream{} };
    const BoundCodecRun run{
        { kTransform, ZL_MAX_FORMAT_VERSION, {}, inputs, outputs },
        sources,
        destinations,
    };
    ASSERT_TRUE(kernel.accepts(run.info));
    ShardMeasure shard;
    ASSERT_FALSE(ZL_isError(kernel.measure({ &run.info, 1 }, shard)));
    EXPECT_EQ(shard.scratch.numDescriptors, 0u);
    EXPECT_EQ(shard.scratch.extraBytes, 0u);
    BatchChoices choices;
    ASSERT_FALSE(ZL_isError(kernel.choose({ &shard, 1 }, choices)));
    ASSERT_FALSE(ZL_isError(kernel.describe(choices, { &run, 1 }, {})));
    EXPECT_FALSE(
            ZL_isError(kernel.launch(choices, {}, nullptr, 0, {}, nullptr)));
}

} // namespace
} // namespace openzl::gpu
