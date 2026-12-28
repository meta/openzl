// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <vector>

#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split.cuh"
#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_cuda.hpp"
#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_wide.cuh"
#include "contrib/gpu/src/codecs/transpose_split/tests/transpose_split_test_frames.hpp"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/common/cuda_target.hpp"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

constexpr PublicTransformInfo kTransform = {
    trt_standard,
    ZL_StandardTransformID_transpose_split,
};
constexpr size_t kGuardBytes = 32;
constexpr uint8_t kCanary    = 0x55;

enum class PlaneSkew { None, LastOnly, Independent };

struct Alignment {
    PlaneSkew planes = PlaneSkew::None;
    size_t output    = 0;
};

size_t planeOffset(PlaneSkew skew, size_t plane, size_t width)
{
    if (skew == PlaneSkew::LastOnly) {
        return plane + 1 == width ? 15 : 0;
    }
    if (skew == PlaneSkew::Independent) {
        return 1 + (plane * 3) % 15;
    }
    return 0;
}

class DeviceRun {
   public:
    DeviceRun(const test::EncodedTransposeSplit& encoded, Alignment alignment)
            : data_(encoded),
              alignment_(alignment),
              outputOffset_(kGuardBytes + alignment.output),
              output_(deviceAlloc<uint8_t>(outputBytes())),
              outputInfo_{
                  { ZL_Type_struct, data_.numElts, data_.eltWidth },
                  { data_.original.size(), 0 },
              },
              outputBinding_{ data_.numElts == 0
                                      ? nullptr
                                      : output_.get() + outputOffset_ }
    {
        for (size_t p = 0; p < data_.planes.size(); ++p) {
            const auto& plane = data_.planes[p];
            inputs_.push_back(
                    { { ZL_Type_serial, plane.size(), 1 },
                      { plane.size(), 0 } });
            if (plane.empty()) {
                bindings_.push_back({});
                continue;
            }
            const size_t offset =
                    planeOffset(alignment_.planes, p, data_.eltWidth);
            planes_.push_back(deviceAlloc<uint8_t>(offset + plane.size()));
            auto* const dst_d = planes_.back().get() + offset;
            ZL_CUDA_CHECK(cudaMemcpy(
                    dst_d, plane.data(), plane.size(), cudaMemcpyHostToDevice));
            bindings_.push_back({ dst_d });
        }
    }

    BoundCodecRun bound(poly::span<const std::byte> codecHeader_h = {}) const
    {
        return {
            { kTransform,
              data_.formatVersion,
              codecHeader_h,
              inputs_,
              { &outputInfo_, 1 } },
            bindings_,
            { &outputBinding_, 1 },
        };
    }

    void resetOutput(cudaStream_t stream) const
    {
        ZL_CUDA_CHECK(
                cudaMemsetAsync(output_.get(), kCanary, outputBytes(), stream));
    }

    void expectOriginalBytes() const
    {
        SCOPED_TRACE(
                testing::Message()
                << "width=" << data_.eltWidth << ", records=" << data_.numElts
                << ", source skew=" << static_cast<int>(alignment_.planes)
                << ", output skew=" << alignment_.output);
        std::vector<uint8_t> actual(outputBytes());
        ZL_CUDA_CHECK(cudaMemcpy(
                actual.data(),
                output_.get(),
                actual.size(),
                cudaMemcpyDeviceToHost));
        const auto begin    = actual.cbegin() + outputOffset_;
        const auto end      = begin + data_.original.size();
        const auto isCanary = [](uint8_t byte) { return byte == kCanary; };
        EXPECT_TRUE(std::all_of(actual.cbegin(), begin, isCanary));
        EXPECT_TRUE(std::all_of(end, actual.cend(), isCanary));
        const auto mismatch =
                std::mismatch(begin, end, data_.original.cbegin());
        EXPECT_EQ(mismatch.first, end)
                << "first differing output byte: " << mismatch.first - begin;
    }

   private:
    size_t outputBytes() const
    {
        return outputOffset_ + data_.original.size() + kGuardBytes;
    }

    const test::EncodedTransposeSplit& data_;
    Alignment alignment_;
    size_t outputOffset_;
    DevicePtr<uint8_t> output_;
    OutputStreamInfo outputInfo_;
    BoundOutputStream outputBinding_;
    std::vector<DevicePtr<uint8_t>> planes_;
    std::vector<InputStreamInfo> inputs_;
    std::vector<BoundInputStream> bindings_;
};

struct TestFailureOutputs {
    DevicePtr<uint64_t> word_d          = deviceAlloc<uint64_t>(1);
    DevicePtr<uint32_t> frameStatuses_d = deviceAlloc<uint32_t>(1);
    DevicePtr<uint64_t> reports_d = deviceAlloc<uint64_t>(reportsWordsOf(1));

    TestFailureOutputs()
    {
        ZL_CUDA_CHECK(cudaMemset(word_d.get(), 0, sizeof(uint64_t)));
        ZL_CUDA_CHECK(cudaMemset(frameStatuses_d.get(), 0, sizeof(uint32_t)));
        ZL_CUDA_CHECK(cudaMemset(
                reports_d.get(), 0xFF, reportsWordsOf(1) * sizeof(uint64_t)));
    }

    FailureOutputs outputs() const noexcept
    {
        return { word_d.get(), frameStatuses_d.get(), reports_d.get() };
    }
};

struct PreparedBatch {
    const DecodeKernel* kernel = nullptr;
    BatchChoices choices;
    std::vector<std::byte> descriptors;
    DevicePtr<std::byte> scratch;
    TestFailureOutputs failure;

    ZL_Report launch(cudaStream_t stream) const
    {
        const auto failureOutputs = failure.outputs();
        EXPECT_TRUE(hasValidFailureOutputs(failureOutputs));
        return kernel->launch(
                choices,
                descriptors,
                scratch.get(),
                descriptors.size(),
                failureOutputs,
                stream);
    }
};

void prepareBatch(
        const DecodeKernel& kernel,
        poly::span<const BoundCodecRun> bound,
        PreparedBatch& batch)
{
    const size_t split = bound.size() / 2;
    const std::array shards{ bound.first(split), bound.subspan(split) };
    std::array<ShardMeasure, 2> measures;
    size_t count = 0;
    for (size_t i = 0; i < shards.size(); ++i) {
        std::vector<CodecRunInfo> info;
        for (const auto& run : shards[i]) {
            info.push_back(run.info);
        }
        ASSERT_FALSE(ZL_isError(kernel.measure(info, measures[i])));
        count += measures[i].scratch.numDescriptors;
    }
    batch.kernel = &kernel;
    ASSERT_FALSE(ZL_isError(kernel.choose(measures, batch.choices)));
    batch.descriptors.resize(count * batch.choices.descriptorSize);
    if (count == 0) {
        return;
    }
    const poly::span<std::byte> descriptors = batch.descriptors;
    size_t offset                           = 0;
    for (size_t i = 0; i < shards.size(); ++i) {
        const size_t bytes = measures[i].scratch.numDescriptors
                * batch.choices.descriptorSize;
        if (bytes != 0) {
            ASSERT_FALSE(ZL_isError(kernel.describe(
                    batch.choices,
                    shards[i],
                    descriptors.subspan(offset, bytes))));
        }
        offset += bytes;
    }
    batch.scratch = deviceAlloc<std::byte>(descriptors.size());
}

void prepareBatches(
        poly::span<const BoundCodecRun> bound,
        std::vector<PreparedBatch>& batches,
        bool wideStores = transposeSplitWideStoresOnCurrentDevice())
{
    size_t accepted = 0;
    for (const auto& kernel : transposeSplitCudaKernels(wideStores)) {
        std::vector<BoundCodecRun> matching;
        for (const auto& run : bound) {
            if (kernel.accepts(run.info)) {
                matching.push_back(run);
            }
        }
        accepted += matching.size();
        if (!matching.empty()) {
            ASSERT_NO_FATAL_FAILURE(
                    prepareBatch(kernel, matching, batches.emplace_back()));
        }
    }
    EXPECT_EQ(accepted, bound.size());
}

void expectDecodePaths(
        poly::span<const DeviceRun> runs,
        std::initializer_list<TransposeSplitPath> paths,
        bool wideStores = transposeSplitWideStoresOnCurrentDevice())
{
    std::vector<BoundCodecRun> bound;
    bound.reserve(runs.size());
    for (const auto& run : runs) {
        bound.push_back(run.bound());
    }
    std::vector<PreparedBatch> batches;
    ASSERT_NO_FATAL_FAILURE(prepareBatches(bound, batches, wideStores));
    ASSERT_EQ(batches.size(), paths.size());
    std::vector<TransposeSplitPath> remaining(paths);
    const CudaStream stream;
    for (const auto& run : runs) {
        run.resetOutput(stream.get());
    }
    for (const auto& batch : batches) {
        const auto path = planDescribedTransposeSplitLaunch(
                                  batch.choices, batch.descriptors, wideStores)
                                  .path;
        const auto found = std::find(remaining.begin(), remaining.end(), path);
        ASSERT_NE(found, remaining.end());
        remaining.erase(found);
        const auto report = batch.launch(stream.get());
        ASSERT_FALSE(ZL_isError(report))
                << ZL_ErrorCode_toString(ZL_errorCode(report));
    }
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    for (const auto& run : runs) {
        run.expectOriginalBytes();
    }
}

void expectRoundTrip(poly::span<const Alignment> alignments)
{
    constexpr std::array<size_t, 4> kWidths{ 2, 3, 4, 8 };
    constexpr std::array<size_t, 18> kCounts{
        0,  1,  15,  16,  17,  46,  47,  48,  63,
        64, 65, 127, 128, 129, 255, 256, 257, 513,
    };
    const bool hasSkewedPlanes = std::any_of(
            alignments.begin(), alignments.end(), [](const Alignment& a) {
                return a.planes != PlaneSkew::None;
            });
    const bool hasSkewedOutput32 = std::any_of(
            alignments.begin(), alignments.end(), [](const Alignment& a) {
                return a.output % 32 != 0;
            });
    const bool useWidePath = transposeSplitWideStoresOnCurrentDevice();

    std::vector<test::EncodedTransposeSplit> encoded;
    encoded.reserve(kWidths.size() * kCounts.size());
    uint32_t seed = 0;
    for (size_t width : kWidths) {
        for (size_t count : kCounts) {
            encoded.push_back(
                    test::encodeTransposeSplit(
                            width, count, ZL_MAX_FORMAT_VERSION, ++seed));
            ASSERT_EQ(encoded.back().planes.size(), width);
        }
    }

    std::vector<DeviceRun> deviceRuns;
    deviceRuns.reserve(encoded.size() * alignments.size());
    for (const auto& run : encoded) {
        for (const Alignment alignment : alignments) {
            deviceRuns.emplace_back(run, alignment);
        }
    }

    const size_t runsPerWidth = kCounts.size() * alignments.size();
    const auto width8Path     = hasSkewedPlanes
                ? TransposeSplitPath::Shifted
                : (useWidePath && !hasSkewedOutput32 ? TransposeSplitPath::Wide8
                                                     : TransposeSplitPath::Staged);
    for (size_t i = 0; i < kWidths.size(); ++i) {
        const size_t width = kWidths[i];
        SCOPED_TRACE(testing::Message() << "homogeneous width=" << width);
        const poly::span<const DeviceRun> widthRuns{
            deviceRuns.data() + i * runsPerWidth, runsPerWidth
        };
        if (width == 2) {
            ASSERT_NO_FATAL_FAILURE(expectDecodePaths(
                    widthRuns, { TransposeSplitPath::Packed2 }));
        } else if (width == 3) {
            ASSERT_NO_FATAL_FAILURE(expectDecodePaths(
                    widthRuns, { TransposeSplitPath::Bytes }));
        } else if (width == 4) {
            const auto path = hasSkewedPlanes ? TransposeSplitPath::Shifted
                                              : TransposeSplitPath::Staged;
            ASSERT_NO_FATAL_FAILURE(expectDecodePaths(widthRuns, { path }));
        } else {
            ASSERT_NO_FATAL_FAILURE(
                    expectDecodePaths(widthRuns, { width8Path }));
            if (width8Path == TransposeSplitPath::Wide8) {
                ASSERT_NO_FATAL_FAILURE(expectDecodePaths(
                        widthRuns, { TransposeSplitPath::Staged }, false));
            }
        }
    }

    // Also exercise the mixed-width Bytes path across the same boundary counts.
    ASSERT_NO_FATAL_FAILURE(expectDecodePaths(
            deviceRuns, { width8Path, TransposeSplitPath::Bytes }));
}

TEST(DecodeTransposeSplitCudaTest, RoundTripsAlignedCpuEncodedPlanes)
{
    // Protects exact bytes and canary guards across packet, guard, and tile
    // boundaries on Packed2, Staged, Wide8, and mixed Bytes batches. Fails if
    // any boundary count corrupts output bytes, overwrites guards, or selects
    // the wrong kernel path.
    const std::array alignments{ Alignment{} };
    expectRoundTrip(alignments);
}

TEST(DecodeTransposeSplitCudaTest, RoundTripsMisalignedCpuEncodedPlanes)
{
    // Protects misaligned plane and output boundaries on Packed2, Shifted,
    // Staged (misaligned output with aligned planes), and mixed Bytes batches.
    // Fails if skewed loads or misaligned stores corrupt bytes, overwrite
    // guards, or select the wrong kernel path.
    const std::array alignments{
        Alignment{ PlaneSkew::LastOnly, 0 },
        Alignment{ PlaneSkew::Independent, 0 },
        Alignment{ PlaneSkew::None, 1 },
        Alignment{ PlaneSkew::Independent, 3 },
    };
    expectRoundTrip(alignments);
    const std::array outputOnlyMisaligned{ Alignment{ PlaneSkew::None, 1 } };
    expectRoundTrip(outputOnlyMisaligned);
}

TEST(DecodeTransposeSplitCudaTest, DecodesOnDefaultAndExplicitStreams)
{
    const auto encoded =
            test::encodeTransposeSplit(4, 513, ZL_MAX_FORMAT_VERSION, 1);
    const DeviceRun run(encoded, {});
    const auto bound = std::array{ run.bound() };
    const CudaStream stream;
    const std::array<cudaStream_t, 3> streams{ nullptr,
                                               cudaStreamLegacy,
                                               stream.get() };
    for (auto native : streams) {
        SCOPED_TRACE(static_cast<const void*>(native));
        std::vector<PreparedBatch> batches;
        ASSERT_NO_FATAL_FAILURE(prepareBatches(bound, batches));
        ASSERT_EQ(batches.size(), 1u);
        run.resetOutput(native);
        const auto report = batches.front().launch(native);
        ASSERT_FALSE(ZL_isError(report))
                << ZL_ErrorCode_toString(ZL_errorCode(report));
        ZL_CUDA_CHECK(cudaStreamSynchronize(native));
        run.expectOriginalBytes();
    }
}

TEST(DecodeTransposeSplitCudaTest, DecodesWithAnUnusedHeader)
{
    const auto encoded =
            test::encodeTransposeSplit(3, 129, ZL_MAX_FORMAT_VERSION, 1);
    ASSERT_EQ(encoded.planes.size(), 3u);
    const DeviceRun run(encoded, { PlaneSkew::Independent, 1 });
    const std::array header_h{ std::byte{ 1 }, std::byte{ 2 } };
    const std::array bound{ run.bound(header_h) };
    std::vector<PreparedBatch> batches;
    ASSERT_NO_FATAL_FAILURE(prepareBatches(bound, batches));
    ASSERT_EQ(batches.size(), 1u);
    const CudaStream stream;
    run.resetOutput(stream.get());
    ASSERT_FALSE(ZL_isError(batches.front().launch(stream.get())));
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    run.expectOriginalBytes();
}

TEST(DecodeTransposeSplitCudaTest, RejectsInvalidScratchAndBinding)
{
    const auto encoded =
            test::encodeTransposeSplit(2, 1, ZL_MAX_FORMAT_VERSION, 1);
    ASSERT_EQ(encoded.planes.size(), 2u);
    const DeviceRun run(encoded, {});
    auto bound = std::array{ run.bound() };
    std::vector<PreparedBatch> batches;
    ASSERT_NO_FATAL_FAILURE(prepareBatches(bound, batches));
    ASSERT_EQ(batches.size(), 1u);
    auto& batch        = batches.front();
    const auto& kernel = *batch.kernel;
    const size_t bytes = batch.descriptors.size();
    ASSERT_GT(bytes, 0u);
    const auto scratch = deviceAlloc<std::byte>(bytes + 1);
    const auto failure = batch.failure.outputs();
    ASSERT_TRUE(hasValidFailureOutputs(failure));
    EXPECT_EQ(
            ZL_errorCode(kernel.launch(
                    batch.choices,
                    batch.descriptors,
                    scratch.get(),
                    bytes - 1,
                    failure,
                    nullptr)),
            ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(
            ZL_errorCode(kernel.launch(
                    batch.choices,
                    batch.descriptors,
                    scratch.get() + 1,
                    bytes,
                    failure,
                    nullptr)),
            ZL_ErrorCode_parameter_invalid);
    bound.front().inputs = {};
    EXPECT_EQ(
            ZL_errorCode(
                    kernel.describe(batch.choices, bound, batch.descriptors)),
            ZL_ErrorCode_parameter_invalid);
    EXPECT_FALSE(
            ZL_isError(kernel.launch({}, {}, nullptr, 0, failure, nullptr)));
}

TEST(DecodeTransposeSplitCudaTest, StagesShortRunsForBothWidths)
{
    for (size_t width : { 4u, 8u }) {
        SCOPED_TRACE(width);
        const size_t tile = kTransposeStageBytes / width;
        const auto one =
                test::encodeTransposeSplit(width, 1, ZL_MAX_FORMAT_VERSION, 1);
        const auto edge = test::encodeTransposeSplit(
                width, tile - 1, ZL_MAX_FORMAT_VERSION, 2);
        const auto full = test::encodeTransposeSplit(
                width, tile, ZL_MAX_FORMAT_VERSION, 3);
        const auto tail = test::encodeTransposeSplit(
                width, tile + 1, ZL_MAX_FORMAT_VERSION, 4);
        const std::array aligned{
            DeviceRun(one, {}),
            DeviceRun(edge, {}),
            DeviceRun(full, {}),
            DeviceRun(tail, {}),
        };
        const std::array skewed{
            DeviceRun(one, { PlaneSkew::None, 1 }),
            DeviceRun(edge, { PlaneSkew::LastOnly, 0 }),
            DeviceRun(full, { PlaneSkew::Independent, 0 }),
            DeviceRun(tail, { PlaneSkew::Independent, 3 }),
        };
        const auto path =
                width == 8 && transposeSplitWideStoresOnCurrentDevice()
                ? TransposeSplitPath::Wide8
                : TransposeSplitPath::Staged;
        expectDecodePaths(aligned, { path });
        expectDecodePaths(skewed, { TransposeSplitPath::Shifted });
    }
}

TEST(DecodeTransposeSplitCudaTest, PacksMisalignedOutputAcrossRecordBoundaries)
{
    for (size_t width : { 4u, 8u }) {
        std::array encoded{
            test::encodeTransposeSplit(width, 1, ZL_MAX_FORMAT_VERSION, 1),
            test::encodeTransposeSplit(width, 9, ZL_MAX_FORMAT_VERSION, 2),
            test::encodeTransposeSplit(width, 129, ZL_MAX_FORMAT_VERSION, 3),
            test::encodeTransposeSplit(width, 4097, ZL_MAX_FORMAT_VERSION, 4),
        };
        std::vector<DeviceRun> runs;
        runs.reserve(encoded.size() * 15);
        for (const auto& data : encoded) {
            for (size_t offset = 1; offset < 16; ++offset) {
                runs.emplace_back(
                        data, Alignment{ PlaneSkew::Independent, offset });
            }
        }
        expectDecodePaths(runs, { TransposeSplitPath::Shifted });
    }
}

TEST(DecodeTransposeSplitCudaTest, DecodesMixedStagedAndFallbackBatches)
{
    const auto width4 =
            test::encodeTransposeSplit(4, 16385, ZL_MAX_FORMAT_VERSION, 1);
    const auto width3 =
            test::encodeTransposeSplit(3, 129, ZL_MAX_FORMAT_VERSION, 2);
    const auto width8 =
            test::encodeTransposeSplit(8, 257, ZL_MAX_FORMAT_VERSION, 3);
    const auto empty =
            test::encodeTransposeSplit(2, 0, ZL_MAX_FORMAT_VERSION, 4);
    const auto width2 =
            test::encodeTransposeSplit(2, 513, ZL_MAX_FORMAT_VERSION, 5);
    const std::array runs{
        DeviceRun(width3, { PlaneSkew::Independent, 0 }), DeviceRun(width8, {}),
        DeviceRun(width4, { PlaneSkew::Independent, 0 }), DeviceRun(empty, {}),
        DeviceRun(width2, { PlaneSkew::Independent, 1 }),
    };
    expectDecodePaths(
            runs,
            { transposeSplitWideStoresOnCurrentDevice()
                      ? TransposeSplitPath::Wide8
                      : TransposeSplitPath::Staged,
              TransposeSplitPath::Bytes });
}

TEST(DecodeTransposeSplitCudaTest, CanReuseDescriptorsAfterLaunch)
{
    const auto encoded =
            test::encodeTransposeSplit(8, 262145, ZL_MAX_FORMAT_VERSION, 1);
    const DeviceRun run(encoded, { PlaneSkew::Independent, 1 });
    std::vector<PreparedBatch> batches;
    const std::array bound{ run.bound() };
    ASSERT_NO_FATAL_FAILURE(prepareBatches(bound, batches));
    ASSERT_EQ(batches.size(), 1u);
    auto& batch = batches.front();

    const CudaStream stream;
    constexpr size_t busyBytes = 8 * 1024 * 1024;
    const auto busy_d          = deviceAlloc<std::byte>(busyBytes);
    ZL_CUDA_CHECK(cudaMemsetAsync(busy_d.get(), 0, busyBytes, stream.get()));
    run.resetOutput(stream.get());
    ASSERT_FALSE(ZL_isError(batch.launch(stream.get())));
    std::fill(
            batch.descriptors.begin(), batch.descriptors.end(), std::byte{ 0 });
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    run.expectOriginalBytes();
}

TEST(DecodeTransposeSplitCudaTest, SelectsWideStoresForAlignedWidthEight)
{
    const bool useWidePath = transposeSplitWideStoresOnCurrentDevice();
    const size_t stage     = kTransposeStageBytes / 8;
    const std::array counts{
        stage - 1, stage, stage + 1, kTransposeWarpBytes / 8 + 1
    };
    for (size_t count : counts) {
        SCOPED_TRACE(count);
        const auto encoded =
                test::encodeTransposeSplit(8, count, ZL_MAX_FORMAT_VERSION, 1);
        ASSERT_EQ(encoded.planes.size(), 8u);
        const std::array aligned{ DeviceRun(encoded, {}) };
        const std::array unalignedForWide{ DeviceRun(
                encoded, { PlaneSkew::None, 16 }) };
        expectDecodePaths(
                aligned,
                { useWidePath ? TransposeSplitPath::Wide8
                              : TransposeSplitPath::Staged });
        expectDecodePaths(aligned, { TransposeSplitPath::Staged }, false);
        expectDecodePaths(
                unalignedForWide, { TransposeSplitPath::Staged }, true);
    }
}

TEST(DecodeTransposeSplitCudaTest, HandlesAllAlignmentsInTheTwoByteKernel)
{
    const auto encoded =
            test::encodeTransposeSplit(2, 129, ZL_MAX_FORMAT_VERSION, 1);
    ASSERT_EQ(encoded.planes.size(), 2u);
    const std::array<size_t, 3> offsets{ 0, 1, 2 };
    for (size_t offset : offsets) {
        SCOPED_TRACE(offset);
        const DeviceRun run(encoded, { PlaneSkew::Independent, offset });
        const std::array bound{ run.bound() };
        std::vector<PreparedBatch> batches;
        ASSERT_NO_FATAL_FAILURE(prepareBatches(bound, batches));
        ASSERT_EQ(batches.size(), 1u);
        const auto& batch = batches.front();
        EXPECT_EQ(
                planDescribedTransposeSplitLaunch(
                        batch.choices, batch.descriptors, false)
                        .path,
                TransposeSplitPath::Packed2);
        const CudaStream stream;
        run.resetOutput(stream.get());
        ASSERT_FALSE(ZL_isError(batch.launch(stream.get())));
        ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        run.expectOriginalBytes();
    }
}

TEST(DecodeTransposeSplitCudaTest, LaunchesNothingForAnAllEmptyBatch)
{
    // Protects the no-op early return for empty descriptor batches. Fails if an
    // empty launch enqueues any copy or kernel node onto the stream.
    const auto width2 =
            test::encodeTransposeSplit(2, 0, ZL_MAX_FORMAT_VERSION, 1);
    const auto width8 =
            test::encodeTransposeSplit(8, 0, ZL_MAX_FORMAT_VERSION, 2);
    ASSERT_EQ(width2.planes.size(), 2u);
    ASSERT_EQ(width8.planes.size(), 8u);
    const std::array runs{ DeviceRun(width2, {}), DeviceRun(width8, {}) };
    const std::array bound{ runs[0].bound(), runs[1].bound() };
    std::vector<PreparedBatch> batches;
    ASSERT_NO_FATAL_FAILURE(prepareBatches(bound, batches));
    ASSERT_EQ(batches.size(), 2u);
    const CudaStream stream;
    ZL_CUDA_CHECK(cudaStreamBeginCapture(
            stream.get(), cudaStreamCaptureModeThreadLocal));
    for (const auto& batch : batches) {
        EXPECT_TRUE(batch.descriptors.empty());
        EXPECT_EQ(batch.scratch.get(), nullptr);
        EXPECT_FALSE(ZL_isError(batch.launch(stream.get())));
    }
    cudaGraph_t graph = nullptr;
    ZL_CUDA_CHECK(cudaStreamEndCapture(stream.get(), &graph));
    ASSERT_NE(graph, nullptr);
    size_t numNodes            = 1;
    const cudaError_t nodesErr = cudaGraphGetNodes(graph, nullptr, &numNodes);
    (void)cudaGraphDestroy(graph);
    ZL_CUDA_CHECK(nodesErr);
    EXPECT_EQ(numNodes, 0u);
}

TEST(DecodeTransposeSplitCudaTest, MergesTiledAndUntiledRunsInOneBatch)
{
    const std::array<Alignment, 4> alignments{
        Alignment{},
        Alignment{ PlaneSkew::Independent, 0 },
        Alignment{ PlaneSkew::None, 1 },
        Alignment{ PlaneSkew::Independent, 3 },
    };
    for (const size_t width : { 2, 3, 4, 8, 9, 16, 17 }) {
        SCOPED_TRACE(width);
        const size_t planes    = std::min(width, kTransposeMaxPlanesPerRange);
        const size_t warpLimit = (width == 2 || usesTransposeSplitStaging(width)
                                          ? kTransposeWarpBytes
                                          : kTransposeFallbackWarpBytes)
                / planes;
        const size_t tile = width == 8 ? kTransposeWideRangeElts
                                       : kTransposeBlockBytes / planes;
        const std::array lengths{ warpLimit - 1, warpLimit, warpLimit + 1,
                                  3 * tile - 1,  3 * tile,  3 * tile + 1 };
        std::vector<test::EncodedTransposeSplit> encoded;
        for (size_t i = 0; i < lengths.size(); ++i) {
            encoded.push_back(
                    test::encodeTransposeSplit(
                            width,
                            lengths[i],
                            ZL_MAX_FORMAT_VERSION,
                            static_cast<uint32_t>(i + 1)));
            ASSERT_EQ(encoded.back().planes.size(), width);
        }
        for (const Alignment alignment : alignments) {
            std::vector<DeviceRun> runs;
            runs.reserve(encoded.size());
            for (const auto& run : encoded) {
                runs.emplace_back(run, alignment);
            }
            const CudaStream stream;
            std::vector<BoundCodecRun> bound;
            for (const auto& run : runs) {
                bound.push_back(run.bound());
                run.resetOutput(stream.get());
            }
            std::vector<PreparedBatch> batches;
            ASSERT_NO_FATAL_FAILURE(prepareBatches(bound, batches));
            ASSERT_EQ(batches.size(), 1u);
            const auto& batch   = batches.front();
            const size_t groups = 1 + (width - 1) / planes;
            const size_t count =
                    batch.descriptors.size() / batch.choices.descriptorSize;
            EXPECT_GT(count, runs.size() * groups);
            const auto launch = planDescribedTransposeSplitLaunch(
                    batch.choices, batch.descriptors, false);
            EXPECT_EQ(launch.schedule, TransposeSplitSchedule::Block);
            EXPECT_EQ(
                    launch.blockTileShift,
                    width == 8 ? kTransposeBlockTileShift : 0u);
            EXPECT_EQ(launch.blocks, count << launch.blockTileShift);
            ASSERT_FALSE(ZL_isError(batch.launch(stream.get())));
            ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
            for (const auto& run : runs) {
                run.expectOriginalBytes();
            }
        }
    }
}

TEST(DecodeTransposeSplitCudaTest, DecodesLargeDescriptorBatch)
{
    const auto encoded = test::encodeTransposeSplit(
            8, (size_t{ 4 } << 20) / 8 + 1, ZL_MAX_FORMAT_VERSION, 1);
    ASSERT_EQ(encoded.planes.size(), 8u);
    const std::array runs{ DeviceRun(encoded, { PlaneSkew::Independent, 0 }) };
    expectDecodePaths(runs, { TransposeSplitPath::Shifted });
}

TEST(DecodeTransposeSplitCudaTest, KeepsALongRangeParallelAmongShortRuns)
{
    const auto longRun = test::encodeTransposeSplit(
            8, kTransposeWideRangeElts, ZL_MAX_FORMAT_VERSION, 1);
    const auto shortRun =
            test::encodeTransposeSplit(8, 17, ZL_MAX_FORMAT_VERSION, 2);
    std::vector<DeviceRun> runs;
    runs.reserve(33);
    runs.emplace_back(longRun, Alignment{ PlaneSkew::Independent, 0 });
    for (size_t i = 0; i < 32; ++i) {
        runs.emplace_back(shortRun, Alignment{});
    }
    const CudaStream stream;
    std::vector<BoundCodecRun> bound;
    for (const auto& run : runs) {
        bound.push_back(run.bound());
        run.resetOutput(stream.get());
    }
    std::vector<PreparedBatch> batches;
    ASSERT_NO_FATAL_FAILURE(prepareBatches(bound, batches));
    ASSERT_EQ(batches.size(), 1u);
    const auto& batch = batches.front();
    EXPECT_EQ(
            batch.descriptors.size(),
            runs.size() * batch.choices.descriptorSize);
    const auto launch = planDescribedTransposeSplitLaunch(
            batch.choices, batch.descriptors, false);
    EXPECT_EQ(launch.schedule, TransposeSplitSchedule::Block);
    EXPECT_EQ(launch.blockTileShift, kTransposeBlockTileShift);
    ASSERT_FALSE(ZL_isError(batch.launch(stream.get())));
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    for (const auto& run : runs) {
        run.expectOriginalBytes();
    }
}

void expectRunsPastGridCap(
        size_t width,
        size_t firstCount,
        size_t otherCount,
        size_t lastCount,
        size_t numRuns,
        TransposeSplitPath expectedPath,
        TransposeSplitSchedule schedule,
        unsigned expectedThreads)
{
    ASSERT_GE(numRuns, 2u);
    const auto first = test::encodeTransposeSplit(
            width, firstCount, ZL_MAX_FORMAT_VERSION, 1);
    const auto other = test::encodeTransposeSplit(
            width, otherCount, ZL_MAX_FORMAT_VERSION, 2);
    const auto last = test::encodeTransposeSplit(
            width, lastCount, ZL_MAX_FORMAT_VERSION, 3);
    if (firstCount == lastCount && firstCount > 0) {
        ASSERT_NE(first.original, last.original);
    }
    const DeviceRun firstInputs(first, {});
    const DeviceRun otherInputs(other, {});
    const DeviceRun lastInputs(last, {});
    const auto slotBytes = [](size_t bytes) {
        return (bytes + 2 * kGuardBytes - 1) & ~(kGuardBytes - 1);
    };
    const size_t firstSlot = slotBytes(first.original.size());
    const size_t otherSlot = slotBytes(other.original.size());
    const size_t lastSlot  = slotBytes(last.original.size());
    std::vector<uint8_t> expected(
            firstSlot + (numRuns - 2) * otherSlot + lastSlot, kCanary);
    const auto dst_d = deviceAlloc<uint8_t>(expected.size());
    std::vector<BoundOutputStream> outputs(numRuns);
    std::vector<BoundCodecRun> bound;
    bound.reserve(numRuns);
    for (size_t i = 0; i < numRuns; ++i) {
        const size_t offset = i == 0 ? 0 : firstSlot + (i - 1) * otherSlot;
        const auto& bytes   = i == 0 ? first.original
                  : i + 1 == numRuns ? last.original
                                     : other.original;
        std::copy(bytes.begin(), bytes.end(), expected.begin() + offset);
        outputs[i].data_d = dst_d.get() + offset;
        bound.push_back(
                i == 0                     ? firstInputs.bound()
                        : i + 1 == numRuns ? lastInputs.bound()
                                           : otherInputs.bound());
        bound.back().outputs = { &outputs[i], 1 };
    }
    std::vector<PreparedBatch> batches;
    ASSERT_NO_FATAL_FAILURE(prepareBatches(bound, batches));
    ASSERT_EQ(batches.size(), 1u);
    const auto& batch = batches.front();
    const auto launch = planDescribedTransposeSplitLaunch(
            batch.choices, batch.descriptors, false);
    EXPECT_EQ(launch.path, expectedPath);
    EXPECT_EQ(launch.schedule, schedule);
    EXPECT_EQ(launch.blocks, kTransposeMaxBlocks);
    EXPECT_EQ(launch.threads, expectedThreads);
    const CudaStream stream;
    ZL_CUDA_CHECK(cudaMemsetAsync(
            dst_d.get(), kCanary, expected.size(), stream.get()));
    const auto decoded = batch.launch(stream.get());
    ASSERT_FALSE(ZL_isError(decoded))
            << ZL_ErrorCode_toString(ZL_errorCode(decoded));
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    std::vector<uint8_t> actual(expected.size());
    ZL_CUDA_CHECK(cudaMemcpy(
            actual.data(), dst_d.get(), actual.size(), cudaMemcpyDeviceToHost));
    const auto mismatch =
            std::mismatch(actual.begin(), actual.end(), expected.begin());
    EXPECT_EQ(mismatch.first, actual.end())
            << "first differing byte: " << mismatch.first - actual.begin();
}

TEST(DecodeTransposeSplitCudaTest, ReusesWarpStoragePastTheGridCap)
{
    // Protects shared-memory tile reuse across warp grid-stride iterations:
    // with 65535 blocks * 2 warps, block 0 warp 0 stages both descriptor 0 and
    // descriptor 2 * kTransposeMaxBlocks into the same warp tile using distinct
    // inputs. Fails if stale staged bytes leak or synchronization is missing.
    const size_t stagedCount = kTransposeStageBytes / 4 + 1;
    expectRunsPastGridCap(
            4,
            stagedCount,
            1,
            stagedCount,
            2 * kTransposeMaxBlocks + 1,
            TransposeSplitPath::Staged,
            TransposeSplitSchedule::Warp,
            64);
}

TEST(DecodeTransposeSplitCudaTest,
     SelectsWideStoresOnlyForCompatibleTargetAndBuild)
{
    const auto portable = transposeSplitCudaKernels(false);
    const auto wide     = transposeSplitCudaKernels(true);

    const bool builtForSm100 = detail::transposeSplitWideBuiltFor(10, 0);
#if CUDART_VERSION >= 12090
    EXPECT_EQ(builtForSm100, cudaBuildSupportsMinArch(1000, 10, 0));
#else
    EXPECT_FALSE(builtForSm100);
#endif
    EXPECT_FALSE(detail::transposeSplitWideBuiltFor(8, 0));
    EXPECT_FALSE(detail::transposeSplitWideBuiltFor(9, 0));

    EXPECT_EQ(transposeSplitCudaKernels().data(), portable.data());
    EXPECT_EQ(
            transposeSplitCudaKernels(CudaTarget{ 8, 0, 12080 }).data(),
            portable.data());
    EXPECT_EQ(
            transposeSplitCudaKernels(CudaTarget{ 9, 0, 13030 }).data(),
            portable.data());
    EXPECT_EQ(
            transposeSplitCudaKernels(CudaTarget{ 10, 0, 12080 }).data(),
            portable.data());
    EXPECT_EQ(
            transposeSplitCudaKernels(CudaTarget{ 10, 3, 13030 }).data(),
            portable.data());
    const auto expectedSm100 = builtForSm100 ? wide.data() : portable.data();
    EXPECT_EQ(
            transposeSplitCudaKernels(CudaTarget{ 10, 0, 12090 }).data(),
            expectedSm100);
    EXPECT_EQ(
            transposeSplitCudaKernels(CudaTarget{ 10, 0, 13000 }).data(),
            expectedSm100);

    // A pending CUDA error does not block probing and is preserved.
    const bool expectedWide = transposeSplitWideStoresOnCurrentDevice();
    ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);
    const bool wideWhilePending = transposeSplitWideStoresOnCurrentDevice();
    EXPECT_EQ(wideWhilePending, expectedWide);
    EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidDevice);
}

void expectWide8DecodeWithSchedule(
        poly::span<const DeviceRun> runs,
        TransposeSplitSchedule expectedSchedule,
        bool expectTiled)
{
    std::vector<BoundCodecRun> bound;
    bound.reserve(runs.size());
    for (const auto& run : runs) {
        bound.push_back(run.bound());
    }
    std::vector<PreparedBatch> batches;
    ASSERT_NO_FATAL_FAILURE(
            prepareBatches(bound, batches, /*wideStores=*/true));
    ASSERT_EQ(batches.size(), 1u);
    const auto& batch = batches.front();
    const auto launch = planDescribedTransposeSplitLaunch(
            batch.choices, batch.descriptors, /*wideStores=*/true);
    EXPECT_EQ(launch.path, TransposeSplitPath::Wide8);
    EXPECT_EQ(launch.schedule, expectedSchedule);
    if (expectTiled) {
        EXPECT_GT(launch.blockTileShift, 0u);
        EXPECT_GT(launch.blocks, 1u);
    } else {
        EXPECT_EQ(launch.blockTileShift, 0u);
    }
    const CudaStream stream;
    for (const auto& run : runs) {
        run.resetOutput(stream.get());
    }
    const auto report = batch.launch(stream.get());
    ASSERT_FALSE(ZL_isError(report))
            << ZL_ErrorCode_toString(ZL_errorCode(report));
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    for (const auto& run : runs) {
        run.expectOriginalBytes();
    }
}

TEST(DecodeTransposeSplitCudaTest,
     DecodesForcedWideStoreVariantOnWidth8BlockSchedule)
{
    // Unconditionally exercises the wide width-8 block kernel (including its
    // portable fallback body on pre-SM100 GPUs and CUDA 12.8 builds) on
    // non-tiled, single-descriptor tiled, and multi-descriptor tiled runs so
    // nonzero tile offsets, partial final tiles, and idle tile blocks are all
    // executed and verified.
    const auto smallBlockData = test::encodeTransposeSplit(
            8, kTransposeStageBytes / 8 + 1, ZL_MAX_FORMAT_VERSION, 1);
    const auto singleDescTiledData = test::encodeTransposeSplit(
            8, 4 * (kTransposeBlockBytes / 8) + 1, ZL_MAX_FORMAT_VERSION, 2);
    const auto multiDescTiledData = test::encodeTransposeSplit(
            8, kTransposeWideRangeElts + 1, ZL_MAX_FORMAT_VERSION, 3);
    const std::array<DeviceRun, 1> smallBlockRuns{ DeviceRun(
            smallBlockData, {}) };
    const std::array<DeviceRun, 1> singleDescTiledRuns{ DeviceRun(
            singleDescTiledData, {}) };
    const std::array<DeviceRun, 1> multiDescTiledRuns{ DeviceRun(
            multiDescTiledData, {}) };
    ASSERT_NO_FATAL_FAILURE(expectWide8DecodeWithSchedule(
            smallBlockRuns,
            TransposeSplitSchedule::Block,
            /*expectTiled=*/false));
    ASSERT_NO_FATAL_FAILURE(expectWide8DecodeWithSchedule(
            singleDescTiledRuns,
            TransposeSplitSchedule::Block,
            /*expectTiled=*/true));
    ASSERT_NO_FATAL_FAILURE(expectWide8DecodeWithSchedule(
            multiDescTiledRuns,
            TransposeSplitSchedule::Block,
            /*expectTiled=*/true));
}

TEST(DecodeTransposeSplitCudaTest,
     DecodesForcedWideStoreVariantOnWidth8WarpSchedule)
{
    // Unconditionally exercises the wide width-8 warp kernel (including its
    // portable fallback body on pre-SM100 GPUs and CUDA 12.8 builds) across
    // tail-only, exact full-slice, and multi-slice double-buffered + tail runs.
    const size_t stageElts  = kTransposeStageBytes / 8;
    const auto tailOnlyData = test::encodeTransposeSplit(
            8, stageElts / 2 + 13, ZL_MAX_FORMAT_VERSION, 1);
    const auto oneSliceData =
            test::encodeTransposeSplit(8, stageElts, ZL_MAX_FORMAT_VERSION, 2);
    const auto multiSliceData = test::encodeTransposeSplit(
            8, 3 * stageElts + 13, ZL_MAX_FORMAT_VERSION, 3);
    const std::array<DeviceRun, 1> singleWarpRuns{ DeviceRun(
            oneSliceData, {}) };
    const std::array<DeviceRun, 3> multiWarpRuns{
        DeviceRun(tailOnlyData, {}),
        DeviceRun(oneSliceData, {}),
        DeviceRun(multiSliceData, {}),
    };
    ASSERT_NO_FATAL_FAILURE(expectWide8DecodeWithSchedule(
            singleWarpRuns,
            TransposeSplitSchedule::Warp,
            /*expectTiled=*/false));
    ASSERT_NO_FATAL_FAILURE(expectWide8DecodeWithSchedule(
            multiWarpRuns,
            TransposeSplitSchedule::Warp,
            /*expectTiled=*/false));
}

TEST(DecodeTransposeSplitCudaTest, ReusesBlockGridPastTheGridCap)
{
    // Protects block grid-stride wrapping past kTransposeMaxBlocks. Fails if
    // descriptors past the grid cap are skipped or corrupt adjacent outputs.
    const size_t tile = kTransposeBlockBytes / 3;
    expectRunsPastGridCap(
            3,
            tile + 2,
            tile + 1,
            tile + 1,
            kTransposeMaxBlocks / 2 + 1,
            TransposeSplitPath::Bytes,
            TransposeSplitSchedule::Block,
            kTransposeBlockThreads);
}

} // namespace
} // namespace openzl::gpu
