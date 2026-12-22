// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <string_view>
#include <type_traits>
#include <vector>

#include "contrib/gpu/src/codecs/delta/decode_delta.cuh"
#include "contrib/gpu/src/codecs/delta/decode_delta_binding.hpp"
#include "contrib/gpu/src/codecs/delta/decode_delta_cuda.hpp"
#include "contrib/gpu/src/codecs/delta/tests/delta_test_frames.hpp"
#include "contrib/gpu/src/common/cuda_raii.cuh"

namespace openzl::gpu {
namespace {

constexpr PublicTransformInfo kDelta{ trt_standard,
                                      ZL_StandardTransformID_delta_int };
constexpr size_t kGuardBytes = 32;
constexpr uint8_t kCanary    = 0x55;

class DeviceRun {
   public:
    DeviceRun(
            const test::DeltaTestRun& encoded,
            size_t srcOffset,
            size_t dstOffset)
            : encoded_(encoded),
              srcOffset_(srcOffset),
              outputStart_(kGuardBytes + dstOffset),
              output_(deviceAlloc<uint8_t>(outputSize())),
              inputInfo_{ { ZL_Type_numeric,
                            encoded.encoded.size() / encoded.width,
                            encoded.width },
                          { encoded.encoded.size(), 0 } },
              outputInfo_{ { ZL_Type_numeric,
                             encoded.original.size() / encoded.width,
                             encoded.width },
                           { encoded.original.size(), 0 } }
    {
        if (!encoded.encoded.empty()) {
            // No tail padding and no initialized prefix. Sanitizers can
            // catch aligned loads that cross either end of this payload.
            input_ = deviceAlloc<uint8_t>(srcOffset + encoded.encoded.size());
            auto* src_d = input_.get() + srcOffset;
            ZL_CUDA_CHECK(cudaMemcpy(
                    src_d,
                    encoded.encoded.data(),
                    encoded.encoded.size(),
                    cudaMemcpyHostToDevice));
            boundInput_.data_d = src_d;
        }
        if (!encoded.original.empty()) {
            boundOutput_.data_d = output_.get() + outputStart_;
        }
    }

    BoundCodecRun bind() const
    {
        return {
            { kDelta,
              encoded_.version,
              encoded_.header,
              { &inputInfo_, 1 },
              { &outputInfo_, 1 } },
            { &boundInput_, 1 },
            { &boundOutput_, 1 },
        };
    }

    void resetOutput(cudaStream_t stream) const
    {
        ZL_CUDA_CHECK(
                cudaMemsetAsync(output_.get(), kCanary, outputSize(), stream));
    }

    void expectOriginal() const
    {
        SCOPED_TRACE(
                testing::Message()
                << "version=" << encoded_.version << " width=" << encoded_.width
                << " count=" << encoded_.original.size() / encoded_.width
                << " src offset=" << srcOffset_
                << " dst offset=" << outputStart_ - kGuardBytes);
        std::vector<uint8_t> actual(outputSize());
        ZL_CUDA_CHECK(cudaMemcpy(
                actual.data(),
                output_.get(),
                actual.size(),
                cudaMemcpyDeviceToHost));
        const auto decoded  = actual.cbegin() + outputStart_;
        const auto end      = decoded + encoded_.original.size();
        const auto isCanary = [](uint8_t byte) { return byte == kCanary; };
        EXPECT_TRUE(std::all_of(actual.cbegin(), decoded, isCanary))
                << "write before output";
        EXPECT_TRUE(std::all_of(end, actual.cend(), isCanary))
                << "write after output";
        const auto diff = std::mismatch(
                encoded_.original.cbegin(), encoded_.original.cend(), decoded);
        EXPECT_EQ(diff.first, encoded_.original.cend())
                << "first differing byte: "
                << diff.first - encoded_.original.cbegin();
    }

   private:
    size_t outputSize() const
    {
        return outputStart_ + encoded_.original.size() + kGuardBytes;
    }

    const test::DeltaTestRun& encoded_;
    size_t srcOffset_;
    size_t outputStart_;
    DevicePtr<uint8_t> input_;
    DevicePtr<uint8_t> output_;
    InputStreamInfo inputInfo_;
    OutputStreamInfo outputInfo_;
    BoundInputStream boundInput_;
    BoundOutputStream boundOutput_;
};

struct BoundBatch {
    explicit BoundBatch(poly::span<const DeviceRun> device)
    {
        for (const auto& run : device) {
            runs.push_back(run.bind());
        }
    }

    std::vector<BoundCodecRun> runs;
};

struct PreparedBatch {
    const DecodeKernel* kernel = nullptr;
    BatchChoices choices;
    std::vector<std::byte> descriptors;
    size_t scratchBytes = 0;
    DevicePtr<std::byte> scratch_d;

    ZL_Report launch(cudaStream_t stream) const
    {
        return kernel->launch(
                choices,
                descriptors,
                scratch_d.get(),
                scratchBytes,
                {},
                stream);
    }
};

void prepare(
        const DecodeKernel& kernel,
        poly::span<const BoundCodecRun> runs,
        PreparedBatch& batch)
{
    const size_t split = runs.size() / 2;
    const std::array shards{ runs.first(split), runs.subspan(split) };
    std::array<ShardMeasure, 2> measures;
    size_t count = 0;
    size_t extra = 0;
    for (size_t i = 0; i < shards.size(); ++i) {
        std::vector<CodecRunInfo> info;
        for (const auto& run : shards[i]) {
            ASSERT_TRUE(kernel.accepts(run.info));
            info.push_back(run.info);
        }
        ASSERT_FALSE(ZL_isError(kernel.measure(info, measures[i])));
        count += measures[i].scratch.numDescriptors;
        extra += measures[i].scratch.extraBytes;
    }
    batch.kernel = &kernel;
    ASSERT_FALSE(ZL_isError(kernel.choose(measures, batch.choices)));
    batch.descriptors.resize(count * batch.choices.descriptorSize);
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
    batch.scratchBytes =
            extraScratchOffset(batch.choices, batch.descriptors.size()) + extra;
    batch.scratch_d = deviceAlloc<std::byte>(batch.scratchBytes);
}

void prepareBatches(
        const BoundBatch& bound,
        std::vector<PreparedBatch>& batches,
        DeltaCudaMode mode = deltaCudaModeOnCurrentDevice())
{
    size_t accepted = 0;
    for (const auto& kernel : deltaCudaKernels(mode)) {
        std::vector<BoundCodecRun> matching;
        for (const auto& run : bound.runs) {
            if (kernel.accepts(run.info)) {
                matching.push_back(run);
            }
        }
        accepted += matching.size();
        if (!matching.empty()) {
            ASSERT_NO_FATAL_FAILURE(
                    prepare(kernel, matching, batches.emplace_back()));
        }
    }
    EXPECT_EQ(accepted, bound.runs.size());
}

void expectBatchRoundTrip(poly::span<const DeviceRun> device)
{
    std::vector<PreparedBatch> batches;
    ASSERT_NO_FATAL_FAILURE(prepareBatches(BoundBatch(device), batches));
    const CudaStream stream;
    for (const auto& run : device) {
        run.resetOutput(stream.get());
    }
    for (const auto& batch : batches) {
        const auto report = batch.launch(stream.get());
        ASSERT_FALSE(ZL_isError(report))
                << ZL_ErrorCode_toString(ZL_errorCode(report));
    }
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    for (const auto& run : device) {
        run.expectOriginal();
    }
}

TEST(DecodeDeltaCudaTest, RoundTripsCpuEncodedWidthsAndVersions)
{
    struct Shape {
        size_t count;
        size_t srcOffset;
        size_t dstOffset;
    };
    constexpr Shape kShapes[] = {
        { 0, 0, 0 },   { 1, 0, 1 },   { 2, 1, 0 },   { 128, 0, 0 },
        { 129, 1, 1 }, { 130, 1, 0 }, { 257, 0, 1 }, { 258, 0, 0 },
    };
    std::vector<test::DeltaTestRun> data;
    for (const auto version : test::kDeltaTestVersions) {
        for (const auto width : test::kDeltaTestWidths) {
            for (const auto shape : kShapes) {
                data.push_back({ .version = version, .width = width });
                ASSERT_NO_FATAL_FAILURE(
                        test::encodeDeltaTestRun(data.back(), shape.count));
            }
        }
    }
    std::vector<DeviceRun> device;
    device.reserve(data.size());
    for (size_t i = 0; i < data.size(); ++i) {
        const auto shape = kShapes[i % std::size(kShapes)];
        device.emplace_back(data[i], shape.srcOffset, shape.dstOffset);
    }
    expectBatchRoundTrip(device);
}

struct GraphLaunches {
    size_t uploads       = 1;
    size_t warps         = 1;
    size_t tiles         = 1;
    unsigned tileThreads = 0;
};

void expectCapturedRoundTrip(
        poly::span<const DeviceRun> device,
        GraphLaunches expected = {},
        DeltaCudaMode mode     = deltaCudaModeOnCurrentDevice())
{
    std::vector<PreparedBatch> batches;
    ASSERT_NO_FATAL_FAILURE(prepareBatches(BoundBatch(device), batches, mode));
    const CudaStream stream;

    ZL_CUDA_CHECK(
            cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeGlobal));
    for (const auto& batch : batches) {
        EXPECT_FALSE(ZL_isError(batch.launch(stream.get())));
    }
    cudaGraph_t rawGraph = nullptr;
    const auto ended     = cudaStreamEndCapture(stream.get(), &rawGraph);
    std::unique_ptr<
            std::remove_pointer_t<cudaGraph_t>,
            decltype(&cudaGraphDestroy)>
            graph(rawGraph, cudaGraphDestroy);
    ZL_CUDA_CHECK(ended);

    size_t nodeCount = 0;
    ZL_CUDA_CHECK(cudaGraphGetNodes(graph.get(), nullptr, &nodeCount));
    std::vector<cudaGraphNode_t> nodes(nodeCount);
    ZL_CUDA_CHECK(cudaGraphGetNodes(graph.get(), nodes.data(), &nodeCount));
    size_t uploads      = 0;
    size_t warpKernels  = 0;
    size_t tiledKernels = 0;
    for (auto node : nodes) {
        cudaGraphNodeType type;
        ZL_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        if (type == cudaGraphNodeTypeMemcpy) {
            ++uploads;
        } else if (type == cudaGraphNodeTypeKernel) {
            cudaKernelNodeParams params{};
            ZL_CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &params));
            const char* name = nullptr;
            ZL_CUDA_CHECK(cudaFuncGetName(&name, params.func));
            ASSERT_NE(name, nullptr);
            const std::string_view kernelName(name);
            if (kernelName.find("decodeDeltaKernel")
                != std::string_view::npos) {
                ++warpKernels;
            } else if (
                    kernelName.find("decodeDeltaTilesKernel")
                            != std::string_view::npos
                    || kernelName.find("decodeInlineDeltaTilesKernel")
                            != std::string_view::npos) {
                ++tiledKernels;
                if (expected.tileThreads != 0) {
                    EXPECT_EQ(params.blockDim.x, expected.tileThreads);
                }
            } else {
                ADD_FAILURE() << "Unexpected graph kernel " << name;
            }
        }
    }
    EXPECT_EQ(uploads, expected.uploads);
    EXPECT_EQ(warpKernels, expected.warps);
    EXPECT_EQ(tiledKernels, expected.tiles);

    cudaGraphExec_t rawExec = nullptr;
    ZL_CUDA_CHECK(cudaGraphInstantiate(&rawExec, graph.get(), 0));
    const std::unique_ptr<
            std::remove_pointer_t<cudaGraphExec_t>,
            decltype(&cudaGraphExecDestroy)>
            exec(rawExec, cudaGraphExecDestroy);
    graph.reset();
    for (int replay = 0; replay < 2; ++replay) {
        for (const auto& batch : batches) {
            ZL_CUDA_CHECK(cudaMemsetAsync(
                    batch.scratch_d.get(),
                    kCanary,
                    batch.scratchBytes,
                    stream.get()));
        }
        for (const auto& run : device) {
            run.resetOutput(stream.get());
        }
        ZL_CUDA_CHECK(cudaGraphLaunch(exec.get(), stream.get()));
        ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        for (const auto& run : device) {
            run.expectOriginal();
        }
    }
}

TEST(DecodeDeltaCudaTest, ReplaysTheCapturedDescriptorUpload)
{
    test::DeltaTestRun shortRun{ .version = 13, .width = 8 };
    test::DeltaTestRun longRun{ .version = 12, .width = 2 };
    ASSERT_NO_FATAL_FAILURE(test::encodeDeltaTestRun(shortRun, 514));
    ASSERT_NO_FATAL_FAILURE(
            test::encodeDeltaTestRun(longRun, kDeltaExtentBytes / 2 + 2));
    const std::array runs{ DeviceRun(shortRun, 1, 1),
                           DeviceRun(longRun, 1, 0) };
    expectCapturedRoundTrip(runs);
}

TEST(DecodeDeltaCudaTest, KeepsATiledTailInABatchOfIndependentMediumRuns)
{
    test::DeltaTestRun medium{ .version = 13, .width = 2 };
    test::DeltaTestRun longRun{ .version = 12, .width = 8 };
    ASSERT_NO_FATAL_FAILURE(test::encodeDeltaTestRun(medium, 16385));
    ASSERT_NO_FATAL_FAILURE(test::encodeDeltaTestRun(longRun, 65537));
    const size_t denseRuns =
            deltaDenseMediumRuns(deltaCudaModeOnCurrentDevice());
    std::vector<DeviceRun> runs;
    runs.reserve(denseRuns + 1);
    for (size_t i = 0; i < denseRuns; ++i) {
        runs.emplace_back(medium, i % 2, 0);
        if (i == denseRuns / 2) {
            runs.emplace_back(longRun, 1, 1);
        }
    }
    // Regular runs use a warp launch; the long run's extents fit inline.
    expectCapturedRoundTrip(runs);
}

TEST(DecodeDeltaCudaTest, FusesShortAndMediumRunsInOneWarpLaunch)
{
    test::DeltaTestRun shortRun{ .version = 13, .width = 2 };
    test::DeltaTestRun medium{ .version = 12, .width = 2 };
    ASSERT_NO_FATAL_FAILURE(test::encodeDeltaTestRun(shortRun, 513));
    ASSERT_NO_FATAL_FAILURE(test::encodeDeltaTestRun(medium, 16385));
    const size_t denseRuns =
            deltaDenseMediumRuns(deltaCudaModeOnCurrentDevice());
    std::vector<DeviceRun> runs;
    runs.reserve(2 * denseRuns);
    for (size_t i = 0; i < denseRuns; ++i) {
        runs.emplace_back(shortRun, 1, 0);
        runs.emplace_back(medium, i % 2, 0);
    }
    expectCapturedRoundTrip(runs, { 1, 1, 0 });
}

TEST(DecodeDeltaCudaTest, Sm80TilesAtThePortableMediumDensityCutoff)
{
    test::DeltaTestRun medium{ .version = 13, .width = 2 };
    ASSERT_NO_FATAL_FAILURE(test::encodeDeltaTestRun(medium, 16385));
    std::vector<DeviceRun> runs;
    runs.reserve(kDeltaDenseMediumRuns);
    for (size_t i = 0; i < kDeltaDenseMediumRuns; ++i) {
        runs.emplace_back(medium, i % 2, 0);
    }
    expectCapturedRoundTrip(runs, { 1, 1, 0 }, DeltaCudaMode::portable);
    expectCapturedRoundTrip(runs, { 1, 0, 1 }, DeltaCudaMode::sm80);
}

TEST(DecodeDeltaCudaTest, TilesSparseRegularRunsWithASeedOnlyNeighbor)
{
    test::DeltaTestRun seed{ .version = 13, .width = 2 };
    test::DeltaTestRun medium{ .version = 12, .width = 2 };
    ASSERT_NO_FATAL_FAILURE(test::encodeDeltaTestRun(seed, 1));
    ASSERT_NO_FATAL_FAILURE(test::encodeDeltaTestRun(medium, 16385));
    const std::array runs{ DeviceRun(seed, 0, 1), DeviceRun(medium, 1, 0) };
    expectCapturedRoundTrip(runs, { 0, 0, 1 });
}

TEST(DecodeDeltaCudaTest, TilesSparseRegularRunsFromDeviceDescriptors)
{
    test::DeltaTestRun medium{ .version = 13, .width = 2 };
    ASSERT_NO_FATAL_FAILURE(test::encodeDeltaTestRun(medium, 16385));
    std::vector<DeviceRun> runs;
    runs.reserve(kDeltaInlineExtentCount + 1);
    for (size_t i = 0; i <= kDeltaInlineExtentCount; ++i) {
        runs.emplace_back(medium, i % 2, 0);
    }
    expectCapturedRoundTrip(runs, { 1, 0, 1 });
}

TEST(DecodeDeltaCudaTest, TilesAnIsolatedMediumTailAmongShortRuns)
{
    test::DeltaTestRun shortRun{ .version = 13, .width = 2 };
    test::DeltaTestRun tail{ .version = 12, .width = 2 };
    ASSERT_NO_FATAL_FAILURE(test::encodeDeltaTestRun(shortRun, 1025));
    ASSERT_NO_FATAL_FAILURE(test::encodeDeltaTestRun(tail, 16385));
    std::vector<DeviceRun> runs;
    runs.reserve(257);
    for (size_t i = 0; i < 256; ++i) {
        runs.emplace_back(shortRun, i % 2, 0);
    }
    runs.emplace_back(tail, 1, 1);
    expectCapturedRoundTrip(runs);
}

TEST(DecodeDeltaCudaTest, TilesSmallMixedBatchesAcrossTheShortRunCutoff)
{
    constexpr size_t width = sizeof(uint64_t);
    test::DeltaTestRun medium{ .version = 13, .width = width };
    test::DeltaTestRun longRun{ .version = 13, .width = width };
    ASSERT_NO_FATAL_FAILURE(
            test::encodeDeltaTestRun(medium, 32 * 1024 / width + 1));
    ASSERT_NO_FATAL_FAILURE(
            test::encodeDeltaTestRun(
                    longRun, deltaMaxWarpRunBytes(width) / width + 2));
    for (const auto mode :
         { DeltaCudaMode::sm80, DeltaCudaMode::widePackets }) {
        const size_t cutoff = deltaSmallRunBytes(width, mode);
        for (size_t bytes : { cutoff - width, cutoff, cutoff + width }) {
            SCOPED_TRACE(bytes);
            test::DeltaTestRun shortRun{ .version = 13, .width = width };
            ASSERT_NO_FATAL_FAILURE(
                    test::encodeDeltaTestRun(shortRun, bytes / width + 1));
            std::vector<DeviceRun> runs;
            runs.reserve(76);
            for (size_t i = 0; i < 64; ++i) {
                runs.emplace_back(shortRun, 0, 0);
            }
            for (size_t i = 0; i < 8; ++i) {
                runs.emplace_back(medium, 0, 0);
            }
            for (size_t i = 0; i < 4; ++i) {
                runs.emplace_back(longRun, 0, 0);
            }
            expectCapturedRoundTrip(runs, { 1, 0, 2 }, mode);
        }
    }
}

TEST(DecodeDeltaCudaTest, ExtendsDenseAlignedWarpsPastTheWideRunCutoff)
{
    constexpr size_t width = sizeof(uint64_t);
    constexpr auto mode    = DeltaCudaMode::widePackets;
    constexpr size_t count = deltaDenseMediumRuns(mode);
    test::DeltaTestRun longRun{ .version = 13, .width = width };
    ASSERT_NO_FATAL_FAILURE(
            test::encodeDeltaTestRun(
                    longRun, deltaMaxWarpRunBytes(width) / width + 2));
    for (const bool skew : { false, true }) {
        SCOPED_TRACE(skew);
        std::vector<DeviceRun> runs;
        runs.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            runs.emplace_back(longRun, skew && i == 0 ? 4 : 0, 0);
        }
        expectCapturedRoundTrip(
                runs,
                skew ? GraphLaunches{ 1, 0, 1, 256 } : GraphLaunches{ 1, 1, 0 },
                mode);
    }
}

TEST(DecodeDeltaCudaTest, Sm80ExtendsTheWarpLimitForDenseAlignedRuns)
{
    constexpr size_t width = sizeof(uint64_t);
    constexpr auto mode    = DeltaCudaMode::sm80;
    constexpr size_t count = deltaDenseMediumRuns(mode);
    test::DeltaTestRun nearLimit{ .version = 13, .width = width };
    test::DeltaTestRun aboveLimit{ .version = 13, .width = width };
    ASSERT_NO_FATAL_FAILURE(
            test::encodeDeltaTestRun(
                    nearLimit, deltaMaxWarpRunBytes(width) / width + 2));
    ASSERT_NO_FATAL_FAILURE(
            test::encodeDeltaTestRun(
                    aboveLimit, kDeltaSm80MaxDenseWarpBytes / width + 2));
    std::vector<DeviceRun> runs;
    runs.reserve(count);
    for (size_t i = 0; i + 1 < count; ++i) {
        runs.emplace_back(nearLimit, 16, 16);
    }
    expectCapturedRoundTrip(runs, { 1, 0, 1 }, mode);
    runs.emplace_back(nearLimit, 0, 0);
    expectCapturedRoundTrip(runs, { 1, 1, 0 }, mode);
    runs.pop_back();
    runs.emplace_back(nearLimit, 4, 0);
    expectCapturedRoundTrip(runs, { 1, 0, 1 }, mode);
    runs.pop_back();
    runs.emplace_back(aboveLimit, 0, 0);
    expectCapturedRoundTrip(runs, { 1, 0, 1 }, mode);
}

TEST(DecodeDeltaCudaTest, UsesLargerTilesForDenseShiftedWideExtents)
{
    constexpr size_t width = sizeof(uint64_t);
    constexpr size_t payloads[]{
        deltaMaxWarpRunBytes(width) + width,
        kDeltaExtentBytes - width,
        kDeltaExtentBytes,
    };
    constexpr size_t offsets[]{ 4, 15, 31 };
    std::array<test::DeltaTestRun, 3> encoded;
    for (size_t i = 0; i < encoded.size(); ++i) {
        encoded[i].width   = width;
        encoded[i].version = 13;
        ASSERT_NO_FATAL_FAILURE(
                test::encodeDeltaTestRun(encoded[i], payloads[i] / width + 1));
    }
    std::vector<DeviceRun> runs;
    runs.reserve(kDeltaDenseLongRuns);
    for (size_t i = 0; i < kDeltaDenseLongRuns; ++i) {
        const size_t kind = i % encoded.size();
        runs.emplace_back(encoded[kind], offsets[kind], 0);
    }
    expectCapturedRoundTrip(
            runs,
            { 1, 0, 1, CUDART_VERSION >= 13000 ? 512u : 256u },
            DeltaCudaMode::widePackets);
}

void expectMixedRunGraph(
        size_t smallRuns,
        size_t tailRuns,
        size_t tailBytes,
        GraphLaunches expected,
        bool skewTail      = false,
        DeltaCudaMode mode = deltaCudaModeOnCurrentDevice())
{
    constexpr size_t width = 8;
    test::DeltaTestRun small{ .version = 13, .width = width };
    test::DeltaTestRun tail{ .version = skewTail ? 12u : 13u, .width = width };
    ASSERT_NO_FATAL_FAILURE(test::encodeDeltaTestRun(small, 256 / width + 1));
    ASSERT_NO_FATAL_FAILURE(
            test::encodeDeltaTestRun(tail, tailBytes / width + 1));
    std::vector<DeviceRun> runs;
    runs.reserve(smallRuns + tailRuns);
    for (size_t i = 0; i < smallRuns; ++i) {
        runs.emplace_back(small, 0, 0);
        if ((i + 1) * tailRuns / smallRuns != i * tailRuns / smallRuns) {
            runs.emplace_back(tail, skewTail, skewTail && i % 2 != 0);
        }
    }
    expectCapturedRoundTrip(runs, expected, mode);
}

TEST(DecodeDeltaCudaTest, TilesLongTailsOnBothSidesOfInlineLimit)
{
    for (const size_t tailRuns : { size_t{ 32 },
                                   size_t{ 33 },
                                   kDeltaInlineExtentCount,
                                   kDeltaInlineExtentCount + 1 }) {
        SCOPED_TRACE(tailRuns);
        expectMixedRunGraph(
                512,
                tailRuns,
                kDeltaExtentBytes,
                { tailRuns > kDeltaInlineExtentCount ? 2u : 1u, 1, 1 });
    }
}

TEST(DecodeDeltaCudaTest, TilesTailsInDenseBatchesOfShortRuns)
{
    expectMixedRunGraph(1024, 4, kDeltaExtentBytes, { 1, 1, 1 });
    expectMixedRunGraph(1024, 4, deltaMaxWarpRunBytes(8), { 1, 1, 1 });
}

TEST(DecodeDeltaCudaTest, CompactsMediumTailsBeyondInlineLimit)
{
    expectMixedRunGraph(
            512,
            kDeltaInlineExtentCount + 1,
            deltaMaxWarpRunBytes(8),
            { 1, 1, 1 },
            true);
}

TEST(DecodeDeltaCudaTest, Sm80TilesWideTailsAboveItsSmallRunLimit)
{
    constexpr auto mode     = DeltaCudaMode::sm80;
    constexpr size_t cutoff = deltaSmallRunBytes(sizeof(uint64_t), mode);
    for (size_t bytes : { cutoff - 8, cutoff, cutoff + 8 }) {
        SCOPED_TRACE(bytes);
        expectMixedRunGraph(
                512, 4, bytes, { 1, 1, size_t{ bytes > cutoff } }, true, mode);
    }
    expectMixedRunGraph(
            512,
            4,
            kDeltaSmallRunBytes,
            { 1, 1, 0 },
            true,
            DeltaCudaMode::portable);
    expectMixedRunGraph(
            512,
            kDeltaInlineExtentCount + 1,
            kDeltaSmallRunBytes,
            { 1, 1, 1 },
            true,
            mode);
}

TEST(DecodeDeltaCudaTest, DecodesOnDefaultAndExplicitStreams)
{
    test::DeltaTestRun shortRun{ .version = 13, .width = 2 };
    test::DeltaTestRun longRun{ .version = 12, .width = 2 };
    ASSERT_NO_FATAL_FAILURE(test::encodeDeltaTestRun(shortRun, 513));
    ASSERT_NO_FATAL_FAILURE(
            test::encodeDeltaTestRun(longRun, kDeltaExtentBytes / 2 + 2));
    const std::array runs{ DeviceRun(shortRun, 1, 0),
                           DeviceRun(longRun, 1, 1) };
    std::vector<PreparedBatch> batches;
    ASSERT_NO_FATAL_FAILURE(prepareBatches(BoundBatch(runs), batches));
    const CudaStream explicitStream;
    for (const auto stream : std::array<cudaStream_t, 3>{
                 nullptr, cudaStreamLegacy, explicitStream.get() }) {
        for (const auto& run : runs) {
            run.resetOutput(stream);
        }
        for (const auto& batch : batches) {
            ASSERT_FALSE(ZL_isError(batch.launch(stream)));
        }
        ZL_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (const auto& run : runs) {
            run.expectOriginal();
        }
    }
}

TEST(DecodeDeltaCudaTest, ReusesDescriptorsAfterSubmittingOnABusyStream)
{
    test::DeltaTestRun shortRun{ .version = 13, .width = 2 };
    test::DeltaTestRun longRun{ .version = 13, .width = 8 };
    ASSERT_NO_FATAL_FAILURE(test::encodeDeltaTestRun(shortRun, 514));
    ASSERT_NO_FATAL_FAILURE(test::encodeDeltaTestRun(longRun, 65537));
    const std::array runs{ DeviceRun(shortRun, 1, 0),
                           DeviceRun(longRun, 1, 1) };
    std::vector<PreparedBatch> batches;
    ASSERT_NO_FATAL_FAILURE(prepareBatches(BoundBatch(runs), batches));
    ASSERT_EQ(batches.size(), 2u);
    const CudaStream stream;
    constexpr size_t busyBytes = 8 * 1024 * 1024;
    const auto busy_d          = deviceAlloc<uint8_t>(busyBytes);
    ZL_CUDA_CHECK(cudaMemsetAsync(busy_d.get(), 0, busyBytes, stream.get()));
    for (const auto& run : runs) {
        run.resetOutput(stream.get());
    }
    for (auto& batch : batches) {
        ASSERT_FALSE(ZL_isError(batch.launch(stream.get())));
        std::fill(
                batch.descriptors.begin(),
                batch.descriptors.end(),
                std::byte{ 0 });
    }
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    for (const auto& run : runs) {
        run.expectOriginal();
    }
}

TEST(DecodeDeltaCudaTest, RejectsInvalidScratchAndCompactsEmptyRuns)
{
    test::DeltaTestRun empty{ .version = 13, .width = 2 };
    test::DeltaTestRun one{ .version = 13, .width = 2 };
    ASSERT_NO_FATAL_FAILURE(test::encodeDeltaTestRun(empty, 0));
    ASSERT_NO_FATAL_FAILURE(test::encodeDeltaTestRun(one, 1));
    const std::array device{ DeviceRun(empty, 0, 0), DeviceRun(one, 0, 1) };
    BoundBatch batch(device);
    const auto& kernel = deltaCudaKernels().front();
    PreparedBatch prepared;
    ASSERT_NO_FATAL_FAILURE(prepare(kernel, batch.runs, prepared));
    EXPECT_EQ(prepared.scratchBytes, sizeof(DeltaRange));
    EXPECT_EQ(prepared.choices.alignment, alignof(DeltaRange));
    const auto memory = deviceAlloc<std::byte>(prepared.scratchBytes + 1);
    for (const auto report : {
                 kernel.launch(
                         prepared.choices,
                         prepared.descriptors,
                         memory.get(),
                         prepared.scratchBytes - 1,
                         {},
                         nullptr),
                 kernel.launch(
                         prepared.choices,
                         prepared.descriptors,
                         memory.get() + 1,
                         prepared.scratchBytes,
                         {},
                         nullptr),
                 kernel.launch(
                         prepared.choices,
                         prepared.descriptors,
                         nullptr,
                         prepared.scratchBytes,
                         {},
                         nullptr),
         }) {
        EXPECT_EQ(ZL_errorCode(report), ZL_ErrorCode_parameter_invalid);
    }
    batch.runs.back().inputs = {};
    EXPECT_EQ(
            ZL_errorCode(kernel.describe(
                    prepared.choices, batch.runs, prepared.descriptors)),
            ZL_ErrorCode_parameter_invalid);
    EXPECT_FALSE(ZL_isError(kernel.launch({}, {}, nullptr, 0, {}, nullptr)));
}

struct DeltaShape {
    size_t width;
    size_t count;
    size_t srcOffset;
    size_t dstOffset;
    uint32_t version = 13;
};

void expectDeltaShapes(poly::span<const DeltaShape> shapes)
{
    std::vector<test::DeltaTestRun> data;
    data.reserve(shapes.size());
    std::vector<DeviceRun> runs;
    runs.reserve(shapes.size());
    for (const auto shape : shapes) {
        data.push_back({ .version = shape.version, .width = shape.width });
        ASSERT_NO_FATAL_FAILURE(
                test::encodeDeltaTestRun(data.back(), shape.count));
        runs.emplace_back(data.back(), shape.srcOffset, shape.dstOffset);
    }
    expectBatchRoundTrip(runs);
}

TEST(DecodeDeltaCudaTest, TilesShiftedPacketsAtExactPayloadEnds)
{
    for (const size_t width : test::kDeltaTestWidths) {
        SCOPED_TRACE(width);
        std::vector<DeltaShape> shapes;
        for (const size_t srcOffset : { 0, 1, 4, 8, 15, 16, 31 }) {
            for (const size_t tail : { width,
                                       1024 - width,
                                       size_t{ 1024 },
                                       1024 + width,
                                       kDeltaTileBytes - width,
                                       kDeltaTileBytes }) {
                const size_t deltas = deltaMaxWarpRunBytes(width) + tail;
                shapes.push_back({ width, deltas / width + 1, srcOffset, 0 });
            }
        }
        expectDeltaShapes(shapes);
    }
}

TEST(DecodeDeltaCudaTest, TilesWidePacketsAtEveryInputOffset)
{
    constexpr size_t width = sizeof(uint64_t);
    constexpr size_t base  = deltaMaxWarpRunBytes(width);
    std::vector<DeltaShape> shapes;
    for (size_t offset = 0; offset < 32; ++offset) {
        // Exercise the last full and partial packet without readable padding.
        shapes.push_back({ width, (base + 32) / width + 1, offset, 0 });
        shapes.push_back(
                { width, (base + 1024 - width) / width + 1, offset, 0 });
        shapes.push_back({ width, (base + 1024) / width + 1, offset, 1, 12 });
    }
    expectDeltaShapes(shapes);
}

TEST(DecodeDeltaCudaTest, ScansAlignedPacketsAndTilesAtEveryWidth)
{
    for (const size_t width : test::kDeltaTestWidths) {
        SCOPED_TRACE(width);
        std::vector<DeltaShape> shapes;
        for (const size_t packetBytes : { 16, 32 }) {
            const size_t offset = packetBytes == 16 ? 16 : 0;
            // Counts include the seed. 1024 bytes is a complete tile for
            // 32-byte packets and two tiles for 16-byte packets.
            const size_t tile   = 1024 / width + 1;
            const size_t packet = packetBytes / width;
            for (const size_t edge : { tile, tile + packet }) {
                shapes.push_back({ width, edge - 1, offset, 0 });
                shapes.push_back({ width, edge, 0, offset });
                shapes.push_back({ width, edge + 1, offset, offset });
            }
        }
        shapes.push_back(
                {
                        width,
                        16384 / width + 1,
                        0,
                        0,
                        ZL_MAX_FORMAT_VERSION,
                });
        expectDeltaShapes(shapes);
    }
}

TEST(DecodeDeltaCudaTest, ScansShiftedPacketsWithoutReadingOutsideTheInput)
{
    for (const size_t width : test::kDeltaTestWidths) {
        SCOPED_TRACE(width);
        const size_t tile = 1024 / width;
        std::vector<DeltaShape> shapes{
            { width, tile + 1, 0, 0 },
            { width, tile + 1, 16, 0 },
        };
        for (const size_t dstOffset : { 0, 16 }) {
            for (size_t srcOffset = 1; srcOffset < 32; ++srcOffset) {
                if (srcOffset == 16) {
                    continue; // Already covered by the aligned uint4 case.
                }
                const size_t packetBytes =
                        dstOffset == 0 && srcOffset < 4 ? 32 : 16;
                const size_t skew      = srcOffset % packetBytes;
                const size_t readAhead = skew < 4 ? 4 : 16;
                // The peel and reserved lookahead shift the tile boundary.
                // One below it also exercises the two-round byte tail.
                const size_t edge = 1 + tile + packetBytes / width
                        + (readAhead - skew + width - 1) / width;
                shapes.push_back({ width, edge - 1, srcOffset, dstOffset });
                shapes.push_back({ width, edge, srcOffset, dstOffset });
                shapes.push_back({ width, edge + 1, srcOffset, dstOffset });
            }
        }
        expectDeltaShapes(shapes);
    }
}

TEST(DecodeDeltaCudaTest, HandlesShortShiftedAndSeedOnlyRuns)
{
    for (const size_t width : test::kDeltaTestWidths) {
        SCOPED_TRACE(width);
        std::vector<DeltaShape> shapes;
        for (const size_t srcOffset : { 1, 3, 4, 9, 15 }) {
            for (const size_t dstOffset : { 0, 16 }) {
                const size_t packetBytes =
                        dstOffset == 0 && srcOffset < 4 ? 32 : 16;
                const size_t readAhead   = srcOffset < 4 ? 4 : 16;
                const size_t firstVector = 1 + 2 * packetBytes / width
                        + (readAhead - srcOffset + width - 1) / width;
                shapes.push_back({ width, 1, srcOffset, dstOffset });
                shapes.push_back({ width, 2, srcOffset, dstOffset });
                shapes.push_back(
                        { width, firstVector - 1, srcOffset, dstOffset });
                shapes.push_back({ width, firstVector, srcOffset, dstOffset });
                shapes.push_back(
                        { width, firstVector + 1, srcOffset, dstOffset });
            }
        }
        for (const size_t bytes : { 64, 128, 256, 504 }) {
            shapes.push_back({ width, bytes / width + 1, 0, 0 });
            shapes.push_back({ width, bytes / width + 1, 1, 0 });
            shapes.push_back({ width, bytes / width + 1, 5, width });
            shapes.push_back({ width, bytes / width + 1, 1, 1, 12 });
        }
        expectDeltaShapes(shapes);
    }
}

TEST(DecodeDeltaCudaTest, DecodesLongRunsAtEveryWidth)
{
    for (const size_t width : test::kDeltaTestWidths) {
        SCOPED_TRACE(width);
        std::vector<DeltaShape> shapes;
        for (const size_t bytes : { 65536, 131072 }) {
            const size_t count = bytes / width + 1;
            shapes.push_back({ width, count, 0, 0 });
            shapes.push_back({ width, count, 1, 0 });
            shapes.push_back({ width, count - 1, 17, 16 });
            shapes.push_back({ width, count + 1, 4, width });
            shapes.push_back({ width, count + 1, 3, 1, 12 });
        }
        expectDeltaShapes(shapes);
    }
}

TEST(DecodeDeltaCudaTest, DecodesMixedRoutesWidthsAndSeedPlacements)
{
    constexpr DeltaShape kShapes[] = {
        { 1, 0, 0, 0 },
        { 1, 1, 0, 3 },
        { 2, 3, 1, 1, 12 },
        { 4, 129, 1, 0 },
        { 2, 1025, 0, 0 },
        { 8, 16384 / 8 + 1, 31, 0 },
        { 8, 65536 / 8 + 1, 4, 8 },
        { 4, 131072 / 4, 0, 0, 12 },
        { 1, 131072 + 1, 1, 0, ZL_MAX_FORMAT_VERSION },
    };
    expectDeltaShapes(kShapes);
}

TEST(DecodeDeltaCudaTest, ReplaysSharedTileStateAcrossValueWidths)
{
    // Each run spans more than one look-back window. The tiled batch can
    // contain both packed and separate prefix state on wide-packet devices.
    test::DeltaTestRun bytes{ .version = 12, .width = 1 };
    test::DeltaTestRun wide{ .version = 13, .width = 8 };
    test::DeltaTestRun words{ .version = 13, .width = 2 };
    ASSERT_NO_FATAL_FAILURE(
            test::encodeDeltaTestRun(bytes, 37 * kDeltaTileBytes + 1));
    ASSERT_NO_FATAL_FAILURE(
            test::encodeDeltaTestRun(wide, 35 * kDeltaTileBytes / 8 + 2));
    ASSERT_NO_FATAL_FAILURE(
            test::encodeDeltaTestRun(words, 65 * kDeltaTileBytes / 2));
    const std::array runs{ DeviceRun(bytes, 1, 1),
                           DeviceRun(wide, 0, 0),
                           DeviceRun(words, 3, 0) };
    expectCapturedRoundTrip(runs, { 0, 0, 1 });
}

TEST(DecodeDeltaCudaTest, RoutesAroundTheWarpCutoffAndTileEdges)
{
    std::vector<DeltaShape> shapes;
    for (const size_t width : test::kDeltaTestWidths) {
        const size_t threshold  = kDeltaSmallRunBytes / width + 1;
        const size_t tileEdge   = 5 * kDeltaTileBytes / width;
        const size_t warpLimit  = deltaMaxWarpRunBytes(width) / width + 1;
        const size_t extentEdge = kDeltaExtentBytes / width + 1;
        for (const size_t count : { threshold - 1,
                                    threshold,
                                    threshold + 1,
                                    tileEdge - 1,
                                    tileEdge,
                                    tileEdge + 1,
                                    warpLimit - 1,
                                    warpLimit,
                                    warpLimit + 1,
                                    extentEdge - 1,
                                    extentEdge,
                                    extentEdge + 1 }) {
            shapes.push_back({ width, count, 0, 0 });
            shapes.push_back({ width, count, 1, 0 });
            shapes.push_back({ width, count, 0, 1, 12 });
            shapes.push_back({ width, count, 5, 1, ZL_MAX_FORMAT_VERSION });
        }
    }
    shapes.push_back({ 2, (size_t{ 4 } << 20) / 2 + 1, 1, 0 });
    expectDeltaShapes(shapes);
}

} // namespace
} // namespace openzl::gpu
