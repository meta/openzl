// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <future>
#include <initializer_list>
#include <memory>
#include <string_view>
#include <type_traits>
#include <vector>

#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split.cuh"
#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_cuda.hpp"
#include "contrib/gpu/src/codecs/transpose_split/tests/transpose_split_test_frames.hpp"
#include "contrib/gpu/src/common/cuda_raii.cuh"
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
            auto* const dst = planes_.back().get() + offset;
            ZL_CUDA_CHECK(cudaMemcpy(
                    dst, plane.data(), plane.size(), cudaMemcpyHostToDevice));
            bindings_.push_back({ dst });
        }
    }

    BoundCodecRun bound() const
    {
        return {
            { kTransform,
              data_.formatVersion,
              {},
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

struct PreparedBatch {
    const DecodeKernel* kernel = nullptr;
    BatchChoices choices;
    std::vector<std::byte> descriptors;
    DevicePtr<std::byte> scratch;

    ZL_Report launch(cudaStream_t stream) const
    {
        return kernel->launch(
                choices,
                descriptors,
                scratch.get(),
                descriptors.size(),
                {},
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
        std::vector<PreparedBatch>& batches)
{
    size_t accepted       = 0;
    const bool wideStores = transposeSplitWideStoresOnCurrentDevice();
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

void expectRoundTrip(poly::span<const Alignment> alignments)
{
    std::vector<test::EncodedTransposeSplit> encoded;
    uint32_t seed = 0;
    for (size_t width : { 2, 3, 4, 8 }) {
        for (size_t count : {
                     0,
                     1,
                     15,
                     16,
                     17,
                     63,
                     64,
                     65,
                     127,
                     128,
                     129,
                     255,
                     256,
                     257,
                     513,
             }) {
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
    const CudaStream stream;
    std::vector<BoundCodecRun> bound;
    for (const auto& run : deviceRuns) {
        bound.push_back(run.bound());
        run.resetOutput(stream.get());
    }
    std::vector<PreparedBatch> batches;
    ASSERT_NO_FATAL_FAILURE(prepareBatches(bound, batches));
    for (const auto& batch : batches) {
        const auto decoded = batch.launch(stream.get());
        ASSERT_FALSE(ZL_isError(decoded))
                << ZL_ErrorCode_toString(ZL_errorCode(decoded));
    }
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    for (const auto& run : deviceRuns) {
        run.expectOriginalBytes();
    }
}

TEST(DecodeTransposeSplitCudaTest, RoundTripsAlignedCpuEncodedPlanes)
{
    const std::array alignments{ Alignment{} };
    expectRoundTrip(alignments);
}

TEST(DecodeTransposeSplitCudaTest, RoundTripsMisalignedCpuEncodedPlanes)
{
    const std::array alignments{
        Alignment{ PlaneSkew::LastOnly, 0 },
        Alignment{ PlaneSkew::Independent, 0 },
        Alignment{ PlaneSkew::None, 1 },
        Alignment{ PlaneSkew::Independent, 3 },
    };
    expectRoundTrip(alignments);
}

TEST(DecodeTransposeSplitCudaTest, ReplaysTheCapturedDescriptorUpload)
{
    const auto encoded =
            test::encodeTransposeSplit(2, 129, ZL_MAX_FORMAT_VERSION, 1);
    const auto other =
            test::encodeTransposeSplit(2, 257, ZL_MAX_FORMAT_VERSION, 2);
    ASSERT_EQ(encoded.planes.size(), 2u);
    ASSERT_EQ(other.planes.size(), 2u);
    const DeviceRun captured(encoded, { PlaneSkew::LastOnly, 0 });
    const DeviceRun ordinary(other, { PlaneSkew::Independent, 0 });
    const auto bound = std::array{ captured.bound() };
    std::vector<PreparedBatch> batches;
    ASSERT_NO_FATAL_FAILURE(prepareBatches(bound, batches));
    ASSERT_EQ(batches.size(), 1u);
    auto& batch = batches.front();
    const CudaStream stream;

    ZL_CUDA_CHECK(
            cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeGlobal));
    const auto decoded = batch.launch(stream.get());
    cudaGraph_t handle = nullptr;
    const auto ended   = cudaStreamEndCapture(stream.get(), &handle);
    std::unique_ptr<
            std::remove_pointer_t<cudaGraph_t>,
            decltype(&cudaGraphDestroy)>
            graph(handle, cudaGraphDestroy);
    ASSERT_FALSE(ZL_isError(decoded))
            << ZL_ErrorCode_toString(ZL_errorCode(decoded));
    ZL_CUDA_CHECK(ended);
    cudaGraphExec_t execHandle = nullptr;
    ZL_CUDA_CHECK(cudaGraphInstantiate(&execHandle, graph.get(), 0));
    const std::unique_ptr<
            std::remove_pointer_t<cudaGraphExec_t>,
            decltype(&cudaGraphExecDestroy)>
            exec(execHandle, cudaGraphExecDestroy);
    // Captured descriptor bytes belong to the graph.
    graph.reset();
    const auto replacement = std::array{ ordinary.bound() };
    ASSERT_TRUE(batch.kernel->accepts(replacement.front().info));
    ASSERT_FALSE(ZL_isError(batch.kernel->describe(
            batch.choices, replacement, batch.descriptors)));
    for (int replay = 0; replay < 2; ++replay) {
        ordinary.resetOutput(stream.get());
        ASSERT_FALSE(ZL_isError(batch.launch(stream.get())));
        ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        ordinary.expectOriginalBytes();

        ZL_CUDA_CHECK(cudaMemsetAsync(
                batch.scratch.get(),
                0,
                batch.descriptors.size(),
                stream.get()));
        captured.resetOutput(stream.get());
        ZL_CUDA_CHECK(cudaGraphLaunch(exec.get(), stream.get()));
        ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        captured.expectOriginalBytes();
    }
}

struct StreamHold {
    std::promise<void> release;
    std::future<void> released = release.get_future();
    std::atomic<bool> timedOut{ false };
};

void CUDART_CB waitForRelease(void* opaque)
{
    auto& hold = *static_cast<StreamHold*>(opaque);
    hold.timedOut = hold.released.wait_for(std::chrono::seconds(5))
            == std::future_status::timeout;
}

TEST(DecodeTransposeSplitCudaTest, EnqueuesOnABusyStream)
{
    const auto encoded =
            test::encodeTransposeSplit(4, 513, ZL_MAX_FORMAT_VERSION, 1);
    ASSERT_EQ(encoded.planes.size(), 4u);
    const DeviceRun run(encoded, {});
    const auto bound = std::array{ run.bound() };
    std::vector<PreparedBatch> batches;
    ASSERT_NO_FATAL_FAILURE(prepareBatches(bound, batches));
    ASSERT_EQ(batches.size(), 1u);
    const auto& batch = batches.front();
    const CudaStream stream;
    ASSERT_FALSE(ZL_isError(batch.launch(stream.get())));
    run.resetOutput(stream.get());
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));

    StreamHold hold;
    ZL_CUDA_CHECK(cudaLaunchHostFunc(stream.get(), waitForRelease, &hold));
    const auto decoded = batch.launch(stream.get());
    const auto queued  = cudaStreamQuery(stream.get());
    hold.release.set_value();
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));

    ASSERT_FALSE(ZL_isError(decoded))
            << ZL_ErrorCode_toString(ZL_errorCode(decoded));
    EXPECT_EQ(queued, cudaErrorNotReady);
    EXPECT_FALSE(hold.timedOut);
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
    EXPECT_EQ(
            ZL_errorCode(kernel.launch(
                    batch.choices,
                    batch.descriptors,
                    scratch.get(),
                    bytes - 1,
                    {},
                    nullptr)),
            ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(
            ZL_errorCode(kernel.launch(
                    batch.choices,
                    batch.descriptors,
                    scratch.get() + 1,
                    bytes,
                    {},
                    nullptr)),
            ZL_ErrorCode_parameter_invalid);
    bound.front().inputs = {};
    EXPECT_EQ(
            ZL_errorCode(
                    kernel.describe(batch.choices, bound, batch.descriptors)),
            ZL_ErrorCode_parameter_invalid);
    EXPECT_FALSE(ZL_isError(kernel.launch({}, {}, nullptr, 0, {}, nullptr)));
}

void expectCapturedLaunches(
        poly::span<const DeviceRun> runs,
        std::initializer_list<std::string_view> expectedKernels,
        bool multiUpload = false)
{
    std::vector<BoundCodecRun> bound;
    for (const auto& run : runs) {
        bound.push_back(run.bound());
    }
    std::vector<PreparedBatch> batches;
    ASSERT_NO_FATAL_FAILURE(prepareBatches(bound, batches));
    const CudaStream stream;
    std::vector<ZL_Report> reports;
    reports.reserve(batches.size());
    ZL_CUDA_CHECK(
            cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeGlobal));
    for (const auto& batch : batches) {
        reports.push_back(batch.launch(stream.get()));
    }
    cudaGraph_t handle = nullptr;
    const auto ended   = cudaStreamEndCapture(stream.get(), &handle);
    std::unique_ptr<
            std::remove_pointer_t<cudaGraph_t>,
            decltype(&cudaGraphDestroy)>
            graph(handle, cudaGraphDestroy);
    ZL_CUDA_CHECK(ended);
    for (const auto report : reports) {
        ASSERT_FALSE(ZL_isError(report))
                << ZL_ErrorCode_toString(ZL_errorCode(report));
    }

    size_t n = 0;
    ZL_CUDA_CHECK(cudaGraphGetNodes(graph.get(), nullptr, &n));
    std::vector<cudaGraphNode_t> nodes(n);
    ZL_CUDA_CHECK(cudaGraphGetNodes(graph.get(), nodes.data(), &n));
    std::vector<std::string_view> remaining(expectedKernels);
    size_t uploads = 0;
    for (const auto node : nodes) {
        cudaGraphNodeType type;
        ZL_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        if (type == cudaGraphNodeTypeKernel) {
            cudaKernelNodeParams params{};
            ZL_CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &params));
            const char* name = nullptr;
            ZL_CUDA_CHECK(cudaFuncGetName(&name, params.func));
            ASSERT_NE(name, nullptr);
            if (std::string_view(name).find("uploadDescriptorWords")
                != std::string_view::npos) {
                ++uploads;
                continue;
            }
            const auto match = std::find_if(
                    remaining.begin(), remaining.end(), [name](auto expected) {
                        return std::string_view(name).find(expected)
                                != std::string_view::npos;
                    });
            ASSERT_NE(match, remaining.end()) << "Unexpected launch: " << name;
            remaining.erase(match);
        }
    }
    EXPECT_TRUE(remaining.empty());
    if (multiUpload) {
        EXPECT_GT(uploads, expectedKernels.size());
    } else {
        EXPECT_EQ(uploads, expectedKernels.size());
    }

    cudaGraphExec_t execHandle = nullptr;
    ZL_CUDA_CHECK(cudaGraphInstantiate(&execHandle, graph.get(), 0));
    const std::unique_ptr<
            std::remove_pointer_t<cudaGraphExec_t>,
            decltype(&cudaGraphExecDestroy)>
            exec(execHandle, cudaGraphExecDestroy);
    graph.reset();
    for (auto& batch : batches) {
        std::fill(
                batch.descriptors.begin(),
                batch.descriptors.end(),
                std::byte{});
    }
    for (int replay = 0; replay < 2; ++replay) {
        for (const auto& batch : batches) {
            if (!batch.descriptors.empty()) {
                ZL_CUDA_CHECK(cudaMemsetAsync(
                        batch.scratch.get(),
                        0,
                        batch.descriptors.size(),
                        stream.get()));
            }
        }
        for (const auto& run : runs) {
            run.resetOutput(stream.get());
        }
        ZL_CUDA_CHECK(cudaGraphLaunch(exec.get(), stream.get()));
        ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        for (const auto& run : runs) {
            run.expectOriginalBytes();
        }
    }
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
        expectCapturedLaunches(aligned, { "transposeSplitStagedKernel" });
        expectCapturedLaunches(skewed, { "transposeSplitStagedKernel" });
    }
}

TEST(DecodeTransposeSplitCudaTest, CapturesMixedStagedAndFallbackBatches)
{
    const auto width4 =
            test::encodeTransposeSplit(4, 1, ZL_MAX_FORMAT_VERSION, 1);
    const auto width3 =
            test::encodeTransposeSplit(3, 129, ZL_MAX_FORMAT_VERSION, 2);
    const auto width8 =
            test::encodeTransposeSplit(8, 257, ZL_MAX_FORMAT_VERSION, 3);
    const auto empty =
            test::encodeTransposeSplit(2, 0, ZL_MAX_FORMAT_VERSION, 4);
    const std::array runs{
        DeviceRun(width3, { PlaneSkew::Independent, 3 }),
        DeviceRun(width8, {}),
        DeviceRun(width4, {}),
        DeviceRun(empty, {}),
    };
    expectCapturedLaunches(
            runs, { "transposeSplitStagedKernel", "transposeSplitKernel" });
}

TEST(DecodeTransposeSplitCudaTest, SelectsTheBulkWidthEightPath)
{
    const size_t tile = kTransposeStageBytes / 8;
    const auto one =
            test::encodeTransposeSplit(8, tile, ZL_MAX_FORMAT_VERSION, 1);
    const auto several = test::encodeTransposeSplit(
            8, 5 * tile + 1, ZL_MAX_FORMAT_VERSION, 2);
    const std::array runs{ DeviceRun(one, {}), DeviceRun(several, {}) };
    bool useWidePath = false;
#if CUDART_VERSION >= 12090
    int device = 0;
    cudaDeviceProp properties{};
    ZL_CUDA_CHECK(cudaGetDevice(&device));
    ZL_CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    useWidePath = properties.major == 10 && properties.minor == 0;
#endif
    expectCapturedLaunches(
            runs,
            { useWidePath ? "transposeSplitWide8Kernel"
                          : "transposeSplitStagedKernel" });
}

TEST(DecodeTransposeSplitCudaTest, TilesLongRunsWithoutReroutingSmallRuns)
{
    for (const size_t width : { 2, 3, 4, 8, 17 }) {
        SCOPED_TRACE(width);
        const size_t planes = std::min(width, kTransposeMaxPlanesPerRange);
        const size_t groups = 1 + (width - 1) / planes;
        const size_t warpLimit =
                (usesTransposeSplitStaging(width) ? kTransposeWarpBytes
                                                  : kTransposeFallbackWarpBytes)
                / planes;
        const size_t tile = kTransposeBlockBytes / planes;
        const std::array lengths{
            warpLimit - 1, warpLimit, warpLimit + 1, 5 * tile + 1
        };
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
        for (const Alignment alignment : { Alignment{},
                                           { PlaneSkew::Independent, 0 },
                                           { PlaneSkew::None, 1 },
                                           { PlaneSkew::Independent, 3 } }) {
            const std::array runs{ DeviceRun(encoded[0], alignment),
                                   DeviceRun(encoded[1], alignment),
                                   DeviceRun(encoded[2], alignment),
                                   DeviceRun(encoded[3], alignment) };
            const CudaStream stream;
            std::vector<BoundCodecRun> bound;
            for (const auto& run : runs) {
                bound.push_back(run.bound());
                run.resetOutput(stream.get());
            }
            std::vector<PreparedBatch> batches;
            ASSERT_NO_FATAL_FAILURE(prepareBatches(bound, batches));
            ASSERT_EQ(batches.size(), 2u);
            for (const auto& batch : batches) {
                const auto launch = planDescribedTransposeSplitLaunch(
                        batch.choices,
                        batch.descriptors,
                        transposeSplitWideStoresOnCurrentDevice());
                const size_t count =
                        batch.descriptors.size() / batch.choices.descriptorSize;
                if (launch.schedule == TransposeSplitSchedule::Block) {
                    EXPECT_EQ(count, (warpLimit / tile + 1 + 6) * groups);
                    EXPECT_EQ(launch.blocks, count);
                } else {
                    EXPECT_EQ(count, 2 * groups);
                    EXPECT_LT(launch.blocks, count);
                }
                ASSERT_FALSE(ZL_isError(batch.launch(stream.get())));
            }
            ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
            for (const auto& run : runs) {
                run.expectOriginalBytes();
            }
        }
    }
}

TEST(DecodeTransposeSplitCudaTest, CapturesMultiTileUploadsWithoutHostStorage)
{
    const auto encoded = test::encodeTransposeSplit(
            8, (size_t{ 2 } << 20) / 8 + 1, ZL_MAX_FORMAT_VERSION, 1);
    ASSERT_EQ(encoded.planes.size(), 8u);
    const std::array runs{ DeviceRun(encoded, { PlaneSkew::Independent, 0 }) };
    expectCapturedLaunches(runs, { "transposeSplitStagedKernel" }, true);
}

TEST(DecodeTransposeSplitCudaTest, ReusesWarpStoragePastTheGridCap)
{
    constexpr size_t kRuns = 2 * kTransposeMaxBlocks + 1;
    const auto bulk        = test::encodeTransposeSplit(
            4, kTransposeStageBytes / 4 + 1, ZL_MAX_FORMAT_VERSION, 1);
    const auto small =
            test::encodeTransposeSplit(4, 1, ZL_MAX_FORMAT_VERSION, 2);
    const DeviceRun bulkInputs(bulk, {});
    const DeviceRun smallInputs(small, {});
    const size_t bulkSlot =
            (bulk.original.size() + kGuardBytes - 1) & ~(kGuardBytes - 1);
    std::vector<uint8_t> expected(
            bulkSlot + (kRuns - 1) * kGuardBytes, kCanary);
    const auto dst = deviceAlloc<uint8_t>(expected.size());
    std::vector<BoundOutputStream> outputs(kRuns);
    std::vector<BoundCodecRun> bound;
    bound.reserve(kRuns);
    for (size_t i = 0; i < kRuns; ++i) {
        const size_t offset = i == 0 ? 0 : bulkSlot + (i - 1) * kGuardBytes;
        const auto& bytes   = i == 0 ? bulk.original : small.original;
        std::copy(bytes.begin(), bytes.end(), expected.begin() + offset);
        outputs[i].data_d = dst.get() + offset;
        bound.push_back(i == 0 ? bulkInputs.bound() : smallInputs.bound());
        bound.back().outputs = { &outputs[i], 1 };
    }
    std::vector<PreparedBatch> batches;
    ASSERT_NO_FATAL_FAILURE(prepareBatches(bound, batches));
    ASSERT_EQ(batches.size(), 1u);
    const CudaStream stream;
    ZL_CUDA_CHECK(
            cudaMemsetAsync(dst.get(), kCanary, expected.size(), stream.get()));
    const auto decoded = batches.front().launch(stream.get());
    ASSERT_FALSE(ZL_isError(decoded))
            << ZL_ErrorCode_toString(ZL_errorCode(decoded));
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    std::vector<uint8_t> actual(expected.size());
    ZL_CUDA_CHECK(cudaMemcpy(
            actual.data(), dst.get(), actual.size(), cudaMemcpyDeviceToHost));
    const auto mismatch =
            std::mismatch(actual.begin(), actual.end(), expected.begin());
    EXPECT_EQ(mismatch.first, actual.end())
            << "first differing byte: " << mismatch.first - actual.begin();
}

} // namespace
} // namespace openzl::gpu
