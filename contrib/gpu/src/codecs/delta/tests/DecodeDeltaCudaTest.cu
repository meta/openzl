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
#include <iterator>
#include <memory>
#include <string_view>
#include <type_traits>
#include <vector>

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
            auto* src = input_.get() + srcOffset;
            ZL_CUDA_CHECK(cudaMemcpy(
                    src,
                    encoded.encoded.data(),
                    encoded.encoded.size(),
                    cudaMemcpyHostToDevice));
            boundInput_.data_d = src;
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

const DecodeKernel& deltaKernel()
{
    return deltaCudaKernels().front();
}

struct BoundBatch {
    explicit BoundBatch(poly::span<const DeviceRun> device)
    {
        for (const auto& run : device) {
            runs.push_back(run.bind());
            info.push_back(runs.back().info);
        }
    }

    std::vector<BoundCodecRun> runs;
    std::vector<CodecRunInfo> info;
};

void expectBatchRoundTrip(poly::span<const DeviceRun> device)
{
    const auto& kernel = deltaKernel();
    const BoundBatch batch(device);
    for (const auto& info : batch.info) {
        ASSERT_TRUE(kernel.accepts(info));
    }
    const CudaStream stream;
    ScratchSize scratch;
    const auto planned = kernel.scratchSize(batch.info, scratch);
    ASSERT_FALSE(ZL_isError(planned))
            << ZL_ErrorCode_toString(ZL_errorCode(planned));
    const auto memory = deviceAlloc<std::byte>(scratch.bytes);
    for (const auto& run : device) {
        run.resetOutput(stream.get());
    }
    const auto report = kernel.decode(
            batch.runs, memory.get(), scratch.bytes, stream.get());
    ASSERT_FALSE(ZL_isError(report))
            << ZL_ErrorCode_toString(ZL_errorCode(report));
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

void expectCapturedRoundTrip(poly::span<const DeviceRun> device)
{
    const auto& kernel = deltaKernel();
    BoundBatch batch(device);
    ScratchSize scratch;
    ASSERT_FALSE(ZL_isError(kernel.scratchSize(batch.info, scratch)));
    const auto memory = deviceAlloc<std::byte>(scratch.bytes);
    const CudaStream stream;

    ZL_CUDA_CHECK(
            cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeGlobal));
    const auto report = kernel.decode(
            batch.runs, memory.get(), scratch.bytes, stream.get());
    cudaGraph_t rawGraph = nullptr;
    const auto ended     = cudaStreamEndCapture(stream.get(), &rawGraph);
    std::unique_ptr<
            std::remove_pointer_t<cudaGraph_t>,
            decltype(&cudaGraphDestroy)>
            graph(rawGraph, cudaGraphDestroy);
    ASSERT_FALSE(ZL_isError(report))
            << ZL_ErrorCode_toString(ZL_errorCode(report));
    ZL_CUDA_CHECK(ended);

    size_t nodeCount = 0;
    ZL_CUDA_CHECK(cudaGraphGetNodes(graph.get(), nullptr, &nodeCount));
    ASSERT_EQ(nodeCount, 2u);
    std::array<cudaGraphNode_t, 2> nodes;
    ZL_CUDA_CHECK(cudaGraphGetNodes(graph.get(), nodes.data(), &nodeCount));
    size_t uploads = 0;
    size_t kernels = 0;
    for (auto node : nodes) {
        cudaGraphNodeType type;
        ZL_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        if (type == cudaGraphNodeTypeMemcpy) {
            ++uploads;
        } else if (type == cudaGraphNodeTypeKernel) {
            ++kernels;
            cudaKernelNodeParams params{};
            ZL_CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &params));
            const char* name = nullptr;
            ZL_CUDA_CHECK(cudaFuncGetName(&name, params.func));
            ASSERT_NE(name, nullptr);
            EXPECT_NE(
                    std::string_view(name).find("decodeDeltaKernel"),
                    std::string_view::npos)
                    << name;
        }
    }
    EXPECT_EQ(uploads, 1u);
    EXPECT_EQ(kernels, 1u);

    cudaGraphExec_t rawExec = nullptr;
    ZL_CUDA_CHECK(cudaGraphInstantiate(&rawExec, graph.get(), 0));
    const std::unique_ptr<
            std::remove_pointer_t<cudaGraphExec_t>,
            decltype(&cudaGraphExecDestroy)>
            exec(rawExec, cudaGraphExecDestroy);
    graph.reset();
    batch.runs.clear();
    batch.info.clear();
    for (int replay = 0; replay < 2; ++replay) {
        ZL_CUDA_CHECK(
                cudaMemsetAsync(memory.get(), 0, scratch.bytes, stream.get()));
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
    test::DeltaTestRun data{ .version = 13, .width = 8 };
    ASSERT_NO_FATAL_FAILURE(test::encodeDeltaTestRun(data, 514));
    const std::array runs{ DeviceRun(data, 1, 1) };
    expectCapturedRoundTrip(runs);
}

struct StreamHold {
    std::promise<void> release;
    std::future<void> released = release.get_future();
    std::atomic<bool> timedOut{ false };
};

void CUDART_CB waitForRelease(void* opaque)
{
    auto& hold    = *static_cast<StreamHold*>(opaque);
    hold.timedOut = hold.released.wait_for(std::chrono::seconds(5))
            == std::future_status::timeout;
}

TEST(DecodeDeltaCudaTest, EnqueuesOnABusyStream)
{
    test::DeltaTestRun data{ .version = 13, .width = 2 };
    ASSERT_NO_FATAL_FAILURE(test::encodeDeltaTestRun(data, 514));
    const DeviceRun device(data, 1, 0);
    const auto run     = device.bind();
    const auto& kernel = deltaKernel();
    ScratchSize scratch;
    ASSERT_FALSE(ZL_isError(kernel.scratchSize({ &run.info, 1 }, scratch)));
    const auto memory = deviceAlloc<std::byte>(scratch.bytes);
    const CudaStream stream;
    // The steady-state path should not wait behind work already on the stream.
    ASSERT_FALSE(ZL_isError(kernel.decode(
            { &run, 1 }, memory.get(), scratch.bytes, stream.get())));
    device.resetOutput(stream.get());
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));

    StreamHold hold;
    ZL_CUDA_CHECK(cudaLaunchHostFunc(stream.get(), waitForRelease, &hold));
    const auto report = kernel.decode(
            { &run, 1 }, memory.get(), scratch.bytes, stream.get());
    const auto queued = cudaStreamQuery(stream.get());
    hold.release.set_value();
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    EXPECT_EQ(queued, cudaErrorNotReady);
    EXPECT_FALSE(hold.timedOut);
    ASSERT_FALSE(ZL_isError(report))
            << ZL_ErrorCode_toString(ZL_errorCode(report));
    device.expectOriginal();
}

TEST(DecodeDeltaCudaTest, RejectsInvalidScratchAndCompactsEmptyRuns)
{
    test::DeltaTestRun empty{ .version = 13, .width = 2 };
    test::DeltaTestRun one{ .version = 13, .width = 2 };
    ASSERT_NO_FATAL_FAILURE(test::encodeDeltaTestRun(empty, 0));
    ASSERT_NO_FATAL_FAILURE(test::encodeDeltaTestRun(one, 1));
    const std::array device{ DeviceRun(empty, 0, 0), DeviceRun(one, 0, 1) };
    BoundBatch batch(device);
    const auto& kernel = deltaKernel();
    ScratchSize scratch;
    ASSERT_FALSE(ZL_isError(kernel.scratchSize(batch.info, scratch)));
    EXPECT_EQ(scratch.bytes, sizeof(DeltaRange));
    EXPECT_EQ(scratch.alignment, alignof(DeltaRange));
    const auto memory = deviceAlloc<std::byte>(scratch.bytes + 1);
    for (const auto report : {
                 kernel.decode(
                         batch.runs, memory.get(), scratch.bytes - 1, nullptr),
                 kernel.decode(
                         batch.runs, memory.get() + 1, scratch.bytes, nullptr),
                 kernel.decode(batch.runs, nullptr, scratch.bytes, nullptr),
         }) {
        EXPECT_EQ(ZL_errorCode(report), ZL_ErrorCode_parameter_invalid);
    }
    batch.runs.back().inputs = {};
    EXPECT_EQ(
            ZL_errorCode(kernel.decode(
                    batch.runs, memory.get(), scratch.bytes, nullptr)),
            ZL_ErrorCode_parameter_invalid);
    EXPECT_FALSE(ZL_isError(kernel.decode({}, nullptr, 0, nullptr)));
    EXPECT_FALSE(ZL_isError(
            kernel.decode({ batch.runs.data(), 1 }, nullptr, 0, nullptr)));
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
    expectCapturedRoundTrip(runs);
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

TEST(DecodeDeltaCudaTest, LaunchesOnceForMixedSizesWidthsAndSeedPlacements)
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

} // namespace
} // namespace openzl::gpu
