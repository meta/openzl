// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/decompress/gpu_decompress.hpp"
#include "contrib/gpu/src/decompress/gpu_decompress_cuda.h"
#include "contrib/gpu/src/device/cuda_device.hpp"
#include "contrib/gpu/testkit/frame_verifier.h"
#include "contrib/gpu/testkit/host_frame.h"
#include "contrib/gpu/testkit/multichunk_frame.h"
#include "openzl/common/errors_internal.h"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/decompress/dctx2.h"
#include "openzl/openzl.hpp"

namespace openzl {
namespace tests {
namespace {

constexpr size_t kEltsPerChunk = 20000;

gpu::Stream defaultCudaStream()
{
    static const std::unique_ptr<gpu::Device> device =
            gpu::makeCurrentCudaDevice();
    return device->defaultStream();
}

std::string makeTwoChunkFrame()
{
    std::vector<int32_t> values(2 * kEltsPerChunk);
    for (size_t i = 0; i < kEltsPerChunk; ++i) {
        values[i]                 = static_cast<int32_t>(i % 8);
        values[kEltsPerChunk + i] = static_cast<int32_t>(i) * 3;
    }

    const Input input =
            Input::refNumeric<int32_t>(values.data(), values.size());
    Compressor compressor;
    const GraphID bitpack      = graphs::Bitpack{}();
    const GraphID deltaToStore = ZL_Compressor_registerStaticGraph_fromNode1o(
            compressor.get(), nodes::DeltaInt::node, graphs::Store{}());
    return gpu::testkit::makeMultiChunkFrame(
            compressor,
            {
                    gpu::testkit::ChunkSpec{ kEltsPerChunk, bitpack },
                    gpu::testkit::ChunkSpec{ kEltsPerChunk, deltaToStore },
            },
            input);
}

poly::span<const std::byte> bytes(const std::string& frame)
{
    return {
        reinterpret_cast<const std::byte*>(frame.data()),
        frame.size(),
    };
}

TEST(GPUDecompressPreparationTest, BuildsContextsWithoutReadingPayload)
{
    // This fails if preparation reads payload/checksum bytes, loses decoded
    // graph metadata, stages the wrong transform-header bytes, or binds stored
    // streams outside their chunk.
    const std::string frame = makeTwoChunkFrame();
    const std::vector<std::vector<uint32_t>> codecsPerChunk =
            gpu::testkit::standardCodecsPerChunk(frame);
    std::string frame_h = frame;

    gpu::ParsedFrames parsed;
    ZL_Report const directoryResult = gpu::testkit::appendHostFrame(
            defaultCudaStream(), bytes(frame_h), parsed);
    ASSERT_FALSE(ZL_isError(directoryResult));
    ASSERT_EQ(parsed.chunks.size(), codecsPerChunk.size());
    ASSERT_FALSE(parsed.chunks.empty());
    ASSERT_LT(parsed.chunks[0].chunkHeaderSize, parsed.chunks[0].chunkSize);
    frame_h[parsed.chunks[0].chunkOffset + parsed.chunks[0].chunkSize - 1] =
            '\xa5';

    gpu::DCtxPool pool;
    const gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepareResult =
            gpu::prepareChunksForPlanning(parsed, pool);
    ASSERT_FALSE(prepareResult.isError());
    const std::vector<gpu::PreparedGPUChunk>& preparedChunks =
            prepareResult.value();
    ASSERT_EQ(preparedChunks.size(), parsed.chunks.size());

    for (size_t i = 0; i < preparedChunks.size(); ++i) {
        const gpu::PreparedGPUChunk& prepared = preparedChunks[i];
        EXPECT_EQ(prepared.chunk.frameIdx, parsed.chunks[i].frameIdx);
        EXPECT_EQ(prepared.chunk.chunkOffset, parsed.chunks[i].chunkOffset);
        EXPECT_EQ(
                prepared.chunkStart,
                bytes(frame_h).data() + parsed.chunks[i].chunkOffset);
        EXPECT_EQ(prepared.chunk.chunkSize, parsed.chunks[i].chunkSize);
        EXPECT_EQ(
                prepared.chunk.chunkHeaderSize,
                parsed.chunks[i].chunkHeaderSize);
        EXPECT_EQ(
                ZL_DCtx_getParameter(
                        prepared.dctx.get(), ZL_DParam_enableCodecFusion),
                ZL_TernaryParam_disable);

        const DFH_Struct* const frameHeader =
                DCtx_getFrameHeader(prepared.dctx.get());
        ASSERT_NE(frameHeader, nullptr);
        EXPECT_EQ(VECTOR_SIZE(frameHeader->nodes), codecsPerChunk[i].size());

        const uintptr_t chunkBegin =
                reinterpret_cast<uintptr_t>(prepared.chunkStart);
        const size_t chunkOffset = prepared.chunk.chunkOffset;
        const size_t transformHeaderOffset =
                chunkOffset + prepared.chunk.chunkHeaderSize;
        ASSERT_LE(transformHeaderOffset, frame.size());
        ASSERT_LE(
                frameHeader->totalTHSize, frame.size() - transformHeaderOffset);
        const auto* const frameBytes =
                reinterpret_cast<const std::byte*>(frame.data());
        const std::vector<std::byte> expectedTransformHeaders{
            frameBytes + transformHeaderOffset,
            frameBytes + transformHeaderOffset + frameHeader->totalTHSize,
        };
        EXPECT_EQ(prepared.transformHeaders_h, expectedTransformHeaders);

        const uintptr_t payloadBegin = chunkBegin
                + prepared.chunk.chunkHeaderSize + frameHeader->totalTHSize;
        const uintptr_t chunkEnd = chunkBegin + prepared.chunk.chunkSize;
        size_t boundStreamCount  = 0;
        for (size_t streamIdx = 0;
             streamIdx < ZL_DCtx_getNumStreams(prepared.dctx.get());
             ++streamIdx) {
            const ZL_Data* const stream = ZL_DCtx_getConstStream(
                    prepared.dctx.get(), static_cast<ZL_IDType>(streamIdx));
            if (stream == nullptr || ZL_Data_rPtr(stream) == nullptr) {
                continue;
            }

            const uintptr_t streamBegin =
                    reinterpret_cast<uintptr_t>(ZL_Data_rPtr(stream));
            EXPECT_GE(streamBegin, payloadBegin);
            ASSERT_LE(streamBegin, chunkEnd);
            EXPECT_LE(ZL_Data_contentSize(stream), chunkEnd - streamBegin);
            ++boundStreamCount;
        }
        EXPECT_GT(boundStreamCount, 0);
    }
}

TEST(GPUDecompressPreparationTest, RejectsNullHostRange)
{
    // Planning reads a host range with memcpy, so a null one must fail the
    // descriptor check.
    gpu::ParsedFrames frames;
    frames.frames.push_back(
            { .frameHeaderSize = 1,
              .frameSize       = 1,
              .src_d           = nullptr,
              .ranges_h        = {
                      { .offset  = 0,
                               .bytes_h = { static_cast<const std::byte*>(nullptr),
                                            1 } } } });

    gpu::DCtxPool pool;
    const gpu::Result<std::vector<gpu::PreparedGPUChunk>> result =
            gpu::prepareChunksForPlanning(frames, pool);

    ASSERT_TRUE(result.isError());
    const ZL_Report report = result.report();
    EXPECT_EQ(ZL_errorCode(report), ZL_ErrorCode_parameter_invalid);
    const std::string message{ ZL_E_str(ZL_RES_error(report)) };
    EXPECT_NE(message.find("A host range has no address"), std::string::npos)
            << message;
}

gpu::DevicePtr<std::byte> copyToDevice(const std::string& frame)
{
    gpu::DevicePtr<std::byte> frame_d =
            gpu::deviceAlloc<std::byte>(frame.size());
    ZL_CUDA_CHECK(cudaMemcpy(
            frame_d.get(), frame.data(), frame.size(), cudaMemcpyHostToDevice));
    return frame_d;
}

TEST(GPUDecompressPreparationTest, RejectsTruncatedFrameHeader)
{
    // This fails if a frame-header descriptor that is too short to parse
    // throws instead of returning corruption.
    const std::string frame = makeTwoChunkFrame();
    gpu::ParsedFrames frames;
    frames.frames.push_back(
            { .frameHeaderSize = 4,
              .frameSize       = frame.size(),
              .src_d           = nullptr,
              .ranges_h = { { .offset = 0, .bytes_h = bytes(frame) } } });

    gpu::DCtxPool pool;
    const gpu::Result<std::vector<gpu::PreparedGPUChunk>> result =
            gpu::prepareChunksForPlanning(frames, pool);

    ASSERT_TRUE(result.isError());
    EXPECT_EQ(ZL_errorCode(result.report()), ZL_ErrorCode_corruption);
}

TEST(GPUDecompressPreparationTest, DropsPlanningErrorInfo)
{
    // Chunk 0 uses Bitpack, which has no GPU planner. The planning error keeps
    // its info in that chunk's DCTX, which goes back to the pool for the next
    // call, or is freed with the pool. This fails if the C++ or the C API
    // returns an error that still points into that DCTX.
    const std::string frame                 = makeTwoChunkFrame();
    const gpu::DevicePtr<std::byte> frame_d = copyToDevice(frame);
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(
                    defaultCudaStream(), bytes(frame), parsed)));

    const poly::span<std::byte> output;
    size_t size = 0;
    const ZL_GPU_Frame source{
        .src_d   = frame_d.get(),
        .src_h   = nullptr,
        .srcSize = frame.size(),
    };
    void* const dst_d        = nullptr;
    const size_t dstCapacity = 0;
    gpu::DCtxPool pool;
    gpu::PerCallDeviceMemoryProvider deviceMemory;
    const gpu::DevicePtr<uint64_t> failure_d = gpu::deviceAlloc<uint64_t>(1);
    const gpu::CudaStream stream;

    ZL_Report const result = gpu::decompressChunks(
            defaultCudaStream(),
            { &output, 1 },
            { &size, 1 },
            failure_d.get(),
            parsed,
            pool,
            deviceMemory);
    ZL_Report const cResult = ZL_CUDA_decompress(
            &dst_d,
            &dstCapacity,
            nullptr,
            failure_d.get(),
            &source,
            1,
            stream.get());

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_temporaryLibraryLimitation);
    EXPECT_EQ(ZL_E_dy(ZL_RES_error(result)), nullptr);
    EXPECT_EQ(ZL_errorCode(cResult), ZL_ErrorCode_temporaryLibraryLimitation);
    EXPECT_EQ(ZL_E_dy(ZL_RES_error(cResult)), nullptr);
}

} // namespace
} // namespace tests
} // namespace openzl
