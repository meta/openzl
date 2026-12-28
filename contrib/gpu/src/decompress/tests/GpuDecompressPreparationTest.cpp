// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "contrib/gpu/src/decompress/gpu_decompress.hpp"
#include "contrib/gpu/src/device/cuda_backend.hpp"
#include "contrib/gpu/testkit/frame_factory.h"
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
    static const std::unique_ptr<gpu::Device> device = []() {
        int ordinal = 0;
        if (cudaGetDevice(&ordinal) != cudaSuccess) {
            throw std::runtime_error("No current CUDA device");
        }
        gpu::Result<std::unique_ptr<gpu::Device>> created =
                gpu::makeCudaDevice(ordinal);
        if (created.isError()) {
            throw std::runtime_error("Failed to create CUDA device");
        }
        return std::move(created).value();
    }();
    return device->unboundStream();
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
                        prepared.dctx->get(), ZL_DParam_enableCodecFusion),
                ZL_TernaryParam_disable);

        const DFH_Struct* const frameHeader =
                DCtx_getFrameHeader(prepared.dctx->get());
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
             streamIdx < ZL_DCtx_getNumStreams(prepared.dctx->get());
             ++streamIdx) {
            const ZL_Data* const stream = ZL_DCtx_getConstStream(
                    prepared.dctx->get(), static_cast<ZL_IDType>(streamIdx));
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

TEST(GPUDecompressPreparationTest, RejectsTruncatedFrameHeader)
{
    // A frame-header descriptor that is too short to parse is a broken frame,
    // with core's code for a header that ends early. This fails if it throws
    // or returns a code that is not broken.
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
    EXPECT_EQ(ZL_errorCode(result.report()), ZL_ErrorCode_srcSize_tooSmall);
}

TEST(GPUDecompressPreparationTest, CallsAnInvalidStandardGraphCorrupt)
{
    // Byte 12 of this bf16 frame belongs to the decode graph of its chunk.
    // With its top bit flipped, a node reads more streams than the chunk has,
    // and core's chunk preparation rejects the graph as invalid. The graph
    // names no custom transform, so no CPU decoder decodes the frame. Parsing
    // reads the frame before the change, so only preparation sees it. This
    // fails if preparation reports the frame with a code that sends it to the
    // CPU.
    std::string values(400, '\0');
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<char>(i * 5);
    }
    Compressor compressor;
    const GraphID bf16 = compressor.buildStaticGraph(
            nodes::BFloat16Deconstruct::node,
            { graphs::Store{}(), graphs::Store{}() });
    std::string frame_h = gpu::testkit::makeFrameWithGraph(
            compressor,
            nodes::ConvertSerialToNumLE16{}(compressor, bf16),
            Input::refSerial(values.data(), values.size()));
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(
                    defaultCudaStream(), bytes(frame_h), parsed)));
    frame_h[12] ^= '\x80';
    std::string cpuOutput(values.size(), '\0');
    ASSERT_EQ(
            ZL_errorCode(ZL_decompress(
                    cpuOutput.data(),
                    cpuOutput.size(),
                    frame_h.data(),
                    frame_h.size())),
            ZL_ErrorCode_graph_invalid);

    gpu::DCtxPool pool;
    const gpu::Result<std::vector<gpu::PreparedGPUChunk>> result =
            gpu::prepareChunksForPlanning(parsed, pool);

    ASSERT_TRUE(result.isError());
    EXPECT_EQ(ZL_errorCode(result.report()), ZL_ErrorCode_corruption);
}

} // namespace
} // namespace tests
} // namespace openzl
