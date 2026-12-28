// Copyright (c) Meta Platforms, Inc. and affiliates.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <cuda_runtime.h>
#include <unistd.h>

#include "contrib/gpu/src/codecs/float_deconstruct/tests/bf16_test_frames.h"
#include "contrib/gpu/src/codecs/zstd/decode_zstd_cuda.hpp"
#include "contrib/gpu/src/codecs/zstd/tests/zstd_test_frames.h"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/common/result.hpp"
#include "contrib/gpu/src/decompress/gpu_decompress.hpp"
#include "contrib/gpu/src/decompress/gpu_decompress_cuda.h"
#include "contrib/gpu/src/decompress/jump_table.hpp"
#include "contrib/gpu/src/decompress/tests/corrupt_frames.h"
#include "contrib/gpu/src/decompress/tests/decompress_on_gpu.h"
#include "contrib/gpu/src/decompress/tests/two_stream_zstd_frame.h"
#include "contrib/gpu/src/device/cuda_backend.hpp"
#include "contrib/gpu/src/device/cuda_kernel_table.hpp"
#include "contrib/gpu/testkit/frame_factory.h"
#include "contrib/gpu/testkit/frame_verifier.h"
#include "contrib/gpu/testkit/graph_builders.h"
#include "contrib/gpu/testkit/jump_table_frame.h"
#include "contrib/gpu/testkit/multichunk_frame.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/codecs/Zstd.hpp"
#include "openzl/decompress/dctx2.h"
#include "openzl/decompress/decode_frameheader.h"
#include "openzl/openzl.hpp"
#include "openzl/shared/mem.h"
#include "openzl/shared/xxhash.h"
#include "openzl/zl_decompress.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

template <typename T>
std::string bytesOf(const std::vector<T>& values)
{
    return { reinterpret_cast<const char*>(values.data()),
             values.size() * sizeof(T) };
}

TEST(GpuDecompressEndToEndTest, DecodesBf16FloatDeconstructInTwoChunks)
{
    // Both chunks decode in one batch. This fails if a codec run reads the
    // wrong frame bytes or writes outside its chunk's part of the output.
    const std::vector<uint16_t> values = test::makeBf16Values(150000, 11);
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID bf16 = compressor.buildStaticGraph(
            nodes::BFloat16Deconstruct::node,
            { graphs::Store{}(), graphs::Store{}() });
    // GPU decoding supports only a serial output, so the frame converts serial
    // bytes to 16-bit numbers first.
    const GraphID graph     = nodes::ConvertSerialToNumLE16{}(compressor, bf16);
    const std::string frame = testkit::makeMultiChunkFrame(
            compressor,
            {
                    testkit::ChunkSpec{ 50000 * sizeof(uint16_t), graph },
                    testkit::ChunkSpec{ 100000 * sizeof(uint16_t), graph },
            },
            Input::refSerial(values.data(), values.size() * sizeof(uint16_t)));
    ZL_ErrorCode code = ZL_ErrorCode_no_error;

    const std::string decoded = testkit::decompressOnGpu(
            frame, values.size() * sizeof(uint16_t), code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_EQ(decoded, bytesOf(values));
}

void expectTokenizeInTwoChunks(bool fixed)
{
    constexpr size_t kFirstChunkElts  = 513;
    constexpr size_t kSecondChunkElts = 769;
    std::vector<uint32_t> values(kFirstChunkElts + kSecondChunkElts);
    // The chunks use disjoint dictionaries of 64 and 257 entries, so
    // the CPU encoder emits one- and two-byte indices, respectively.
    for (size_t i = 0; i < values.size(); ++i) {
        const size_t symbol = i < kFirstChunkElts
                ? i % 64
                : 512 + (i - kFirstChunkElts) % 257;
        values[i]           = static_cast<uint32_t>(symbol) * 2654435761u;
    }

    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID indices   = testkit::storeNum(compressor);
    const GraphID tokenize  = fixed
             ? nodes::TokenizeStruct{}(
                      compressor, testkit::storeStruct(compressor), indices)
             : nodes::TokenizeNumeric{}(
                      compressor, testkit::storeNum(compressor), indices);
    const GraphID graph     = fixed
                ? nodes::ConvertSerialToStruct{ sizeof(uint32_t) }(
                      compressor, tokenize)
                : nodes::ConvertSerialToNumLE32{}(compressor, tokenize);
    const size_t size       = values.size() * sizeof(uint32_t);
    const std::string frame = testkit::makeMultiChunkFrame(
            compressor,
            {
                    testkit::ChunkSpec{ kFirstChunkElts * sizeof(uint32_t),
                                        graph },
                    testkit::ChunkSpec{ kSecondChunkElts * sizeof(uint32_t),
                                        graph },
            },
            Input::refSerial(values.data(), size));

    // Confirm both chunks contain the codec, so decoding stored bytes
    // cannot pass the test without exercising the registered decoder.
    const uint32_t transform = fixed ? ZL_StandardTransformID_tokenize_fixed
                                     : ZL_StandardTransformID_tokenize_numeric;
    const auto codecs        = testkit::standardCodecsPerChunk(frame);
    ASSERT_EQ(codecs.size(), 2u);
    for (const auto& chunk : codecs) {
        ASSERT_EQ(std::count(chunk.begin(), chunk.end(), transform), 1);
    }

    ZL_ErrorCode code         = ZL_ErrorCode_no_error;
    const std::string decoded = testkit::decompressOnGpu(frame, size, code);
    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_EQ(decoded, bytesOf(values));
}

TEST(GpuDecompressEndToEndTest, DecodesNumericTokenizeInTwoChunks)
{
    expectTokenizeInTwoChunks(false);
}

TEST(GpuDecompressEndToEndTest, DecodesFixedTokenizeInTwoChunks)
{
    expectTokenizeInTwoChunks(true);
}

struct ParsedSingleChunkHeader {
    size_t chunkOffset         = 0;
    size_t chunkHeaderSize     = 0;
    size_t chunkSize           = 0;
    size_t totalTHSize         = 0;
    uint32_t formatVersion     = 0;
    bool hasCompressedChecksum = false;
    std::vector<DFH_NodeInfo> nodes;
};

void parseSingleChunkHeader(
        const std::string& frame,
        ParsedSingleChunkHeader& out)
{
    openzl::FrameInfo frameInfo{ std::string_view{ frame } };
    const ZL_Report hdrSizeRes = ZL_getHeaderSize(frame.data(), frame.size());
    ASSERT_FALSE(ZL_isError(hdrSizeRes));
    out.chunkOffset = ZL_validResult(hdrSizeRes);
    openzl::DCtx dctx;
    ASSERT_FALSE(ZL_isError(ZL_DCtx_setParameter(
            dctx.get(), ZL_DParam_enableCodecFusion, ZL_TernaryParam_disable)));
    ASSERT_FALSE(
            ZL_isError(DCTX_initFromFrameInfo(dctx.get(), frameInfo.get())));
    const auto chunkRes = DCTX_prepareFrameChunk(
            dctx.get(), frame.data(), frame.size(), out.chunkOffset);
    ASSERT_FALSE(ZL_RES_isError(chunkRes));
    const DCTX_FrameChunkInfo chunk = ZL_RES_value(chunkRes);
    const DFH_Struct* const header  = DCtx_getFrameHeader(dctx.get());
    ASSERT_NE(header, nullptr);
    out.chunkHeaderSize = chunk.chunkHeaderSize;
    out.chunkSize       = chunk.chunkSize;
    out.totalTHSize     = header->totalTHSize;
    out.formatVersion   = header->formatVersion;
    out.hasCompressedChecksum =
            FrameInfo_hasCompressedChecksum(header->frameinfo) != 0;
    const size_t n          = VECTOR_SIZE(header->nodes);
    const DFH_NodeInfo* ptr = VECTOR_DATA(header->nodes);
    out.nodes.assign(ptr, ptr + n);
}

void injectTokenizeCodecHeaderByte(
        const std::string& baseline,
        uint32_t expectedTrid,
        uint8_t headerByte,
        std::string& patched)
{
    ParsedSingleChunkHeader info;
    ASSERT_NO_FATAL_FAILURE(parseSingleChunkHeader(baseline, info));
    ASSERT_GE(info.formatVersion, static_cast<uint32_t>(ZL_CHUNK_VERSION_MIN));
    ASSERT_LT(info.nodes.size(), 127u);
    ASSERT_TRUE(info.hasCompressedChecksum);

    size_t tokIdx = info.nodes.size();
    for (size_t i = 0; i < info.nodes.size(); ++i) {
        ASSERT_EQ(info.nodes[i].trpid.trt, trt_standard);
        if (info.nodes[i].trpid.trid == expectedTrid) {
            ASSERT_EQ(info.nodes[i].trhSize, 0u);
            tokIdx = i;
        }
    }
    ASSERT_LT(tokIdx, info.nodes.size());

    const size_t baseCkPos        = info.chunkOffset + info.chunkSize - 4;
    const uint32_t baseStoredCk   = ZL_readCE32(baseline.data() + baseCkPos);
    const uint32_t baseComputedCk = static_cast<uint32_t>(XXH3_64bits(
            baseline.data() + info.chunkOffset, info.chunkSize - 4));
    ASSERT_EQ(baseStoredCk, baseComputedCk);

    // Locate the trhSizes bitmap inside the v21+ chunk header:
    //   1 byte nbDecoders varint + 1 byte nbStoredStreams varint
    // + ceil(nbNodes / 8) bytes trt bitpack
    // + ceil(nbNodes * tridBits / 8) bytes standard trID bitpack.
    const size_t trtBytes = (info.nodes.size() + 7) / 8;
    const size_t tridBits = static_cast<size_t>(
            ZL_StandardTransformID_numBits(info.formatVersion));
    const size_t tridBytes      = (info.nodes.size() * tridBits + 7) / 8;
    const size_t trhBitmapPos   = info.chunkOffset + 2 + trtBytes + tridBytes;
    const size_t trhBitmapBytes = (info.nodes.size() + 7) / 8;

    for (size_t i = 0; i < info.nodes.size(); ++i) {
        const bool bit = (static_cast<uint8_t>(baseline[trhBitmapPos + i / 8])
                          >> (i % 8))
                & 1u;
        ASSERT_EQ(bit, info.nodes[i].trhSize > 0);
    }

    size_t varintInsertPos = trhBitmapPos + trhBitmapBytes;
    size_t thInsertOffset  = 0;
    for (size_t j = 0; j < tokIdx; ++j) {
        if (info.nodes[j].trhSize > 0) {
            while ((static_cast<uint8_t>(baseline[varintInsertPos]) & 0x80u)
                   != 0) {
                ++varintInsertPos;
            }
            ++varintInsertPos;
            thInsertOffset += info.nodes[j].trhSize;
        }
    }

    const size_t thStreamPos = info.chunkOffset + info.chunkHeaderSize;
    patched                  = baseline;
    // Set bit tokIdx in trhSizes bitmap and insert varint 0x00 (size 0+1 = 1).
    patched[trhBitmapPos + tokIdx / 8] = static_cast<char>(
            static_cast<uint8_t>(patched[trhBitmapPos + tokIdx / 8])
            | static_cast<uint8_t>(1u << (tokIdx % 8)));
    patched.insert(varintInsertPos, 1, static_cast<char>(0x00));
    // Insert the 1-byte codec header payload into thstream (shifted by +1).
    patched.insert(
            thStreamPos + 1 + thInsertOffset, 1, static_cast<char>(headerByte));

    // Recompute the chunk's XXH3 compressed checksum (chunk grew by 2 bytes).
    const size_t newChunkSize = info.chunkSize + 2;
    const size_t newCkPos     = info.chunkOffset + newChunkSize - 4;
    const uint32_t newCk      = static_cast<uint32_t>(
            XXH3_64bits(patched.data() + info.chunkOffset, newChunkSize - 4));
    ZL_writeCE32(&patched[newCkPos], newCk);

    ParsedSingleChunkHeader check;
    ASSERT_NO_FATAL_FAILURE(parseSingleChunkHeader(patched, check));
    ASSERT_EQ(check.totalTHSize, info.totalTHSize + 1);
    ASSERT_EQ(check.nodes[tokIdx].trpid.trid, expectedTrid);
    ASSERT_EQ(check.nodes[tokIdx].trhSize, 1u);
    ASSERT_EQ(
            static_cast<uint8_t>(
                    patched[check.chunkOffset + check.chunkHeaderSize
                            + check.nodes[tokIdx].trhStart]),
            headerByte);
}

TEST(GpuDecompressEndToEndTest, DecodesTokenizeFramesWithNonEmptyCodecHeader)
{
    // Protects CPU/GPU parity when a checksum-valid tokenize_numeric or
    // tokenize_fixed node carries a non-empty codec header, which core's
    // DI_tokenize ignores. Fails if the GPU planner reports corruption, if
    // binding rejects the run to CPU fallback, or if GPU output differs from
    // CPU ZL_DCtx_decompress.
    std::vector<uint32_t> values;
    values.reserve(32);
    for (size_t i = 0; i < 8; ++i) {
        values.push_back(10u);
        values.push_back(20u);
        values.push_back(10u);
        values.push_back(30u);
    }
    const size_t size = values.size() * sizeof(uint32_t);

    for (const bool fixed : { false, true }) {
        SCOPED_TRACE(fixed ? "tokenize_fixed" : "tokenize_numeric");
        Compressor compressor;
        compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
        compressor.setParameter(
                CParam::StoreOnExpansion, ZL_TernaryParam_disable);
        compressor.setParameter(
                CParam::CompressedChecksum, ZL_TernaryParam_enable);
        compressor.setParameter(
                CParam::ContentChecksum, ZL_TernaryParam_enable);
        const GraphID tokenize     = fixed
                    ? nodes::TokenizeStruct{}(
                          compressor, graphs::Store{}(), graphs::Store{}())
                    : nodes::TokenizeNumeric{}(
                          compressor, graphs::Store{}(), graphs::Store{}());
        const GraphID graph        = fixed
                       ? nodes::ConvertSerialToStruct{ sizeof(uint32_t) }(
                          compressor, tokenize)
                       : nodes::ConvertSerialToNumLE32{}(compressor, tokenize);
        const std::string baseline = testkit::makeFrameWithGraph(
                compressor, graph, Input::refSerial(values.data(), size));

        const uint32_t trid = fixed ? ZL_StandardTransformID_tokenize_fixed
                                    : ZL_StandardTransformID_tokenize_numeric;
        std::string patched;
        ASSERT_NO_FATAL_FAILURE(
                injectTokenizeCodecHeaderByte(baseline, trid, 0x42, patched));

        // Verify CPU core decodes the patched checksum-valid frame cleanly.
        std::string cpuDecoded(size, '\0');
        openzl::DCtx cpuDctx;
        const ZL_Report cpuResult = ZL_DCtx_decompress(
                cpuDctx.get(),
                cpuDecoded.data(),
                cpuDecoded.size(),
                patched.data(),
                patched.size());
        ASSERT_FALSE(ZL_isError(cpuResult))
                << ZL_ErrorCode_toString(ZL_errorCode(cpuResult));
        ASSERT_EQ(ZL_validResult(cpuResult), size);
        ASSERT_EQ(cpuDecoded, bytesOf(values));

        // GPU decode must plan, bind, and decode on GPU with no error or CPU
        // fallback.
        ZL_ErrorCode gpuCode = ZL_ErrorCode_no_error;
        const std::string gpuDecoded =
                testkit::decompressOnGpu(patched, size, gpuCode);
        ASSERT_EQ(gpuCode, ZL_ErrorCode_no_error)
                << ZL_ErrorCode_toString(gpuCode);
        EXPECT_EQ(gpuDecoded, cpuDecoded);
    }
}

TEST(GpuDecompressEndToEndTest, DecodesTransposeSplitInTwoChunks)
{
    for (int width : { 2, 4, 8, 17 }) {
        SCOPED_TRACE(width);
        const size_t recordBytes = static_cast<size_t>(width);
        const size_t shortBytes  = 17 * recordBytes;
        const size_t longBytes   = 8193 * recordBytes;
        std::string values(shortBytes + longBytes, '\0');
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = static_cast<char>((37 * i) ^ (i / 128));
        }

        Compressor compressor;
        compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
        const GraphID transpose = testkit::transposeSplit(
                compressor,
                std::vector<GraphID>(recordBytes, graphs::Store{}()));
        const GraphID graph =
                nodes::ConvertSerialToStruct(width)(compressor, transpose);
        const auto frame = testkit::makeMultiChunkFrame(
                compressor,
                { { shortBytes, graph }, { longBytes, graph } },
                Input::refSerial(values));

        const auto codecs = testkit::standardCodecsPerChunk(frame);
        ASSERT_EQ(codecs.size(), 2u);
        for (const auto& chunk : codecs) {
            ASSERT_EQ(
                    std::count(
                            chunk.begin(),
                            chunk.end(),
                            ZL_StandardTransformID_transpose_split),
                    1);
        }

        const auto cpuDecoded = openzl::DCtx{}.decompressSerial(frame);
        ASSERT_EQ(cpuDecoded, values);
        ZL_ErrorCode code = ZL_ErrorCode_no_error;
        auto decoded = testkit::decompressOnGpu(frame, cpuDecoded.size(), code);
        EXPECT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
        if (code == ZL_ErrorCode_no_error) {
            EXPECT_EQ(decoded, cpuDecoded);
        }
        decoded = testkit::decompressHostFrameOnGpu(
                frame, cpuDecoded.size(), code);
        EXPECT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
        if (code == ZL_ErrorCode_no_error) {
            EXPECT_EQ(decoded, cpuDecoded);
        }
    }
}

TEST(GpuDecompressEndToEndTest, RejectsANumericOutput)
{
    // The output buffer has no type, so GPU decoding does not support a typed
    // output yet. This fails if either entry point decodes the frame, or if
    // the error is not the library limitation that tells the caller to decode
    // on the CPU.
    std::vector<uint32_t> values(20000);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<uint32_t>(i * 3);
    }
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const std::string frame = testkit::makeFrameWithGraph(
            compressor,
            graphs::Store{}(),
            Input::refNumeric<uint32_t>(values.data(), values.size()));
    const size_t size       = values.size() * sizeof(uint32_t);
    ZL_ErrorCode deviceCode = ZL_ErrorCode_no_error;
    ZL_ErrorCode hostCode   = ZL_ErrorCode_no_error;

    (void)testkit::decompressOnGpu(frame, size, deviceCode);
    (void)testkit::decompressHostFrameOnGpu(frame, size, hostCode);

    EXPECT_EQ(deviceCode, ZL_ErrorCode_temporaryLibraryLimitation)
            << ZL_ErrorCode_toString(deviceCode);
    EXPECT_EQ(hostCode, ZL_ErrorCode_temporaryLibraryLimitation)
            << ZL_ErrorCode_toString(hostCode);
}

TEST(GpuDecompressEndToEndTest, DecodesAZstdFrame)
{
    const std::string values = test::makeCompressibleBytes(1 << 20, 21);
    ZL_ErrorCode code        = ZL_ErrorCode_no_error;

    const std::string decoded = testkit::decompressOnGpu(
            test::makeZstdFrame(values), values.size(), code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_EQ(decoded, values);
}

TEST(GpuDecompressEndToEndTest, DecodesZstdChunksInOneBatch)
{
    // Each chunk has its own zstd frame.
    const std::string values = test::makeCompressibleBytes(600000, 22);
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID zstd      = graphs::Zstd{ 3 }(compressor);
    const std::string frame = testkit::makeMultiChunkFrame(
            compressor,
            {
                    testkit::ChunkSpec{ 200000, zstd },
                    testkit::ChunkSpec{ 400000, zstd },
            },
            Input::refSerial(values.data(), values.size()));
    ZL_ErrorCode code = ZL_ErrorCode_no_error;

    const std::string decoded =
            testkit::decompressOnGpu(frame, values.size(), code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_EQ(decoded, values);
}

TEST(GpuDecompressEndToEndTest, DecodesBf16FloatDeconstructBehindZstd)
{
    // zstd decodes both float_deconstruct streams into the workspace, then
    // float_deconstruct reads them.
    const std::vector<uint16_t> values = test::makeBf16Values(300001, 23);
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID zstd  = graphs::Zstd{ 3 }(compressor);
    const GraphID graph = nodes::ConvertSerialToNumLE16{}(
            compressor,
            compressor.buildStaticGraph(
                    nodes::BFloat16Deconstruct::node, { zstd, zstd }));
    const std::string frame = testkit::makeFrameWithGraph(
            compressor,
            graph,
            Input::refSerial(values.data(), values.size() * sizeof(uint16_t)));
    ZL_ErrorCode code = ZL_ErrorCode_no_error;

    const std::string decoded = testkit::decompressOnGpu(
            frame, values.size() * sizeof(uint16_t), code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_EQ(decoded, bytesOf(values));
}

TEST(GpuDecompressEndToEndTest, DecodesHostFramesLikeDeviceFrames)
{
    // Planning reads the frame, chunk, and transform headers from the host
    // frame, and zstd's planning bytes.
    const std::vector<uint16_t> values = test::makeBf16Values(300000, 23);
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID bf16 = nodes::ConvertSerialToNumLE16{}(
            compressor,
            compressor.buildStaticGraph(
                    nodes::BFloat16Deconstruct::node,
                    { graphs::Store{}(), graphs::Store{}() }));
    const Input input =
            Input::refSerial(values.data(), values.size() * sizeof(uint16_t));
    const std::string bytes = test::makeCompressibleBytes(600000, 23);
    const GraphID zstd      = graphs::Zstd{ 3 }(compressor);
    const std::vector<std::string> frames{
        testkit::makeMultiChunkFrame(
                compressor,
                {
                        testkit::ChunkSpec{ 100000 * sizeof(uint16_t), bf16 },
                        testkit::ChunkSpec{ 200000 * sizeof(uint16_t), bf16 },
                },
                input),
        testkit::makeFrameWithGraph(compressor, graphs::Store{}(), input),
        testkit::makeMultiChunkFrame(
                compressor,
                {
                        testkit::ChunkSpec{ 200000, zstd },
                        testkit::ChunkSpec{ 400000, zstd },
                },
                Input::refSerial(bytes.data(), bytes.size())),
    };
    const size_t valuesSize = values.size() * sizeof(uint16_t);
    const size_t sizes[]    = { valuesSize, valuesSize, bytes.size() };
    for (size_t i = 0; i < frames.size(); ++i) {
        ZL_ErrorCode deviceCode = ZL_ErrorCode_no_error;
        ZL_ErrorCode hostCode   = ZL_ErrorCode_no_error;

        const std::string fromDevice =
                testkit::decompressOnGpu(frames[i], sizes[i], deviceCode);
        const std::string fromHost = testkit::decompressHostFrameOnGpu(
                frames[i], sizes[i], hostCode);

        ASSERT_EQ(hostCode, ZL_ErrorCode_no_error)
                << "frame " << i << ": " << ZL_ErrorCode_toString(hostCode);
        ASSERT_EQ(deviceCode, ZL_ErrorCode_no_error) << "frame " << i;
        EXPECT_EQ(fromHost, fromDevice) << "frame " << i;
    }
}

TEST(GpuDecompressEndToEndTest, FramesRejectAFrameWithoutACopy)
{
    // A frame with neither copy must fail before planning or device work.
    // This fails if the call accepts the frame, or if it writes the status
    // array or the word before it finds the error.
    const DevicePtr<std::byte> dst_d = deviceAlloc<std::byte>(16);
    void* const dsts_d[]             = { dst_d.get() };
    const size_t capacity            = 16;
    const ZL_GPU_Frame frame{ .src_d   = nullptr,
                              .src_h   = nullptr,
                              .srcSize = 16 };
    const DevicePtr<uint64_t> failure_d  = deviceAlloc<uint64_t>(1);
    const DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(1);
    ZL_GPU_DecodeStatus status{ .failure_d       = failure_d.get(),
                                .frameStatuses_d = statuses_d.get() };
    const CudaStream stream;
    ZL_CUDA_CHECK(cudaMemsetAsync(
            failure_d.get(), 0, sizeof(uint64_t), stream.get()));
    ZL_CUDA_CHECK(cudaMemsetAsync(
            statuses_d.get(), 0xff, sizeof(uint32_t), stream.get()));

    const ZL_Report result = ZL_CUDA_decompress(
            dsts_d, &capacity, nullptr, &frame, 1, &status, stream.get());

    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
    uint64_t word        = 1;
    uint32_t frameStatus = 0;
    ZL_CUDA_CHECK(cudaMemcpy(
            &word, failure_d.get(), sizeof(word), cudaMemcpyDeviceToHost));
    ZL_CUDA_CHECK(cudaMemcpy(
            &frameStatus,
            statuses_d.get(),
            sizeof(frameStatus),
            cudaMemcpyDeviceToHost));
    EXPECT_EQ(word, 0u);
    EXPECT_EQ(frameStatus, 0xffffffffu);
}

TEST(GpuDecompressEndToEndTest, DecodesTwoFramesWithOneDCtx)
{
    // One context decodes two frames on a device from
    // ZL_GPU_Device_createCuda. This fails if the first decode leaves state in
    // the context that breaks the second.
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const auto pattern = [](size_t size, size_t multiplier) {
        std::string bytes(size, '\0');
        for (size_t i = 0; i < size; ++i) {
            bytes[i] = static_cast<char>(i * multiplier);
        }
        return bytes;
    };
    const std::vector<std::string> inputs{ pattern(70000, 7),
                                           pattern(30000, 5) };
    const CudaStream stream;
    int ordinal = 0;
    ZL_CUDA_CHECK(cudaGetDevice(&ordinal));
    ZL_GPU_Device* device = nullptr;
    ASSERT_FALSE(ZL_isError(ZL_GPU_Device_createCuda(&device, ordinal)));
    ASSERT_NE(device, nullptr);
    ZL_GPU_DCtx* const dctx = ZL_GPU_DCtx_create();
    ASSERT_NE(dctx, nullptr);
    ASSERT_FALSE(ZL_isError(ZL_GPU_DCtx_refDevice(dctx, device)));

    for (const std::string& input : inputs) {
        const std::string frame = testkit::makeFrameWithGraph(
                compressor,
                graphs::Store{}(),
                Input::refSerial(input.data(), input.size()));
        ZL_ErrorCode code = ZL_ErrorCode_no_error;

        const std::string decoded = testkit::decompressOnGpuWithDCtx(
                dctx, stream.get(), frame, input.size(), code);

        ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
        EXPECT_EQ(decoded, input);
    }
    ZL_GPU_DCtx_free(dctx);
    ZL_GPU_Device_free(device);
}

/// A stored frame of @p input, as host bytes.
std::string storedFrameOf(
        const std::string& input,
        int formatVersion = ZL_MAX_FORMAT_VERSION)
{
    Compressor compressor;
    return testkit::makeFrameWithGraph(
            compressor,
            graphs::Store{}(),
            Input::refSerial(input.data(), input.size()),
            formatVersion);
}

/// The @p size bytes at @p src_d, after the caller checks stream completion.
std::string deviceBytes(const void* src_d, size_t size)
{
    std::string bytes(size, '\0');
    ZL_CUDA_CHECK(
            cudaMemcpy(bytes.data(), src_d, size, cudaMemcpyDeviceToHost));
    return bytes;
}

template <typename T>
T deviceValue(const T* src_d)
{
    T value{};
    ZL_CUDA_CHECK(
            cudaMemcpy(&value, src_d, sizeof(value), cudaMemcpyDeviceToHost));
    return value;
}

/// @p size bytes in a pattern that varies with @p seed and the byte offset.
std::string patternBytes(size_t size, size_t seed)
{
    std::string bytes(size, '\0');
    for (size_t i = 0; i < size; ++i) {
        bytes[i] = static_cast<char>((i * 7 + seed) % 251);
    }
    return bytes;
}

TEST(GpuDecompressEndToEndTest, DecodeLeavesTheFailureWordAsTheCallerSetIt)
{
    // The bf16 frame runs a decode kernel. Only a kernel that finds bad data,
    // or planning that finds a broken frame, sets the word, the decoder never
    // clears it, and no kernel reads it, so
    // several calls can share one word. This fails if a decode of good data
    // sets the word, if the decoder clears a word that holds an earlier
    // failure, or if a set word stops the decode.
    const std::vector<uint16_t> values = test::makeBf16Values(5000, 3);
    const std::string input            = bytesOf(values);
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID bf16 = compressor.buildStaticGraph(
            nodes::BFloat16Deconstruct::node,
            { graphs::Store{}(), graphs::Store{}() });
    const std::string frame = testkit::makeFrameWithGraph(
            compressor,
            nodes::ConvertSerialToNumLE16{}(compressor, bf16),
            Input::refSerial(input.data(), input.size()));
    const ZL_GPU_Frame source{ .src_d   = nullptr,
                               .src_h   = frame.data(),
                               .srcSize = frame.size() };
    const DevicePtr<std::byte> dst_d    = deviceAlloc<std::byte>(input.size());
    void* const dsts_d[]                = { dst_d.get() };
    const size_t capacity               = input.size();
    const DevicePtr<uint64_t> failure_d = deviceAlloc<uint64_t>(1);
    const CudaStream stream;
    const uint64_t earlierFailure =
            (uint64_t{ ZL_ErrorCode_corruption } << 32) | 5;

    for (const uint64_t before : { uint64_t{ 0 }, earlierFailure }) {
        ZL_CUDA_CHECK(
                cudaMemsetAsync(dst_d.get(), 0, input.size(), stream.get()));
        ZL_CUDA_CHECK(cudaMemcpyAsync(
                failure_d.get(),
                &before,
                sizeof(before),
                cudaMemcpyHostToDevice,
                stream.get()));
        const DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(1);
        ZL_GPU_DecodeStatus status{ .failure_d       = failure_d.get(),
                                    .frameStatuses_d = statuses_d.get() };
        const ZL_Report result = ZL_CUDA_decompress(
                dsts_d, &capacity, nullptr, &source, 1, &status, stream.get());
        ASSERT_FALSE(ZL_isError(result))
                << ZL_ErrorCode_toString(ZL_errorCode(result));
        uint64_t after = 0;
        ZL_CUDA_CHECK(cudaMemcpyAsync(
                &after,
                failure_d.get(),
                sizeof(after),
                cudaMemcpyDeviceToHost,
                stream.get()));
        ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));

        EXPECT_EQ(after, before);
        EXPECT_EQ(deviceBytes(dst_d.get(), input.size()), input);
    }
}

TEST(GpuDecompressEndToEndTest, OneCallAcceptsTheNullStream)
{
    // A null stream selects CUDA's default stream. This fails if that path
    // rejects the submission or does not copy the stored output.
    const std::string input = patternBytes(3000, 1);
    const std::string frame = storedFrameOf(input);
    const ZL_GPU_Frame source{ .src_d   = nullptr,
                               .src_h   = frame.data(),
                               .srcSize = frame.size() };
    const DevicePtr<std::byte> dst_d    = deviceAlloc<std::byte>(input.size());
    void* const dst                     = dst_d.get();
    const size_t capacity               = input.size();
    const DevicePtr<uint64_t> failure_d = deviceAlloc<uint64_t>(1);
    ZL_CUDA_CHECK(
            cudaMemsetAsync(failure_d.get(), 0, sizeof(uint64_t), nullptr));
    const DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(1);
    ZL_GPU_DecodeStatus status{ .failure_d       = failure_d.get(),
                                .frameStatuses_d = statuses_d.get() };

    const ZL_Report result = ZL_CUDA_decompress(
            &dst, &capacity, nullptr, &source, 1, &status, nullptr);
    ZL_CUDA_CHECK(cudaStreamSynchronize(nullptr));

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), 1u);
    ASSERT_EQ(deviceValue(failure_d.get()), 0u);
    EXPECT_EQ(deviceBytes(dst_d.get(), input.size()), input);
}

__global__ void spinForNanoseconds(unsigned long long duration)
{
    unsigned long long start = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    unsigned long long now = start;
    while (now - start < duration) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    }
}

/// Enqueues on @p stream a kernel that takes every thread slot of every SM of
/// the current device for about @p milliseconds.
void occupyEverySm(cudaStream_t stream, unsigned long long milliseconds)
{
    constexpr int kThreads = 256;
    int device             = 0;
    int sms                = 0;
    int threadsPerSm       = 0;
    ZL_CUDA_CHECK(cudaGetDevice(&device));
    ZL_CUDA_CHECK(cudaDeviceGetAttribute(
            &sms, cudaDevAttrMultiProcessorCount, device));
    ZL_CUDA_CHECK(cudaDeviceGetAttribute(
            &threadsPerSm, cudaDevAttrMaxThreadsPerMultiProcessor, device));
    const int blocks = sms * (threadsPerSm / kThreads);
    spinForNanoseconds<<<blocks, kThreads, 0, stream>>>(
            milliseconds * 1000 * 1000);
    ZL_CUDA_CHECK(cudaGetLastError());
}

TEST(GpuDecompressEndToEndTest, RepeatedOneCallsReturnBeforeTheirFreesRun)
{
    // Each ZL_CUDA_decompress call creates and destroys its own device, and
    // returns before the GPU runs the call's cudaFreeAsync. A kernel on
    // another stream fills every SM, so each decode and its free are still
    // queued when the call returns. If the backend destroys a memory pool
    // while a free from that pool is still queued, an affected driver (seen
    // with 580.126.09) crashes in a later cudaMemPoolDestroy.
    constexpr int kCalls               = 6;
    const std::vector<uint16_t> values = test::makeBf16Values(5000, 3);
    const std::string input            = bytesOf(values);
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID bf16 = compressor.buildStaticGraph(
            nodes::BFloat16Deconstruct::node,
            { graphs::Store{}(), graphs::Store{}() });
    const std::string frame = testkit::makeFrameWithGraph(
            compressor,
            nodes::ConvertSerialToNumLE16{}(compressor, bf16),
            Input::refSerial(input.data(), input.size()));
    const ZL_GPU_Frame source{ .src_d   = nullptr,
                               .src_h   = frame.data(),
                               .srcSize = frame.size() };
    const DevicePtr<std::byte> dst_d = deviceAlloc<std::byte>(input.size());
    void* const dsts_d[]             = { dst_d.get() };
    const size_t capacity            = input.size();
    const CudaStream stream;
    const CudaStream busy;
    const DevicePtr<uint64_t> failure_d  = deviceAlloc<uint64_t>(1);
    const DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(1);
    ZL_CUDA_CHECK(cudaMemsetAsync(
            failure_d.get(), 0, sizeof(uint64_t), stream.get()));
    ZL_GPU_DecodeStatus status{ .failure_d       = failure_d.get(),
                                .frameStatuses_d = statuses_d.get() };
    // With lazy module loading, the first decode loads its kernel, and that
    // load waits for the GPU. So that decode runs before any busy kernel.
    ASSERT_FALSE(ZL_isError(ZL_CUDA_decompress(
            dsts_d, &capacity, nullptr, &source, 1, &status, stream.get())));
    int queuedAtReturn = 0;

    for (int call = 0; call < kCalls; ++call) {
        occupyEverySm(busy.get(), 5);
        ZL_CUDA_CHECK(
                cudaMemsetAsync(dst_d.get(), 0, input.size(), stream.get()));
        const ZL_Report result = ZL_CUDA_decompress(
                dsts_d, &capacity, nullptr, &source, 1, &status, stream.get());
        if (cudaStreamQuery(stream.get()) == cudaErrorNotReady) {
            ++queuedAtReturn;
        }

        ASSERT_FALSE(ZL_isError(result))
                << "call " << call << ": "
                << ZL_ErrorCode_toString(ZL_errorCode(result));
        EXPECT_EQ(deviceBytes(dst_d.get(), input.size()), input)
                << "call " << call;
    }

    // The crash needs a pool destruction after an earlier one with a queued
    // free, so at least two calls must return with their work queued.
    EXPECT_GE(queuedAtReturn, 2);
}

/**
 * Decodes the frame of @p frame_h, which has only a host copy, into @p dst_d,
 * which holds @p capacity bytes, with ZL_GPU_DCtx_decompress, @p status,
 * @p stream, and a new context on a device from ZL_GPU_Device_createCuda
 * that references @p memory.
 */
ZL_Report decodeHostFrameWithDCtx(
        const std::string_view frame_h,
        void* dst_d,
        size_t capacity,
        ZL_GPU_DecodeStatus& status,
        ZL_GPU_MemoryProvider* memory,
        cudaStream_t stream)
{
    const ZL_GPU_Frame source{ .src_d   = nullptr,
                               .src_h   = frame_h.data(),
                               .srcSize = frame_h.size() };
    int ordinal = 0;
    if (cudaGetDevice(&ordinal) != cudaSuccess) {
        ADD_FAILURE() << "Cannot query current CUDA device";
        return ZL_returnError(ZL_ErrorCode_GENERIC);
    }
    ZL_GPU_Device* rawDevice = nullptr;
    const ZL_Report created  = ZL_GPU_Device_createCuda(&rawDevice, ordinal);
    const std::unique_ptr<ZL_GPU_Device, decltype(&ZL_GPU_Device_free)> device{
        rawDevice, &ZL_GPU_Device_free
    };
    const std::unique_ptr<ZL_GPU_DCtx, decltype(&ZL_GPU_DCtx_free)> dctx{
        ZL_GPU_DCtx_create(), &ZL_GPU_DCtx_free
    };
    if (ZL_isError(created) || device == nullptr || dctx == nullptr) {
        ADD_FAILURE() << "Cannot create the device or the context";
        return ZL_returnError(ZL_ErrorCode_allocation);
    }
    const ZL_Report attached = ZL_GPU_DCtx_refDevice(dctx.get(), device.get());
    if (ZL_isError(attached)) {
        return attached;
    }
    ZL_GPU_DCtx_refMemoryProvider(dctx.get(), memory);
    return ZL_GPU_DCtx_decompress(
            dctx.get(),
            &dst_d,
            &capacity,
            nullptr,
            &source,
            1,
            &status,
            stream);
}

TEST(GpuDecompressEndToEndTest, PerCallProviderAcceptsTheNullStream)
{
    // This fails if an explicit per-call provider cannot allocate or release
    // workspace and frame storage on the default stream.
    const std::string input          = patternBytes(3000, 2);
    const std::string frame          = storedFrameOf(input);
    const DevicePtr<std::byte> dst_d = deviceAlloc<std::byte>(input.size());
    const std::unique_ptr<
            ZL_GPU_MemoryProvider,
            decltype(&ZL_GPU_MemoryProvider_free)>
            memory{ ZL_GPU_MemoryProvider_createPerCall(),
                    &ZL_GPU_MemoryProvider_free };
    ASSERT_NE(memory, nullptr);
    ZL_CUDA_CHECK(cudaMemsetAsync(dst_d.get(), 0, input.size(), nullptr));
    const DevicePtr<uint64_t> failure_d = deviceAlloc<uint64_t>(1);
    ZL_CUDA_CHECK(
            cudaMemsetAsync(failure_d.get(), 0, sizeof(uint64_t), nullptr));
    const DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(1);
    ZL_GPU_DecodeStatus status{ .failure_d       = failure_d.get(),
                                .frameStatuses_d = statuses_d.get() };

    const ZL_Report result = decodeHostFrameWithDCtx(
            frame, dst_d.get(), input.size(), status, memory.get(), nullptr);
    ZL_CUDA_CHECK(cudaStreamSynchronize(nullptr));

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), 1u);
    ASSERT_EQ(deviceValue(failure_d.get()), 0u);
    EXPECT_EQ(deviceBytes(dst_d.get(), input.size()), input);
}

/// Frames of four kinds, with different codecs and output sizes, and the
/// bytes that each one decodes to.
struct MixedFrames {
    std::vector<std::string> frames;
    std::vector<std::string> expected;
};

MixedFrames makeMixedFrames()
{
    MixedFrames mixed;
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    // bf16 float_deconstruct in two chunks, behind a conversion from serial.
    const std::vector<uint16_t> bf16 = test::makeBf16Values(150000, 11);
    const GraphID deconstruct        = nodes::ConvertSerialToNumLE16{}(
            compressor,
            compressor.buildStaticGraph(
                    nodes::BFloat16Deconstruct::node,
                    { graphs::Store{}(), graphs::Store{}() }));
    mixed.frames.push_back(
            testkit::makeMultiChunkFrame(
                    compressor,
                    {
                            testkit::ChunkSpec{ 50000 * sizeof(uint16_t),
                                                deconstruct },
                            testkit::ChunkSpec{ 100000 * sizeof(uint16_t),
                                                deconstruct },
                    },
                    Input::refSerial(
                            bf16.data(), bf16.size() * sizeof(uint16_t))));
    mixed.expected.emplace_back(
            reinterpret_cast<const char*>(bf16.data()),
            bf16.size() * sizeof(uint16_t));
    // zstd in two chunks, which needs planning bytes.
    const std::string bytes = test::makeCompressibleBytes(600000, 23);
    const GraphID zstd      = graphs::Zstd{ 3 }(compressor);
    mixed.frames.push_back(
            testkit::makeMultiChunkFrame(
                    compressor,
                    {
                            testkit::ChunkSpec{ 200000, zstd },
                            testkit::ChunkSpec{ 400000, zstd },
                    },
                    Input::refSerial(bytes.data(), bytes.size())));
    mixed.expected.push_back(bytes);
    // Stored 32-bit values in two chunks, which the executor copies.
    std::vector<uint32_t> ints(60000);
    for (size_t i = 0; i < ints.size(); ++i) {
        ints[i] = static_cast<uint32_t>(i * 2654435761u);
    }
    const GraphID storedInts =
            nodes::ConvertSerialToNumLE32{}(compressor, graphs::Store{}());
    mixed.frames.push_back(
            testkit::makeMultiChunkFrame(
                    compressor,
                    {
                            testkit::ChunkSpec{ 20000 * sizeof(uint32_t),
                                                storedInts },
                            testkit::ChunkSpec{ 40000 * sizeof(uint32_t),
                                                storedInts },
                    },
                    Input::refSerial(
                            ints.data(), ints.size() * sizeof(uint32_t))));
    mixed.expected.emplace_back(
            reinterpret_cast<const char*>(ints.data()),
            ints.size() * sizeof(uint32_t));
    // Stored bytes, which the executor copies.
    const std::string stored = patternBytes(70000, 29);
    mixed.frames.push_back(
            testkit::makeFrameWithGraph(
                    compressor,
                    graphs::Store{}(),
                    Input::refSerial(stored.data(), stored.size())));
    mixed.expected.push_back(stored);
    return mixed;
}

std::vector<size_t> sizesOf(const std::vector<std::string>& values)
{
    std::vector<size_t> sizes;
    for (const std::string& value : values) {
        sizes.push_back(value.size());
    }
    return sizes;
}

TEST(GpuDecompressEndToEndTest, DecodesSeveralFramesInOneCall)
{
    // The frames share one plan and one decode. This fails if a frame decodes
    // into another frame's buffer, or if the chunks of two frames mix.
    const MixedFrames mixed = makeMixedFrames();
    ZL_ErrorCode code       = ZL_ErrorCode_no_error;

    const std::vector<std::string> decoded = testkit::decompressFramesOnGpu(
            mixed.frames, sizesOf(mixed.expected), code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_TRUE(decoded == mixed.expected);
}

TEST(GpuDecompressEndToEndTest, DecodesOneFrameManyTimesInOneCall)
{
    // Twelve copies of one frame make one batch of 24 float_deconstruct runs.
    const MixedFrames mixed = makeMixedFrames();
    const std::vector<std::string> frames(12, mixed.frames.front());
    const std::vector<std::string> expected(12, mixed.expected.front());
    ZL_ErrorCode code = ZL_ErrorCode_no_error;

    const std::vector<std::string> decoded =
            testkit::decompressFramesOnGpu(frames, sizesOf(expected), code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_TRUE(decoded == expected);
}

TEST(GpuDecompressEndToEndTest, DecodesThePlanningTasksOfOneCallInMergedBatches)
{
    // 150 one-chunk frames make three planning tasks, whose float_deconstruct
    // batches run as one kernel call. This fails if a task's slices read from
    // another frame or write to another frame's output.
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID graph = nodes::ConvertSerialToNumLE16{}(
            compressor,
            compressor.buildStaticGraph(
                    nodes::BFloat16Deconstruct::node,
                    { graphs::Store{}(), graphs::Store{}() }));
    std::vector<std::string> frames;
    std::vector<std::string> expected;
    for (size_t f = 0; f < 150; ++f) {
        expected.push_back(bytesOf(
                test::makeBf16Values(2000 + f, static_cast<unsigned>(f))));
        frames.push_back(
                testkit::makeFrameWithGraph(
                        compressor,
                        graph,
                        Input::refSerial(
                                expected.back().data(),
                                expected.back().size())));
    }
    ZL_ErrorCode code = ZL_ErrorCode_no_error;

    const std::vector<std::string> decoded =
            testkit::decompressFramesOnGpu(frames, sizesOf(expected), code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_TRUE(decoded == expected);
}

TEST(GpuDecompressEndToEndTest, RejectsFramesAndDecodesTheOthers)
{
    // A mixed batch must publish every rejection reason at its original index
    // in the device array, clear stale device statuses for planned frames, and
    // leave rejected destinations untouched. The host array names only the
    // frames that need the CPU, and the word reports the first broken frame:
    // the one whose output does not fit its buffer. This fails if an array
    // misplaces or drops a reason, if the host array names a broken frame, if
    // the word misses the first broken frame, or if the result counts a
    // rejected frame.
    struct Case {
        std::string frame;
        size_t capacity;
        uint32_t status;
        /// The decoded bytes, or empty for a rejected frame.
        std::string expected;
    };
    const MixedFrames mixed = makeMixedFrames();
    std::string truncated   = storedFrameOf(patternBytes(500, 3));
    truncated.pop_back();
    // Standard LZ (ZL_NODE_LZ) has no GPU planner or kernel, and takes serial
    // input directly so it reaches codec planning rather than typed-output
    // rejection.
    const std::string lzInput = patternBytes(40000, 12);
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID lz = compressor.buildStaticGraph(
            nodes::Lz::node,
            { graphs::Store{}(),
              graphs::Store{}(),
              graphs::Store{}(),
              graphs::Store{}() });
    const std::string noKernel = testkit::makeFrameWithGraph(
            compressor, lz, Input::refSerial(lzInput.data(), lzInput.size()));
    const std::vector<Case> cases{
        { mixed.frames[0], mixed.expected[0].size(), 0, mixed.expected[0] },
        { storedFrameOf(patternBytes(800, 5), ZL_CHUNK_VERSION_MIN - 1),
          800,
          ZL_ErrorCode_formatVersion_unsupported,
          {} },
        { mixed.frames[1], mixed.expected[1].size(), 0, mixed.expected[1] },
        { storedFrameOf(patternBytes(600, 7)),
          599,
          ZL_ErrorCode_dstCapacity_tooSmall,
          {} },
        { truncated, 500, ZL_ErrorCode_srcSize_tooSmall, {} },
        { noKernel,
          lzInput.size(),
          ZL_ErrorCode_temporaryLibraryLimitation,
          {} },
        { mixed.frames[2], mixed.expected[2].size(), 0, mixed.expected[2] },
    };
    const CudaStream stream;
    std::vector<ZL_GPU_Frame> sources;
    std::vector<size_t> capacities;
    std::vector<DevicePtr<std::byte>> dsts;
    std::vector<void*> dsts_d;
    for (const Case& c : cases) {
        sources.push_back(
                { .src_d   = nullptr,
                  .src_h   = c.frame.data(),
                  .srcSize = c.frame.size() });
        capacities.push_back(c.capacity);
        dsts.push_back(deviceAlloc<std::byte>(c.capacity));
        ZL_CUDA_CHECK(cudaMemsetAsync(
                dsts.back().get(), 0x5a, c.capacity, stream.get()));
        dsts_d.push_back(dsts.back().get());
    }
    std::vector<size_t> dstSizes(cases.size(), 7);
    std::vector<uint32_t> statuses_h(cases.size());
    std::vector<uint32_t> cpuFallback_h(cases.size(), 9);
    const size_t statusBytes             = cases.size() * sizeof(uint32_t);
    const DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(cases.size());
    const DevicePtr<uint64_t> failure_d  = deviceAlloc<uint64_t>(1);
    ZL_CUDA_CHECK(
            cudaMemsetAsync(statuses_d.get(), 0xff, statusBytes, stream.get()));
    ZL_CUDA_CHECK(cudaMemsetAsync(
            failure_d.get(), 0, sizeof(uint64_t), stream.get()));
    ZL_GPU_DecodeStatus status{ .failure_d       = failure_d.get(),
                                .frameStatuses_d = statuses_d.get(),
                                .cpuFallback_h   = cpuFallback_h.data() };

    const ZL_Report result = ZL_CUDA_decompress(
            dsts_d.data(),
            capacities.data(),
            dstSizes.data(),
            sources.data(),
            sources.size(),
            &status,
            stream.get());
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), 3u);
    const uint64_t word = deviceValue(failure_d.get());
    EXPECT_EQ(ZL_GPU_failureCode(word), ZL_ErrorCode_dstCapacity_tooSmall);
    EXPECT_EQ(ZL_GPU_failureFrameIndex(word), 3u);
    ZL_CUDA_CHECK(cudaMemcpy(
            statuses_h.data(),
            statuses_d.get(),
            statusBytes,
            cudaMemcpyDeviceToHost));
    for (size_t f = 0; f < cases.size(); ++f) {
        const Case& c = cases[f];
        EXPECT_EQ(statuses_h[f], c.status) << "frame " << f;
        const bool broken = c.status == ZL_ErrorCode_dstCapacity_tooSmall
                || c.status == ZL_ErrorCode_srcSize_tooSmall;
        EXPECT_EQ(cpuFallback_h[f], broken ? 0 : c.status) << "frame " << f;
        EXPECT_EQ(dstSizes[f], c.expected.size()) << "frame " << f;
        EXPECT_EQ(
                deviceBytes(dsts_d[f], c.capacity),
                c.status == 0 ? c.expected : std::string(c.capacity, '\x5a'))
                << "frame " << f;
    }
}

TEST(GpuDecompressEndToEndTest, ReportsEachChecksumThatAChangedChunkFails)
{
    // The frames of the cases have two chunks and one changed byte in the
    // second chunk. Two unchanged frames surround them: a stored frame of one
    // chunk first, and a bf16 frame of two chunks last. The
    // compressed check hashes the bytes that the decode reads, the caller's
    // device copy or the upload of a host copy, and the content check hashes
    // the decoded output. Each frame gets the code of the CPU decoder, which
    // also checks both checksums by default, the compressed one first, and a
    // frame without checksums decodes the changed bytes, as on the CPU. The
    // frames with only a device copy carry a jump table, and the checks read
    // the frame, not the table.
    std::string values(200000, '\0');
    std::mt19937 rng{ 5 };
    for (char& c : values) {
        c = static_cast<char>(rng());
    }
    std::string changedValues = values;
    changedValues[120000] ^= 1;
    const Input input = Input::refSerial(values.data(), values.size());
    struct Case {
        ZL_TernaryParam compressedChecksum;
        ZL_TernaryParam contentChecksum;
        uint32_t status;
    };
    const std::vector<Case> cases{
        { ZL_TernaryParam_enable,
          ZL_TernaryParam_enable,
          ZL_ErrorCode_compressedChecksumWrong },
        { ZL_TernaryParam_enable,
          ZL_TernaryParam_disable,
          ZL_ErrorCode_compressedChecksumWrong },
        { ZL_TernaryParam_disable,
          ZL_TernaryParam_enable,
          ZL_ErrorCode_contentChecksumWrong },
        { ZL_TernaryParam_disable, ZL_TernaryParam_disable, 0 },
    };
    std::vector<std::string> frames{ storedFrameOf(values) };
    std::vector<uint32_t> expected{ 0 };
    for (const Case& c : cases) {
        Compressor compressor;
        compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
        compressor.setParameter(
                CParam::CompressedChecksum, c.compressedChecksum);
        compressor.setParameter(CParam::ContentChecksum, c.contentChecksum);
        const GraphID store = graphs::Store{}();
        std::string frame   = testkit::makeMultiChunkFrame(
                compressor,
                { testkit::ChunkSpec{ 50000, store },
                    testkit::ChunkSpec{ 150000, store } },
                input);
        const size_t changed = frame.find(values.substr(120000, 64));
        ASSERT_NE(changed, std::string::npos);
        frame[changed] ^= 1;
        std::string cpuOutput(values.size(), '\0');
        ASSERT_EQ(
                static_cast<uint32_t>(ZL_errorCode(ZL_decompress(
                        cpuOutput.data(),
                        cpuOutput.size(),
                        frame.data(),
                        frame.size()))),
                c.status);
        frames.push_back(frame);
        expected.push_back(c.status);
    }
    // The output of this frame is a view of the bf16 decode's output, so its
    // bytes come from a kernel and a conversion, not from a stored stream.
    const std::vector<uint16_t> bf16 = test::makeBf16Values(100000, 13);
    const std::string bf16Bytes      = bytesOf(bf16);
    {
        Compressor compressor;
        compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
        const GraphID graph = nodes::ConvertSerialToNumLE16{}(
                compressor,
                compressor.buildStaticGraph(
                        nodes::BFloat16Deconstruct::node,
                        { graphs::Store{}(), graphs::Store{}() }));
        frames.push_back(
                testkit::makeMultiChunkFrame(
                        compressor,
                        { testkit::ChunkSpec{ 50000, graph },
                          testkit::ChunkSpec{ 150000, graph } },
                        Input::refSerial(bf16Bytes.data(), bf16Bytes.size())));
        expected.push_back(0);
    }

    for (const bool hostCopies : { false, true }) {
        const CudaStream stream;
        std::vector<DevicePtr<std::byte>> srcs;
        std::vector<DevicePtr<std::byte>> dsts;
        std::vector<ZL_GPU_Frame> sources;
        std::vector<void*> dsts_d;
        for (const std::string& frame : frames) {
            // A frame with only a device copy plans from its jump table, so
            // the device checks run on the jump-table path too.
            const std::string src =
                    hostCopies ? frame : testkit::withJumpTable(frame);
            srcs.push_back(deviceAlloc<std::byte>(src.size()));
            ZL_CUDA_CHECK(cudaMemcpy(
                    srcs.back().get(),
                    src.data(),
                    src.size(),
                    cudaMemcpyHostToDevice));
            sources.push_back(
                    { .src_d   = hostCopies ? nullptr : srcs.back().get(),
                      .src_h   = hostCopies ? frame.data() : nullptr,
                      .srcSize = src.size() });
            dsts.push_back(deviceAlloc<std::byte>(values.size()));
            dsts_d.push_back(dsts.back().get());
        }
        const std::vector<size_t> capacities(frames.size(), values.size());
        const DevicePtr<uint32_t> statuses_d =
                deviceAlloc<uint32_t>(frames.size());
        const DevicePtr<uint64_t> failure_d = deviceAlloc<uint64_t>(1);
        ZL_CUDA_CHECK(cudaMemsetAsync(
                failure_d.get(), 0, sizeof(uint64_t), stream.get()));
        ZL_GPU_DecodeStatus status{ .failure_d       = failure_d.get(),
                                    .frameStatuses_d = statuses_d.get() };

        const ZL_Report result = ZL_CUDA_decompress(
                dsts_d.data(),
                capacities.data(),
                nullptr,
                sources.data(),
                sources.size(),
                &status,
                stream.get());
        ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));

        ASSERT_FALSE(ZL_isError(result))
                << ZL_ErrorCode_toString(ZL_errorCode(result));
        ASSERT_EQ(ZL_validResult(result), frames.size());
        std::vector<uint32_t> statuses(frames.size());
        ZL_CUDA_CHECK(cudaMemcpy(
                statuses.data(),
                statuses_d.get(),
                statuses.size() * sizeof(uint32_t),
                cudaMemcpyDeviceToHost));
        EXPECT_EQ(statuses, expected) << "host copies " << hostCopies;
        // The failure word reports the lowest failed frame index.
        const uint64_t word       = deviceValue(failure_d.get());
        const uint32_t firstFrame = ZL_GPU_failureFrameIndex(word);
        EXPECT_EQ(firstFrame, 1u) << "host copies " << hostCopies;
        EXPECT_EQ(
                ZL_GPU_failureCode(word), ZL_ErrorCode_compressedChecksumWrong);
        EXPECT_EQ(deviceBytes(dsts_d[0], values.size()), values);
        EXPECT_EQ(deviceBytes(dsts_d[4], values.size()), changedValues);
        EXPECT_EQ(deviceBytes(dsts_d[5], values.size()), bf16Bytes);
    }
}

TEST(GpuDecompressEndToEndTest, FollowsTheChecksumParametersOfItsContext)
{
    // One changed byte fails both checksums of the frame. Each call gets the
    // result of a CPU decoder with the same parameters, and, as in core, a
    // call that succeeds resets the parameters unless they are sticky.
    std::string values(70000, '\0');
    std::mt19937 rng{ 9 };
    for (char& c : values) {
        c = static_cast<char>(rng());
    }
    std::string frame      = storedFrameOf(values);
    const size_t inPayload = frame.find(values.substr(30000, 64));
    ASSERT_NE(inPayload, std::string::npos);
    frame[inPayload] ^= 1;
    struct Step {
        /// The parameters that the step sets on the GPU context.
        std::vector<std::pair<ZL_DParam, int>> set;
        /// The checksum parameters in effect for the step's call.
        int compressed;
        int content;
    };
    const std::vector<Step> steps{
        { { { ZL_DParam_checkCompressedChecksum, ZL_TernaryParam_disable },
            { ZL_DParam_checkContentChecksum, ZL_TernaryParam_disable } },
          ZL_TernaryParam_disable,
          ZL_TernaryParam_disable },
        { {}, 0, 0 },
        { { { ZL_DParam_stickyParameters, 1 },
            { ZL_DParam_checkCompressedChecksum, ZL_TernaryParam_disable } },
          ZL_TernaryParam_disable,
          0 },
        { {}, ZL_TernaryParam_disable, 0 },
    };
    const CudaStream stream;
    int ordinal = 0;
    ZL_CUDA_CHECK(cudaGetDevice(&ordinal));
    ZL_GPU_Device* rawDevice = nullptr;
    ASSERT_FALSE(ZL_isError(ZL_GPU_Device_createCuda(&rawDevice, ordinal)));
    const std::unique_ptr<ZL_GPU_Device, decltype(&ZL_GPU_Device_free)> device{
        rawDevice, &ZL_GPU_Device_free
    };
    ASSERT_NE(device, nullptr);
    const std::unique_ptr<ZL_GPU_DCtx, decltype(&ZL_GPU_DCtx_free)> dctx{
        ZL_GPU_DCtx_create(), &ZL_GPU_DCtx_free
    };
    ASSERT_NE(dctx, nullptr);
    ASSERT_FALSE(ZL_isError(ZL_GPU_DCtx_refDevice(dctx.get(), device.get())));

    for (size_t i = 0; i < steps.size(); ++i) {
        for (const auto& [param, value] : steps[i].set) {
            ASSERT_FALSE(ZL_isError(
                    ZL_GPU_DCtx_setParameter(dctx.get(), param, value)));
        }
        const std::unique_ptr<ZL_DCtx, decltype(&ZL_DCtx_free)> cpu{
            ZL_DCtx_create(), &ZL_DCtx_free
        };
        ASSERT_NE(cpu, nullptr);
        ASSERT_FALSE(ZL_isError(ZL_DCtx_setParameter(
                cpu.get(),
                ZL_DParam_checkCompressedChecksum,
                steps[i].compressed)));
        ASSERT_FALSE(ZL_isError(ZL_DCtx_setParameter(
                cpu.get(), ZL_DParam_checkContentChecksum, steps[i].content)));
        std::string cpuOutput(values.size(), '\0');
        const ZL_Report cpuResult = ZL_DCtx_decompress(
                cpu.get(),
                cpuOutput.data(),
                cpuOutput.size(),
                frame.data(),
                frame.size());
        ZL_ErrorCode code = ZL_ErrorCode_no_error;

        const std::string decoded = testkit::decompressOnGpuWithDCtx(
                dctx.get(), stream.get(), frame, values.size(), code);

        EXPECT_EQ(code, ZL_errorCode(cpuResult)) << "step " << i;
        if (!ZL_isError(cpuResult)) {
            EXPECT_EQ(decoded, cpuOutput) << "step " << i;
        }
    }
    EXPECT_EQ(
            ZL_GPU_DCtx_getParameter(
                    dctx.get(), ZL_DParam_checkCompressedChecksum),
            ZL_TernaryParam_disable);
}

TEST(GpuDecompressEndToEndTest,
     MatchesCpuAcrossAllChecksumFlagsAndParameterCombinations)
{
    // Protects full CPU parity across all 16 combinations of frame checksum
    // flags and context checksum parameters on empty (0-byte) frames and
    // multi-chunk frames with a 0-byte chunk next to a tiled (>64 KiB) chunk.
    // Fails if a 0-byte output dereferences null, if a checksum offset shifts
    // when one flag is off, or if any GPU status or decoded byte disagrees with
    // core's CPU decoder.
    const CudaStream stream;
    int ordinal = 0;
    ZL_CUDA_CHECK(cudaGetDevice(&ordinal));
    ZL_GPU_Device* rawDevice = nullptr;
    ASSERT_FALSE(ZL_isError(ZL_GPU_Device_createCuda(&rawDevice, ordinal)));
    const std::unique_ptr<ZL_GPU_Device, decltype(&ZL_GPU_Device_free)> device{
        rawDevice, &ZL_GPU_Device_free
    };
    ASSERT_NE(device, nullptr);
    const std::unique_ptr<ZL_GPU_DCtx, decltype(&ZL_GPU_DCtx_free)> gpuDctx{
        ZL_GPU_DCtx_create(), &ZL_GPU_DCtx_free
    };
    ASSERT_NE(gpuDctx, nullptr);
    ASSERT_FALSE(
            ZL_isError(ZL_GPU_DCtx_refDevice(gpuDctx.get(), device.get())));

    const std::unique_ptr<ZL_DCtx, decltype(&ZL_DCtx_free)> cpuDctx{
        ZL_DCtx_create(), &ZL_DCtx_free
    };
    ASSERT_NE(cpuDctx, nullptr);
    ASSERT_FALSE(ZL_isError(ZL_DCtx_setParameter(
            cpuDctx.get(), ZL_DParam_stickyParameters, 1)));
    ASSERT_FALSE(ZL_isError(ZL_GPU_DCtx_setParameter(
            gpuDctx.get(), ZL_DParam_stickyParameters, 1)));

    const auto compareWithCpu = [&](const std::string& frame,
                                    size_t dstCap,
                                    ZL_TernaryParam checkComp,
                                    ZL_TernaryParam checkCont,
                                    const std::string& label) {
        ASSERT_FALSE(ZL_isError(ZL_DCtx_setParameter(
                cpuDctx.get(), ZL_DParam_checkCompressedChecksum, checkComp)));
        ASSERT_FALSE(ZL_isError(ZL_DCtx_setParameter(
                cpuDctx.get(), ZL_DParam_checkContentChecksum, checkCont)));
        ASSERT_FALSE(ZL_isError(ZL_GPU_DCtx_setParameter(
                gpuDctx.get(), ZL_DParam_checkCompressedChecksum, checkComp)));
        ASSERT_FALSE(ZL_isError(ZL_GPU_DCtx_setParameter(
                gpuDctx.get(), ZL_DParam_checkContentChecksum, checkCont)));

        std::string cpuOut(dstCap, '\x5A');
        const ZL_Report cpuRes = ZL_DCtx_decompress(
                cpuDctx.get(),
                dstCap == 0 ? nullptr : cpuOut.data(),
                dstCap,
                frame.data(),
                frame.size());
        const ZL_ErrorCode cpuCode = ZL_isError(cpuRes) ? ZL_errorCode(cpuRes)
                                                        : ZL_ErrorCode_no_error;

        DevicePtr<std::byte> dst_d = dstCap == 0
                ? DevicePtr<std::byte>{}
                : deviceAlloc<std::byte>(dstCap);
        void* dstPtr               = dstCap == 0 ? nullptr : dst_d.get();
        const size_t cap           = dstCap;
        size_t outSize             = 999999;
        const ZL_GPU_Frame src{ .src_d   = nullptr,
                                .src_h   = frame.data(),
                                .srcSize = frame.size() };
        const DevicePtr<uint64_t> failure_d  = deviceAlloc<uint64_t>(1);
        const DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(1);
        ZL_CUDA_CHECK(cudaMemsetAsync(
                failure_d.get(), 0, sizeof(uint64_t), stream.get()));
        uint32_t cpuFallback = 0;
        ZL_GPU_DecodeStatus st{ .failure_d       = failure_d.get(),
                                .frameStatuses_d = statuses_d.get(),
                                .cpuFallback_h   = &cpuFallback };
        const ZL_Report gpuRes = ZL_GPU_DCtx_decompress(
                gpuDctx.get(),
                &dstPtr,
                &cap,
                &outSize,
                &src,
                1,
                &st,
                stream.get());
        ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        ASSERT_FALSE(ZL_isError(gpuRes)) << label;
        uint32_t gpuStatus = 0;
        ZL_CUDA_CHECK(cudaMemcpy(
                &gpuStatus, statuses_d.get(), 4, cudaMemcpyDeviceToHost));
        const uint64_t word = deviceValue(failure_d.get());
        EXPECT_EQ(cpuFallback, 0u) << label;
        EXPECT_EQ(gpuStatus, static_cast<uint32_t>(cpuCode)) << label;
        if (cpuCode == ZL_ErrorCode_no_error) {
            EXPECT_EQ(word, 0u) << label;
            EXPECT_EQ(outSize, ZL_validResult(cpuRes)) << label;
            if (outSize > 0) {
                EXPECT_EQ(
                        deviceBytes(dst_d.get(), outSize),
                        cpuOut.substr(0, outSize))
                        << label;
            }
        } else {
            EXPECT_EQ(ZL_GPU_failureCode(word), cpuCode) << label;
            EXPECT_EQ(ZL_GPU_failureFrameIndex(word), 0u) << label;
        }
    };

    for (const ZL_TernaryParam fComp :
         { ZL_TernaryParam_enable, ZL_TernaryParam_disable }) {
        for (const ZL_TernaryParam fCont :
             { ZL_TernaryParam_enable, ZL_TernaryParam_disable }) {
            Compressor c;
            c.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
            c.setParameter(CParam::CompressedChecksum, fComp);
            c.setParameter(CParam::ContentChecksum, fCont);
            const std::string emptyFrame = testkit::makeFrameWithGraph(
                    c, graphs::Store{}(), Input::refSerial(nullptr, 0));
            for (const ZL_TernaryParam dComp :
                 { ZL_TernaryParam_enable, ZL_TernaryParam_disable }) {
                for (const ZL_TernaryParam dCont :
                     { ZL_TernaryParam_enable, ZL_TernaryParam_disable }) {
                    compareWithCpu(emptyFrame, 0, dComp, dCont, "empty intact");
                    if (fComp == ZL_TernaryParam_enable) {
                        std::string badComp = emptyFrame;
                        badComp[badComp.size() - 2] ^= 1;
                        compareWithCpu(
                                badComp, 0, dComp, dCont, "empty badComp");
                    }
                    if (fCont == ZL_TernaryParam_enable) {
                        std::string badCont = emptyFrame;
                        const size_t pos    = badCont.size() - 2
                                - (fComp == ZL_TernaryParam_enable ? 4 : 0);
                        badCont[pos] ^= 1;
                        compareWithCpu(
                                badCont, 0, dComp, dCont, "empty badCont");
                    }
                }
            }
        }
    }

    const std::string data = patternBytes(80000, 17);
    for (const bool zeroFirst : { true, false }) {
        for (const ZL_TernaryParam fComp :
             { ZL_TernaryParam_enable, ZL_TernaryParam_disable }) {
            for (const ZL_TernaryParam fCont :
                 { ZL_TernaryParam_enable, ZL_TernaryParam_disable }) {
                Compressor c;
                c.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
                c.setParameter(CParam::CompressedChecksum, fComp);
                c.setParameter(CParam::ContentChecksum, fCont);
                const GraphID store     = graphs::Store{}();
                const std::string frame = zeroFirst
                        ? testkit::makeMultiChunkFrame(
                                  c,
                                  { testkit::ChunkSpec{ 0, store },
                                    testkit::ChunkSpec{ 80000, store } },
                                  Input::refSerial(data.data(), data.size()))
                        : testkit::makeMultiChunkFrame(
                                  c,
                                  { testkit::ChunkSpec{ 80000, store },
                                    testkit::ChunkSpec{ 0, store } },
                                  Input::refSerial(data.data(), data.size()));
                const size_t payloadPos = frame.find(data.substr(1000, 64));
                ASSERT_NE(payloadPos, std::string::npos);
                std::string badPayload = frame;
                badPayload[payloadPos] ^= 0x40;
                // Also corrupt the 0-byte chunk's trailing checksum byte when
                // the 0-byte chunk is second (just before the frame end byte).
                std::string badZeroChunk = frame;
                const bool testZeroChunk = !zeroFirst
                        && (fComp == ZL_TernaryParam_enable
                            || fCont == ZL_TernaryParam_enable);
                if (testZeroChunk) {
                    badZeroChunk[badZeroChunk.size() - 2] ^= 0x01;
                }
                for (const ZL_TernaryParam dComp :
                     { ZL_TernaryParam_enable, ZL_TernaryParam_disable }) {
                    for (const ZL_TernaryParam dCont :
                         { ZL_TernaryParam_enable, ZL_TernaryParam_disable }) {
                        compareWithCpu(
                                frame, 80000, dComp, dCont, "zeroChunk intact");
                        compareWithCpu(
                                badPayload,
                                80000,
                                dComp,
                                dCont,
                                "zeroChunk badPayload");
                        if (testZeroChunk) {
                            compareWithCpu(
                                    badZeroChunk,
                                    80000,
                                    dComp,
                                    dCont,
                                    "zeroChunk badZeroChunk");
                        }
                    }
                }
            }
        }
    }
}

TEST(GpuDecompressEndToEndTest,
     ResetsNonStickyParametersOnPlanningFailureAndKeepsThemOnCallError)
{
    // Protects the non-sticky parameter reset contract on
    // ZL_GPU_DCtx_decompress: a call error inside DCtx::decompress keeps
    // parameters, while a call that returns success resets them even when every
    // frame fails planning. Fails if a call error clears parameters or a
    // planning-only failure leaks parameters into the next call.
    const CudaStream stream;
    int ordinal = 0;
    ZL_CUDA_CHECK(cudaGetDevice(&ordinal));
    ZL_GPU_Device* rawDevice = nullptr;
    ASSERT_FALSE(ZL_isError(ZL_GPU_Device_createCuda(&rawDevice, ordinal)));
    const std::unique_ptr<ZL_GPU_Device, decltype(&ZL_GPU_Device_free)> device{
        rawDevice, &ZL_GPU_Device_free
    };
    ASSERT_NE(device, nullptr);
    const std::unique_ptr<ZL_GPU_DCtx, decltype(&ZL_GPU_DCtx_free)> dctx{
        ZL_GPU_DCtx_create(), &ZL_GPU_DCtx_free
    };
    ASSERT_NE(dctx, nullptr);
    ASSERT_FALSE(ZL_isError(ZL_GPU_DCtx_refDevice(dctx.get(), device.get())));

    ASSERT_FALSE(ZL_isError(ZL_GPU_DCtx_setParameter(
            dctx.get(),
            ZL_DParam_checkCompressedChecksum,
            ZL_TernaryParam_disable)));

    const DevicePtr<uint64_t> failure_d  = deviceAlloc<uint64_t>(1);
    const DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(1);
    ZL_CUDA_CHECK(cudaMemsetAsync(
            failure_d.get(), 0, sizeof(uint64_t), stream.get()));
    ZL_GPU_DecodeStatus status{ .failure_d       = failure_d.get(),
                                .frameStatuses_d = statuses_d.get() };

    // Call error inside DCtx::decompress (nonempty destination capacity with a
    // null destination pointer fails in checkOutputBuffers) must keep the
    // non-sticky parameter.
    const std::string validFrame = storedFrameOf(patternBytes(32, 3));
    const ZL_GPU_Frame validSrc{ .src_d   = nullptr,
                                 .src_h   = validFrame.data(),
                                 .srcSize = validFrame.size() };
    void* nullDst           = nullptr;
    const size_t nonZeroCap = 32;
    EXPECT_EQ(
            ZL_errorCode(ZL_GPU_DCtx_decompress(
                    dctx.get(),
                    &nullDst,
                    &nonZeroCap,
                    nullptr,
                    &validSrc,
                    1,
                    &status,
                    stream.get())),
            ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(
            ZL_GPU_DCtx_getParameter(
                    dctx.get(), ZL_DParam_checkCompressedChecksum),
            ZL_TernaryParam_disable);

    const std::string badFrame = "not a frame";
    const ZL_GPU_Frame frame{ .src_d   = nullptr,
                              .src_h   = badFrame.data(),
                              .srcSize = badFrame.size() };
    void* dst        = nullptr;
    const size_t cap = 0;

    // Planning rejection (numPlanned == 0, returns success) must reset it.
    const ZL_Report res = ZL_GPU_DCtx_decompress(
            dctx.get(), &dst, &cap, nullptr, &frame, 1, &status, stream.get());
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    ASSERT_FALSE(ZL_isError(res));
    EXPECT_EQ(ZL_validResult(res), 0u);
    EXPECT_EQ(
            ZL_GPU_DCtx_getParameter(
                    dctx.get(), ZL_DParam_checkCompressedChecksum),
            0);
}

TEST(GpuDecompressEndToEndTest, DecodesF32FloatDeconstructInTwoChunks)
{
    // Encodes f32 values across two chunks and decodes on the GPU without CPU
    // fallback. Fails if f32 falls back or mismatches CPU output across chunks.
    const std::vector<uint32_t> values = test::makeF32Values(100000, 14);
    const std::string expected         = bytesOf(values);
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID f32 = compressor.buildStaticGraph(
            nodes::Float32Deconstruct::node,
            { graphs::Store{}(), graphs::Store{}() });
    const GraphID graph     = nodes::ConvertSerialToNumLE32{}(compressor, f32);
    const std::string frame = testkit::makeMultiChunkFrame(
            compressor,
            {
                    testkit::ChunkSpec{ 60000 * sizeof(uint32_t), graph },
                    testkit::ChunkSpec{ 40000 * sizeof(uint32_t), graph },
            },
            Input::refSerial(expected.data(), expected.size()));

    std::string cpuDecoded(expected.size(), '\0');
    const ZL_Report cpuResult = ZL_decompress(
            cpuDecoded.data(), cpuDecoded.size(), frame.data(), frame.size());
    ASSERT_FALSE(ZL_isError(cpuResult));
    ASSERT_EQ(ZL_validResult(cpuResult), expected.size());
    ASSERT_EQ(cpuDecoded, expected);

    const DevicePtr<std::byte> dst_d = deviceAlloc<std::byte>(expected.size());
    void* const dsts_d[]             = { dst_d.get() };
    const size_t capacity            = expected.size();
    size_t outSize                   = 0;
    const DevicePtr<uint64_t> failure_d = deviceAlloc<uint64_t>(1);
    const DevicePtr<uint32_t> status_d  = deviceAlloc<uint32_t>(1);
    ZL_CUDA_CHECK(cudaMemset(dst_d.get(), 0x5a, expected.size()));
    ZL_CUDA_CHECK(cudaMemset(failure_d.get(), 0, sizeof(uint64_t)));
    ZL_CUDA_CHECK(cudaMemset(status_d.get(), 0xff, sizeof(uint32_t)));
    uint32_t cpuFallback = 9;
    const ZL_GPU_Frame source{ .src_d   = nullptr,
                               .src_h   = frame.data(),
                               .srcSize = frame.size() };
    const ZL_GPU_DecodeStatus status{ .failure_d       = failure_d.get(),
                                      .frameStatuses_d = status_d.get(),
                                      .cpuFallback_h   = &cpuFallback };

    const ZL_Report result = ZL_CUDA_decompress(
            dsts_d, &capacity, &outSize, &source, 1, &status, nullptr);
    ZL_CUDA_CHECK(cudaDeviceSynchronize());

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), 1u);
    EXPECT_EQ(cpuFallback, 0u);
    EXPECT_EQ(deviceValue(failure_d.get()), 0u);
    EXPECT_EQ(deviceValue(status_d.get()), 0u);
    EXPECT_EQ(outSize, expected.size());
    EXPECT_EQ(deviceBytes(dst_d.get(), expected.size()), cpuDecoded);
}

TEST(GpuDecompressEndToEndTest, DecodesF16FloatDeconstructInTwoChunks)
{
    // Encodes all 65,536 IEEE 754 binary16 bit patterns plus additional random
    // values across two chunks and decodes on the GPU without CPU fallback.
    // Fails if f16 falls back to CPU, mismatches CPU ZL_decompress, or loses
    // any bit pattern across chunks.
    std::vector<uint16_t> values(65536 + 50000);
    for (size_t i = 0; i < 65536; ++i) {
        values[i] = static_cast<uint16_t>(i);
    }
    const std::vector<uint16_t> extra = test::makeF16Values(50000, 17);
    std::copy(extra.begin(), extra.end(), values.begin() + 65536);
    const std::string expected = bytesOf(values);

    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID f16 = compressor.buildStaticGraph(
            nodes::Float16Deconstruct::node,
            { graphs::Store{}(), graphs::Store{}() });
    const GraphID graph     = nodes::ConvertSerialToNumLE16{}(compressor, f16);
    const std::string frame = testkit::makeMultiChunkFrame(
            compressor,
            {
                    testkit::ChunkSpec{ 65536 * sizeof(uint16_t), graph },
                    testkit::ChunkSpec{ 50000 * sizeof(uint16_t), graph },
            },
            Input::refSerial(expected.data(), expected.size()));

    std::string cpuDecoded(expected.size(), '\0');
    const ZL_Report cpuResult = ZL_decompress(
            cpuDecoded.data(), cpuDecoded.size(), frame.data(), frame.size());
    ASSERT_FALSE(ZL_isError(cpuResult));
    ASSERT_EQ(ZL_validResult(cpuResult), expected.size());
    ASSERT_EQ(cpuDecoded, expected);

    const DevicePtr<std::byte> dst_d = deviceAlloc<std::byte>(expected.size());
    void* const dsts_d[]             = { dst_d.get() };
    const size_t capacity            = expected.size();
    size_t outSize                   = 0;
    const DevicePtr<uint64_t> failure_d = deviceAlloc<uint64_t>(1);
    const DevicePtr<uint32_t> status_d  = deviceAlloc<uint32_t>(1);
    ZL_CUDA_CHECK(cudaMemset(dst_d.get(), 0x5a, expected.size()));
    ZL_CUDA_CHECK(cudaMemset(failure_d.get(), 0, sizeof(uint64_t)));
    ZL_CUDA_CHECK(cudaMemset(status_d.get(), 0xff, sizeof(uint32_t)));
    uint32_t cpuFallback = 9;
    const ZL_GPU_Frame source{ .src_d   = nullptr,
                               .src_h   = frame.data(),
                               .srcSize = frame.size() };
    const ZL_GPU_DecodeStatus status{ .failure_d       = failure_d.get(),
                                      .frameStatuses_d = status_d.get(),
                                      .cpuFallback_h   = &cpuFallback };

    const ZL_Report result = ZL_CUDA_decompress(
            dsts_d, &capacity, &outSize, &source, 1, &status, nullptr);
    ZL_CUDA_CHECK(cudaDeviceSynchronize());

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), 1u);
    EXPECT_EQ(cpuFallback, 0u);
    EXPECT_EQ(deviceValue(failure_d.get()), 0u);
    EXPECT_EQ(deviceValue(status_d.get()), 0u);
    EXPECT_EQ(outSize, expected.size());
    EXPECT_EQ(deviceBytes(dst_d.get(), expected.size()), cpuDecoded);
}

TEST(GpuDecompressEndToEndTest, DecodesMixedBf16F32AndF16FramesInOneCall)
{
    // A single batched GPU call containing bf16, f32, and f16 float_deconstruct
    // frames must dispatch all three without CPU fallback and match CPU output.
    // Fails if any element type falls back or writes wrong bytes.
    const std::string bf16Bytes = bytesOf(test::makeBf16Values(40000, 31));
    const std::string f32Bytes  = bytesOf(test::makeF32Values(30000, 32));
    const std::string f16Bytes  = bytesOf(test::makeF16Values(45000, 33));
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const auto makeFloatFrame =
            [&](NodeID node, const std::string& bytes, bool is32Bit) {
                const GraphID decon = compressor.buildStaticGraph(
                        node, { graphs::Store{}(), graphs::Store{}() });
                const GraphID graph = is32Bit
                        ? nodes::ConvertSerialToNumLE32{}(compressor, decon)
                        : nodes::ConvertSerialToNumLE16{}(compressor, decon);
                return testkit::makeFrameWithGraph(
                        compressor,
                        graph,
                        Input::refSerial(bytes.data(), bytes.size()));
            };
    const std::vector<std::string> frames{
        makeFloatFrame(nodes::BFloat16Deconstruct::node, bf16Bytes, false),
        makeFloatFrame(nodes::Float32Deconstruct::node, f32Bytes, true),
        makeFloatFrame(nodes::Float16Deconstruct::node, f16Bytes, false),
    };
    const std::vector<std::string> expected{ bf16Bytes, f32Bytes, f16Bytes };
    std::vector<std::string> cpuDecoded(frames.size());
    for (size_t i = 0; i < frames.size(); ++i) {
        cpuDecoded[i].resize(expected[i].size());
        const ZL_Report cpuResult = ZL_decompress(
                cpuDecoded[i].data(),
                cpuDecoded[i].size(),
                frames[i].data(),
                frames[i].size());
        ASSERT_FALSE(ZL_isError(cpuResult)) << "frame " << i;
        ASSERT_EQ(ZL_validResult(cpuResult), expected[i].size())
                << "frame " << i;
        ASSERT_EQ(cpuDecoded[i], expected[i]) << "frame " << i;
    }
    std::vector<DevicePtr<std::byte>> dsts;
    std::vector<void*> dsts_d;
    std::vector<size_t> capacities;
    std::vector<ZL_GPU_Frame> sources;
    for (size_t i = 0; i < frames.size(); ++i) {
        dsts.push_back(deviceAlloc<std::byte>(expected[i].size()));
        ZL_CUDA_CHECK(cudaMemset(dsts.back().get(), 0x5a, expected[i].size()));
        dsts_d.push_back(dsts.back().get());
        capacities.push_back(expected[i].size());
        sources.push_back(
                { .src_d   = nullptr,
                  .src_h   = frames[i].data(),
                  .srcSize = frames[i].size() });
    }
    const DevicePtr<uint64_t> failure_d  = deviceAlloc<uint64_t>(1);
    const DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(3);
    ZL_CUDA_CHECK(cudaMemset(failure_d.get(), 0, sizeof(uint64_t)));
    ZL_CUDA_CHECK(cudaMemset(statuses_d.get(), 0xff, 3 * sizeof(uint32_t)));
    std::vector<uint32_t> cpuFallback(3, 9);
    const ZL_GPU_DecodeStatus status{ .failure_d       = failure_d.get(),
                                      .frameStatuses_d = statuses_d.get(),
                                      .cpuFallback_h   = cpuFallback.data() };

    const ZL_Report result = ZL_CUDA_decompress(
            dsts_d.data(),
            capacities.data(),
            nullptr,
            sources.data(),
            sources.size(),
            &status,
            nullptr);
    ZL_CUDA_CHECK(cudaDeviceSynchronize());

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), 3u);
    EXPECT_EQ(cpuFallback, (std::vector<uint32_t>{ 0, 0, 0 }));
    EXPECT_EQ(deviceValue(failure_d.get()), 0u);
    std::vector<uint32_t> statuses(3, 9);
    ZL_CUDA_CHECK(cudaMemcpy(
            statuses.data(),
            statuses_d.get(),
            statuses.size() * sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
    EXPECT_EQ(statuses, (std::vector<uint32_t>{ 0, 0, 0 }));
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(deviceBytes(dsts_d[i], expected[i].size()), cpuDecoded[i])
                << "frame " << i;
    }
}

TEST(GpuDecompressEndToEndTest, RejectsACorruptBf16FrameAndDecodesTheOthers)
{
    // A corrupt bf16 frame (selected solely via CPU validation without probing
    // the GPU decoder) mixed with valid frames must report corruption at its
    // index without blocking or corrupting the valid frames. Fails if the
    // corrupt frame decodes, falls back to CPU, or breaks its neighbors.
    const std::string input = bytesOf(test::makeBf16Values(20000, 19));
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    compressor.setParameter(
            CParam::CompressedChecksum, ZL_TernaryParam_disable);
    compressor.setParameter(CParam::ContentChecksum, ZL_TernaryParam_disable);
    const GraphID bf16 = compressor.buildStaticGraph(
            nodes::BFloat16Deconstruct::node,
            { graphs::Store{}(), graphs::Store{}() });
    const GraphID graph    = nodes::ConvertSerialToNumLE16{}(compressor, bf16);
    const std::string good = testkit::makeFrameWithGraph(
            compressor, graph, Input::refSerial(input.data(), input.size()));

    const std::unique_ptr<ZL_DCtx, decltype(&ZL_DCtx_free)> cpu{
        ZL_DCtx_create(), ZL_DCtx_free
    };
    ASSERT_NE(cpu, nullptr);
    std::string cpuOutput(input.size(), '\0');
    std::string corrupt;
    // Flip a byte past the generic frame header so frame-header parsing
    // succeeds while CPU decompression rejects the chunk header/codec metadata
    // with corruption.
    for (size_t pos = 10; pos < good.size() && pos < 128; ++pos) {
        std::string changed = good;
        changed[pos]        = static_cast<char>(changed[pos] ^ 0xFF);
        const std::unique_ptr<ZL_FrameInfo, decltype(&ZL_FrameInfo_free)> fi{
            ZL_FrameInfo_create(changed.data(), changed.size()),
            ZL_FrameInfo_free
        };
        if (fi == nullptr) {
            continue;
        }
        const ZL_Report cpuRes = ZL_DCtx_decompress(
                cpu.get(),
                cpuOutput.data(),
                cpuOutput.size(),
                changed.data(),
                changed.size());
        if (ZL_isError(cpuRes)
            && ZL_errorCode(cpuRes) == ZL_ErrorCode_corruption) {
            corrupt = std::move(changed);
            break;
        }
    }
    ASSERT_FALSE(corrupt.empty());
    const std::string* const frames[] = { &good, &corrupt, &good };
    std::vector<DevicePtr<std::byte>> dsts;
    std::vector<void*> dsts_d;
    std::vector<ZL_GPU_Frame> sources;
    for (const std::string* frame : frames) {
        dsts.push_back(deviceAlloc<std::byte>(input.size()));
        ZL_CUDA_CHECK(cudaMemset(dsts.back().get(), 0x5a, input.size()));
        dsts_d.push_back(dsts.back().get());
        sources.push_back(
                { .src_d   = nullptr,
                  .src_h   = frame->data(),
                  .srcSize = frame->size() });
    }
    const std::vector<size_t> capacities(3, input.size());
    const DevicePtr<uint64_t> failure_d  = deviceAlloc<uint64_t>(1);
    const DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(3);
    ZL_CUDA_CHECK(cudaMemset(failure_d.get(), 0, sizeof(uint64_t)));
    ZL_CUDA_CHECK(cudaMemset(statuses_d.get(), 0xff, 3 * sizeof(uint32_t)));
    std::vector<uint32_t> cpuFallback(3, 9);
    const ZL_GPU_DecodeStatus status{ .failure_d       = failure_d.get(),
                                      .frameStatuses_d = statuses_d.get(),
                                      .cpuFallback_h   = cpuFallback.data() };

    const ZL_Report result = ZL_CUDA_decompress(
            dsts_d.data(),
            capacities.data(),
            nullptr,
            sources.data(),
            sources.size(),
            &status,
            nullptr);
    ZL_CUDA_CHECK(cudaDeviceSynchronize());

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), 2u);
    const uint64_t word = deviceValue(failure_d.get());
    EXPECT_EQ(ZL_GPU_failureCode(word), ZL_ErrorCode_corruption);
    EXPECT_EQ(ZL_GPU_failureFrameIndex(word), 1u);
    EXPECT_EQ(cpuFallback, (std::vector<uint32_t>{ 0, 0, 0 }));
    std::vector<uint32_t> statuses(3, 9);
    ZL_CUDA_CHECK(cudaMemcpy(
            statuses.data(),
            statuses_d.get(),
            statuses.size() * sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
    EXPECT_EQ(
            statuses, (std::vector<uint32_t>{ 0, ZL_ErrorCode_corruption, 0 }));
    EXPECT_EQ(deviceBytes(dsts_d[0], input.size()), input);
    EXPECT_EQ(
            deviceBytes(dsts_d[1], input.size()),
            std::string(input.size(), '\x5a'));
    EXPECT_EQ(deviceBytes(dsts_d[2], input.size()), input);
}

TEST(GpuDecompressEndToEndTest, FramesRejectNoFramesAndNullArrays)
{
    // The CUDA entry point requires a nonempty batch, destination pointers, a
    // status descriptor, and its frame status array. This fails if the call
    // accepts no frames, null destinations, a null status, or a null array.
    const DevicePtr<std::byte> buffer_d = deviceAlloc<std::byte>(16);
    void* const dst                     = buffer_d.get();
    const size_t size                   = 16;
    const ZL_GPU_Frame frame{
        .src_d   = buffer_d.get(),
        .src_h   = nullptr,
        .srcSize = size,
    };
    const DevicePtr<uint64_t> failure_d  = deviceAlloc<uint64_t>(1);
    const DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(1);
    ZL_GPU_DecodeStatus status{ .failure_d       = failure_d.get(),
                                .frameStatuses_d = statuses_d.get() };
    const CudaStream stream;
    ZL_CUDA_CHECK(cudaMemsetAsync(
            failure_d.get(), 0, sizeof(uint64_t), stream.get()));

    const ZL_Report noFrames = ZL_CUDA_decompress(
            &dst, &size, nullptr, &frame, 0, &status, stream.get());
    const ZL_Report nullDsts = ZL_CUDA_decompress(
            nullptr, &size, nullptr, &frame, 1, &status, stream.get());
    const ZL_Report nullStatus = ZL_CUDA_decompress(
            &dst, &size, nullptr, &frame, 1, nullptr, stream.get());
    ZL_GPU_DecodeStatus wordOnly{ .failure_d = failure_d.get() };
    const ZL_Report nullArray = ZL_CUDA_decompress(
            &dst, &size, nullptr, &frame, 1, &wordOnly, stream.get());
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));

    EXPECT_EQ(ZL_errorCode(noFrames), ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(ZL_errorCode(nullDsts), ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(ZL_errorCode(nullStatus), ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(ZL_errorCode(nullArray), ZL_ErrorCode_parameter_invalid);
}

TEST(GpuDecompressEndToEndTest, DecodesSeveralHostFramesInOneCall)
{
    // Each frame is in its own host string, so each one needs its own copy.
    const MixedFrames mixed = makeMixedFrames();
    const std::vector<std::string_view> frames(
            mixed.frames.begin(), mixed.frames.end());
    ZL_ErrorCode code = ZL_ErrorCode_no_error;

    const std::vector<std::string> decoded = testkit::decompressHostFramesOnGpu(
            frames, sizesOf(mixed.expected), code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_TRUE(decoded == mixed.expected);
}

TEST(GpuDecompressEndToEndTest, DecodesHostFramesThatShareOneBuffer)
{
    // The frames are back to back in one host buffer, so one copy moves them
    // all. This fails if a frame lands at the wrong device offset.
    const MixedFrames mixed = makeMixedFrames();
    std::string buffer;
    for (const std::string& frame : mixed.frames) {
        buffer += frame;
    }
    std::vector<std::string_view> frames;
    size_t offset = 0;
    for (const std::string& frame : mixed.frames) {
        frames.push_back(std::string_view(buffer).substr(offset, frame.size()));
        offset += frame.size();
    }
    ZL_ErrorCode code = ZL_ErrorCode_no_error;

    const std::vector<std::string> decoded = testkit::decompressHostFramesOnGpu(
            frames, sizesOf(mixed.expected), code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_TRUE(decoded == mixed.expected);
}

TEST(GpuDecompressEndToEndTest, DecodesHostFramesThatArePartlyPinned)
{
    // The first frame ends at a page boundary, and only its page is pinned.
    // CUDA rejects one copy of both frames, so each frame needs its own copy.
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const std::string bytes = patternBytes(1000, 31);
    const std::string frame = testkit::makeFrameWithGraph(
            compressor,
            graphs::Store{}(),
            Input::refSerial(bytes.data(), bytes.size()));
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    ASSERT_LT(frame.size(), page);
    const std::unique_ptr<char, decltype(&std::free)> buffer{
        static_cast<char*>(std::aligned_alloc(page, 2 * page)), &std::free
    };
    ASSERT_NE(buffer, nullptr);
    char* const first = buffer.get() + page - frame.size();
    std::memcpy(first, frame.data(), frame.size());
    std::memcpy(buffer.get() + page, frame.data(), frame.size());
    ZL_CUDA_CHECK(
            cudaHostRegister(buffer.get(), page, cudaHostRegisterDefault));
    // Unregisters the page before `buffer` frees it, also when a check throws.
    const auto unregister = [](char* page_h) {
        (void)cudaHostUnregister(page_h);
    };
    std::unique_ptr<char, decltype(unregister)> registered{ buffer.get(),
                                                            unregister };
    const DevicePtr<char> probe_d = deviceAlloc<char>(2 * frame.size());
    const cudaError_t merged      = cudaMemcpy(
            probe_d.get(), first, 2 * frame.size(), cudaMemcpyHostToDevice);
    (void)cudaGetLastError();
    ZL_ErrorCode code = ZL_ErrorCode_no_error;

    const std::vector<std::string> decoded = testkit::decompressHostFramesOnGpu(
            { std::string_view(first, frame.size()),
              std::string_view(buffer.get() + page, frame.size()) },
            { bytes.size(), bytes.size() },
            code);

    const cudaError_t lastError = cudaGetLastError();
    ZL_CUDA_CHECK(cudaHostUnregister(registered.release()));
    EXPECT_NE(merged, cudaSuccess);
    // The shared copy of both frames fails, and the per-frame copies succeed.
    // The decode must leave no CUDA error pending.
    EXPECT_EQ(lastError, cudaSuccess);
    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_EQ(decoded, (std::vector<std::string>{ bytes, bytes }));
}

/// A per-call device memory provider that keeps the size of each request.
class SizeRecordingProvider final : public DeviceMemoryProvider {
   public:
    std::vector<size_t> sizes;

    ZL_Report acquire(
            const Stream& stream,
            size_t size,
            size_t alignment,
            std::byte*& block_d) override
    {
        sizes.push_back(size);
        return perCall_.acquire(stream, size, alignment, block_d);
    }

    void release(const Stream& stream, std::byte* block_d) noexcept override
    {
        perCall_.release(stream, block_d);
    }

   private:
    PerCallDeviceMemoryProvider perCall_;
};

/// Test-only CUDA device that substitutes @c zstdCudaKernels(mode) using the
/// stateless @c makeCudaBackend and immutable @c Device constructor.
std::unique_ptr<Device> makeZstdModeCudaDevice(
        ZstdMatchResolution mode,
        int ordinal)
{
    DeviceKernelTable table                   = cudaKernelTable();
    table.decode[ZL_StandardTransformID_zstd] = zstdCudaKernels(mode);
    return std::make_unique<Device>(
            makeCudaBackend(), DeviceId{ ordinal }, std::move(table));
}

/**
 * Decodes @p frame_h, which decodes to @p expected, on @p device, and
 * @returns the bytes that the decode requests from its memory provider.
 */
size_t requestedDeviceBytes(
        Device& device,
        const std::string& frame_h,
        const std::string& expected)
{
    SizeRecordingProvider memory;
    DCtx dctx;
    EXPECT_FALSE(ZL_isError(dctx.refDevice(device)));
    dctx.refMemoryProvider(&memory);
    const DevicePtr<std::byte> dst_d = deviceAlloc<std::byte>(expected.size());
    const DevicePtr<uint64_t> failure_d  = deviceAlloc<uint64_t>(1);
    const DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(1);
    ZL_CUDA_CHECK(cudaMemset(failure_d.get(), 0, sizeof(uint64_t)));
    const ZL_GPU_DecodeStatus status{ .failure_d       = failure_d.get(),
                                      .frameStatuses_d = statuses_d.get() };
    const poly::span<std::byte> dst{ dst_d.get(), expected.size() };
    const ZL_GPU_Frame source{ .src_d   = nullptr,
                               .src_h   = frame_h.data(),
                               .srcSize = frame_h.size() };

    const ZL_Report result =
            dctx.decompress({ &dst, 1 }, {}, status, { &source, 1 }, nullptr);
    ZL_CUDA_CHECK(cudaDeviceSynchronize());

    EXPECT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(deviceValue(failure_d.get()), 0u);
    EXPECT_EQ(deviceBytes(dst_d.get(), expected.size()), expected);
    size_t total = 0;
    for (const size_t size : memory.sizes) {
        total += size;
    }
    return total;
}

TEST(GpuDecompressEndToEndTest,
     DefaultZstdDecodeRequestsThePointerJumpWorkspace)
{
    // Protects the default match resolution of zstd: a 1 MiB frame resolves
    // its matches by pointer jumping, so the default CUDA device requests
    // about 4 bytes more per decompressed zstd byte from its memory provider
    // than serial execution. The test fails if the default changes, or if a
    // serial decode reserves the pointer-jump state.
    const std::string values = test::makeCompressibleBytes(1 << 20, 5);
    const std::string frame  = test::makeZstdFrame(values);
    int ordinal              = 0;
    ZL_CUDA_CHECK(cudaGetDevice(&ordinal));
    Result<std::unique_ptr<Device>> created = makeCudaDevice(ordinal);
    ASSERT_FALSE(created.isError());
    const std::unique_ptr<Device> defaultDevice = std::move(created).value();
    const std::unique_ptr<Device> serialDevice =
            makeZstdModeCudaDevice(ZstdMatchResolution::serial, ordinal);
    const std::unique_ptr<Device> jumpDevice =
            makeZstdModeCudaDevice(ZstdMatchResolution::pointerJump, ordinal);

    const size_t byDefault =
            requestedDeviceBytes(*defaultDevice, frame, values);
    const size_t serial = requestedDeviceBytes(*serialDevice, frame, values);
    const size_t jump   = requestedDeviceBytes(*jumpDevice, frame, values);

    EXPECT_EQ(byDefault, jump);
    EXPECT_GE(jump, serial + 4 * values.size());
    EXPECT_LT(jump, serial + 5 * values.size());
}

TEST(GpuDecompressEndToEndTest, ReportsEachCorruptZstdFrame)
{
    // Frames 1 and 3 of five have a byte set to 0, which core rejects, with
    // both checksums disabled so planning accepts the frames and the zstd
    // kernel finds the error. 50 KB frames take the two-warp path and 200 KB
    // frames take the block pipeline (serial or pointer-jump). This fails if
    // the call misses or misplaces a report, sends a frame to the CPU, or
    // lets a corrupt frame change a good one.
    constexpr size_t kNumFrames = 5;
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    compressor.setParameter(
            CParam::CompressedChecksum, ZL_TernaryParam_disable);
    compressor.setParameter(CParam::ContentChecksum, ZL_TernaryParam_disable);
    const GraphID zstd = graphs::Zstd{ 3 }(compressor);
    for (const size_t baseSize : { size_t{ 50000 }, size_t{ 200000 } }) {
        std::vector<std::string> data;
        std::vector<std::string> frames;
        for (size_t f = 0; f < kNumFrames; ++f) {
            data.push_back(test::makeCompressibleBytes(baseSize + f, 20 + f));
            frames.push_back(
                    testkit::makeFrameWithGraph(
                            compressor,
                            zstd,
                            Input::refSerial(
                                    data.back().data(), data.back().size())));
        }
        testkit::expectEachCorruptFrameReported(frames, data, { 1, 3 });
    }
}

TEST(GpuDecompressEndToEndTest, DecodesAMixedBatchOfJumpTablesAsTheCpuDoes)
{
    // Each frame has only a device copy: with the writer's jump table, with a
    // table whose formal header sizes core does not decode, without a table,
    // or with a trailer whose checksum fails. Each chunk stores two zstd
    // streams, so planning reads bytes apart from each other and the batch
    // takes the gather of stored stream bytes. Only the frames with the
    // writer's table decode on the GPU, and every other frame goes to the CPU
    // with temporaryLibraryLimitation. This fails if a frame decodes to other
    // bytes than the CPU decoder gives, if a frame without a usable table is
    // broken, decodes, or changes the sentinel in its output, or if it
    // changes the result of another frame of the call.
    const std::string frame = test::makeTwoStreamZstdFrame();
    Result<JumpTable> built = buildJumpTable(
            { reinterpret_cast<const std::byte*>(frame.data()), frame.size() });
    ASSERT_FALSE(built.isError());
    const JumpTable complete = std::move(built).value();
    const ZL_Report size = ZL_getDecompressedSize(frame.data(), frame.size());
    ASSERT_FALSE(ZL_isError(size));
    std::string cpuOutput(ZL_validResult(size), '\0');
    ASSERT_FALSE(ZL_isError(ZL_decompress(
            cpuOutput.data(), cpuOutput.size(), frame.data(), frame.size())));
    const auto withTable = [&](const JumpTable& table) {
        Result<std::vector<std::byte>> trailer = encodeJumpTable(table);
        if (trailer.isError()) {
            throw std::runtime_error("The writer cannot encode the table");
        }
        return frame
                + std::string(
                        reinterpret_cast<const char*>(trailer.value().data()),
                        trailer.value().size());
    };
    JumpTable longFormal = complete;
    longFormal.chunks.at(1).formalHeaderSize += 1;
    JumpTable shortFormal = complete;
    shortFormal.chunks.at(0).formalHeaderSize -= 1;
    std::string badChecksum = testkit::withJumpTable(frame);
    // The checksum is at byte 12 of the 20-byte tail.
    badChecksum[badChecksum.size() - 8] ^= 1;
    const uint32_t cpu = ZL_ErrorCode_temporaryLibraryLimitation;
    const std::vector<std::string> srcs = {
        testkit::withJumpTable(frame), withTable(longFormal),
        testkit::withJumpTable(frame), frame,
        withTable(shortFormal),        badChecksum,
    };
    const std::vector<uint32_t> expected = { 0, cpu, 0, cpu, cpu, cpu };
    const CudaStream stream;
    std::vector<DevicePtr<std::byte>> srcs_d;
    std::vector<DevicePtr<std::byte>> dsts;
    std::vector<ZL_GPU_Frame> sources;
    std::vector<void*> dsts_d;
    for (const std::string& src : srcs) {
        srcs_d.push_back(deviceAlloc<std::byte>(src.size()));
        ZL_CUDA_CHECK(cudaMemcpy(
                srcs_d.back().get(),
                src.data(),
                src.size(),
                cudaMemcpyHostToDevice));
        sources.push_back(
                { .src_d   = srcs_d.back().get(),
                  .src_h   = nullptr,
                  .srcSize = src.size() });
        dsts.push_back(deviceAlloc<std::byte>(cpuOutput.size()));
        ZL_CUDA_CHECK(cudaMemset(dsts.back().get(), 's', cpuOutput.size()));
        dsts_d.push_back(dsts.back().get());
    }
    const std::vector<size_t> capacities(srcs.size(), cpuOutput.size());
    std::vector<size_t> dstSizes(srcs.size(), ~size_t{ 0 });
    const DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(srcs.size());
    const DevicePtr<uint64_t> failure_d  = deviceAlloc<uint64_t>(1);
    ZL_CUDA_CHECK(cudaMemsetAsync(
            failure_d.get(), 0, sizeof(uint64_t), stream.get()));
    std::vector<uint32_t> cpuFallback(srcs.size(), ~0u);
    ZL_GPU_DecodeStatus status{ .failure_d       = failure_d.get(),
                                .frameStatuses_d = statuses_d.get(),
                                .cpuFallback_h   = cpuFallback.data() };

    const ZL_Report result = ZL_CUDA_decompress(
            dsts_d.data(),
            capacities.data(),
            dstSizes.data(),
            sources.data(),
            sources.size(),
            &status,
            stream.get());
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), 2u);
    std::vector<uint32_t> statuses(srcs.size());
    ZL_CUDA_CHECK(cudaMemcpy(
            statuses.data(),
            statuses_d.get(),
            statuses.size() * sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
    EXPECT_EQ(statuses, expected);
    EXPECT_EQ(cpuFallback, expected);
    EXPECT_EQ(deviceValue(failure_d.get()), 0u);
    for (size_t f = 0; f < srcs.size(); ++f) {
        EXPECT_EQ(dstSizes[f], expected[f] == 0 ? cpuOutput.size() : 0)
                << "frame " << f;
        EXPECT_EQ(
                deviceBytes(dsts_d[f], cpuOutput.size()),
                expected[f] == 0 ? cpuOutput
                                 : std::string(cpuOutput.size(), 's'))
                << "frame " << f;
    }
}

TEST(GpuDecompressEndToEndTest,
     FreshWorkerDefaultStreamDeviceOnlyPrepareAndFinish)
{
    // A fresh worker thread makes no CUDA calls before prepareFrames on the
    // default stream with a device-only frame. Preparing and finishing must
    // both succeed and decode the exact bytes.
    int ordinal = -1;
    ZL_CUDA_CHECK(cudaGetDevice(&ordinal));
    if (ordinal != 0) {
        GTEST_SKIP() << "Requires main thread on CUDA device 0";
    }
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const std::string input = test::makeCompressibleBytes(100000, 29);
    const std::string frame = testkit::withJumpTable(
            testkit::makeFrameWithGraph(
                    compressor,
                    graphs::Store{}(),
                    Input::refSerial(input.data(), input.size())));

    Result<std::unique_ptr<Device>> created = makeCudaDevice(0);
    ASSERT_FALSE(created.isError())
            << ZL_ErrorCode_toString(ZL_errorCode(created.report()));
    const std::unique_ptr<Device> device = std::move(created).value();

    const Result<Stream> mainBound = device->bindStream(nullptr);
    ASSERT_FALSE(mainBound.isError())
            << ZL_ErrorCode_toString(ZL_errorCode(mainBound.report()));
    const ZL_Report canGather = mainBound.value().canGatherJumpTables();
    ASSERT_FALSE(ZL_isError(canGather))
            << ZL_ErrorCode_toString(ZL_errorCode(canGather));
    if (ZL_validResult(canGather) == 0) {
        GTEST_SKIP() << "Device does not support jump-table gathering";
    }

    const DevicePtr<std::byte> src_d = deviceAlloc<std::byte>(frame.size());
    ZL_CUDA_CHECK(cudaMemcpy(
            src_d.get(), frame.data(), frame.size(), cudaMemcpyHostToDevice));
    const DevicePtr<std::byte> dst_d     = deviceAlloc<std::byte>(input.size());
    const DevicePtr<uint64_t> failure_d  = deviceAlloc<uint64_t>(1);
    const DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(1);
    ZL_CUDA_CHECK(cudaMemset(dst_d.get(), 0, input.size()));
    ZL_CUDA_CHECK(cudaMemset(failure_d.get(), 0, sizeof(uint64_t)));
    ZL_CUDA_CHECK(cudaMemset(statuses_d.get(), 0xff, sizeof(uint32_t)));
    ZL_CUDA_CHECK(cudaDeviceSynchronize());

    const ZL_GPU_Frame source{ .src_d   = src_d.get(),
                               .src_h   = nullptr,
                               .srcSize = frame.size() };
    const poly::span<std::byte> dst{ dst_d.get(), input.size() };
    const ZL_GPU_DecodeStatus status{ .failure_d       = failure_d.get(),
                                      .frameStatuses_d = statuses_d.get() };

    std::exception_ptr workerException;
    std::thread worker([&]() {
        try {
            DCtx dctx;
            ASSERT_FALSE(ZL_isError(dctx.refDevice(*device)));
            size_t preparedSize  = 0;
            uint32_t cpuFallback = ~0u;
            const ZL_Report prep = dctx.prepareFrames(
                    { &preparedSize, 1 },
                    { &cpuFallback, 1 },
                    { &source, 1 },
                    nullptr);
            ASSERT_FALSE(ZL_isError(prep))
                    << ZL_ErrorCode_toString(ZL_errorCode(prep));
            EXPECT_EQ(preparedSize, input.size());
            EXPECT_EQ(cpuFallback, 0u);

            size_t decodedSize  = 0;
            const ZL_Report fin = dctx.decompressPrepared(
                    { &dst, 1 }, { &decodedSize, 1 }, status, nullptr);
            ASSERT_FALSE(ZL_isError(fin))
                    << ZL_ErrorCode_toString(ZL_errorCode(fin));
            EXPECT_EQ(ZL_validResult(fin), 1u);
            EXPECT_EQ(decodedSize, input.size());
            ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        } catch (...) {
            workerException = std::current_exception();
        }
    });
    worker.join();
    if (workerException != nullptr) {
        std::rethrow_exception(workerException);
    }
    ASSERT_FALSE(HasFatalFailure());

    EXPECT_EQ(deviceValue(failure_d.get()), 0u);
    uint32_t frameStatus = ~0u;
    ZL_CUDA_CHECK(cudaMemcpy(
            &frameStatus,
            statuses_d.get(),
            sizeof(frameStatus),
            cudaMemcpyDeviceToHost));
    EXPECT_EQ(frameStatus, ZL_ErrorCode_no_error);
    EXPECT_EQ(deviceBytes(dst_d.get(), input.size()), input);
}

TEST(GpuDecompressEndToEndTest, CudaDecompressAndCreateCudaPreservePendingError)
{
    int count = 0;
    ZL_CUDA_CHECK(cudaGetDeviceCount(&count));
    ASSERT_GT(count, 0);
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const std::string input = test::makeCompressibleBytes(4096, 37);
    const std::string frame = testkit::makeFrameWithGraph(
            compressor,
            graphs::Store{}(),
            Input::refSerial(input.data(), input.size()));

    const DevicePtr<std::byte> dst_d     = deviceAlloc<std::byte>(input.size());
    const DevicePtr<uint64_t> failure_d  = deviceAlloc<uint64_t>(1);
    const DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(1);
    ZL_CUDA_CHECK(cudaMemset(dst_d.get(), 0, input.size()));
    ZL_CUDA_CHECK(cudaMemset(failure_d.get(), 0, sizeof(uint64_t)));
    ZL_CUDA_CHECK(cudaMemset(statuses_d.get(), 0xff, sizeof(uint32_t)));
    ZL_CUDA_CHECK(cudaDeviceSynchronize());

    const ZL_GPU_Frame source{ nullptr, frame.data(), frame.size() };
    void* const dstPtr       = dst_d.get();
    const size_t dstCapacity = input.size();
    size_t dstSize           = 0;
    const ZL_GPU_DecodeStatus status{ failure_d.get(),
                                      statuses_d.get(),
                                      nullptr };

    struct ErrorDrain {
        ~ErrorDrain()
        {
            (void)cudaGetLastError();
        }
    } drain;
    ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);
    ZL_GPU_Device* badDevice = nullptr;
    EXPECT_EQ(
            ZL_errorCode(ZL_GPU_Device_createCuda(&badDevice, count)),
            ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(badDevice, nullptr);
    EXPECT_EQ(cudaPeekAtLastError(), cudaErrorInvalidDevice);

    const ZL_Report decoded = ZL_CUDA_decompress(
            &dstPtr, &dstCapacity, &dstSize, &source, 1, &status, nullptr);
    EXPECT_FALSE(ZL_isError(decoded))
            << ZL_ErrorCode_toString(ZL_errorCode(decoded));
    EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidDevice);
    if (!ZL_isError(decoded)) {
        EXPECT_EQ(ZL_validResult(decoded), 1u);
        EXPECT_EQ(dstSize, input.size());
    }

    ZL_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    EXPECT_EQ(deviceValue(failure_d.get()), 0u);
    uint32_t frameStatus = ~0u;
    ZL_CUDA_CHECK(cudaMemcpy(
            &frameStatus,
            statuses_d.get(),
            sizeof(frameStatus),
            cudaMemcpyDeviceToHost));
    EXPECT_EQ(frameStatus, ZL_ErrorCode_no_error);
    EXPECT_EQ(deviceBytes(dst_d.get(), input.size()), input);
}

} // namespace
} // namespace openzl::gpu
