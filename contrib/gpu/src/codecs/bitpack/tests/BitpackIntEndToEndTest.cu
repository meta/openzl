// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/decompress/gpu_decompress_cuda.h"
#include "contrib/gpu/src/decompress/tests/decompress_on_gpu.h"
#include "contrib/gpu/src/planning/decode_planner.hpp"
#include "contrib/gpu/testkit/frame_factory.h"
#include "contrib/gpu/testkit/frame_verifier.h"
#include "contrib/gpu/testkit/graph_builders.h"
#include "contrib/gpu/testkit/multichunk_frame.h"
#include "openzl/common/vector.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/CParam.hpp"
#include "openzl/cpp/DCtx.hpp"
#include "openzl/cpp/FrameInfo.hpp"
#include "openzl/cpp/codecs/Conversion.hpp"
#include "openzl/cpp/codecs/Sentinel.hpp"
#include "openzl/decompress/dctx2.h"
#include "openzl/decompress/decode_frameheader.h"
#include "openzl/openzl.hpp"
#include "openzl/zl_common_types.h"
#include "openzl/zl_compress.h"
#include "openzl/zl_decompress.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

template <typename T>
std::string bytesOf(const std::vector<T>& values)
{
    return { reinterpret_cast<const char*>(values.data()),
             values.size() * sizeof(T) };
}

std::string deviceBytes(const void* src_d, size_t size)
{
    std::string bytes(size, '\0');
    if (size > 0) {
        ZL_CUDA_CHECK(
                cudaMemcpy(bytes.data(), src_d, size, cudaMemcpyDeviceToHost));
    }
    return bytes;
}

template <typename T>
T deviceScalar(const T* src_d)
{
    T value{};
    ZL_CUDA_CHECK(
            cudaMemcpy(&value, src_d, sizeof(value), cudaMemcpyDeviceToHost));
    return value;
}

template <typename T>
std::vector<T> makeValues(int nbBits, size_t n, uint64_t seed)
{
    std::mt19937_64 rng{ seed };
    std::vector<T> values(n);
    const uint64_t mask =
            nbBits == 64 ? ~uint64_t{ 0 } : (uint64_t{ 1 } << nbBits) - 1;
    for (T& v : values) {
        v = static_cast<T>(rng() & mask);
    }
    if (n > 0) {
        values[n / 2] = static_cast<T>(mask);
    }
    return values;
}

/// GPU decoding supports serial final outputs, so the frame converts serial
/// bytes to numeric elements before bitpack_int.
template <typename T>
std::string makeBitpackIntFrame(
        const std::vector<T>& values,
        size_t commentLength               = 0,
        ZL_TernaryParam compressedChecksum = ZL_TernaryParam_enable,
        ZL_TernaryParam contentChecksum    = ZL_TernaryParam_enable)
{
    Compressor compressor;
    const GraphID graph =
            nodes::ConvertSerialToNumLE{ static_cast<int>(sizeof(T)) }(
                    compressor, testkit::bitpackInt(compressor));
    compressor.selectStartingGraph(graph);

    CCtx cctx;
    cctx.refCompressor(compressor);
    cctx.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    cctx.setParameter(CParam::StoreOnExpansion, ZL_TernaryParam_disable);
    cctx.setParameter(CParam::MinStreamSize, -1);
    cctx.setParameter(CParam::CompressedChecksum, compressedChecksum);
    cctx.setParameter(CParam::ContentChecksum, contentChecksum);
    if (commentLength > 0) {
        const std::string comment(commentLength, 'b');
        EXPECT_FALSE(ZL_isError(ZL_CCtx_addHeaderComment(
                cctx.get(), comment.data(), comment.size())));
    }
    return cctx.compressOne(
            Input::refSerial(values.data(), values.size() * sizeof(T)));
}

void expectBitpackIntInEveryChunk(const std::string& frame)
{
    const std::vector<std::vector<uint32_t>> perChunk =
            testkit::standardCodecsPerChunk(frame);
    ASSERT_FALSE(perChunk.empty());
    for (size_t c = 0; c < perChunk.size(); ++c) {
        EXPECT_NE(
                std::find(
                        perChunk[c].begin(),
                        perChunk[c].end(),
                        static_cast<uint32_t>(
                                ZL_StandardTransformID_bitpack_int)),
                perChunk[c].end())
                << "chunk " << c << " missing bitpack_int codec";
    }
}

struct Chunk0Offsets {
    size_t storedStreamOffset  = 0;
    size_t bitpackHeaderOffset = 0;
};

/// Locates the first stored stream and the bitpack_int codec header in chunk 0.
std::optional<Chunk0Offsets> inspectBitpackIntChunk0(const std::string& frame)
{
    FrameInfo frameInfo{ std::string_view{ frame } };
    const ZL_Report headerSizeRes =
            ZL_getHeaderSize(frame.data(), frame.size());
    if (ZL_isError(headerSizeRes)) {
        ADD_FAILURE() << "ZL_getHeaderSize failed";
        return std::nullopt;
    }
    const size_t chunkOffset = ZL_validResult(headerSizeRes);
    DCtx dctx;
    if (ZL_isError(ZL_DCtx_setParameter(
                dctx.get(),
                ZL_DParam_enableCodecFusion,
                ZL_TernaryParam_disable))
        || ZL_isError(DCTX_initFromFrameInfo(dctx.get(), frameInfo.get()))) {
        ADD_FAILURE() << "DCtx initialization failed";
        return std::nullopt;
    }
    const ZL_RESULT_OF(DCTX_FrameChunkInfo) chunkRes = DCTX_prepareFrameChunk(
            dctx.get(), frame.data(), frame.size(), chunkOffset);
    if (ZL_RES_isError(chunkRes)) {
        ADD_FAILURE() << "DCTX_prepareFrameChunk failed";
        return std::nullopt;
    }
    const DCTX_FrameChunkInfo chunk = ZL_RES_value(chunkRes);
    const DFH_Struct* const dfh     = DCtx_getFrameHeader(dctx.get());
    if (dfh == nullptr) {
        ADD_FAILURE() << "DCtx_getFrameHeader returned nullptr";
        return std::nullopt;
    }
    const auto* const bytes = reinterpret_cast<const std::byte*>(frame.data());
    const PreparedGpuChunkView view{
        .dctx               = dctx.get(),
        .chunkStart         = bytes + chunkOffset,
        .transformHeaders_h = { bytes + chunkOffset + chunk.chunkHeaderSize,
                                dfh->totalTHSize },
    };
    const Result<DecodePlan> planRes = planDecode({ &view, 1 });
    if (planRes.isError()) {
        ADD_FAILURE() << "planDecode failed";
        return std::nullopt;
    }

    std::optional<size_t> storedOffset;
    for (const PlannedStream& stream : planRes.value().streams) {
        if (stream.storageClass == StorageClass::Stored) {
            storedOffset = chunkOffset + stream.storedOffset;
            break;
        }
    }
    std::optional<size_t> headerOffset;
    for (size_t n = 0; n < VECTOR_SIZE(dfh->nodes); ++n) {
        const DFH_NodeInfo& node = VECTOR_AT(dfh->nodes, n);
        if (node.trpid.trt == trt_standard
            && node.trpid.trid == ZL_StandardTransformID_bitpack_int) {
            headerOffset = chunkOffset + chunk.chunkHeaderSize + node.trhStart;
            break;
        }
    }
    if (!storedOffset.has_value() || !headerOffset.has_value()) {
        ADD_FAILURE() << "chunk 0 missing stored stream or bitpack_int header";
        return std::nullopt;
    }
    return Chunk0Offsets{ *storedOffset, *headerOffset };
}

std::string makeDurableUnsupportedSerialFrame(size_t numElts)
{
    std::vector<uint32_t> values(numElts);
    for (size_t i = 0; i < numElts; ++i) {
        values[i] = static_cast<uint32_t>(i % 300);
    }
    Compressor compressor;
    const GraphID sentinel = nodes::SentinelByte{}(
            compressor, graphs::Store{}(), graphs::Store{}());
    const GraphID graph = nodes::ConvertSerialToNumLE32{}(compressor, sentinel);
    return testkit::makeFrameWithGraph(
            compressor,
            graph,
            Input::refSerial(values.data(), values.size() * sizeof(uint32_t)));
}

template <typename T>
void expectDecodes(int nbBits, size_t n)
{
    const std::vector<T> values = makeValues<T>(
            nbBits, n, static_cast<uint64_t>(nbBits) * 1000 + sizeof(T));
    const std::string expected = bytesOf(values);
    const std::string frame    = makeBitpackIntFrame(values);
    expectBitpackIntInEveryChunk(frame);

    std::string cpuDecoded(expected.size(), '\0');
    const ZL_Report cpuReport = ZL_decompress(
            cpuDecoded.data(), cpuDecoded.size(), frame.data(), frame.size());
    ASSERT_FALSE(ZL_isError(cpuReport))
            << sizeof(T) << " bytes, " << nbBits << " bits";
    ASSERT_EQ(ZL_validResult(cpuReport), expected.size());
    ASSERT_EQ(cpuDecoded, expected);

    ZL_ErrorCode deviceCode = ZL_ErrorCode_no_error;
    ZL_ErrorCode hostCode   = ZL_ErrorCode_no_error;
    const std::string fromDevice =
            testkit::decompressOnGpu(frame, expected.size(), deviceCode);
    const std::string fromHost =
            testkit::decompressHostFrameOnGpu(frame, expected.size(), hostCode);

    ASSERT_EQ(deviceCode, ZL_ErrorCode_no_error)
            << sizeof(T) << " bytes, " << nbBits
            << " bits: " << ZL_ErrorCode_toString(deviceCode);
    ASSERT_EQ(hostCode, ZL_ErrorCode_no_error)
            << sizeof(T) << " bytes, " << nbBits
            << " bits: " << ZL_ErrorCode_toString(hostCode);
    EXPECT_EQ(fromDevice, cpuDecoded)
            << sizeof(T) << " bytes, " << nbBits << " bits";
    EXPECT_EQ(fromHost, cpuDecoded)
            << sizeof(T) << " bytes, " << nbBits << " bits";
}

TEST(BitpackIntEndToEndTest, DecodesNumericWidthsAndBoundaryBitCounts)
{
    for (const int bits : { 1, 2, 3, 4, 5, 6, 7, 8 }) {
        expectDecodes<uint8_t>(bits, 100003);
    }
    for (const int bits : { 1, 8, 9, 13, 15, 16 }) {
        expectDecodes<uint16_t>(bits, 70001);
    }
    for (const int bits : { 1, 8, 16, 17, 25, 31, 32 }) {
        expectDecodes<uint32_t>(bits, 50001);
    }
    for (const int bits : { 1, 8, 16, 32, 33, 57, 63, 64 }) {
        expectDecodes<uint64_t>(bits, 30001);
    }
    expectDecodes<uint32_t>(1, 0);
}

TEST(BitpackIntEndToEndTest, DecodesMultiChunkOddStoredOffsetAndUnalignedOutput)
{
    // Multi-chunk frame with distinct bit widths per chunk (>32 KiB each).
    {
        const size_t chunk0Elts      = 5003;
        const size_t chunk1Elts      = 5501;
        std::vector<uint64_t> values = makeValues<uint64_t>(13, chunk0Elts, 41);
        const std::vector<uint64_t> tail =
                makeValues<uint64_t>(64, chunk1Elts, 42);
        values.insert(values.end(), tail.begin(), tail.end());
        const std::string expected = bytesOf(values);

        Compressor compressor;
        const GraphID graph = nodes::ConvertSerialToNumLE64{}(
                compressor, testkit::bitpackInt(compressor));
        const std::string frame = testkit::makeMultiChunkFrame(
                compressor,
                {
                        testkit::ChunkSpec{ chunk0Elts * sizeof(uint64_t),
                                            graph },
                        testkit::ChunkSpec{ chunk1Elts * sizeof(uint64_t),
                                            graph },
                },
                Input::refSerial(
                        values.data(), values.size() * sizeof(uint64_t)));
        expectBitpackIntInEveryChunk(frame);

        ZL_ErrorCode code = ZL_ErrorCode_no_error;
        const std::string decoded =
                testkit::decompressOnGpu(frame, expected.size(), code);
        ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
        EXPECT_EQ(decoded, expected);
    }

    // Stored packed stream placed at a proven odd byte offset via frame header
    // comment, decoded into an unaligned (+1 byte) serial output buffer.
    {
        const std::vector<uint64_t> values = makeValues<uint64_t>(57, 1029, 99);
        const std::string expected         = bytesOf(values);
        std::string oddFrame;
        for (size_t commentLen = 0; commentLen < 16; ++commentLen) {
            std::string candidate = makeBitpackIntFrame(values, commentLen);
            const std::optional<Chunk0Offsets> offsets =
                    inspectBitpackIntChunk0(candidate);
            ASSERT_TRUE(offsets.has_value());
            if (offsets->storedStreamOffset % 2 == 1) {
                oddFrame = std::move(candidate);
                break;
            }
        }
        ASSERT_FALSE(oddFrame.empty());
        expectBitpackIntInEveryChunk(oddFrame);

        const CudaStream stream;
        const DevicePtr<std::byte> frame_d =
                deviceAlloc<std::byte>(oddFrame.size());
        ZL_CUDA_CHECK(cudaMemcpyAsync(
                frame_d.get(),
                oddFrame.data(),
                oddFrame.size(),
                cudaMemcpyHostToDevice,
                stream.get()));
        const DevicePtr<std::byte> dstBuf_d =
                deviceAlloc<std::byte>(expected.size() + 2);
        ZL_CUDA_CHECK(cudaMemsetAsync(
                dstBuf_d.get(), 0x5A, expected.size() + 2, stream.get()));
        void* dst_d      = dstBuf_d.get() + 1;
        const size_t cap = expected.size();
        size_t outSize   = 0;
        const ZL_GPU_Frame src{
            .src_d   = frame_d.get(),
            .src_h   = oddFrame.data(),
            .srcSize = oddFrame.size(),
        };
        const DevicePtr<uint32_t> status_d  = deviceAlloc<uint32_t>(1);
        const DevicePtr<uint64_t> failure_d = deviceAlloc<uint64_t>(1);
        ZL_CUDA_CHECK(cudaMemsetAsync(
                status_d.get(), 0xFF, sizeof(uint32_t), stream.get()));
        ZL_CUDA_CHECK(cudaMemsetAsync(
                failure_d.get(), 0, sizeof(uint64_t), stream.get()));
        ZL_GPU_DecodeStatus status{
            .failure_d       = failure_d.get(),
            .frameStatuses_d = status_d.get(),
            .cpuFallback_h   = nullptr,
        };
        const ZL_Report report = ZL_CUDA_decompress(
                &dst_d, &cap, &outSize, &src, 1, &status, stream.get());
        ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));

        ASSERT_FALSE(ZL_isError(report))
                << ZL_ErrorCode_toString(ZL_errorCode(report));
        EXPECT_EQ(ZL_validResult(report), 1u);
        EXPECT_EQ(outSize, expected.size());
        EXPECT_EQ(deviceScalar(status_d.get()), 0u);
        EXPECT_EQ(deviceScalar(failure_d.get()), 0u);
        EXPECT_EQ(
                deviceBytes(dstBuf_d.get(), expected.size() + 2),
                std::string("\x5A", 1) + expected + "\x5A");
    }
}

TEST(BitpackIntEndToEndTest, DecodesMixedBatchWithUnsupportedAndBrokenFrames)
{
    struct Case {
        std::string frame;
        size_t capacity;
        uint32_t expectedStatus;
        uint32_t expectedFallback;
        std::string expectedBytes;
    };

    std::vector<Case> cases;
    {
        const auto v        = makeValues<uint8_t>(5, 2053, 101);
        const std::string f = makeBitpackIntFrame(v);
        expectBitpackIntInEveryChunk(f);
        cases.push_back({ f, v.size(), 0u, 0u, bytesOf(v) });
    }
    {
        const auto v        = makeValues<uint16_t>(13, 2053, 102);
        const std::string f = makeBitpackIntFrame(v);
        expectBitpackIntInEveryChunk(f);
        cases.push_back({ f, v.size() * sizeof(uint16_t), 0u, 0u, bytesOf(v) });
    }
    {
        const auto v        = makeValues<uint32_t>(25, 2053, 103);
        const std::string f = makeBitpackIntFrame(v);
        expectBitpackIntInEveryChunk(f);
        cases.push_back({ f, v.size() * sizeof(uint32_t), 0u, 0u, bytesOf(v) });
    }
    {
        const auto v        = makeValues<uint64_t>(64, 1027, 104);
        const std::string f = makeBitpackIntFrame(v);
        expectBitpackIntInEveryChunk(f);
        cases.push_back({ f, v.size() * sizeof(uint64_t), 0u, 0u, bytesOf(v) });
    }
    // Empty bitpack_int frame.
    {
        const std::vector<uint32_t> empty;
        const std::string f = makeBitpackIntFrame(empty);
        expectBitpackIntInEveryChunk(f);
        cases.push_back({ f, 0u, 0u, 0u, {} });
    }
    // Frame 5: durable unsupported codec (SentinelByte, ID 18) -> CPU fallback.
    {
        const std::string f = makeDurableUnsupportedSerialFrame(512);
        cases.push_back(
                { f,
                  512 * sizeof(uint32_t),
                  ZL_ErrorCode_temporaryLibraryLimitation,
                  ZL_ErrorCode_temporaryLibraryLimitation,
                  {} });
    }
    // Frame 6: broken frame (capacity 1 byte short) -> failure word reports 6.
    {
        const auto v        = makeValues<uint32_t>(19, 128, 105);
        const std::string f = makeBitpackIntFrame(v);
        cases.push_back(
                { f,
                  v.size() * sizeof(uint32_t) - 1,
                  ZL_ErrorCode_dstCapacity_tooSmall,
                  0u,
                  {} });
    }
    // Frame 7: bitpack_int header mutated so nbBits > 8 * eltWidth (broken on
    // CPU and GPU).
    {
        const auto v  = makeValues<uint8_t>(5, 128, 106);
        std::string f = makeBitpackIntFrame(
                v, 0, ZL_TernaryParam_disable, ZL_TernaryParam_disable);
        const std::optional<Chunk0Offsets> offsets = inspectBitpackIntChunk0(f);
        ASSERT_TRUE(offsets.has_value());
        // eltWidth=1 (log2=0), nbBits=64 (0x3F): invalid because 64 > 8.
        f[offsets->bitpackHeaderOffset] = static_cast<char>(0x3F);
        ASSERT_TRUE(testkit::coreRejects(f));
        cases.push_back({ f, v.size(), ZL_ErrorCode_corruption, 0u, {} });
    }

    std::vector<std::string> frames;
    std::vector<size_t> capacities;
    frames.reserve(cases.size());
    capacities.reserve(cases.size());
    for (const Case& c : cases) {
        frames.push_back(c.frame);
        capacities.push_back(c.capacity);
    }

    const testkit::BatchReport report =
            testkit::decompressHostFrames(frames, capacities);
    ASSERT_FALSE(ZL_isError(report.result))
            << ZL_ErrorCode_toString(ZL_errorCode(report.result));
    EXPECT_EQ(ZL_validResult(report.result), 5u);
    EXPECT_EQ(
            ZL_GPU_failureCode(report.failure),
            ZL_ErrorCode_dstCapacity_tooSmall);
    EXPECT_EQ(ZL_GPU_failureFrameIndex(report.failure), 6u);

    for (size_t i = 0; i < cases.size(); ++i) {
        EXPECT_EQ(report.frameStatuses[i], cases[i].expectedStatus)
                << "frame " << i;
        EXPECT_EQ(report.cpuFallback[i], cases[i].expectedFallback)
                << "frame " << i;
        const std::string expectedOut = cases[i].expectedStatus == 0
                ? cases[i].expectedBytes
                : std::string(cases[i].capacity, '\0');
        EXPECT_EQ(report.buffers[i], expectedOut) << "frame " << i;
    }
}

} // namespace
} // namespace openzl::gpu
