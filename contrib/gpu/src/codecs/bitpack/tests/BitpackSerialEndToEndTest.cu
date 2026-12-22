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

std::string makeSerialBytes(int nbBits, size_t n, uint64_t seed)
{
    std::mt19937_64 rng{ seed };
    const uint32_t mask = (1u << nbBits) - 1u;
    std::string raw(n, '\0');
    for (char& c : raw) {
        c = static_cast<char>(rng() & mask);
    }
    if (n > 0) {
        raw[n / 2] = static_cast<char>(mask);
    }
    return raw;
}

std::string makeBitpackSerialFrame(
        const std::string& raw,
        size_t commentLength               = 0,
        ZL_TernaryParam compressedChecksum = ZL_TernaryParam_enable,
        ZL_TernaryParam contentChecksum    = ZL_TernaryParam_enable)
{
    Compressor compressor;
    compressor.selectStartingGraph(testkit::bitpackSerial(compressor));

    CCtx cctx;
    cctx.refCompressor(compressor);
    cctx.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    cctx.setParameter(CParam::StoreOnExpansion, ZL_TernaryParam_disable);
    cctx.setParameter(CParam::MinStreamSize, -1);
    cctx.setParameter(CParam::CompressedChecksum, compressedChecksum);
    cctx.setParameter(CParam::ContentChecksum, contentChecksum);
    if (commentLength > 0) {
        const std::string comment(commentLength, 's');
        EXPECT_FALSE(ZL_isError(ZL_CCtx_addHeaderComment(
                cctx.get(), comment.data(), comment.size())));
    }
    return cctx.compressOne(Input::refSerial(raw.data(), raw.size()));
}

void expectBitpackSerialInEveryChunk(const std::string& frame)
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
                                ZL_StandardTransformID_bitpack_serial)),
                perChunk[c].end())
                << "chunk " << c << " missing bitpack_serial codec";
    }
}

struct Chunk0Offsets {
    size_t storedStreamOffset  = 0;
    size_t bitpackHeaderOffset = 0;
};

/// Locates the first stored stream and the bitpack_serial codec header in
/// chunk 0.
std::optional<Chunk0Offsets> inspectBitpackSerialChunk0(
        const std::string& frame)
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
            && node.trpid.trid == ZL_StandardTransformID_bitpack_serial) {
            headerOffset = chunkOffset + chunk.chunkHeaderSize + node.trhStart;
            break;
        }
    }
    if (!storedOffset.has_value() || !headerOffset.has_value()) {
        ADD_FAILURE()
                << "chunk 0 missing stored stream or bitpack_serial header";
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

void expectDecodesSerial(int nbBits, size_t n)
{
    const std::string raw = makeSerialBytes(
            nbBits, n, static_cast<uint64_t>(nbBits) * 1009 + n);
    const std::string frame = makeBitpackSerialFrame(raw);
    ASSERT_EQ(testkit::decodeGraphShape(frame), "27:b(b)");

    std::string cpuDecoded(raw.size(), '\0');
    const ZL_Report cpuReport = ZL_decompress(
            cpuDecoded.data(), cpuDecoded.size(), frame.data(), frame.size());
    ASSERT_FALSE(ZL_isError(cpuReport)) << nbBits << " bits, " << n << " bytes";
    ASSERT_EQ(ZL_validResult(cpuReport), raw.size());
    ASSERT_EQ(cpuDecoded, raw);

    ZL_ErrorCode deviceCode = ZL_ErrorCode_no_error;
    ZL_ErrorCode hostCode   = ZL_ErrorCode_no_error;
    const std::string fromDevice =
            testkit::decompressOnGpu(frame, raw.size(), deviceCode);
    const std::string fromHost =
            testkit::decompressHostFrameOnGpu(frame, raw.size(), hostCode);

    ASSERT_EQ(deviceCode, ZL_ErrorCode_no_error)
            << nbBits << " bits, " << n
            << " bytes: " << ZL_ErrorCode_toString(deviceCode);
    ASSERT_EQ(hostCode, ZL_ErrorCode_no_error)
            << nbBits << " bits, " << n
            << " bytes: " << ZL_ErrorCode_toString(hostCode);
    EXPECT_EQ(fromDevice, cpuDecoded) << nbBits << " bits, " << n << " bytes";
    EXPECT_EQ(fromHost, cpuDecoded) << nbBits << " bits, " << n << " bytes";
}

TEST(BitpackSerialEndToEndTest, DecodesEveryBitWidthEndToEnd)
{
    for (const int bits : { 1, 2, 3, 4, 5, 6, 7, 8 }) {
        expectDecodesSerial(bits, 100003);
    }
    expectDecodesSerial(1, 0);
}

TEST(BitpackSerialEndToEndTest, DecodesMultiChunkOddStoredOffsetAndMixedBatch)
{
    // Multi-chunk frame with distinct bit widths per chunk (>32 KiB each).
    {
        const size_t chunk0Bytes = 36003;
        const size_t chunk1Bytes = 40007;
        const std::string raw    = makeSerialBytes(3, chunk0Bytes, 51)
                + makeSerialBytes(7, chunk1Bytes, 52);
        Compressor compressor;
        const GraphID graph     = testkit::bitpackSerial(compressor);
        const std::string frame = testkit::makeMultiChunkFrame(
                compressor,
                {
                        testkit::ChunkSpec{ chunk0Bytes, graph },
                        testkit::ChunkSpec{ chunk1Bytes, graph },
                },
                Input::refSerial(raw.data(), raw.size()));
        expectBitpackSerialInEveryChunk(frame);

        ZL_ErrorCode code = ZL_ErrorCode_no_error;
        const std::string decoded =
                testkit::decompressOnGpu(frame, raw.size(), code);
        ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
        EXPECT_EQ(decoded, raw);
    }

    // Stored packed stream placed at a proven odd device byte offset decoded
    // into an unaligned destination buffer.
    {
        const std::string raw = makeSerialBytes(5, 4099, 53);
        std::string oddFrame;
        for (size_t commentLen = 0; commentLen < 16; ++commentLen) {
            std::string candidate = makeBitpackSerialFrame(raw, commentLen);
            const std::optional<Chunk0Offsets> offsets =
                    inspectBitpackSerialChunk0(candidate);
            ASSERT_TRUE(offsets.has_value());
            if (offsets->storedStreamOffset % 2 == 1) {
                oddFrame = std::move(candidate);
                break;
            }
        }
        ASSERT_FALSE(oddFrame.empty());
        expectBitpackSerialInEveryChunk(oddFrame);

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
                deviceAlloc<std::byte>(raw.size() + 2);
        ZL_CUDA_CHECK(cudaMemsetAsync(
                dstBuf_d.get(), 0x5A, raw.size() + 2, stream.get()));
        void* dst_d      = dstBuf_d.get() + 1;
        const size_t cap = raw.size();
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
        EXPECT_EQ(outSize, raw.size());
        EXPECT_EQ(deviceScalar(status_d.get()), 0u);
        EXPECT_EQ(deviceScalar(failure_d.get()), 0u);
        EXPECT_EQ(
                deviceBytes(dstBuf_d.get(), raw.size() + 2),
                std::string("\x5A", 1) + raw + "\x5A");
    }

    // Mixed batch combining bitpack_serial, bitpack_int, empty serial,
    // unsupported SentinelByte, dstCapacity_tooSmall, and a bitpack_serial
    // header mutated to eltWidth == 2 (header_unknown on CPU and GPU).
    struct Case {
        std::string frame;
        size_t capacity;
        uint32_t expectedStatus;
        uint32_t expectedFallback;
        std::string expectedBytes;
    };

    std::vector<Case> cases;
    {
        const std::string raw   = makeSerialBytes(3, 4099, 201);
        const std::string frame = makeBitpackSerialFrame(raw);
        expectBitpackSerialInEveryChunk(frame);
        cases.push_back({ frame, raw.size(), 0u, 0u, raw });
    }
    {
        const std::string raw   = makeSerialBytes(8, 2051, 202);
        const std::string frame = makeBitpackSerialFrame(raw);
        expectBitpackSerialInEveryChunk(frame);
        cases.push_back({ frame, raw.size(), 0u, 0u, raw });
    }
    {
        const std::string frame = makeBitpackSerialFrame({});
        expectBitpackSerialInEveryChunk(frame);
        cases.push_back({ frame, 0u, 0u, 0u, {} });
    }
    // Coexistence with bitpack_int in the same batch.
    {
        std::vector<uint32_t> vals(1027);
        for (size_t i = 0; i < vals.size(); ++i) {
            vals[i] = static_cast<uint32_t>((i * 19u) & 0x1FFFFu);
        }
        Compressor c;
        const std::string frame = testkit::makeFrameWithGraph(
                c,
                nodes::ConvertSerialToNumLE32{}(c, testkit::bitpackInt(c)),
                Input::refSerial(vals.data(), vals.size() * sizeof(uint32_t)));
        const std::string expected(
                reinterpret_cast<const char*>(vals.data()),
                vals.size() * sizeof(uint32_t));
        cases.push_back({ frame, expected.size(), 0u, 0u, expected });
    }
    // Frame 4: unsupported SentinelByte -> CPU fallback.
    {
        const std::string frame = makeDurableUnsupportedSerialFrame(512);
        cases.push_back(
                { frame,
                  512 * sizeof(uint32_t),
                  ZL_ErrorCode_temporaryLibraryLimitation,
                  ZL_ErrorCode_temporaryLibraryLimitation,
                  {} });
    }
    // Frame 5: broken bitpack_serial header declaring eltWidth == 2 (log2 = 1,
    // nbBits = 8 -> 0x47), checksums disabled.
    {
        const std::string raw = makeSerialBytes(8, 128, 203);
        std::string frame     = makeBitpackSerialFrame(
                raw, 0, ZL_TernaryParam_disable, ZL_TernaryParam_disable);
        const std::optional<Chunk0Offsets> offsets =
                inspectBitpackSerialChunk0(frame);
        ASSERT_TRUE(offsets.has_value());
        frame[offsets->bitpackHeaderOffset] = static_cast<char>(0x47);
        std::string cpuOut(raw.size(), '\0');
        ASSERT_EQ(
                ZL_errorCode(ZL_decompress(
                        cpuOut.data(),
                        cpuOut.size(),
                        frame.data(),
                        frame.size())),
                ZL_ErrorCode_header_unknown);
        cases.push_back(
                { frame, raw.size(), ZL_ErrorCode_header_unknown, 0u, {} });
    }
    // Frame 6: capacity too small.
    {
        const std::string raw   = makeSerialBytes(5, 128, 204);
        const std::string frame = makeBitpackSerialFrame(raw);
        cases.push_back(
                { frame,
                  raw.size() - 1,
                  ZL_ErrorCode_dstCapacity_tooSmall,
                  0u,
                  {} });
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
    EXPECT_EQ(ZL_validResult(report.result), 4u);
    EXPECT_EQ(ZL_GPU_failureCode(report.failure), ZL_ErrorCode_header_unknown);
    EXPECT_EQ(ZL_GPU_failureFrameIndex(report.failure), 5u);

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
