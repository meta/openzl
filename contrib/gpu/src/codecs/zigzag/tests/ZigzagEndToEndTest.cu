// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/zigzag/tests/zigzag_test_frames.h"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/decompress/gpu_decompress_cuda.h"
#include "contrib/gpu/src/decompress/tests/decompress_on_gpu.h"
#include "contrib/gpu/src/planning/decode_planner.hpp"
#include "contrib/gpu/testkit/frame_factory.h"
#include "contrib/gpu/testkit/frame_verifier.h"
#include "contrib/gpu/testkit/multichunk_frame.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/DCtx.hpp"
#include "openzl/cpp/FrameInfo.hpp"
#include "openzl/cpp/codecs/Conversion.hpp"
#include "openzl/cpp/codecs/Sentinel.hpp"
#include "openzl/cpp/codecs/Zigzag.hpp"
#include "openzl/decompress/dctx2.h"
#include "openzl/openzl.hpp"
#include "openzl/zl_decompress.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

std::string toString(const std::vector<std::byte>& bytes)
{
    return { reinterpret_cast<const char*>(bytes.data()), bytes.size() };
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

uint64_t deviceU64(const uint64_t* src_d)
{
    uint64_t value = 0;
    ZL_CUDA_CHECK(
            cudaMemcpy(&value, src_d, sizeof(value), cudaMemcpyDeviceToHost));
    return value;
}

/// Returns the byte offset from the start of @p frame to the first stored
/// stream in chunk 0, so a test can verify odd stored-stream offsets directly.
std::optional<size_t> firstStoredStreamFrameOffset(const std::string& frame)
{
    FrameInfo frameInfo{ std::string_view{ frame } };
    const ZL_Report headerSizeRes =
            ZL_getHeaderSize(frame.data(), frame.size());
    if (ZL_isError(headerSizeRes)) {
        ADD_FAILURE() << "ZL_getHeaderSize failed: "
                      << ZL_ErrorCode_toString(ZL_errorCode(headerSizeRes));
        return std::nullopt;
    }
    const size_t chunkOffset = ZL_validResult(headerSizeRes);
    DCtx dctx;
    if (ZL_isError(ZL_DCtx_setParameter(
                dctx.get(),
                ZL_DParam_enableCodecFusion,
                ZL_TernaryParam_disable))) {
        ADD_FAILURE() << "ZL_DCtx_setParameter failed";
        return std::nullopt;
    }
    if (ZL_isError(DCTX_initFromFrameInfo(dctx.get(), frameInfo.get()))) {
        ADD_FAILURE() << "DCTX_initFromFrameInfo failed";
        return std::nullopt;
    }
    const ZL_RESULT_OF(DCTX_FrameChunkInfo) chunkRes = DCTX_prepareFrameChunk(
            dctx.get(), frame.data(), frame.size(), chunkOffset);
    if (ZL_RES_isError(chunkRes)) {
        ADD_FAILURE() << "DCTX_prepareFrameChunk failed: "
                      << ZL_ErrorCode_toString(ZL_RES_code(chunkRes));
        return std::nullopt;
    }
    const DCTX_FrameChunkInfo chunk = ZL_RES_value(chunkRes);
    const DFH_Struct* const header  = DCtx_getFrameHeader(dctx.get());
    if (header == nullptr) {
        ADD_FAILURE() << "DCtx_getFrameHeader returned nullptr";
        return std::nullopt;
    }
    const auto* const bytes = reinterpret_cast<const std::byte*>(frame.data());
    const PreparedGpuChunkView view{
        .dctx               = dctx.get(),
        .chunkStart         = bytes + chunkOffset,
        .transformHeaders_h = { bytes + chunkOffset + chunk.chunkHeaderSize,
                                header->totalTHSize },
    };
    const Result<DecodePlan> planRes = planDecode({ &view, 1 });
    if (planRes.isError()) {
        ADD_FAILURE() << "planDecode failed: "
                      << ZL_ErrorCode_toString(ZL_errorCode(planRes.report()));
        return std::nullopt;
    }
    for (const PlannedStream& stream : planRes.value().streams) {
        if (stream.storageClass == StorageClass::Stored) {
            return chunkOffset + stream.storedOffset;
        }
    }
    ADD_FAILURE() << "no stored stream found in planned chunk";
    return std::nullopt;
}

/// Verifies every chunk of @p frame contains the zigzag standard transform.
void expectZigzagInEveryChunk(const std::string& frame)
{
    const std::vector<std::vector<uint32_t>> perChunk =
            testkit::standardCodecsPerChunk(frame);
    ASSERT_FALSE(perChunk.empty());
    for (size_t c = 0; c < perChunk.size(); ++c) {
        EXPECT_NE(
                std::find(
                        perChunk[c].begin(),
                        perChunk[c].end(),
                        static_cast<uint32_t>(ZL_StandardTransformID_zigzag)),
                perChunk[c].end())
                << "chunk " << c << " missing zigzag codec";
    }
}

/// Builds a serial-output frame containing SentinelByte (transform ID 18), a
/// standard codec outside GPU coverage, for mixed-batch CPU-fallback tests.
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

TEST(ZigzagEndToEndTest, DecodesAllWidthsAndBoundariesWithCpuParity)
{
    // Protects full GPU decompression through ZL_CUDA_decompress for all 4
    // zigzag widths (1, 2, 4, 8 bytes), signed boundaries, multi-chunk frames,
    // and both device-resident and host-only frames. Fails if any width falls
    // back to CPU, drops zigzag from the frame, or differs by any byte from
    // core's CPU decoder.
    for (const size_t width :
         { size_t{ 1 }, size_t{ 2 }, size_t{ 4 }, size_t{ 8 } }) {
        // Two chunks, each above ZL_MIN_CHUNK_SIZE (32768 bytes), with odd
        // element counts per chunk.
        const size_t chunk0Elts          = (36000 / width) | 1u;
        const size_t chunk1Elts          = (44000 / width) | 1u;
        const size_t totalElts           = chunk0Elts + chunk1Elts;
        const std::vector<std::byte> raw = test::makeZigzagValues(
                width, totalElts, static_cast<unsigned>(width + 30));
        const std::string expected = toString(raw);

        Compressor compressor;
        const GraphID zigzagGraph = compressor.buildStaticGraph(
                nodes::Zigzag::node, { graphs::Store{}() });
        const GraphID graph =
                nodes::ConvertSerialToNumLE{ static_cast<int>(width) }(
                        compressor, zigzagGraph);
        const std::string frame = testkit::makeMultiChunkFrame(
                compressor,
                {
                        testkit::ChunkSpec{ chunk0Elts * width, graph },
                        testkit::ChunkSpec{ chunk1Elts * width, graph },
                },
                Input::refSerial(raw.data(), raw.size()));
        expectZigzagInEveryChunk(frame);

        // Compare against core CPU decompression.
        std::string cpuDecoded(expected.size(), '\0');
        const ZL_Report cpuReport = ZL_decompress(
                cpuDecoded.data(),
                cpuDecoded.size(),
                frame.data(),
                frame.size());
        ASSERT_FALSE(ZL_isError(cpuReport)) << "width=" << width;
        ASSERT_EQ(ZL_validResult(cpuReport), expected.size());
        ASSERT_EQ(cpuDecoded, expected);

        ZL_ErrorCode deviceCode = ZL_ErrorCode_no_error;
        ZL_ErrorCode hostCode   = ZL_ErrorCode_no_error;
        const std::string fromDevice =
                testkit::decompressOnGpu(frame, expected.size(), deviceCode);
        const std::string fromHost = testkit::decompressHostFrameOnGpu(
                frame, expected.size(), hostCode);

        ASSERT_EQ(deviceCode, ZL_ErrorCode_no_error)
                << "width=" << width << ": "
                << ZL_ErrorCode_toString(deviceCode);
        ASSERT_EQ(hostCode, ZL_ErrorCode_no_error)
                << "width=" << width << ": " << ZL_ErrorCode_toString(hostCode);
        EXPECT_EQ(fromDevice, cpuDecoded) << "width=" << width;
        EXPECT_EQ(fromHost, cpuDecoded) << "width=" << width;
    }
}

TEST(ZigzagEndToEndTest, DecodesRealFramesWithOddStoredStreamByteOffsets)
{
    // Protects the kernel contract that a stored input stream can start at any
    // byte offset: OpenZL stores streams back to back without padding, so a
    // numeric stream of 2-, 4-, or 8-byte elements can start at an odd address.
    // Uses header comments to place the stored numeric stream at a proven odd
    // byte offset relative to the aligned frame buffer. Fails if an odd stored
    // stream offset faults or decodes differently from CPU.
    for (const size_t width : { size_t{ 2 }, size_t{ 4 }, size_t{ 8 } }) {
        const size_t numElts             = 5000 / width + 17;
        const std::vector<std::byte> raw = test::makeZigzagValues(
                width, numElts, static_cast<unsigned>(width + 90));
        const std::string expected = toString(raw);

        std::string oddFrame;
        for (size_t commentLen = 0; commentLen < 16; ++commentLen) {
            std::string candidate =
                    test::makeZigzagSerialFrame(raw, width, commentLen);
            const std::optional<size_t> offset =
                    firstStoredStreamFrameOffset(candidate);
            ASSERT_TRUE(offset.has_value());
            if (*offset % 2 == 1) {
                oddFrame = std::move(candidate);
                break;
            }
        }
        ASSERT_FALSE(oddFrame.empty())
                << "failed to find odd stored-stream offset for width="
                << width;
        expectZigzagInEveryChunk(oddFrame);

        ZL_ErrorCode code = ZL_ErrorCode_no_error;
        const std::string decoded =
                testkit::decompressOnGpu(oddFrame, expected.size(), code);

        ASSERT_EQ(code, ZL_ErrorCode_no_error)
                << "width=" << width << ": " << ZL_ErrorCode_toString(code);
        EXPECT_EQ(decoded, expected) << "width=" << width;
    }
}

TEST(ZigzagEndToEndTest,
     DecodesMixedBatchWithAllWidthsUnsupportedAndBrokenFrames)
{
    // Protects GPU dispatch in a mixed batch containing all 4 zigzag widths, an
    // empty zigzag frame, a durable unsupported standard codec (SentinelByte),
    // and a broken frame (dstCapacity_tooSmall). Fails if zigzag frames fall
    // back to CPU, if the unsupported frame sets the failure word, or if the
    // broken frame reports the wrong index or code.
    struct Case {
        std::string frame;
        size_t capacity;
        uint32_t expectedStatus;
        uint32_t expectedFallback;
        std::string expectedBytes;
    };

    std::vector<Case> cases;
    for (const size_t width :
         { size_t{ 1 }, size_t{ 2 }, size_t{ 4 }, size_t{ 8 } }) {
        const std::vector<std::byte> raw = test::makeZigzagValues(
                width, 4099, static_cast<unsigned>(width + 200));
        const std::string frame = test::makeZigzagSerialFrame(raw, width);
        expectZigzagInEveryChunk(frame);
        cases.push_back({ frame, raw.size(), 0u, 0u, toString(raw) });
    }
    // Empty zigzag frame (0 elements).
    {
        const std::vector<std::byte> empty;
        const std::string frame = test::makeZigzagSerialFrame(empty, 4);
        expectZigzagInEveryChunk(frame);
        cases.push_back({ frame, 0u, 0u, 0u, {} });
    }
    // Durable unsupported standard codec (SentinelByte, ID 18) -> CPU fallback.
    {
        const std::string unsupported = makeDurableUnsupportedSerialFrame(1000);
        cases.push_back(
                { unsupported,
                  1000 * sizeof(uint32_t),
                  ZL_ErrorCode_temporaryLibraryLimitation,
                  ZL_ErrorCode_temporaryLibraryLimitation,
                  {} });
    }
    // Broken frame (capacity 1 byte short) -> failure word reports index 6.
    {
        const std::vector<std::byte> raw = test::makeZigzagValues(4, 256, 77);
        const std::string frame          = test::makeZigzagSerialFrame(raw, 4);
        cases.push_back(
                { frame,
                  raw.size() - 1,
                  ZL_ErrorCode_dstCapacity_tooSmall,
                  0u,
                  {} });
    }

    const CudaStream stream;
    std::vector<DevicePtr<std::byte>> dstStorage;
    std::vector<void*> dsts_d;
    std::vector<size_t> capacities;
    std::vector<ZL_GPU_Frame> sources;
    for (const Case& c : cases) {
        sources.push_back(
                { .src_d   = nullptr,
                  .src_h   = c.frame.data(),
                  .srcSize = c.frame.size() });
        capacities.push_back(c.capacity);
        if (c.capacity > 0) {
            dstStorage.push_back(deviceAlloc<std::byte>(c.capacity));
            ZL_CUDA_CHECK(cudaMemsetAsync(
                    dstStorage.back().get(), 0x5A, c.capacity, stream.get()));
            dsts_d.push_back(dstStorage.back().get());
        } else {
            dsts_d.push_back(nullptr);
        }
    }

    std::vector<size_t> dstSizes(cases.size(), 999);
    std::vector<uint32_t> cpuFallback_h(cases.size(), 999);
    const DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(cases.size());
    const DevicePtr<uint64_t> failure_d  = deviceAlloc<uint64_t>(1);
    ZL_CUDA_CHECK(cudaMemsetAsync(
            statuses_d.get(),
            0xFF,
            cases.size() * sizeof(uint32_t),
            stream.get()));
    ZL_CUDA_CHECK(cudaMemsetAsync(
            failure_d.get(), 0, sizeof(uint64_t), stream.get()));

    ZL_GPU_DecodeStatus status{
        .failure_d       = failure_d.get(),
        .frameStatuses_d = statuses_d.get(),
        .cpuFallback_h   = cpuFallback_h.data(),
    };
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
    // Five zigzag frames (4 widths + empty) planned and decoded on GPU.
    EXPECT_EQ(ZL_validResult(result), 5u);

    std::vector<uint32_t> statuses_h(cases.size());
    ZL_CUDA_CHECK(cudaMemcpy(
            statuses_h.data(),
            statuses_d.get(),
            cases.size() * sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
    const uint64_t word = deviceU64(failure_d.get());
    EXPECT_EQ(ZL_GPU_failureCode(word), ZL_ErrorCode_dstCapacity_tooSmall);
    EXPECT_EQ(ZL_GPU_failureFrameIndex(word), 6u);

    for (size_t i = 0; i < cases.size(); ++i) {
        EXPECT_EQ(statuses_h[i], cases[i].expectedStatus) << "frame " << i;
        EXPECT_EQ(cpuFallback_h[i], cases[i].expectedFallback) << "frame " << i;
        EXPECT_EQ(dstSizes[i], cases[i].expectedBytes.size()) << "frame " << i;
        if (cases[i].capacity > 0) {
            const std::string expectedOut = cases[i].expectedStatus == 0
                    ? cases[i].expectedBytes
                    : std::string(cases[i].capacity, '\x5A');
            EXPECT_EQ(deviceBytes(dsts_d[i], cases[i].capacity), expectedOut)
                    << "frame " << i;
        }
    }
}

} // namespace
} // namespace openzl::gpu
