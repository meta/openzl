// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

#include "contrib/gpu/src/decompress/tests/decompress_on_gpu.h"
#include "contrib/gpu/testkit/frame_factory.h"
#include "contrib/gpu/testkit/multichunk_frame.h"
#include "openzl/codecs/zl_split.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/FrameInfo.hpp"
#include "openzl/cpp/codecs/Conversion.hpp"
#include "openzl/decompress/dctx2.h"
#include "openzl/openzl.hpp"
#include "openzl/zl_data.h"
#include "openzl/zl_decompress.h"
#include "openzl/zl_errors.h"

namespace openzl::gpu {
namespace {

GraphID splitGraph(
        Compressor& compressor,
        ZL_Type type,
        std::initializer_list<size_t> sizes,
        GraphID successor = graphs::Store{}())
{
    const auto node = ZL_Compressor_registerSplitNode_withParams(
            compressor.get(), type, sizes.begin(), sizes.size());
    EXPECT_NE(node.nid, ZL_NODE_ILLEGAL.nid);
    return compressor.buildStaticGraph(node, { successor });
}

std::string makePayload(size_t size, unsigned seed)
{
    std::string bytes(size, '\0');
    for (char& byte : bytes) {
        seed = seed * 1664525u + 1013904223u;
        byte = static_cast<char>(seed >> 24);
    }
    return bytes;
}

std::string cpuDecode(const std::string& frame)
{
    const auto out = DCtx{}.decompressOne(frame);
    return out.contentSize() == 0
            ? std::string{}
            : std::string{ static_cast<const char*>(out.ptr()),
                           out.contentSize() };
}

void expectSplitN(
        const std::string& frame,
        uint32_t type,
        size_t expectedChunks = 1,
        size_t joinsPerChunk  = 1)
{
    // A final serial SplitN can be optimized away during CPU decoding.
    // Inspect the actual chunk headers so the assertion counts those nodes too.
    const FrameInfo info{ std::string_view{ frame } };
    DCtx parser;
    parser.unwrap(ZL_DCtx_setParameter(
            parser.get(),
            ZL_DParam_enableCodecFusion,
            ZL_TernaryParam_disable));
    parser.unwrap(DCTX_initFromFrameInfo(parser.get(), info.get()));
    size_t offset = parser.unwrap(ZL_getHeaderSize(frame.data(), frame.size()));
    for (size_t i = 0; i < expectedChunks; ++i) {
        ASSERT_LT(offset, frame.size()) << "chunk " << i;
        const auto chunk = DCTX_prepareFrameChunk(
                parser.get(), frame.data(), frame.size(), offset);
        ASSERT_FALSE(ZL_RES_isError(chunk))
                << ZL_ErrorCode_toString(ZL_RES_code(chunk));
        offset += ZL_RES_value(chunk).chunkSize;
        const auto* header = DCtx_getFrameHeader(parser.get());
        ASSERT_NE(header, nullptr);
        size_t joins = 0;
        for (size_t n = 0; n < VECTOR_SIZE(header->nodes); ++n) {
            const auto transform = VECTOR_AT(header->nodes, n).trpid;
            joins += transform.trt == trt_standard && transform.trid == type;
        }
        EXPECT_EQ(joins, joinsPerChunk) << "chunk " << i;
    }
    ASSERT_LT(offset, frame.size());
    EXPECT_EQ(frame.size() - offset, 1u); // End-of-frame marker.
    EXPECT_EQ(frame[offset], '\0');
}

TEST(SplitNEndToEndTest, DecodesCpuEncodedSerialStructAndNumericFrames)
{
    struct Case {
        ZL_Type type;
        uint32_t transform;
        size_t width;
    };
    for (const Case c : {
                 Case{ ZL_Type_serial, ZL_StandardTransformID_splitn, 1 },
                 Case{ ZL_Type_struct,
                       ZL_StandardTransformID_splitn_struct,
                       3 },
                 Case{ ZL_Type_struct,
                       ZL_StandardTransformID_splitn_struct,
                       33 },
                 Case{ ZL_Type_numeric, ZL_StandardTransformID_splitn_num, 1 },
                 Case{ ZL_Type_numeric, ZL_StandardTransformID_splitn_num, 2 },
                 Case{ ZL_Type_numeric, ZL_StandardTransformID_splitn_num, 4 },
                 Case{ ZL_Type_numeric, ZL_StandardTransformID_splitn_num, 8 },
         }) {
        SCOPED_TRACE(testing::Message() << c.transform << '/' << c.width);
        const size_t count = 6557;
        const auto raw     = makePayload(count * c.width, c.transform);
        Compressor compressor;
        auto graph = splitGraph(compressor, c.type, { 0, 5, 0, 31, 0 });
        // The GPU API writes a single serial output per frame. Exercise
        // typed SplitN as an intermediate node of a serial-output frame.
        if (c.type == ZL_Type_struct) {
            graph = nodes::ConvertSerialToStruct(static_cast<int>(c.width))(
                    compressor, graph);
        } else if (c.type == ZL_Type_numeric) {
            graph = nodes::ConvertSerialToNumLE(static_cast<int>(c.width))(
                    compressor, graph);
        }
        const auto frame = testkit::makeFrameWithGraph(
                compressor, graph, Input::refSerial(raw));
        expectSplitN(frame, c.transform);
        const auto expected = cpuDecode(frame);
        ASSERT_EQ(expected, raw);

        ZL_ErrorCode code = ZL_ErrorCode_no_error;
        const auto fromDevice =
                testkit::decompressOnGpu(frame, expected.size(), code);
        ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
        EXPECT_EQ(fromDevice, expected);
        const auto fromHost =
                testkit::decompressHostFrameOnGpu(frame, expected.size(), code);
        ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
        EXPECT_EQ(fromHost, expected);
    }
}

TEST(SplitNEndToEndTest, JoinsNestedSegmentsWithinEachChunk)
{
    constexpr size_t kFirstChunk  = 36001;
    constexpr size_t kSecondChunk = 44003;
    const auto raw                = makePayload(kFirstChunk + kSecondChunk, 23);
    Compressor compressor;
    const auto inner = splitGraph(compressor, ZL_Type_serial, { 31, 0 });
    const auto outer =
            splitGraph(compressor, ZL_Type_serial, { 16385, 0 }, inner);
    const auto frame = testkit::makeMultiChunkFrame(
            compressor,
            { { kFirstChunk, outer }, { kSecondChunk, outer } },
            Input::refSerial(raw.data(), raw.size()));
    expectSplitN(frame, ZL_StandardTransformID_splitn, 2, 3);
    const auto expected = cpuDecode(frame);
    ASSERT_EQ(expected, raw);
    ZL_ErrorCode code = ZL_ErrorCode_no_error;
    const auto actual = testkit::decompressOnGpu(frame, expected.size(), code);
    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_EQ(actual, expected);
}

TEST(SplitNEndToEndTest, DecodesAnEmptyTypedSplitNWithNoSegments)
{
    Compressor compressor;
    const auto node = ZL_Compressor_registerSplitNode_withParser(
            compressor.get(),
            ZL_Type_struct,
            [](ZL_SplitState*, const ZL_Input*) -> ZL_SplitInstructions {
                static constexpr size_t kUnused = 0;
                return { &kUnused, 0 };
            },
            nullptr);
    ASSERT_NE(node.nid, ZL_NODE_ILLEGAL.nid);
    const auto split = compressor.buildStaticGraph(node, { graphs::Store{}() });
    // A width greater than one must be read from the zero-input codec header.
    const auto graph = nodes::ConvertSerialToStruct(257)(compressor, split);
    const auto frame = testkit::makeFrameWithGraph(
            compressor, graph, Input::refSerial(""));
    expectSplitN(frame, ZL_StandardTransformID_splitn_struct);
    EXPECT_TRUE(cpuDecode(frame).empty());
    ZL_ErrorCode code = ZL_ErrorCode_no_error;
    EXPECT_TRUE(testkit::decompressOnGpu(frame, 0, code).empty());
    EXPECT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
}

TEST(SplitNEndToEndTest, BatchesShortFramesLongFramesAndJaggedSegments)
{
    constexpr size_t kGuardBytes = 29;
    std::vector<std::string> frames;
    std::vector<std::string> expected;
    std::vector<size_t> capacities;
    auto addFrame = [&](size_t size, std::initializer_list<size_t> segments) {
        const auto raw =
                makePayload(size, static_cast<unsigned>(frames.size()));
        Compressor compressor;
        const auto graph = splitGraph(compressor, ZL_Type_serial, segments);
        auto frame       = testkit::makeFrameWithGraph(
                compressor, graph, Input::refSerial(raw.data(), raw.size()));
        expectSplitN(frame, ZL_StandardTransformID_splitn);
        auto cpu = cpuDecode(frame);
        EXPECT_EQ(cpu, raw);
        capacities.push_back(cpu.size() + kGuardBytes);
        expected.push_back(std::move(cpu));
        frames.push_back(std::move(frame));
    };
    // Cross a planning-shard boundary. The long copies produce separate tiles
    // even when most frames contain only tiny segments.
    for (size_t i = 0; i < 67; ++i) {
        if (i == 17) {
            addFrame(256 * 1024 + 5, { 128 * 1024, 0 });
        } else if (i == 64) {
            addFrame(128 * 1024 + 71, { 5, 0, 128 * 1024, 0 });
        } else {
            addFrame(256 + i % 7, { 7, 0, 35, 0 });
        }
    }
    // Only one nonempty segment; the plan can use an input-backed stream.
    addFrame(513, { 0, 0, 0 });
    const auto report = testkit::decompressHostFrames(frames, capacities);
    ASSERT_FALSE(ZL_isError(report.result));
    EXPECT_EQ(ZL_validResult(report.result), frames.size());
    EXPECT_EQ(report.failure, 0u);
    EXPECT_EQ(report.frameStatuses, std::vector<uint32_t>(frames.size(), 0));
    EXPECT_EQ(report.cpuFallback, std::vector<uint32_t>(frames.size(), 0));
    ASSERT_EQ(report.buffers.size(), frames.size());
    for (size_t i = 0; i < frames.size(); ++i) {
        EXPECT_EQ(
                report.buffers[i], expected[i] + std::string(kGuardBytes, '\0'))
                << "frame " << i;
    }
}

TEST(SplitNEndToEndTest, BatchesManyCpuEncodedShortSegments)
{
    constexpr size_t kFrames     = 512;
    constexpr size_t kGuardBytes = 29;
    constexpr std::array<size_t, 4> kSizes{ 16, 32, 80, 128 };
    std::array<size_t, 64> segments;
    size_t bytes = 0;
    for (size_t i = 0; i < segments.size(); ++i) {
        segments[i] = kSizes[i % kSizes.size()];
        bytes += segments[i];
    }
    segments.back() = 0; // Instruct the encoder to emit the remaining bytes.
    Compressor compressor;
    const auto node = ZL_Compressor_registerSplitNode_withParams(
            compressor.get(), ZL_Type_serial, segments.data(), segments.size());
    ASSERT_NE(node.nid, ZL_NODE_ILLEGAL.nid);
    const auto graph = compressor.buildStaticGraph(node, { graphs::Store{}() });
    std::array<std::string, 2> variants, expected;
    for (size_t i = 0; i < variants.size(); ++i) {
        const auto raw = makePayload(bytes, static_cast<unsigned>(i));
        variants[i]    = testkit::makeFrameWithGraph(
                compressor, graph, Input::refSerial(raw));
        expectSplitN(variants[i], ZL_StandardTransformID_splitn);
        expected[i] = cpuDecode(variants[i]);
        ASSERT_EQ(expected[i], raw);
        expected[i].append(kGuardBytes, '\0');
    }
    std::vector<std::string> frames;
    frames.reserve(kFrames);
    for (size_t i = 0; i < kFrames; ++i) {
        frames.push_back(variants[i % variants.size()]);
    }
    const auto report = testkit::decompressHostFrames(
            frames, std::vector<size_t>(frames.size(), bytes + kGuardBytes));
    ASSERT_FALSE(ZL_isError(report.result))
            << ZL_ErrorCode_toString(ZL_errorCode(report.result));
    EXPECT_EQ(ZL_validResult(report.result), frames.size());
    EXPECT_EQ(report.failure, 0u);
    EXPECT_EQ(report.frameStatuses, std::vector<uint32_t>(frames.size(), 0));
    EXPECT_EQ(report.cpuFallback, std::vector<uint32_t>(frames.size(), 0));
    ASSERT_EQ(report.buffers.size(), frames.size());
    for (size_t i = 0; i < frames.size(); ++i) {
        EXPECT_EQ(report.buffers[i], expected[i % expected.size()])
                << "frame " << i;
    }
}

} // namespace
} // namespace openzl::gpu
