// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "contrib/gpu/src/decompress/tests/decompress_on_gpu.h"
#include "contrib/gpu/testkit/bytes.h"
#include "contrib/gpu/testkit/frame_factory.h"
#include "contrib/gpu/testkit/frame_verifier.h"
#include "contrib/gpu/testkit/graph_builders.h"
#include "openzl/common/wire_format.h"
#include "openzl/openzl.hpp"

namespace openzl::gpu {
namespace {

std::vector<uint32_t> allChunkCodecs(const std::string& frame)
{
    std::vector<uint32_t> codecs;
    for (const auto& chunk : testkit::standardCodecsPerChunk(frame)) {
        codecs.insert(codecs.end(), chunk.begin(), chunk.end());
    }
    return codecs;
}

bool contains(const std::vector<uint32_t>& codecs, uint32_t codec)
{
    return std::find(codecs.begin(), codecs.end(), codec) != codecs.end();
}

/// Decodes @p frame on the GPU and checks that it gives back @p raw.
void expectDecodesOnGpu(const std::string& frame, const std::string& raw)
{
    ZL_ErrorCode code = ZL_ErrorCode_no_error;

    const std::string decoded =
            testkit::decompressOnGpu(frame, raw.size(), code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error)
            << ZL_ErrorCode_toString(code) << ", codecs "
            << ::testing::PrintToString(allChunkCodecs(frame));
    EXPECT_EQ(decoded, raw);
}

/// @p count values, each @p base plus one of 50 offsets below 256.
template <typename T>
std::vector<T> valuesOf50(T base, size_t count)
{
    std::mt19937_64 rng{ sizeof(T) };
    std::vector<T> offsets(50);
    for (T& offset : offsets) {
        offset = (T)(rng() % 256);
    }
    std::vector<T> values(count);
    for (T& v : values) {
        v = (T)(base + offsets[rng() % offsets.size()]);
    }
    return values;
}

/// A frame of @p values tokenized by core with a sorted alphabet. The
/// alphabet is delta-encoded and stored, and the indices are stored.
template <typename T>
std::string tokenizeThenDeltaFrame(const std::vector<T>& values)
{
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID tokenize = testkit::tokenize(
            compressor,
            testkit::delta(compressor, testkit::store()),
            testkit::store());
    return testkit::makeFrameWithGraph(
            compressor,
            nodes::ConvertSerialToNumLE{ static_cast<int>(sizeof(T)) }(
                    compressor, tokenize),
            Input::refSerial(values.data(), values.size() * sizeof(T)));
}

TEST(DeltaIntEndToEndTest, DecodesATokenizeAlphabetThatDeltaEncodes)
{
    // The test frames tokenize values with a small alphabet, and
    // delta-encode the sorted alphabet. The delta_int output is then a
    // workspace stream that tokenize_numeric reads. This fails if planning,
    // binding, or the kernel table loses delta_int, so the frame falls back
    // to the CPU, or if a decoded value differs.
    const std::vector<uint32_t> u32 =
            valuesOf50<uint32_t>(3'000'000'000U, 100003);
    const std::vector<uint8_t> u8 = valuesOf50<uint8_t>(0, 100003);
    const std::string raw32       = testkit::toLittleEndianBytes(u32);
    const std::string raw8        = testkit::toLittleEndianBytes(u8);
    const std::string frame32     = tokenizeThenDeltaFrame(u32);
    const std::string frame8      = tokenizeThenDeltaFrame(u8);

    for (const std::string& frame : { frame32, frame8 }) {
        const std::vector<uint32_t> codecs = allChunkCodecs(frame);
        ASSERT_TRUE(contains(codecs, ZL_StandardTransformID_tokenize_numeric))
                << ::testing::PrintToString(codecs);
        ASSERT_TRUE(contains(codecs, ZL_StandardTransformID_delta_int))
                << ::testing::PrintToString(codecs);
    }
    expectDecodesOnGpu(frame32, raw32);
    expectDecodesOnGpu(frame8, raw8);
}

/// A frame of @p values delta-encoded by core's delta_int node and stored.
template <typename T>
std::string deltaFrame(const std::vector<T>& values)
{
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID delta =
            compressor.buildStaticGraph(ZL_NODE_DELTA_INT, { ZL_GRAPH_STORE });
    return testkit::makeFrameWithGraph(
            compressor,
            nodes::ConvertSerialToNumLE{ static_cast<int>(sizeof(T)) }(
                    compressor, delta),
            Input::refSerial(values.data(), values.size() * sizeof(T)));
}

TEST(DeltaIntEndToEndTest, DecodesALargeRunThatSpansManyBlocks)
{
    // Increasing timestamps delta-encode into one run of millions of values,
    // which many blocks decode with a look-back across their tiles. The frame
    // stores the deltas, so the kernel reads them in place at any byte
    // offset. This fails if the tiles of the run lose their order, or if the
    // decode falls back to the CPU.
    std::mt19937_64 rng{ 11 };
    std::vector<uint64_t> u64(3000017);
    uint64_t t = uint64_t{ 1 } << 60;
    for (uint64_t& v : u64) {
        t += rng() % 1000;
        v = t;
    }
    std::vector<uint32_t> u32(u64.size());
    for (size_t i = 0; i < u64.size(); ++i) {
        u32[i] = (uint32_t)u64[i];
    }

    expectDecodesOnGpu(deltaFrame(u64), testkit::toLittleEndianBytes(u64));
    expectDecodesOnGpu(deltaFrame(u32), testkit::toLittleEndianBytes(u32));
}

} // namespace
} // namespace openzl::gpu
