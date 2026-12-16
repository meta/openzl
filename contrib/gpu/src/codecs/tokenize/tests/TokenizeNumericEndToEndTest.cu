// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "contrib/gpu/src/decompress/tests/decompress_on_gpu.h"
#include "contrib/gpu/testkit/bytes.h"
#include "contrib/gpu/testkit/frame_factory.h"
#include "openzl/compress/private_nodes.h"
#include "openzl/openzl.hpp"
#include "openzl/zl_reflection.h"

namespace openzl::gpu {
namespace {

using testkit::decompressOnGpu;

/// A frame of @p values tokenized by core, with alphabet and indices stored.
/// GPU decoding supports only a serial output, so the graph converts first.
template <typename T>
std::string tokenizeFrame(const std::vector<T>& values, bool checksums = true)
{
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    if (!checksums) {
        compressor.setParameter(
                CParam::ContentChecksum, ZL_TernaryParam_disable);
        compressor.setParameter(
                CParam::CompressedChecksum, ZL_TernaryParam_disable);
    }
    const GraphID tokenize = compressor.buildStaticGraph(
            ZL_NODE_TOKENIZE_NUMERIC, { ZL_GRAPH_STORE, ZL_GRAPH_STORE });
    return testkit::makeFrameWithGraph(
            compressor,
            nodes::ConvertSerialToNumLE{ static_cast<int>(sizeof(T)) }(
                    compressor, tokenize),
            Input::refSerial(values.data(), values.size() * sizeof(T)));
}

template <typename T>
void expectDecodes(size_t cardinality, size_t n)
{
    std::mt19937_64 rng{ cardinality * 10 + sizeof(T) };
    std::vector<T> alphabet(cardinality);
    for (T& v : alphabet) {
        v = (T)rng();
    }
    std::vector<T> values(n);
    for (T& v : values) {
        v = alphabet[rng() % cardinality];
    }
    const std::string frame = tokenizeFrame(values);
    ZL_ErrorCode code       = ZL_ErrorCode_no_error;

    const std::string decoded = decompressOnGpu(frame, n * sizeof(T), code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error)
            << sizeof(T) << " bytes, " << cardinality
            << " values: " << ZL_ErrorCode_toString(code);
    EXPECT_EQ(decoded, testkit::toLittleEndianBytes(values))
            << sizeof(T) << " bytes, " << cardinality << " values";
}

TEST(TokenizeNumericEndToEndTest, DecodesEveryValueWidthAndCoreIndexWidth)
{
    // 4-byte values with 1-byte indices (at most 256 values) take the vector
    // step when the frame places their streams aligned, and the element step
    // otherwise. Core's encoder writes 1-, 2-, or 4-byte indices, never 8.
    for (const size_t card : { 2, 200, 3000 }) {
        expectDecodes<uint8_t>(card > 256 ? 256 : card, 100003);
        expectDecodes<uint16_t>(card, 100003);
        expectDecodes<uint32_t>(card, 100003);
        expectDecodes<uint64_t>(card, 100003);
    }
    expectDecodes<uint32_t>(70000, 300001);
}

TEST(TokenizeNumericEndToEndTest, DecodesAnIndexPastTheAlphabetAsCoreDoes)
{
    // The frame stores the 1-byte indices, so the test can change one.
    std::vector<uint32_t> values(1000);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = (uint32_t)(i % 5 + 1) * 1000003u; // no zero symbol
    }
    std::string frame = tokenizeFrame(values, /* checksums */ false);
    std::unique_ptr<ZL_ReflectionCtx, decltype(&ZL_ReflectionCtx_free)> owner{
        ZL_ReflectionCtx_create(), &ZL_ReflectionCtx_free
    };
    ZL_ReflectionCtx* const rctx = owner.get();
    ASSERT_FALSE(ZL_isError(ZL_ReflectionCtx_setCompressedFrame(
            rctx, frame.data(), frame.size())));
    std::string indices;
    for (size_t i = 0; i < ZL_ReflectionCtx_getNumCodecs_lastChunk(rctx); ++i) {
        const ZL_CodecInfo* const codec =
                ZL_ReflectionCtx_getCodec_lastChunk(rctx, i);
        for (size_t o = 0; o < ZL_CodecInfo_getNumOutputs(codec); ++o) {
            const ZL_DataInfo* const d = ZL_CodecInfo_getOutput(codec, o);
            if (ZL_DataInfo_getNumElts(d) == values.size()
                && ZL_DataInfo_getEltWidth(d) == 1) {
                indices.assign(
                        static_cast<const char*>(ZL_DataInfo_getDataPtr(d)),
                        ZL_DataInfo_getContentSize(d));
            }
        }
    }
    owner.reset();
    ASSERT_EQ(indices.size(), values.size());
    const size_t indexAt = frame.find(indices);
    ASSERT_NE(indexAt, std::string::npos) << "the indices are not stored";
    // Index 1 points at the second alphabet value, so the change shows in the
    // output.
    frame[indexAt + 1]         = (char)0xFF;
    const std::string expected = DCtx().decompressSerial(frame);
    ASSERT_EQ(
            expected.substr(4, 4),
            testkit::toLittleEndianBytes(std::vector<uint32_t>{ 1000003u }));
    ZL_ErrorCode code = ZL_ErrorCode_no_error;

    const std::string decoded = decompressOnGpu(frame, expected.size(), code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_EQ(decoded, expected);
}

} // namespace
} // namespace openzl::gpu
