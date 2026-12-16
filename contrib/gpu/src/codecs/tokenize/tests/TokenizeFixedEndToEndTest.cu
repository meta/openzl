// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "contrib/gpu/src/decompress/tests/decompress_on_gpu.h"
#include "contrib/gpu/testkit/frame_factory.h"
#include "contrib/gpu/testkit/frame_verifier.h"
#include "contrib/gpu/testkit/graph_builders.h"
#include "openzl/openzl.hpp"

namespace openzl::gpu {
namespace {

/// @p count elements of @p width bytes, each one of 100 random tokens.
std::string tokensOf(size_t width, size_t count)
{
    std::mt19937_64 rng{ width };
    std::vector<std::string> alphabet(100);
    for (std::string& token : alphabet) {
        for (size_t b = 0; b < width; ++b) {
            token.push_back((char)rng());
        }
    }
    std::string raw;
    for (size_t i = 0; i < count; ++i) {
        raw += alphabet[rng() % alphabet.size()];
    }
    return raw;
}

TEST(TokenizeFixedEndToEndTest, DecodesStoredTokensOfTwoAndEightBytes)
{
    // Core tokenizes the struct elements with tokenize_fixed and stores the
    // alphabet and the indices, so the kernel reads both in place. Core's
    // encoder takes struct widths of 1, 2, 4, and 8 bytes. 2-byte elements,
    // the width of field_lz's tokens, can take the vector step, and 8-byte
    // elements decode element by element. This fails if planning, binding, or
    // the kernel table loses tokenize_fixed, so the frame falls back to the
    // CPU, or if a decoded byte differs.
    for (const size_t width : { 2, 8 }) {
        const std::string raw = tokensOf(width, 65537);
        Compressor compressor;
        const GraphID tokenize = testkit::node(
                compressor,
                ZL_NODE_TOKENIZE_STRUCT,
                { testkit::storeStruct(compressor),
                  testkit::storeNum(compressor) });
        const std::string frame = testkit::makeFrameWithGraph(
                compressor,
                nodes::ConvertSerialToStruct{ static_cast<int>(width) }(
                        compressor, tokenize),
                Input::refSerial(raw.data(), raw.size()));
        ASSERT_EQ(
                testkit::decodeGraphShape(frame),
                "5:b(36:s" + std::to_string(width) + "(6:s"
                        + std::to_string(width) + "(b),10:n1(b)))");
        ZL_ErrorCode code = ZL_ErrorCode_no_error;

        const std::string decoded =
                testkit::decompressOnGpu(frame, raw.size(), code);

        ASSERT_EQ(code, ZL_ErrorCode_no_error)
                << width << " bytes: " << ZL_ErrorCode_toString(code);
        EXPECT_EQ(decoded, raw) << width << " bytes";
    }
}

} // namespace
} // namespace openzl::gpu
