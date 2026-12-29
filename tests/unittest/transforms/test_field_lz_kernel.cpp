// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "openzl/codecs/lz/common_field_lz.h"
#include "openzl/zl_errors.h"

namespace {

void* testAlloc(void* opaque, size_t size)
{
    auto* buffers =
            static_cast<std::vector<std::unique_ptr<uint8_t[]>>*>(opaque);
    buffers->emplace_back(new uint8_t[size]);
    return buffers->back().get();
}

struct FieldLzSequences {
    std::vector<uint8_t> literals;
    std::vector<uint16_t> tokens;
    std::vector<uint32_t> offsets;
    std::vector<uint32_t> extraLiteralLengths;
    std::vector<uint32_t> extraMatchLengths;

    ZL_FieldLz_InSequences view(size_t eltWidth) const
    {
        return {
            .literalElts           = literals.data(),
            .nbLiteralElts         = literals.size() / eltWidth,
            .tokens                = tokens.data(),
            .nbTokens              = tokens.size(),
            .offsets               = offsets.data(),
            .nbOffsets             = offsets.size(),
            .extraLiteralLengths   = extraLiteralLengths.data(),
            .nbExtraLiteralLengths = extraLiteralLengths.size(),
            .extraMatchLengths     = extraMatchLengths.data(),
            .nbExtraMatchLengths   = extraMatchLengths.size(),
        };
    }
};

// Generates blocks of fields drawn from a small set of random blocks so the
// match finder emits many sequences with new (non-repeat) offsets.
std::vector<uint8_t> generateFields(size_t nbElts, size_t eltWidth)
{
    constexpr size_t kBlockElts = 8;
    constexpr size_t kNbBlocks  = 16;
    size_t const blockBytes     = kBlockElts * eltWidth;
    std::mt19937 gen(0xF1E1D);
    std::uniform_int_distribution<size_t> pick(0, kNbBlocks - 1);
    std::vector<uint8_t> blocks(kNbBlocks * blockBytes);
    for (auto& b : blocks) {
        b = (uint8_t)gen();
    }
    std::vector<uint8_t> src(nbElts * eltWidth);
    for (size_t i = 0; i < src.size(); i += blockBytes) {
        memcpy(src.data() + i,
               blocks.data() + pick(gen) * blockBytes,
               std::min(blockBytes, src.size() - i));
    }
    return src;
}

FieldLzSequences compressFields(
        std::vector<uint8_t> const& src,
        size_t eltWidth)
{
    size_t const nbElts   = src.size() / eltWidth;
    size_t const maxNbSeq = ZL_FieldLz_maxNbSequences(nbElts, eltWidth);
    FieldLzSequences seqs;
    seqs.literals.resize(src.size());
    seqs.tokens.resize(maxNbSeq);
    seqs.offsets.resize(maxNbSeq);
    seqs.extraLiteralLengths.resize(maxNbSeq);
    seqs.extraMatchLengths.resize(maxNbSeq);

    ZL_FieldLz_OutSequences out = {
        .literalElts           = seqs.literals.data(),
        .nbLiteralElts         = 0,
        .literalEltsCapacity   = nbElts,
        .tokens                = seqs.tokens.data(),
        .nbTokens              = 0,
        .offsets               = seqs.offsets.data(),
        .nbOffsets             = 0,
        .extraLiteralLengths   = seqs.extraLiteralLengths.data(),
        .nbExtraLiteralLengths = 0,
        .extraMatchLengths     = seqs.extraMatchLengths.data(),
        .nbExtraMatchLengths   = 0,
        .sequencesCapacity     = maxNbSeq,
    };
    std::vector<std::unique_ptr<uint8_t[]>> buffers;
    ZL_Report const ret = ZS2_FieldLz_compress(
            &out, src.data(), nbElts, eltWidth, 3, { testAlloc, &buffers });
    EXPECT_FALSE(ZL_isError(ret));

    seqs.literals.resize(out.nbLiteralElts * eltWidth);
    seqs.tokens.resize(out.nbTokens);
    seqs.offsets.resize(out.nbOffsets);
    seqs.extraLiteralLengths.resize(out.nbExtraLiteralLengths);
    seqs.extraMatchLengths.resize(out.nbExtraMatchLengths);
    return seqs;
}

// FieldLZ's encoder supports field widths 2, 4 and 8.
class FieldLzDecodeTest : public ::testing::TestWithParam<size_t> {};

TEST_P(FieldLzDecodeTest, RoundTrip)
{
    size_t const eltWidth = GetParam();
    size_t const nbElts   = 4096;
    auto const src        = generateFields(nbElts, eltWidth);
    auto const seqs       = compressFields(src, eltWidth);
    ASSERT_GE(seqs.offsets.size(), 3u);

    std::vector<uint8_t> dst(src.size());
    auto const view = seqs.view(eltWidth);
    ZL_Report const ret =
            ZS2_FieldLz_decompress(dst.data(), nbElts, eltWidth, &view);
    ASSERT_FALSE(ZL_isError(ret));
    EXPECT_EQ(ZL_validResult(ret), nbElts);
    EXPECT_EQ(dst, src);
}

// A match offset of zero would copy the destination onto itself, leaving
// bytes that no decoder wrote in the output. Zero offsets are invalid (the
// encoder only emits non-zero offsets), and so are offsets that become zero
// once scaled by the field width. The decoder must reject both at every
// position, so each of its decoding loops is covered.
TEST_P(FieldLzDecodeTest, ZeroOffsetIsRejected)
{
    size_t const eltWidth = GetParam();
    size_t const nbElts   = 4096;
    auto const src        = generateFields(nbElts, eltWidth);
    auto const seqs       = compressFields(src, eltWidth);
    size_t const nbOffs   = seqs.offsets.size();
    ASSERT_GE(nbOffs, 3u);

    // The second value wraps to zero in 32 bits once scaled by eltWidth.
    std::vector<uint32_t> const badValues = {
        0, uint32_t(1) << (32 - __builtin_ctzll(eltWidth))
    };

    for (size_t pos = 0; pos < nbOffs; ++pos) {
        for (uint32_t bad : badValues) {
            auto corrupted         = seqs;
            corrupted.offsets[pos] = bad;
            std::vector<uint8_t> dst(src.size(), 0xA5);
            auto const view = corrupted.view(eltWidth);
            ZL_Report const ret =
                    ZS2_FieldLz_decompress(dst.data(), nbElts, eltWidth, &view);
            EXPECT_TRUE(ZL_isError(ret))
                    << "eltWidth=" << eltWidth << " pos=" << pos << "/"
                    << nbOffs << " offset=" << bad;
        }
    }
}

// An empty input may come with a NULL pointer (e.g. a typed ref created from
// NULL with 0 elements). The compressor must not hand it to the match finder.
TEST_P(FieldLzDecodeTest, EmptyNullInput)
{
    size_t const eltWidth = GetParam();
    for (int level : { 1, 3 }) {
        uint8_t literals[8];
        uint16_t tokens[1];
        uint32_t offsets[1], extraLiteralLengths[1], extraMatchLengths[1];
        ZL_FieldLz_OutSequences out = {
            .literalElts           = literals,
            .nbLiteralElts         = 1,
            .literalEltsCapacity   = 0,
            .tokens                = tokens,
            .nbTokens              = 1,
            .offsets               = offsets,
            .nbOffsets             = 1,
            .extraLiteralLengths   = extraLiteralLengths,
            .nbExtraLiteralLengths = 1,
            .extraMatchLengths     = extraMatchLengths,
            .nbExtraMatchLengths   = 1,
            .sequencesCapacity     = 0,
        };
        std::vector<std::unique_ptr<uint8_t[]>> buffers;
        ZL_Report const ret = ZS2_FieldLz_compress(
                &out, nullptr, 0, eltWidth, level, { testAlloc, &buffers });
        ASSERT_FALSE(ZL_isError(ret)) << "level=" << level;
        EXPECT_EQ(out.nbLiteralElts, 0u);
        EXPECT_EQ(out.nbTokens, 0u);
        EXPECT_EQ(out.nbOffsets, 0u);
        EXPECT_EQ(out.nbExtraLiteralLengths, 0u);
        EXPECT_EQ(out.nbExtraMatchLengths, 0u);
    }
}

INSTANTIATE_TEST_SUITE_P(
        FieldLzDecodeTest,
        FieldLzDecodeTest,
        ::testing::Values(2, 4, 8));

} // namespace
