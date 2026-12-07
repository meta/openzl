// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <random>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

extern "C" {
#include "openzl/codecs/lz/decode_lz_kernel.h"
}
#include "openzl/codecs/lz/encode_lz_kernel.h"

namespace {

ZL_Lz_InSequences makeSequences(
        const uint8_t* literals,
        size_t numLiterals,
        const void* offsets,
        const void* literalLengths,
        const void* matchLengths,
        size_t numSequences,
        size_t eltWidth)
{
    return {
        .literals               = literals,
        .numLiterals            = numLiterals,
        .offsets                = offsets,
        .offsetsEltWidth        = eltWidth,
        .literalLengths         = literalLengths,
        .literalLengthsEltWidth = eltWidth,
        .matchLengths           = matchLengths,
        .matchLengthsEltWidth   = eltWidth,
        .numSequences           = numSequences,
    };
}

TEST(LzDecodeTest, BasicValid)
{
    // "ABCDBC" encoded as: litLen=4 ("ABCD"), offset=3, matchLen=2 ("BC")
    uint8_t literals[]   = { 'A', 'B', 'C', 'D' };
    uint64_t litLens[]   = { 4 };
    uint64_t offsets[]   = { 3 };
    uint64_t matchLens[] = { 2 };

    auto src = makeSequences(
            literals, 4, offsets, litLens, matchLens, 1, sizeof(uint64_t));

    uint8_t dst[6] = {};
    EXPECT_EQ(ZL_Lz_decode(dst, 6, &src), ZL_LzError_ok);
    EXPECT_EQ(memcmp(dst, "ABCDBC", 6), 0);
}

TEST(LzDecodeOverflowTest, NegativeLiteralLength)
{
    // 8-byte litLen with high bit set → negative ptrdiff_t.
    // Passes the notEnoughLiterals check (negative < 0 ≤ numLiterals),
    // caught by the litLen < 0 check added in the fix.
    uint64_t litLens[]   = { static_cast<uint64_t>(PTRDIFF_MIN) };
    uint64_t offsets[]   = { 1 };
    uint64_t matchLens[] = { 0 };

    auto src = makeSequences(
            nullptr, 0, offsets, litLens, matchLens, 1, sizeof(uint64_t));

    uint8_t dst[16] = {};
    EXPECT_EQ(
            ZL_Lz_decode(dst, sizeof(dst), &src),
            ZL_LzError_literalLengthTooLarge);
}

TEST(LzDecodeOverflowTest, NegativeOffset)
{
    // 8-byte offset with high bit set → negative ptrdiff_t.
    // litLen=4 to advance outPos so the offset validity window is non-empty.
    // Old code only checked offset > outPos (negative < 4 → passes).
    // New code also checks offset < 0.
    uint8_t literals[4]  = {};
    uint64_t litLens[]   = { 4 };
    uint64_t offsets[]   = { static_cast<uint64_t>(PTRDIFF_MIN) };
    uint64_t matchLens[] = { 1 };

    auto src = makeSequences(
            literals, 4, offsets, litLens, matchLens, 1, sizeof(uint64_t));

    uint8_t dst[16] = {};
    EXPECT_EQ(ZL_Lz_decode(dst, sizeof(dst), &src), ZL_LzError_offsetTooLarge);
}

TEST(LzDecodeOverflowTest, NegativeMatchLength)
{
    // 8-byte matchLen with high bit set → negative ptrdiff_t.
    // litLen=4 to produce output for a valid offset.
    // Old code: outPos + matchLen = 4 + PTRDIFF_MIN = wraps, < dstSize →
    // passes. New code: matchLen < 0 → caught.
    uint8_t literals[4]  = {};
    uint64_t litLens[]   = { 4 };
    uint64_t offsets[]   = { 1 };
    uint64_t matchLens[] = { static_cast<uint64_t>(PTRDIFF_MIN) };

    auto src = makeSequences(
            literals, 4, offsets, litLens, matchLens, 1, sizeof(uint64_t));

    uint8_t dst[16] = {};
    EXPECT_EQ(
            ZL_Lz_decode(dst, sizeof(dst), &src),
            ZL_LzError_matchLengthTooLarge);
}

TEST(LzDecodeOverflowTest, LargeLitLenOverflowsLitPosAddition)
{
    // Two sequences: seq 0 advances litPos to 4, seq 1 has litLen =
    // PTRDIFF_MAX. Old code: litPos + litLen = 4 + PTRDIFF_MAX → signed
    // overflow (UB),
    //   wraps negative → negative > numLiterals → false → not caught.
    // New code: litLen > numLiterals - litPos → PTRDIFF_MAX > 4 → caught.
    uint8_t literals[8]  = {};
    uint64_t litLens[]   = { 4, static_cast<uint64_t>(PTRDIFF_MAX) };
    uint64_t offsets[]   = { 1, 1 };
    uint64_t matchLens[] = { 1, 0 };

    auto src = makeSequences(
            literals, 8, offsets, litLens, matchLens, 2, sizeof(uint64_t));

    uint8_t dst[256] = {};
    EXPECT_EQ(
            ZL_Lz_decode(dst, sizeof(dst), &src), ZL_LzError_notEnoughLiterals);
}

TEST(LzDecodeOverflowTest, LargeMatchLenOverflowsOutPosAddition)
{
    // litLen=4 advances outPos to 4, then matchLen = PTRDIFF_MAX.
    // Old code: outPos + matchLen = 4 + PTRDIFF_MAX → signed overflow (UB),
    //   wraps negative → negative > dstSize → false → not caught.
    // New code: matchLen > dstSize - outPos → PTRDIFF_MAX > 252 → caught.
    uint8_t literals[4]  = {};
    uint64_t litLens[]   = { 4 };
    uint64_t offsets[]   = { 1 };
    uint64_t matchLens[] = { static_cast<uint64_t>(PTRDIFF_MAX) };

    auto src = makeSequences(
            literals, 4, offsets, litLens, matchLens, 1, sizeof(uint64_t));

    uint8_t dst[256] = {};
    EXPECT_EQ(
            ZL_Lz_decode(dst, sizeof(dst), &src),
            ZL_LzError_matchLengthTooLarge);
}

TEST(LzDecodeOverflowTest, LargeLitLenOverflowsOutPosAddition)
{
    // Two sequences: seq 0 advances outPos to 5, seq 1 has litLen that
    // overflows outPos + litLen. numLiterals = PTRDIFF_MAX so the
    // notEnoughLiterals check passes (litLen == numLiterals - litPos).
    // Old code: outPos + litLen = 5 + (PTRDIFF_MAX-4) → signed overflow (UB),
    //   wraps negative → negative > dstSize → false → not caught.
    // New code: litLen > dstSize - outPos → (PTRDIFF_MAX-4) > 251 → caught.
    uint8_t literals[4]  = {};
    uint64_t litLens[]   = { 4, static_cast<uint64_t>(PTRDIFF_MAX) - 4 };
    uint64_t offsets[]   = { 1, 1 };
    uint64_t matchLens[] = { 1, 0 };

    auto src = makeSequences(
            literals,
            PTRDIFF_MAX,
            offsets,
            litLens,
            matchLens,
            2,
            sizeof(uint64_t));

    uint8_t dst[256] = {};
    EXPECT_EQ(
            ZL_Lz_decode(dst, sizeof(dst), &src),
            ZL_LzError_literalLengthTooLarge);
}

ZL_Lz_InSequences withHistory(
        ZL_Lz_InSequences src,
        const std::vector<uint8_t>& history)
{
    src.history     = history.data();
    src.historySize = history.size();
    return src;
}

TEST(LzDecodeHistoryTest, MatchFromHistory)
{
    const std::vector<uint8_t> history = { 'H', 'E', 'L', 'L', 'O' };
    uint8_t literals[]                 = { 'X' };
    uint64_t litLens[]                 = { 0 };
    uint64_t offsets[]                 = { 3 };
    uint64_t matchLens[]               = { 3 };

    auto src = withHistory(
            makeSequences(
                    literals,
                    1,
                    offsets,
                    litLens,
                    matchLens,
                    1,
                    sizeof(uint64_t)),
            history);

    uint8_t dst[4] = {};
    EXPECT_EQ(ZL_Lz_decode(dst, sizeof(dst), &src), ZL_LzError_ok);
    EXPECT_EQ(memcmp(dst, "LLOX", 4), 0);
}

TEST(LzDecodeHistoryTest, MatchSpansHistoryIntoOutput)
{
    // "XY", then a match starting 2 bytes back in the history ("BC") that
    // continues into the output ("XY").
    const std::vector<uint8_t> history = { 'A', 'B', 'C' };
    uint8_t literals[]                 = { 'X', 'Y' };
    uint64_t litLens[]                 = { 2 };
    uint64_t offsets[]                 = { 4 };
    uint64_t matchLens[]               = { 4 };

    auto src = withHistory(
            makeSequences(
                    literals,
                    2,
                    offsets,
                    litLens,
                    matchLens,
                    1,
                    sizeof(uint64_t)),
            history);

    uint8_t dst[6] = {};
    EXPECT_EQ(ZL_Lz_decode(dst, sizeof(dst), &src), ZL_LzError_ok);
    EXPECT_EQ(memcmp(dst, "XYBCXY", 6), 0);
}

TEST(LzDecodeHistoryTest, OffsetBeyondHistoryIsRejected)
{
    const std::vector<uint8_t> history = { 'A', 'B', 'C' };
    uint8_t literals[]                 = { 'X' };
    uint64_t litLens[]                 = { 1 };
    uint64_t offsets[]                 = { 5 };
    uint64_t matchLens[]               = { 1 };

    auto src = withHistory(
            makeSequences(
                    literals,
                    1,
                    offsets,
                    litLens,
                    matchLens,
                    1,
                    sizeof(uint64_t)),
            history);

    uint8_t dst[2] = {};
    EXPECT_EQ(ZL_Lz_decode(dst, sizeof(dst), &src), ZL_LzError_offsetTooLarge);
}

TEST(LzDecodeHistoryTest, OffsetIntoMissingHistoryIsRejected)
{
    uint8_t literals[]   = { 'X' };
    uint64_t litLens[]   = { 1 };
    uint64_t offsets[]   = { 2 };
    uint64_t matchLens[] = { 1 };

    auto src = makeSequences(
            literals, 1, offsets, litLens, matchLens, 1, sizeof(uint64_t));

    uint8_t dst[2] = {};
    EXPECT_EQ(ZL_Lz_decode(dst, sizeof(dst), &src), ZL_LzError_offsetTooLarge);
}

struct U16Sequence {
    uint16_t litLen;
    uint16_t offset;
    uint16_t matchLen;
};

/// Decoding algorithm from spec_lz.md.
std::vector<uint8_t> referenceDecode(
        const std::vector<uint8_t>& history,
        const std::vector<uint8_t>& literals,
        const std::vector<U16Sequence>& seqs)
{
    std::vector<uint8_t> out;
    size_t litPos = 0;
    for (const auto& s : seqs) {
        out.insert(
                out.end(),
                literals.begin() + (ptrdiff_t)litPos,
                literals.begin() + (ptrdiff_t)(litPos + s.litLen));
        litPos += s.litLen;
        for (size_t i = 0; i < s.matchLen; ++i) {
            out.push_back(
                    s.offset > out.size()
                            ? history[history.size() + out.size() - s.offset]
                            : out[out.size() - s.offset]);
        }
    }
    out.insert(out.end(), literals.begin() + (ptrdiff_t)litPos, literals.end());
    return out;
}

/// Decodes with 2-byte streams, which the fast loop handles.
ZL_LzError decodeU16(
        const std::vector<uint8_t>& history,
        const std::vector<uint8_t>& literals,
        const std::vector<U16Sequence>& seqs,
        std::vector<uint8_t>& dst)
{
    std::vector<uint16_t> litLens, offsets, matchLens;
    for (const auto& s : seqs) {
        litLens.push_back(s.litLen);
        offsets.push_back(s.offset);
        matchLens.push_back(s.matchLen);
    }
    const ZL_Lz_InSequences src = {
        .literals               = literals.data(),
        .numLiterals            = literals.size(),
        .offsets                = offsets.data(),
        .offsetsEltWidth        = sizeof(uint16_t),
        .literalLengths         = litLens.data(),
        .literalLengthsEltWidth = sizeof(uint16_t),
        .matchLengths           = matchLens.data(),
        .matchLengthsEltWidth   = sizeof(uint16_t),
        .numSequences           = seqs.size(),
        .history                = history.empty() ? nullptr : history.data(),
        .historySize            = history.size(),
    };
    return ZL_Lz_decode(dst.data(), dst.size(), &src);
}

std::vector<uint8_t> iotaBytes(size_t size, uint8_t start)
{
    std::vector<uint8_t> out(size);
    for (size_t i = 0; i < size; ++i) {
        out[i] = (uint8_t)(start + i);
    }
    return out;
}

// The trailing literals leave enough slack for the fast loop to decode the
// sequences.
constexpr size_t kTrailingLiterals = 128;

TEST(LzDecodeHistoryTest, FastLoopDecodesHistoryMatches)
{
    const auto history = iotaBytes(64, 100);
    // 1: match fully in the history. 2: match in dst. 3: match that starts in
    // the history and continues into dst.
    const std::vector<U16Sequence> seqs = {
        { 4, 24, 8 },
        { 4, 10, 6 },
        { 4, 30, 10 },
    };
    const auto literals = iotaBytes(12 + kTrailingLiterals, 0);
    const auto expected = referenceDecode(history, literals, seqs);

    std::vector<uint8_t> decoded(expected.size());
    ASSERT_EQ(decodeU16(history, literals, seqs, decoded), ZL_LzError_ok);
    EXPECT_EQ(decoded, expected);
}

TEST(LzDecodeHistoryTest, FastLoopRejectsOffsetBeyondHistory)
{
    const auto history                  = iotaBytes(64, 100);
    const std::vector<U16Sequence> seqs = { { 4, 4 + 65, 8 } };
    const auto literals                 = iotaBytes(4 + kTrailingLiterals, 0);

    std::vector<uint8_t> dst(literals.size() + 8);
    EXPECT_EQ(
            decodeU16(history, literals, seqs, dst), ZL_LzError_offsetTooLarge);
}

TEST(LzDecodeHistoryTest, FastLoopRejectsOffsetBeforeDstWithoutHistory)
{
    const std::vector<U16Sequence> seqs = { { 4, 5, 8 } };
    const auto literals                 = iotaBytes(4 + kTrailingLiterals, 0);

    std::vector<uint8_t> dst(literals.size() + 8);
    EXPECT_EQ(decodeU16({}, literals, seqs, dst), ZL_LzError_offsetTooLarge);
}

struct LzSequences {
    std::vector<uint8_t> literals;
    std::vector<uint8_t> offsets;
    std::vector<uint16_t> literalLengths;
    std::vector<uint16_t> matchLengths;
    size_t offsetWidth{};
    size_t numSequences{};
};

/// Encodes @p input with the reachable tail of @p history as the prefix, the
/// same way the LZ binding does.
LzSequences encodeWithHistory(
        const std::vector<uint8_t>& history,
        const std::vector<uint8_t>& input,
        ZL_LzStrategy strategy,
        uint32_t windowLog)
{
    ZL_LzParameters params = ZL_LzParameters_default(5, input.size());
    params.strategy        = strategy;
    params.windowLog       = windowLog;
    ZL_LzParameters_adjust(&params, history.size() + input.size());

    const size_t offsetWidth = params.windowLog > 16 ? 4 : 2;
    const size_t prefixSize =
            std::min(history.size(), ZL_Lz_maxPrefixSize(&params, offsetWidth));
    std::vector<uint8_t> buffer(history.end() - prefixSize, history.end());
    buffer.insert(buffer.end(), input.begin(), input.end());

    const size_t maxNumSeq = ZL_Lz_maxNumSequences(input.size());
    LzSequences out;
    out.literals.resize(input.size() + ZL_LZ_LIT_OVER_LENGTH);
    out.offsets.resize(maxNumSeq * offsetWidth);
    out.literalLengths.resize(maxNumSeq);
    out.matchLengths.resize(maxNumSeq);
    out.offsetWidth = offsetWidth;

    std::vector<uint32_t> scratch(
            (ZL_Lz_scratchBytes(&params) + sizeof(uint32_t) - 1)
            / sizeof(uint32_t));

    ZL_Lz_OutSequences dst = {
        .literals          = out.literals.data(),
        .literalsCapacity  = out.literals.size(),
        .numLiterals       = 0,
        .offsets           = out.offsets.data(),
        .offsetWidth       = offsetWidth,
        .literalLengths    = out.literalLengths.data(),
        .matchLengths      = out.matchLengths.data(),
        .sequencesCapacity = maxNumSeq,
        .numSequences      = 0,
    };
    ZL_Lz_encode(
            &dst,
            buffer.data(),
            prefixSize,
            input.size(),
            scratch.data(),
            &params);

    out.literals.resize(dst.numLiterals);
    out.numSequences = dst.numSequences;
    return out;
}

ZL_LzError decodeWithHistory(
        const LzSequences& seqs,
        const std::vector<uint8_t>& history,
        std::vector<uint8_t>& dst)
{
    const ZL_Lz_InSequences src = {
        .literals               = seqs.literals.data(),
        .numLiterals            = seqs.literals.size(),
        .offsets                = seqs.offsets.data(),
        .offsetsEltWidth        = seqs.offsetWidth,
        .literalLengths         = seqs.literalLengths.data(),
        .literalLengthsEltWidth = sizeof(uint16_t),
        .matchLengths           = seqs.matchLengths.data(),
        .matchLengthsEltWidth   = sizeof(uint16_t),
        .numSequences           = seqs.numSequences,
        .history                = history.data(),
        .historySize            = history.size(),
    };
    return ZL_Lz_decode(dst.data(), dst.size(), &src);
}

std::vector<uint8_t> randomBytes(std::mt19937& rng, size_t size)
{
    std::uniform_int_distribution<int> byte(0, 255);
    std::vector<uint8_t> out(size);
    for (auto& b : out) {
        b = (uint8_t)byte(rng);
    }
    return out;
}

/// Builds an input out of chunks copied from @p history, so it is only
/// compressible by referencing the history.
std::vector<uint8_t> inputFromHistory(
        std::mt19937& rng,
        const std::vector<uint8_t>& history,
        size_t size)
{
    constexpr size_t kChunkSize = 64;
    std::uniform_int_distribution<size_t> start(0, history.size() - kChunkSize);
    std::vector<uint8_t> out;
    while (out.size() < size) {
        const size_t s = start(rng);
        out.insert(
                out.end(),
                history.begin() + (ptrdiff_t)s,
                history.begin() + (ptrdiff_t)(s + kChunkSize));
    }
    out.resize(size);
    return out;
}

class LzHistoryRoundTripTest
        : public testing::TestWithParam<std::tuple<ZL_LzStrategy, uint32_t>> {};

TEST_P(LzHistoryRoundTripTest, RoundTrips)
{
    const auto [strategy, windowLog] = GetParam();
    std::mt19937 rng(0xC0FFEE);
    const auto history = randomBytes(rng, 32 << 10);
    const auto input   = inputFromHistory(rng, history, 96 << 10);

    const auto seqs = encodeWithHistory(history, input, strategy, windowLog);
    std::vector<uint8_t> decoded(input.size());
    ASSERT_EQ(decodeWithHistory(seqs, history, decoded), ZL_LzError_ok);
    EXPECT_EQ(decoded, input);
}

/// Only instantiated with windows that reach the whole history, since a
/// smaller window leaves most of the history out of reach.
class LzHistoryReducesLiteralsTest : public LzHistoryRoundTripTest {};

TEST_P(LzHistoryReducesLiteralsTest, HistoryReducesLiterals)
{
    const auto [strategy, windowLog] = GetParam();
    std::mt19937 rng(0xBEEF);
    const auto history = randomBytes(rng, 32 << 10);
    const auto input   = inputFromHistory(rng, history, 96 << 10);

    const auto withDict =
            encodeWithHistory(history, input, strategy, windowLog);
    const auto noDict = encodeWithHistory({}, input, strategy, windowLog);
    EXPECT_LT(withDict.literals.size() * 2, noDict.literals.size());
}

TEST_P(LzHistoryRoundTripTest, EmptyInput)
{
    const auto [strategy, windowLog] = GetParam();
    std::mt19937 rng(1);
    const auto history = randomBytes(rng, 1024);

    const auto seqs = encodeWithHistory(history, {}, strategy, windowLog);
    EXPECT_EQ(seqs.numSequences, 0u);
    EXPECT_TRUE(seqs.literals.empty());
}

TEST_P(LzHistoryRoundTripTest, InputShorterThanMatchSearchLimit)
{
    const auto [strategy, windowLog] = GetParam();
    std::mt19937 rng(2);
    const auto history = randomBytes(rng, 1024);
    const std::vector<uint8_t> input(history.begin(), history.begin() + 20);

    const auto seqs = encodeWithHistory(history, input, strategy, windowLog);
    std::vector<uint8_t> decoded(input.size());
    ASSERT_EQ(decodeWithHistory(seqs, history, decoded), ZL_LzError_ok);
    EXPECT_EQ(decoded, input);
}

constexpr ZL_LzStrategy kLzStrategies[] = {
    ZL_LzStrategy_fast, ZL_LzStrategy_doubleFast, ZL_LzStrategy_greedy,
    ZL_LzStrategy_lazy, ZL_LzStrategy_lazy2,
};

// windowLog 12 only reaches the tail of the history, 16 reaches all of it with
// 16-bit offsets, and 20 is adjusted down to 17 which needs 32-bit offsets.
INSTANTIATE_TEST_SUITE_P(
        LzHistory,
        LzHistoryRoundTripTest,
        testing::Combine(
                testing::ValuesIn(kLzStrategies),
                testing::Values(12u, 16u, 20u)));

INSTANTIATE_TEST_SUITE_P(
        LzHistory,
        LzHistoryReducesLiteralsTest,
        testing::Combine(
                testing::ValuesIn(kLzStrategies),
                testing::Values(16u, 20u)));

} // namespace
