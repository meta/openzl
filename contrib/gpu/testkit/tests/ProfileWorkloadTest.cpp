// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>
#include <cstddef>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cstdint>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "contrib/gpu/testkit/frame_verifier.h"
#include "contrib/gpu/testkit/graph_builders.h"
#include "contrib/gpu/testkit/graph_data.h"
#include "contrib/gpu/testkit/graph_text.h"
#include "contrib/gpu/testkit/mixed_workload.h"
#include "contrib/gpu/testkit/nimble_workloads.h"
#include "contrib/gpu/testkit/profile_workload.h"
#include "openzl/common/wire_format.h"
#include "openzl/openzl.hpp"
#include "openzl/zl_errors.h"
#include "openzl/zl_reflection.h"

namespace openzl::gpu::testkit {
namespace {

const EntropyCodecs kPivcoBoth{ .pivcoForHuffman = true, .pivcoForFse = true };

// A field_lz whose tokens tokenize_fixed codes with 1-byte indices.
constexpr const char* kLzTokenizedGraph =
        "24:s8(6:s8(b),36:s2(6:s2(b),10:n1(b)),10:n4(b),10:n4(b),10:n4(b))";

// The graph that buildGraphFromText() builds from a workload's text must
// write the same frame graph as the workload's own builder, with and without
// pivco_huffman. A wrong codec mapping, slot order, or entropy swap changes
// the frame graph.
TEST(ProfileWorkloadTest, textGraphsMatchWorkloadGraphs)
{
    for (const LadderStep& s : allWorkloads()) {
        const GraphNode node  = parseGraphText(s.graph);
        const std::string raw = generateFrame(s.spec, s.frameBytes);
        EXPECT_EQ(decodeGraphShape(compressWithGraph(node, raw)), s.graph)
                << s.name;
        EXPECT_EQ(
                decodeGraphShape(compressWithGraph(node, raw, kPivcoBoth)),
                decodeGraphShape(compressStep(s, raw, kPivcoBoth)))
                << s.name;
    }
}

// The generator must make data that every workload graph can compress and
// that keeps the graph, such as constant lanes and tokenize index widths,
// with the graph's own entropy codecs and with pivco_huffman. A generator
// rule that breaks one of them makes the row fail.
TEST(ProfileWorkloadTest, synthesizedFramesKeepEveryWorkloadGraph)
{
    std::vector<ProfileRow> rows;
    for (const LadderStep& s : allWorkloads()) {
        rows.push_back({ .graph = s.graph, .decodedBytes = s.frameBytes });
    }
    for (const EntropyCodecs& codecs : { EntropyCodecs{}, kPivcoBoth }) {
        const ProfileFrames frames = makeProfileFrames(
                rows, { .threads = 8, .codecs = codecs, .fitSteps = 0 });
        for (size_t i = 0; i < rows.size(); ++i) {
            EXPECT_EQ(frames.rows[i].error, "") << allWorkloads()[i].name;
        }
    }
}

// A frame census reads as one row per frame, with its extra columns ignored,
// and a comma-separated profile needs quotes around graph text.
TEST(ProfileWorkloadTest, parsesTabAndCommaProfiles)
{
    const std::vector<ProfileRow> tsv = parseProfile(
            "frame\tdata_type\tdecoded_bytes\tframe_bytes\tgraph\n"
            "0\tInt64\t1000\t500\t22:b(b)\n"
            "1\tFloat\t400\t\t9:b(10:n4(b))\n");
    ASSERT_EQ(tsv.size(), 2U);
    EXPECT_EQ(tsv[0].graph, "22:b(b)");
    EXPECT_EQ(tsv[0].decodedBytes, 1000U);
    EXPECT_EQ(tsv[0].frameBytes, 500U);
    EXPECT_EQ(tsv[1].frameBytes, std::nullopt);

    const std::vector<ProfileRow> csv = parseProfile(
            "graph,decoded_bytes,count,workload\r\n"
            "\"29:b(b,b)\",4096,3,1\r\n");
    ASSERT_EQ(csv.size(), 1U);
    EXPECT_EQ(csv[0].graph, "29:b(b,b)");
    EXPECT_EQ(csv[0].count, 3U);
    EXPECT_EQ(csv[0].workload, 1U);

    EXPECT_THROW(parseProfile("graph\n22:b(b)\n"), std::invalid_argument);
    EXPECT_THROW(
            parseProfile("graph,decoded_bytes\n22:b(b),4k\n"),
            std::invalid_argument);
}

// The entropy fit must move the frame size toward frame_bytes. If the fit
// ignores the target, or searches in the wrong direction, both rows get the
// same size or the order flips.
TEST(ProfileWorkloadTest, entropyFitFollowsFrameBytes)
{
    const std::string graph =
            "9:b(8:n8(24:s8(4:s8(b,b,50:b(28:n1(b),b),"
            "b,b,b,22:b(b),44:b(b)),7:s2(28:n2(b)),"
            "25:n4(10:n1(b),b),26:n4(10:n1(b),b),10:n4(b))))";
    const size_t bytes         = 64 * 1024;
    const ProfileFrames frames = makeProfileFrames(
            { { .graph        = graph,
                .decodedBytes = bytes,
                .frameBytes   = bytes / 4 },
              { .graph        = graph,
                .decodedBytes = bytes,
                .frameBytes   = bytes * 3 / 4 } });
    ASSERT_EQ(frames.compressed.size(), 2U);
    EXPECT_LT(frames.rows[0].entropy, frames.rows[1].entropy);
    EXPECT_LT(frames.compressed[0].size(), frames.compressed[1].size());
    EXPECT_LT(frames.compressed[0].size(), bytes / 2);
}

// A row that the builder cannot build reports its error, and the next rows
// still get frames, so one unsupported graph does not stop a profile.
TEST(ProfileWorkloadTest, failedRowKeepsOtherRows)
{
    const ProfileFrames frames = makeProfileFrames(
            { { .graph = "40:b(27:b(b)|22:b(b))*", .decodedBytes = 65536 },
              { .graph = "22:b(b)", .decodedBytes = 4096, .count = 2 } });
    EXPECT_NE(frames.rows[0].error, "");
    EXPECT_EQ(frames.rows[1].error, "");
    EXPECT_EQ(frames.row, (std::vector<size_t>{ 1, 1 }));
    ASSERT_EQ(frames.compressed.size(), 2U);
    EXPECT_EQ(
            openzl::DCtx{}.decompressSerial(frames.compressed[0]),
            frames.raw[0]);
}

// The GraphHints columns parse into each row, an empty field keeps the
// default model, and a value outside its range makes the row fail. A wrong
// column name or a lost hint leaves the fields empty.
TEST(ProfileWorkloadTest, parsesGraphHints)
{
    const auto rows = parseProfile(
            "graph\tdecoded_bytes\tlz_literal_share\tlz_tokens_per_elt\t"
            "tok_alphabet_share\n"
            "22:b(b)\t1000\t0.25\t0.05\t\n"
            "22:b(b)\t1000\t\t\t0.5\n");
    ASSERT_EQ(rows.size(), 2U);
    EXPECT_EQ(rows[0].hints.lzLiteralShare, 0.25);
    EXPECT_EQ(rows[0].hints.lzTokensPerElt, 0.05);
    EXPECT_EQ(rows[0].hints.tokenAlphabetShare, std::nullopt);
    EXPECT_EQ(rows[1].hints.lzLiteralShare, std::nullopt);
    EXPECT_EQ(rows[1].hints.tokenAlphabetShare, 0.5);

    EXPECT_THROW(
            parseProfile(
                    "graph\tdecoded_bytes\tlz_tokens_per_elt\n"
                    "22:b(b)\t1000\t0\n"),
            std::invalid_argument);
    ProfileRow bad{ .graph = "22:b(b)", .decodedBytes = 1000 };
    bad.hints.lzLiteralShare = 2;
    EXPECT_NE(
            makeProfileFrames({ bad }).rows[0].error.find("lz_literal_share"),
            std::string::npos);
}

// tok_alphabet_share sets the tokenize alphabet: the root values of a
// tokenize_numeric graph take exactly that many distinct values. If the
// generator ignores the hint, the entropy sets the alphabet instead.
TEST(ProfileWorkloadTest, alphabetHintSetsTokenizeAlphabet)
{
    const GraphNode node =
            parseGraphText("9:b(37:n4(10:n4(b),10:n1(22:b(b))))");
    const size_t elts = 4000;
    GraphHints hints;
    hints.tokenAlphabetShare = 0.01;
    std::mt19937_64 rng{ 1 };
    const std::string raw = makeGraphInput(node, 4 * elts, 0.5, rng, hints);
    std::set<std::string> distinct;
    for (size_t i = 0; i < elts; ++i) {
        distinct.insert(raw.substr(4 * i, 4));
    }
    EXPECT_EQ(distinct.size(), 40U);
}

// The literal share and the tokens per element of each field_lz in a frame,
// from reflection (outputs in reverse slot order: tokens, then literals).
std::pair<double, double> lzParse(const std::string& frame)
{
    ZL_ReflectionCtx* rctx = ZL_ReflectionCtx_create();
    if (rctx == nullptr
        || ZL_isError(ZL_ReflectionCtx_setCompressedFrame(
                rctx, frame.data(), frame.size()))) {
        ADD_FAILURE() << "reflection cannot read the frame";
        ZL_ReflectionCtx_free(rctx);
        return { 0, 0 };
    }
    double elts = 0, literals = 0, tokens = 0;
    for (size_t i = 0; i < ZL_ReflectionCtx_getNumCodecs_lastChunk(rctx); ++i) {
        const ZL_CodecInfo* c = ZL_ReflectionCtx_getCodec_lastChunk(rctx, i);
        if (ZL_CodecInfo_isStandardCodec(c) && ZL_CodecInfo_getCodecID(c) == 24
            && ZL_CodecInfo_getNumOutputs(c) == 5) {
            elts += ZL_DataInfo_getNumElts(ZL_CodecInfo_getInput(c, 0));
            literals += ZL_DataInfo_getNumElts(ZL_CodecInfo_getOutput(c, 4));
            tokens += ZL_DataInfo_getNumElts(ZL_CodecInfo_getOutput(c, 3));
        }
    }
    ZL_ReflectionCtx_free(rctx);
    return { literals / elts, tokens / elts };
}

// The offsets per token of the field_lz codecs in a frame, from reflection
// (outputs in reverse slot order: offsets at 2, tokens at 3).
double lzOffsetShareOf(const std::string& frame)
{
    ZL_ReflectionCtx* rctx = ZL_ReflectionCtx_create();
    if (rctx == nullptr
        || ZL_isError(ZL_ReflectionCtx_setCompressedFrame(
                rctx, frame.data(), frame.size()))) {
        ADD_FAILURE() << "reflection cannot read the frame";
        ZL_ReflectionCtx_free(rctx);
        return 0;
    }
    double offsets = 0, tokens = 0;
    for (size_t i = 0; i < ZL_ReflectionCtx_getNumCodecs_lastChunk(rctx); ++i) {
        const ZL_CodecInfo* c = ZL_ReflectionCtx_getCodec_lastChunk(rctx, i);
        if (ZL_CodecInfo_isStandardCodec(c)
            && ZL_CodecInfo_getCodecID(c) == ZL_StandardTransformID_field_lz
            && ZL_CodecInfo_getNumOutputs(c) == 5) {
            offsets += ZL_DataInfo_getNumElts(ZL_CodecInfo_getOutput(c, 2));
            tokens += ZL_DataInfo_getNumElts(ZL_CodecInfo_getOutput(c, 3));
        }
    }
    ZL_ReflectionCtx_free(rctx);
    return offsets / tokens;
}

// lz_offset_share sets how many field_lz matches code a new offset: a dense
// parse with a high share keeps distinct offsets, and one with a low share
// reuses them. The test fails if the generator ignores the hint, or if a
// dense literal share does not reach the frame.
TEST(ProfileWorkloadTest, lzOffsetHintSetsTheOffsets)
{
    ProfileRow many{ .graph = kLzTokenizedGraph, .decodedBytes = 8 * 65536 };
    many.hints.lzLiteralShare  = 0.1;
    many.hints.lzTokensPerElt  = 0.15;
    many.hints.lzOffsetShare   = 0.9;
    ProfileRow few             = many;
    few.hints.lzOffsetShare    = 0.3;
    const ProfileFrames frames = makeProfileFrames({ many, few });
    ASSERT_EQ(frames.compressed.size(), 2U);
    EXPECT_LT(lzParse(frames.compressed[0]).first, 0.2);
    EXPECT_NEAR(lzOffsetShareOf(frames.compressed[0]), 0.9, 0.15);
    EXPECT_NEAR(lzOffsetShareOf(frames.compressed[1]), 0.3, 0.15);
}

// For a field_lz whose tokens tokenize_fixed codes with 1-byte indices, the
// literal share and the token count of the frames follow the hints. If the
// generator ignores either hint, both rows get the same parse.
TEST(ProfileWorkloadTest, lzHintsSetTheParse)
{
    const std::string graph = kLzTokenizedGraph;
    const size_t bytes      = 8 * 32768;
    ProfileRow dense{ .graph = graph, .decodedBytes = bytes };
    dense.hints.lzLiteralShare = 0.4;
    dense.hints.lzTokensPerElt = 0.1;
    ProfileRow sparse{ .graph = graph, .decodedBytes = bytes };
    sparse.hints.lzLiteralShare = 0.9;
    sparse.hints.lzTokensPerElt = 0.01;
    const ProfileFrames frames  = makeProfileFrames({ dense, sparse });
    ASSERT_EQ(frames.compressed.size(), 2U)
            << frames.rows[0].error << frames.rows[1].error;
    const auto [denseLiterals, denseTokens]   = lzParse(frames.compressed[0]);
    const auto [sparseLiterals, sparseTokens] = lzParse(frames.compressed[1]);
    EXPECT_NEAR(denseLiterals, 0.4, 0.1);
    EXPECT_NEAR(sparseLiterals, 0.9, 0.1);
    EXPECT_NEAR(denseTokens, 0.1, 0.05);
    EXPECT_NEAR(sparseTokens, 0.01, 0.01);
}

// The entropy-codec hints must set the compressed size of the streams of
// their codec: a zstd stream from windowed bytes and a Huffman stream. Each
// row's frame holds only that codec, so its size over its decoded size is
// close to the hinted ratio. The test fails if a hint is ignored or the fit
// drifts far from its target.
TEST(ProfileWorkloadTest, codecHintsSetTheirRatios)
{
    constexpr size_t kBytes            = 64 * 1024;
    const std::vector<ProfileRow> rows = {
        { .graph        = "22:b(b)",
          .decodedBytes = kBytes,
          .hints        = { .zstdRatio = 0.3 } },
        { .graph        = "22:b(b)",
          .decodedBytes = kBytes,
          .hints        = { .zstdRatio = 0.6 } },
        { .graph        = "50:b(28:n1(b),b)",
          .decodedBytes = kBytes,
          .hints        = { .hufRatio = 0.6, .hufAlphabetShare = 0.002 } },
    };
    const std::vector<double> targets = { 0.3, 0.6, 0.6 };
    const ProfileFrames frames        = makeProfileFrames(rows);
    ASSERT_EQ(frames.compressed.size(), rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        EXPECT_EQ(frames.rows[i].error, "") << i;
        EXPECT_EQ(frames.rows[i].hintFallbackFrames, 0U) << i;
        EXPECT_NEAR(
                static_cast<double>(frames.compressed[i].size()) / kBytes,
                targets[i],
                0.08)
                << i;
    }
}

// The zstd sequence hints must set the parse of a zstd stream: with no ratio
// hint, a stream with many short sequences compresses worse than one with few
// long ones at the same literal share. The test fails if the sequence hints
// are ignored, because both rows then take the same windowed model.
TEST(ProfileWorkloadTest, zstdSequenceHintsSetTheParse)
{
    constexpr size_t kBytes = 64 * 1024;
    ProfileRow few{ .graph = "22:b(b)", .decodedBytes = kBytes };
    few.hints.zstdSeqsPerKb    = 4;
    few.hints.zstdLiteralShare = 0.3;
    ProfileRow many            = few;
    many.hints.zstdSeqsPerKb   = 64;
    const ProfileFrames frames = makeProfileFrames({ few, many });
    ASSERT_EQ(frames.compressed.size(), 2U)
            << frames.rows[0].error << frames.rows[1].error;
    EXPECT_GT(4 * frames.compressed[1].size(), 5 * frames.compressed[0].size());
}

// A one-value tokenize must make a frame, and graph text that the generator
// cannot fill must fail its row, not crash: a child with another element
// width, an element wider than 8 bytes, and nesting deeper than the parser
// allows. Without the checks these read past a stream, assert, or overflow
// the stack.
TEST(ProfileWorkloadTest, invalidGraphsFailTheirRows)
{
    std::string deep = "b";
    for (int i = 0; i < 100; ++i) {
        deep.insert(0, "1:n4(");
        deep += ")";
    }
    const ProfileFrames frames = makeProfileFrames(
            { { .graph = "9:b(37:n4(10:n4(b),10:n1(b)))", .decodedBytes = 4 },
              { .graph = "9:b(1:n8(28:n1(b)))", .decodedBytes = 4096 },
              { .graph = "9:b(28:n16(b))", .decodedBytes = 4096 },
              { .graph = "9:b(" + deep + ")", .decodedBytes = 4096 } });
    ASSERT_EQ(frames.rows.size(), 4U);
    EXPECT_EQ(frames.rows[0].error, "");
    for (size_t i = 1; i < 4; ++i) {
        EXPECT_NE(frames.rows[i].error, "") << i;
    }
    // The parser, not the width check, must reject the deep text.
    EXPECT_NE(frames.rows[3].error.find("nested"), std::string::npos)
            << frames.rows[3].error;
}

// Profiles round each share, so the zstd repeat and near shares of a measured
// frame can add up to a little more than 1. Such a row must build, and a row
// whose shares really overlap must fail with the reason. The test fails if
// rounding fails rows or if the check no longer catches overlapping shares.
TEST(ProfileWorkloadTest, zstdShareSumAllowsRounding)
{
    ProfileRow rounded{ .graph = "22:b(b)", .decodedBytes = 65536 };
    rounded.hints.zstdSeqsPerKb     = 20;
    rounded.hints.zstdLiteralShare  = 0.3;
    rounded.hints.zstdRepShare      = 0.5;
    rounded.hints.zstdNearShare     = 0.5001;
    ProfileRow overlapping          = rounded;
    overlapping.hints.zstdNearShare = 0.51;
    const ProfileFrames frames = makeProfileFrames({ rounded, overlapping });
    ASSERT_EQ(frames.rows.size(), 2U);
    EXPECT_EQ(frames.rows[0].error, "");
    EXPECT_EQ(frames.rows[0].frames, 1U);
    EXPECT_EQ(frames.rows[0].hintFallbackFrames, 0U);
    EXPECT_NE(
            frames.rows[1].error.find("zstd_rep_share and zstd_near_share"),
            std::string::npos)
            << frames.rows[1].error;
}

// A sorted alphabet of about 2,000 2-byte values has gaps whose high byte
// is mostly 0. When the delta child codes that byte lane with huffman_v2,
// the generator must still vary it, because Huffman rejects a constant
// stream; when it codes the lane with constant_serial, the lane must stay
// constant. The test fails if either row fails or falls back to no hints.
TEST(ProfileWorkloadTest, sortedAlphabetsKeepCodedLanesVaried)
{
    const std::string huffmanTop =
            "9:b(37:n2(1:n2(8:n2(4:s2(50:b(28:n1(b),b),50:b(28:n1(b),b)))),"
            "10:n2(b)))";
    const std::string constantTop =
            "9:b(37:n2(1:n2(8:n2(4:s2(50:b(28:n1(b),b),44:b(b)))),10:n2(b)))";
    // 4-byte values whose upper three gap lanes are Huffman-coded; delta
    // writes the first value to its header, so a lane must vary among the
    // other gaps.
    const std::string huffmanWide =
            "9:b(37:n4(1:n4(8:n4(4:s4(50:b(28:n1(b),b),50:b(28:n1(b),b),"
            "50:b(28:n1(b),b),50:b(28:n1(b),b)))),10:n2(b)))";
    std::vector<ProfileRow> rows;
    for (const std::string& graph : { huffmanTop, constantTop }) {
        ProfileRow row{ .graph = graph, .decodedBytes = 65536 };
        row.hints.tokenAlphabetShare = 2000.0 / 32768;
        rows.push_back(row);
    }
    ProfileRow wide{ .graph = huffmanWide, .decodedBytes = 65536 };
    wide.hints.tokenAlphabetShare = 4000.0 / 16384;
    rows.push_back(wide);
    const ProfileFrames frames = makeProfileFrames(rows, { .fitSteps = 0 });
    ASSERT_EQ(frames.rows.size(), rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        EXPECT_EQ(frames.rows[i].error, "") << rows[i].graph;
        EXPECT_EQ(frames.rows[i].hintFallbackFrames, 0U) << rows[i].graph;
    }
}

// The frames of a profile must not depend on the thread count, so that two
// runs of the same profile report the same frames. The test fails if a draw
// depends on which thread makes a row.
TEST(ProfileWorkloadTest, framesDoNotDependOnThreads)
{
    std::vector<ProfileRow> rows;
    for (const char* graph :
         { kLzTokenizedGraph, "22:b(b)", "50:b(28:n1(b),b)" }) {
        rows.push_back({ .graph = graph, .decodedBytes = 32768, .count = 3 });
    }
    const ProfileFrames one   = makeProfileFrames(rows, { .threads = 1 });
    const ProfileFrames eight = makeProfileFrames(rows, { .threads = 8 });
    ASSERT_EQ(one.compressed.size(), 9U);
    for (const auto& row : one.rows) {
        EXPECT_EQ(row.error, "");
    }
    EXPECT_EQ(one.compressed, eight.compressed);
}

// Makes data for `graph` with `hints` from seeds 1 to 64 and compresses it
// with that graph. Returns the seeds whose draw a codec rejects.
std::vector<uint64_t> rejectedSeeds(
        const std::string& graph,
        size_t bytes,
        const GraphHints& hints,
        double entropy = 0.5)
{
    const GraphNode node = parseGraphText(graph);
    std::vector<uint64_t> rejected;
    for (uint64_t seed = 1; seed <= 64; ++seed) {
        std::mt19937_64 rng{ seed };
        try {
            compressWithGraph(
                    node, makeGraphInput(node, bytes, entropy, rng, hints));
        } catch (const std::exception&) {
            rejected.push_back(seed);
        }
    }
    return rejected;
}

// A sorted alphabet of four values leaves three coded gaps. With a steep
// Huffman skew, a byte lane of those gaps is often the same in all three,
// and the generator must change at most two of them so that Huffman gets a
// varied lane. The test fails if any seed's draw leaves a constant lane,
// which Huffman rejects.
TEST(ProfileWorkloadTest, fourValueAlphabetsKeepCodedLanesVaried)
{
    GraphHints hints;
    hints.tokenAlphabetShare = 4.0 / 32768;
    hints.hufRatio           = 0.001;
    EXPECT_EQ(
            rejectedSeeds(
                    "9:b(37:n2(1:n2(8:n2(4:s2(50:b(28:n1(b),b),"
                    "50:b(28:n1(b),b)))),10:n1(b)))",
                    65536,
                    hints),
            std::vector<uint64_t>{});
}

// When the extra literal lengths of a field_lz reach a constant codec, every
// literal run of 15 or more values must have one length, and at least one
// must exist. The graphs have uniform literals and Huffman-coded literal
// lanes, whose skewed values let field_lz find matches inside literal runs.
// The test fails if any seed's draw gives the constant codec no value or two
// values.
TEST(ProfileWorkloadTest, constantExtraLiteralLengthsGetOneValue)
{
    GraphHints hints;
    hints.lzLiteralShare = 0.5;
    hints.lzTokensPerElt = 0.1;
    // Extra literal lengths through quantize_lengths, with uniform and with
    // Huffman-coded literal lanes, and straight into the constant codec.
    const std::pair<const char*, double> cases[] = {
        { "24:s2(4:s2(b,b),7:s2(28:n2(b)),10:n4(b),"
          "26:n4(10:n1(44:b(b)),b),10:n4(b))",
          0.9 },
        { "24:s2(4:s2(50:b(28:n1(b),b),50:b(28:n1(b),b)),7:s2(28:n2(b)),"
          "10:n4(b),26:n4(10:n1(44:b(b)),b),10:n4(b))",
          0.9 },
        { "24:s2(4:s2(b,b),7:s2(28:n2(b)),10:n4(b),10:n4(44:b(b)),10:n4(b))",
          0.5 },
        { "24:s2(4:s2(b,b),7:s2(28:n2(b)),10:n4(b),10:n4(44:b(b)),10:n4(b))",
          0.9 },
    };
    for (const auto& [graph, entropy] : cases) {
        EXPECT_EQ(
                rejectedSeeds(graph, 2 * 16384, hints, entropy),
                std::vector<uint64_t>{})
                << graph << " at entropy " << entropy;
    }
}

// 1-byte values take at most 256 distinct values, so 2-byte tokenize indices
// cannot occur on them. The row must fail with an error; a generator that
// searches for more distinct values than the width allows never returns.
TEST(ProfileWorkloadTest, tooWideIndicesFailTheRow)
{
    const ProfileFrames frames = makeProfileFrames(
            { { .graph        = "9:b(37:n1(10:n1(b),10:n2(b)))",
                .decodedBytes = 4096 } });
    EXPECT_NE(frames.rows[0].error, "");
}

// Extra match lengths that quantize to a constant code need long copies of
// one length; varied long copies give several codes, which the constant codec
// rejects, and the row fails.
TEST(ProfileWorkloadTest, constantExtraMatchLengthsKeepTheGraph)
{
    const ProfileFrames frames = makeProfileFrames(
            { { .graph        = "24:s8(6:s8(b),6:s2(b),10:n4(b),10:n4(b),"
                                "26:n4(10:n1(44:b(b)),b))",
                .decodedBytes = 8 * 8192 } });
    EXPECT_EQ(frames.rows[0].error, "");
}

} // namespace
} // namespace openzl::gpu::testkit
