// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>
#include <cstddef>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "contrib/gpu/testkit/frame_profile.h"
#include "contrib/gpu/testkit/frame_verifier.h"
#include "contrib/gpu/testkit/graph_builders.h"
#include "contrib/gpu/testkit/graph_data.h"
#include "contrib/gpu/testkit/graph_from_text.h"
#include "contrib/gpu/testkit/graph_text.h"
#include "contrib/gpu/testkit/mixed_workload.h"
#include "contrib/gpu/testkit/nimble_workloads.h"
#include "contrib/gpu/testkit/profile_workload.h"
#include "openzl/codecs/zl_lz4.h"
#include "openzl/common/wire_format.h"
#include "openzl/openzl.hpp"
#include "openzl/shared/mem.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_localParams.h"
#include "openzl/zl_reflection.h"

namespace openzl::gpu::testkit {
namespace {

const EntropyCodecs kPivcoBoth{ .pivcoForHuffman = true, .pivcoForFse = true };

// A field_lz whose tokens tokenize_fixed codes with 1-byte indices.
constexpr const char* kLzTokenizedGraph =
        "24:s8(6:s8(b),36:s2(6:s2(b),10:n1(b)),10:n4(b),10:n4(b),10:n4(b))";

// A field_lz graph whose tokens huffman_struct_v2 codes, with FSE on the
// offsets and the extra lengths.
constexpr const char* kLzStructTokenGraph =
        "24:s8(4:s8(b,b,b,b,b,b,b,b),51:s2(10:n1(49:b(52:n2(b),b)),b),"
        "25:n4(10:n1(49:b(52:n2(b),b)),b),26:n4(10:n1(49:b(52:n2(b),b)),b),"
        "26:n4(10:n1(49:b(52:n2(b),b)),b))";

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

using ReflectionCtxPtr =
        std::unique_ptr<ZL_ReflectionCtx, decltype(&ZL_ReflectionCtx_free)>;

ReflectionCtxPtr makeReflectionCtx()
{
    return ReflectionCtxPtr{ ZL_ReflectionCtx_create(),
                             &ZL_ReflectionCtx_free };
}

// Reads element `i` from a reflected numeric stream without assuming alignment.
uint64_t reflectedElt(const ZL_DataInfo* data, size_t i)
{
    const size_t w = ZL_DataInfo_getEltWidth(data);
    return ZL_readLE64_N(
            static_cast<const char*>(ZL_DataInfo_getDataPtr(data)) + i * w, w);
}

// Verifies that a reflected divide_by codec actually divided every element of
// its input stream by `expectedDivisor` (with at least one nonzero element so
// the divisor is observable).
void expectReflectedDivisor(const ZL_CodecInfo* codec, uint64_t expectedDivisor)
{
    ASSERT_EQ(ZL_CodecInfo_getNumInputs(codec), 1u);
    ASSERT_EQ(ZL_CodecInfo_getNumOutputs(codec), 1u);
    const ZL_DataInfo* in  = ZL_CodecInfo_getInput(codec, 0);
    const ZL_DataInfo* out = ZL_CodecInfo_getOutput(codec, 0);
    const size_t n         = ZL_DataInfo_getNumElts(in);
    ASSERT_EQ(ZL_DataInfo_getNumElts(out), n);
    bool sawNonZero = false;
    for (size_t i = 0; i < n; ++i) {
        const uint64_t x = reflectedElt(in, i);
        const uint64_t q = reflectedElt(out, i);
        EXPECT_EQ(q * expectedDivisor, x) << "element " << i;
        sawNonZero |= (x != 0);
    }
    EXPECT_TRUE(sawNonZero);
}

// Checks both outer and inner divide_by divisors of a nested divide_by frame.
void expectNestedDivisors(
        const std::string& frame,
        uint64_t outerExpected,
        uint64_t innerExpected)
{
    const ReflectionCtxPtr rctx = makeReflectionCtx();
    ASSERT_NE(rctx, nullptr);
    ASSERT_FALSE(ZL_isError(ZL_ReflectionCtx_setCompressedFrame(
            rctx.get(), frame.data(), frame.size())));
    const ZL_CodecInfo* outerDiv = nullptr;
    const ZL_CodecInfo* innerDiv = nullptr;
    for (size_t i = 0; i < ZL_ReflectionCtx_getNumCodecs_lastChunk(rctx.get());
         ++i) {
        const ZL_CodecInfo* c =
                ZL_ReflectionCtx_getCodec_lastChunk(rctx.get(), i);
        if (!ZL_CodecInfo_isStandardCodec(c)
            || ZL_CodecInfo_getCodecID(c) != ZL_StandardTransformID_divide_by) {
            continue;
        }
        const ZL_CodecInfo* producer =
                ZL_DataInfo_getProducerCodec(ZL_CodecInfo_getInput(c, 0));
        if (producer != nullptr && ZL_CodecInfo_isStandardCodec(producer)
            && ZL_CodecInfo_getCodecID(producer)
                    == ZL_StandardTransformID_divide_by) {
            innerDiv = c;
        } else {
            outerDiv = c;
        }
    }
    ASSERT_NE(outerDiv, nullptr);
    ASSERT_NE(innerDiv, nullptr);
    expectReflectedDivisor(outerDiv, outerExpected);
    expectReflectedDivisor(innerDiv, innerExpected);
}

// Returns the output element count of the first reflected codec with `codecId`
// in `frame`, or 0 if not found.
size_t reflectedFirstOutputElts(const std::string& frame, uint32_t codecId)
{
    const ReflectionCtxPtr rctx = makeReflectionCtx();
    if (rctx == nullptr
        || ZL_isError(ZL_ReflectionCtx_setCompressedFrame(
                rctx.get(), frame.data(), frame.size()))) {
        ADD_FAILURE() << "reflection cannot read the frame";
        return 0;
    }
    size_t elts = 0;
    for (size_t i = 0; i < ZL_ReflectionCtx_getNumCodecs_lastChunk(rctx.get());
         ++i) {
        const ZL_CodecInfo* c =
                ZL_ReflectionCtx_getCodec_lastChunk(rctx.get(), i);
        if (ZL_CodecInfo_isStandardCodec(c)
            && ZL_CodecInfo_getCodecID(c) == codecId
            && ZL_CodecInfo_getNumOutputs(c) >= 1) {
            elts = ZL_DataInfo_getNumElts(ZL_CodecInfo_getOutput(c, 0));
            break;
        }
    }
    return elts;
}

// Repeated codecs need distinct settings, and stripping settings in
// graphShape() must deduplicate split children and drop stored blocks when a
// coded block exists, matching decodeGraphShape(). Dropping or swapping either
// divide_by setting changes the reflected intermediate streams and fails this
// test.
TEST(ProfileWorkloadTest, parameterizedGraphsKeepTheirSettingsAndShape)
{
    const std::string splitText = "40:b(62:b{level=1}(b)|62:b{level=2}(b))*";
    const auto splitGraph       = parseGraphText(splitText);
    EXPECT_EQ(graphText(splitGraph), splitText);
    EXPECT_EQ(graphShape(splitGraph), "40:b(62:b(b))*");
    EXPECT_EQ(graphShape(parseGraphText("40:b(22:b(b)|b)*")), "40:b(22:b(b))*");
    EXPECT_EQ(graphShape(parseGraphText("40:b(b|b)*")), "40:b(b)*");

    const std::string text =
            "9:b(53:n4{divisor=3}(53:n4{divisor=7}(10:n4(b))))";
    const auto graph = parseGraphText(text);
    EXPECT_EQ(graphText(graph), text);
    EXPECT_EQ(graphShape(graph), "9:b(53:n4(53:n4(10:n4(b))))");
    EXPECT_NE(graph, parseGraphText(graphShape(graph)));
    const auto frames =
            makeProfileFrames({ { .graph = text, .decodedBytes = 4096 } });
    ASSERT_EQ(frames.raw.size(), 1u) << frames.rows.at(0).error;
    for (size_t i = 0; i < frames.raw.front().size(); i += 4) {
        EXPECT_EQ(ZL_readLE32(frames.raw.front().data() + i) % 21, 0u);
    }

    expectNestedDivisors(frames.compressed.front(), 3, 7);

    // Controlled input {42, 84} has GCD 42; after outer division by 3, the
    // inner stream {14, 28} has GCD 14, so dropping the inner divisor=7 falls
    // back to 14 and fails.
    std::string controlled(8, '\0');
    ZL_writeLE32(controlled.data(), 42);
    ZL_writeLE32(controlled.data() + 4, 84);
    expectNestedDivisors(compressWithGraph(graph, controlled), 3, 7);

    const std::string swappedFrame = compressWithGraph(
            parseGraphText("9:b(53:n4{divisor=7}(53:n4{divisor=3}(10:n4(b))))"),
            frames.raw.front());
    const std::string autoGcdFrame = compressWithGraph(
            parseGraphText(graphShape(graph)), frames.raw.front());
    EXPECT_NE(frames.compressed.front(), swappedFrame);
    EXPECT_NE(frames.compressed.front(), autoGcdFrame);
    EXPECT_EQ(decodeGraphShape(swappedFrame), graphShape(graph));
    EXPECT_EQ(decodeGraphShape(autoGcdFrame), graphShape(graph));
}

// Make real frames through the TSV entry point and verify that encoder
// settings reach the compressor rather than falling back to defaults. A wrong
// output order, incompatible draw, or dropped bitunpack, divide_by or LZ4
// setting makes the assertions fail.
TEST(ProfileWorkloadTest, generatesParameterizedFrames)
{
    const auto rows = parseProfile(
            "graph\tdecoded_bytes\tcount\tworkload\n"
            "9:b(3:n4(10:n4(b)))\t1024\t1\t0\n"
            "9:b(33:n2(6:s1(b),b))\t1024\t1\t0\n"
            "9:b(33:n2(6:s2(b),b))\t1024\t1\t0\n"
            "9:b(33:n4(6:s3(b),b))\t1024\t1\t0\n"
            "34:b{bits=13}(33:n2(6:s1(b),b))\t1302\t1\t1\n"
            "34:b{bits=1}(10:n1(b))\t8192\t1\t1\n"
            "9:b(53:n8{divisor=4294967297}(10:n8(b)))\t1024\t1\t1\n"
            "62:b{level=-5}(b)\t4096\t1\t2\n"
            "9:b(63:n4{widths=4+8+12+8}(10:n1(b),10:n1(b),10:n2(b),10:n1(b)))\t1024\t1\t2\n"
            "9:b(64:n4{preset=0}(10:n1(b),b))\t1024\t1\t2\n"
            "9:b(64:n8{custom=1+8+32+512}(10:n1(b),b))\t1024\t1\t2\n");
    const auto frames = makeProfileFrames(rows);
    ASSERT_EQ(frames.rows.size(), rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        EXPECT_EQ(frames.rows[i].frames, 1u)
                << rows[i].graph << ": " << frames.rows[i].error;
    }
    ASSERT_EQ(frames.compressed.size(), rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        EXPECT_EQ(frames.workload[i], rows[i].workload);
        EXPECT_EQ(
                decodeGraphShape(frames.compressed[i]),
                graphShape(parseGraphText(rows[i].graph)));
    }

    // Verify bitunpack bit widths via reflected output element counts
    // (default 16-bit and 8-bit widths would produce 651 and 8192 elements).
    EXPECT_EQ(
            reflectedFirstOutputElts(
                    frames.compressed[4], ZL_StandardTransformID_bitunpack),
            1302u * 8u / 13u);
    EXPECT_EQ(
            reflectedFirstOutputElts(
                    frames.compressed[5], ZL_StandardTransformID_bitunpack),
            8192u * 8u);
    EXPECT_GT(frames.compressed[5].size(), 8192u);

    // Verify divide_by uses the explicit 64-bit divisor rather than GCD:
    // on {2*d, 4*d}, GCD would divide by 2*d instead of d.
    {
        constexpr uint64_t kDiv = 4294967297ULL;
        std::string twoElts(16, '\0');
        ZL_writeLE64(twoElts.data(), 2 * kDiv);
        ZL_writeLE64(twoElts.data() + 8, 4 * kDiv);
        const std::string divFrame =
                compressWithGraph(parseGraphText(rows[6].graph), twoElts);
        const ReflectionCtxPtr rctx = makeReflectionCtx();
        ASSERT_NE(rctx, nullptr);
        ASSERT_FALSE(ZL_isError(ZL_ReflectionCtx_setCompressedFrame(
                rctx.get(), divFrame.data(), divFrame.size())));
        const ZL_CodecInfo* divCodec = nullptr;
        for (size_t i = 0;
             i < ZL_ReflectionCtx_getNumCodecs_lastChunk(rctx.get());
             ++i) {
            const ZL_CodecInfo* c =
                    ZL_ReflectionCtx_getCodec_lastChunk(rctx.get(), i);
            if (ZL_CodecInfo_isStandardCodec(c)
                && ZL_CodecInfo_getCodecID(c)
                        == ZL_StandardTransformID_divide_by) {
                divCodec = c;
            }
        }
        ASSERT_NE(divCodec, nullptr);
        expectReflectedDivisor(divCodec, kDiv);
    }

    // Verify LZ4 level=-5 is stored on the built graph and changes the
    // compressed frame relative to level=9.
    {
        openzl::Compressor compressor;
        const openzl::GraphID gid =
                buildGraphFromText(compressor, parseGraphText(rows[7].graph));
        const ZL_LocalParams lp =
                ZL_Compressor_Graph_getLocalParams(compressor.get(), gid);
        ASSERT_EQ(lp.intParams.nbIntParams, 1u);
        EXPECT_EQ(
                lp.intParams.intParams[0].paramId,
                ZL_LZ4_COMPRESSION_LEVEL_OVERRIDE_PID);
        EXPECT_EQ(lp.intParams.intParams[0].paramValue, -5);
        EXPECT_NE(
                frames.compressed[7],
                compressWithGraph(
                        parseGraphText("62:b{level=9}(b)"), frames.raw[7]));
    }
}

// Invalid shapes, stray split markers, unsupported nestings and settings must
// fail their own row without substituting defaults or stopping the valid row
// that follows.
TEST(ProfileWorkloadTest, rejectsInvalidCodecParametersPerRow)
{
    std::vector<ProfileRow> rows;
    for (const char* graph : {
                 "3:n4{bits=3}(10:n4(b))",
                 "34:b{bits=0}(10:n1(b))",
                 "34:b{bits=17}(10:n2(b))",
                 "53:n1{divisor=256}(10:n1(b))",
                 "53:n8{divisor=18446744073709551616}(10:n8(b))",
                 "63:n1{widths=4+5}(10:n1(b),10:n1(b))",
                 "64:n4{preset=3}(10:n1(b),b)",
                 "64:n4{custom=0+0+2}(10:n1(b),b)",
                 "33:n8(6:s3(b),b)",
                 "62:b{level=abc}(b)",
                 "62:b{level=1}(b)*",
                 "40:b(62:b{level=1}(b))",
                 "9:b(53:n4(53:n4{divisor=7}(10:n4(b))))",
                 "9:b(53:n4(48:n4(53:n4{divisor=7}(10:n4(b)))*))",
                 "9:b(53:n1(64:n1{custom=2+1}(10:n1(b),b)))",
                 "9:b(53:n4(35:n4(10:n2(b))))",
                 "9:b(64:n2{preset=2}(10:n1(b),44:b(b)))",
                 "9:b(63:n4{widths=8+24}(28:n1(b),10:n4(b)))",
                 "9:b(63:n2{widths=8+8}(53:n1{divisor=3}(10:n1(b)),"
                 "53:n1{divisor=7}(10:n1(b))))",
                 "9:b(63:n4{widths=8+24}(10:n1(9:b(10:n1(b))),"
                 "10:n4(9:b(10:n4(b)))))",
                 "34:b{bits=1}(64:n1{custom=4+4+4}(10:n1(b),b))",
                 "34:b{bits=4}(3:n1(53:n1{divisor=3}(10:n1(b))))",
                 "34:b{bits=4}(3:n1(63:n1{widths=1+1}(10:n1(b),10:n1(b))))",
                 "9:b(33:n2(6:s2(b),9:b(53:n1{divisor=3}(10:n1(b)))))",
                 "9:b(33:n2(7:s2(53:n2{divisor=3}(8:n2(6:s2(b)))),b))",
                 "9:b(33:n2(6:s2(b),34:b{bits=8}(53:n1{divisor=3}(10:n1(b)))))",
         }) {
        rows.push_back({ .graph = graph, .decodedBytes = 256 });
    }
    rows.push_back({ .graph = "34:b{bits=16}(10:n2(b))", .decodedBytes = 3 });
    rows.push_back({ .graph = "62:b(b)", .decodedBytes = 256 });
    const auto frames = makeProfileFrames(rows);
    ASSERT_EQ(frames.rows.size(), rows.size());
    for (size_t i = 0; i + 1 < rows.size(); ++i) {
        EXPECT_FALSE(frames.rows[i].error.empty()) << rows[i].graph;
    }
    EXPECT_EQ(frames.row, std::vector<size_t>{ rows.size() - 1 });

    // Direct validation checks: fixed invalid sizes, stray/missing split
    // markers, and bitSplit storage-shortcut marker validation must throw
    // std::invalid_argument before compression.
    std::mt19937_64 rng{ 1 };
    EXPECT_THROW(
            makeGraphInput(
                    parseGraphText("34:b{bits=16}(10:n2(b))"), 3, 0.5, rng),
            std::invalid_argument);
    EXPECT_THROW(
            makeGraphInput(parseGraphText("62:b{level=1}(b)*"), 256, 0.5, rng),
            std::invalid_argument);
    EXPECT_THROW(
            makeGraphInput(
                    parseGraphText("40:b(62:b{level=1}(b))"), 256, 0.5, rng),
            std::invalid_argument);
    EXPECT_THROW(
            makeGraphInput(
                    parseGraphText(
                            "24:s2(6:s2(34:b{bits=64}(10:n8(b))),6:s2(b),"
                            "10:n4(b),10:n4(b),10:n4(b))"),
                    6,
                    0.5,
                    rng),
            std::invalid_argument);
    EXPECT_THROW(
            makeGraphInput(
                    parseGraphText("9:b(1:n2(10:n2(34:b{bits=32}(10:n4(b)))))"),
                    256,
                    0.5,
                    rng),
            std::invalid_argument);
    {
        openzl::Compressor compressor;
        EXPECT_THROW(
                buildGraphFromText(
                        compressor,
                        parseGraphText(
                                "9:b(63:n2{widths=8+8}(10:n1(b),10:n1(b)*))")),
                std::invalid_argument);
        EXPECT_THROW(
                buildGraphFromText(
                        compressor,
                        parseGraphText(
                                "9:b(63:n2{widths=8+8}(10:n1(b)*,10:n1(b)))")),
                std::invalid_argument);
        EXPECT_THROW(
                buildGraphFromText(
                        compressor,
                        parseGraphText(
                                "9:b(63:n4{widths=8+24}(10:n1(n1),10:n4(n4)))")),
                std::invalid_argument);
    }
}

// Short SSO-sized strings must not trigger alignment UB in zigzag or bitunpack,
// two-level 1-bit bitunpack must expand and round-trip within the retry bound,
// pathological nested bitunpack must reject without allocating, and bitunpack
// under variable-length producers must succeed via draw retries.
TEST(ProfileWorkloadTest, shortStringsAndNestedBitunpackBounds)
{
    const std::vector<ProfileRow> shortRows = {
        { .graph = "9:b(3:n1(10:n1(b)))", .decodedBytes = 2 },
        { .graph = "9:b(3:n2(10:n2(b)))", .decodedBytes = 4 },
        { .graph = "9:b(3:n4(10:n4(b)))", .decodedBytes = 4 },
        { .graph = "9:b(3:n8(10:n8(b)))", .decodedBytes = 8 },
        { .graph = "34:b{bits=9}(10:n2(b))", .decodedBytes = 5 },
        { .graph = "34:b{bits=17}(10:n4(b))", .decodedBytes = 5 },
        { .graph = "34:b{bits=33}(10:n8(b))", .decodedBytes = 9 },
        { .graph        = "34:b{bits=1}(10:n1(34:b{bits=1}(10:n1(b))))",
          .decodedBytes = 4096 },
        { .graph        = "34:b{bits=1}(10:n1(34:b{bits=1}(63:n1{widths=2+2+4}"
                          "(10:n1(b),10:n1(b),10:n1(b)))))",
          .decodedBytes = 4096 },
        { .graph        = "9:b(1:n2(10:n2(34:b{bits=32}(10:n4(b)))))",
          .decodedBytes = 258 },
        { .graph = "9:b(37:n2(1:n2(10:n2(34:b{bits=32}(10:n4(b)))),10:n1(b)))",
          .decodedBytes = 1024 },
        { .graph        = "9:b(8:n8(4:s8(34:b{bits=1}(10:n1(34:b{bits=1}(10:n1("
                          "34:b{bits=2}(10:n1(b)))))),b,b,b,b,b,b,b)))",
          .decodedBytes = 4096 },
        { .graph        = "9:b(37:n4(10:n4(34:b{bits=64}(10:n8(b))),10:n1(b)))",
          .decodedBytes = 1024 },
        { .graph        = "24:s2(6:s2(34:b{bits=13}(10:n2(b))),6:s2(b),"
                          "10:n4(b),10:n4(b),10:n4(b))",
          .decodedBytes = 4096 },
    };
    const auto frames = makeProfileFrames(shortRows);
    ASSERT_EQ(frames.rows.size(), shortRows.size());
    for (size_t i = 0; i < shortRows.size(); ++i) {
        EXPECT_EQ(frames.rows[i].error, "") << shortRows[i].graph;
        EXPECT_EQ(frames.rows[i].frames, 1u) << shortRows[i].graph;
    }
    // Two-level 1-bit bitunpack expands 4096 bytes 64x to 262144 bytes.
    ASSERT_EQ(frames.compressed.size(), shortRows.size());
    EXPECT_GT(frames.compressed[7].size(), 262144u);

    // Three nested 1-bit layers on 1 KiB (512 KiB) must fail the 64x relative
    // expansion limit directly, well below the 256 MiB absolute ceiling.
    std::mt19937_64 rng{ 1 };
    EXPECT_THROW(
            makeGraphInput(
                    parseGraphText(
                            "34:b{bits=1}(10:n1(34:b{bits=1}(10:n1("
                            "34:b{bits=1}(10:n1(b))))))"),
                    1024,
                    0.5,
                    rng),
            std::invalid_argument);

    // Ten nested 1-bit bitunpack layers would expand 1 KiB to 1 TiB; it must
    // fail immediately without allocating while the following row succeeds.
    std::string nested = "b";
    for (int i = 0; i < 10; ++i) {
        nested.insert(0, "34:b{bits=1}(10:n1(");
        nested += "))";
    }
    const auto bounded = makeProfileFrames(
            { { .graph = nested, .decodedBytes = 1024 },
              { .graph = "62:b(b)", .decodedBytes = 256 } });
    ASSERT_EQ(bounded.rows.size(), 2u);
    EXPECT_FALSE(bounded.rows[0].error.empty());
    EXPECT_EQ(bounded.rows[1].error, "");
    EXPECT_EQ(bounded.row, std::vector<size_t>{ 1 });

    // Expanding bitunpack streams above the 256 MiB absolute ceiling must throw
    // before allocating, including beneath leaf-model shortcuts like bitpack.
    EXPECT_THROW(
            makeGraphInput(
                    parseGraphText(
                            "34:b{bits=1}(10:n1(34:b{bits=1}(10:n1(b))))"),
                    size_t{ 8 } << 20,
                    0.5,
                    rng),
            std::invalid_argument);
    EXPECT_THROW(
            makeGraphInput(
                    parseGraphText(
                            "27:b(34:b{bits=1}(10:n1(34:b{bits=1}(28:n1(b)))))"),
                    size_t{ 8 } << 20,
                    1.0,
                    rng),
            std::invalid_argument);
    EXPECT_THROW(
            makeGraphInput(
                    parseGraphText("34:b{bits=4}(10:n1(b))"),
                    size_t{ 300 } << 20,
                    0.5,
                    rng),
            std::invalid_argument);

    // A sorted tokenize alphabet with delta_int over bitunpack has 3 distinct
    // values -> 2 deltas (8 bytes) -> 1 64-bit bitunpack output element.
    {
        const GraphNode tokDelta = parseGraphText(
                "9:b(37:n4(1:n4(10:n4(34:b{bits=64}(10:n8(b)))),10:n1(b)))");
        const std::string raw   = makeGraphInput(tokDelta, 12, 1.0, rng);
        const std::string frame = compressWithGraph(tokDelta, raw);
        EXPECT_EQ(decodeGraphShape(frame), graphShape(tokDelta));
        EXPECT_EQ(
                reflectedFirstOutputElts(
                        frame, ZL_StandardTransformID_bitunpack),
                1u);
    }
}

// Constrained successors must stay valid under narrowing parents and nested
// explicit-then-GCD divide_by, and bitSplit must accept shared width-compatible
// or numerically equivalent successors. Breaking range propagation, GCD
// chaining, or bitSplit successor matching fails these rows.
TEST(ProfileWorkloadTest, constrainedSuccessorsAndBitSplitSharing)
{
    // Narrowing parents preserving divide_by, partition, and range_pack
    // invariants across multiple seeds.
    const std::vector<std::string> constrained = {
        "34:b{bits=4}(53:n1{divisor=3}(10:n1(b)))",
        "9:b(63:n1{widths=4+4}(53:n1{divisor=3}(10:n1(b)),"
        "53:n1{divisor=3}(10:n1(b))))",
        "34:b{bits=7}(64:n1{preset=0}(10:n1(b),b))",
        "9:b(53:n1{divisor=2}(64:n1{preset=0}(10:n1(b),b)))",
        "9:b(64:n1{preset=0}(53:n1{divisor=3}(10:n1(b)),b))",
        "34:b{bits=9}(35:n2(10:n1(b)))",
        "9:b(53:n2{divisor=255}(35:n2(10:n2(b))))",
    };
    for (const std::string& graph : constrained) {
        const GraphNode node = parseGraphText(graph);
        for (uint64_t seed = 1; seed <= 16; ++seed) {
            std::mt19937_64 rng{ seed };
            const std::string raw   = makeGraphInput(node, 144, 0.5, rng);
            const std::string frame = compressWithGraph(node, raw);
            EXPECT_EQ(decodeGraphShape(frame), graphShape(node))
                    << graph << " seed " << seed;
        }
    }

    const std::vector<ProfileRow> rows = {
        { .graph        = "9:b(53:n4{divisor=3}(53:n4(10:n4(b))))",
          .decodedBytes = 1024 },
        { .graph        = "9:b(63:n4{widths=8+24}(28:n1(b),28:n4(b)))",
          .decodedBytes = 1024 },
        { .graph = "9:b(63:n2{widths=4+12}(10:n1(22:b(b)),10:n2(22:b(b))))",
          .decodedBytes = 1024 },
        { .graph        = "9:b(63:n2{widths=8+8}(53:n1{divisor=3}(10:n1(b)),"
                          "53:n1{divisor=03}(10:n1(b))))",
          .decodedBytes = 1024 },
        { .graph =
                  "9:b(63:n2{widths=4+12}(63:n1{widths=2+2}(10:n1(b),10:n1(b)),"
                  "63:n2{widths=2+2}(10:n1(b),10:n1(b))))",
          .decodedBytes = 1024 },
    };
    const auto frames = makeProfileFrames(rows);
    ASSERT_EQ(frames.rows.size(), rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        EXPECT_EQ(frames.rows[i].error, "") << rows[i].graph;
        EXPECT_EQ(frames.rows[i].frames, 1u) << rows[i].graph;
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

// lz_offset_bits sets how far back field_lz copies read: rows hinted to
// near and to far offsets measure near their hints and in that order. The
// test fails if the generator ignores the hint or measures the offsets
// wrong.
TEST(ProfileWorkloadTest, lzOffsetBitsSetsTheDistances)
{
    ProfileRow near{ .graph = kLzStructTokenGraph, .decodedBytes = 8 * 65536 };
    near.hints.lzLiteralShare  = 0.5;
    near.hints.lzTokensPerElt  = 0.05;
    near.hints.lzOffsetBits    = 3;
    ProfileRow far             = near;
    far.hints.lzOffsetBits     = 7;
    const ProfileFrames frames = makeProfileFrames({ near, far });
    ASSERT_EQ(frames.compressed.size(), 2U);
    const auto nearBits =
            measureProfileRow(frames.compressed[0]).hints.lzOffsetBits;
    const auto farBits =
            measureProfileRow(frames.compressed[1]).hints.lzOffsetBits;
    ASSERT_TRUE(nearBits && farBits);
    EXPECT_NEAR(*nearBits, 3, 1);
    EXPECT_NEAR(*farBits, 7, 1);
}

// The zstd copy-length shares must follow the hints that a row sets and
// keep the mean copy length. A row with a long share and no short share,
// as older profiles have, must keep long copies long enough for its mean;
// a row with no shape hints and a short mean must get no long copies. The
// test fails if a hinted long share drops the mean or a short mean draws
// long copies.
TEST(ProfileWorkloadTest, zstdCopySharesKeepTheMean)
{
    ProfileRow longOnly{ .graph = "22:b(b)", .decodedBytes = 65536 };
    longOnly.hints.zstdSeqsPerKb    = 9.216;
    longOnly.hints.zstdLiteralShare = 0.1;
    longOnly.hints.zstdLongShare    = 0.5;
    ProfileRow shortMean{ .graph = "22:b(b)", .decodedBytes = 65536 };
    shortMean.hints.zstdSeqsPerKb    = 50;
    shortMean.hints.zstdLiteralShare = 0.3;
    const ProfileFrames frames =
            makeProfileFrames({ longOnly, shortMean }, { .fitSteps = 0 });
    ASSERT_EQ(frames.compressed.size(), 2U);
    const GraphHints a = measureProfileRow(frames.compressed[0]).hints;
    const GraphHints b = measureProfileRow(frames.compressed[1]).hints;
    ASSERT_TRUE(a.zstdSeqsPerKb && a.zstdLongShare && b.zstdLongShare);
    // zstd splits some long copies, so the rate comes out above the hint,
    // but far below the rate of copies at the mid-band mean.
    EXPECT_LT(*a.zstdSeqsPerKb, 20);
    EXPECT_NEAR(*a.zstdLongShare, 0.5, 0.15);
    EXPECT_LT(*b.zstdLongShare, 0.05);
}

// zstd_literal_alphabet_share must set how many byte values the zstd
// literals use. The test fails if the measured literal alphabet is far from
// the hint.
TEST(ProfileWorkloadTest, zstdLiteralAlphabetHintSetsTheLiterals)
{
    std::vector<ProfileRow> rows;
    for (const double share : { 0.02, 0.6 }) {
        ProfileRow row{ .graph = "22:b(b)", .decodedBytes = 65536 };
        row.hints.zstdSeqsPerKb            = 30;
        row.hints.zstdLiteralShare         = 0.5;
        row.hints.zstdLiteralAlphabetShare = share;
        rows.push_back(row);
    }
    const ProfileFrames frames = makeProfileFrames(rows, { .fitSteps = 0 });
    ASSERT_EQ(frames.compressed.size(), 2U);
    const auto small = measureProfileRow(frames.compressed[0])
                               .hints.zstdLiteralAlphabetShare;
    const auto large = measureProfileRow(frames.compressed[1])
                               .hints.zstdLiteralAlphabetShare;
    ASSERT_TRUE(small && large);
    EXPECT_NEAR(*small, 0.02, 0.01);
    EXPECT_NEAR(*large, 0.6, 0.1);
}

// Without zstd_literal_alphabet_share, the literal alphabet size is what fits
// zstd_ratio. The test fails if a row without the alphabet hint cannot reach
// a low and a high hinted ratio.
TEST(ProfileWorkloadTest, zstdRatioFitsWithoutAlphabetHint)
{
    std::vector<ProfileRow> rows;
    for (const double ratio : { 0.35, 0.85 }) {
        ProfileRow row{ .graph = "22:b(b)", .decodedBytes = 65536 };
        row.hints.zstdSeqsPerKb    = 5;
        row.hints.zstdLiteralShare = 0.9;
        row.hints.zstdRatio        = ratio;
        rows.push_back(row);
    }
    const ProfileFrames frames = makeProfileFrames(rows, { .fitSteps = 0 });
    ASSERT_EQ(frames.compressed.size(), 2U);
    for (size_t i = 0; i < rows.size(); ++i) {
        EXPECT_EQ(frames.rows[i].hintFallbackFrames, 0U);
        const auto measured =
                measureProfileRow(frames.compressed[i]).hints.zstdRatio;
        ASSERT_TRUE(measured);
        EXPECT_NEAR(*measured, *rows[i].hints.zstdRatio, 0.1);
    }
}

// A full literal alphabet must make every byte value available to the zstd
// literals. The test fails if the common values repeat, which leaves fewer
// distinct values than the hint asks for.
TEST(ProfileWorkloadTest, fullLiteralAlphabetUsesEveryByteValue)
{
    ProfileRow row{ .graph = "22:b(b)", .decodedBytes = 4 * 65536 };
    row.hints.zstdSeqsPerKb            = 1;
    row.hints.zstdLiteralShare         = 1;
    row.hints.zstdLiteralAlphabetShare = 1;
    const ProfileFrames frames = makeProfileFrames({ row }, { .fitSteps = 0 });
    ASSERT_EQ(frames.raw.size(), 1U);
    std::array<bool, 256> seen{};
    for (const char c : frames.raw[0]) {
        seen[static_cast<uint8_t>(c)] = true;
    }
    EXPECT_EQ(std::count(seen.begin(), seen.end(), true), 256);
}

// lz_offset_share 0 asks for no new offsets, so every match uses a repeat
// offset or a run. The per-row refit corrects a hint by the ratio of hinted to
// measured, which has no meaning for a zero target. The test fails if a zero
// offset share divides by zero, fails the row, or makes its hints fall back.
TEST(ProfileWorkloadTest, zeroOffsetShareBuilds)
{
    ProfileRow row{ .graph = kLzStructTokenGraph, .decodedBytes = 8 * 65536 };
    row.hints.lzLiteralShare = 0.6;
    row.hints.lzTokensPerElt = 0.15;
    row.hints.lzOffsetShare  = 0;
    std::feclearexcept(FE_ALL_EXCEPT);
    const ProfileFrames frames = makeProfileFrames({ row }, { .fitSteps = 0 });
    EXPECT_FALSE(std::fetestexcept(FE_DIVBYZERO));
    ASSERT_EQ(frames.rows.size(), 1U);
    EXPECT_EQ(frames.rows[0].error, "");
    EXPECT_EQ(frames.rows[0].hintFallbackFrames, 0U);
}

// lz_long_match_share must set how many field_lz matches write an extra
// match length. The test fails if the measured share is far from the hint.
TEST(ProfileWorkloadTest, lzLongMatchHintSetsTheLongMatches)
{
    std::vector<ProfileRow> rows;
    for (const double share : { 0.05, 0.3 }) {
        ProfileRow row{ .graph        = kLzStructTokenGraph,
                        .decodedBytes = 8 * 65536 };
        row.hints.lzLiteralShare   = 0.4;
        row.hints.lzTokensPerElt   = 0.05;
        row.hints.lzLongMatchShare = share;
        rows.push_back(row);
    }
    const ProfileFrames frames = makeProfileFrames(rows, { .fitSteps = 0 });
    ASSERT_EQ(frames.compressed.size(), rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto measured =
                measureProfileRow(frames.compressed[i]).hints.lzLongMatchShare;
        ASSERT_TRUE(measured);
        EXPECT_NEAR(*measured, *rows[i].hints.lzLongMatchShare, 0.05);
    }
}

// lz_alphabet_literal_share must set the literal share of a field_lz under a
// tokenize alphabet, and the other field_lz hints must leave that field_lz
// out. The test fails if the measured alphabet share is far from the hint.
TEST(ProfileWorkloadTest, lzAlphabetHintSetsTheAlphabetParse)
{
    const std::string graph =
            "9:b(37:n4(1:n4(8:n4(24:s4(4:s4(b,b,b,b),6:s2(b),10:n4(b),"
            "10:n4(b),10:n4(b)))),10:n1(22:b(b))))";
    std::vector<ProfileRow> rows;
    for (const double share : { 0.3, 0.95 }) {
        ProfileRow row{ .graph = graph, .decodedBytes = 4 * 8192 };
        row.hints.tokenAlphabetShare     = 256.0 / 8192;
        row.hints.lzAlphabetLiteralShare = share;
        rows.push_back(row);
    }
    const ProfileFrames frames = makeProfileFrames(rows, { .fitSteps = 0 });
    ASSERT_EQ(frames.compressed.size(), rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        const GraphHints h = measureProfileRow(frames.compressed[i]).hints;
        ASSERT_TRUE(h.lzAlphabetLiteralShare);
        // field_lz finds fewer matches than planned in a short alphabet.
        EXPECT_NEAR(
                *h.lzAlphabetLiteralShare,
                *rows[i].hints.lzAlphabetLiteralShare,
                0.2);
        EXPECT_FALSE(h.lzLiteralShare);
    }
}

// With lz_long_match_share, the parse must keep the hinted token budget: the
// long runs take the matched values that the copies cannot hold within the
// match length code, instead of more copies. The test checks the encoded
// frames of a varied-length token graph and a 1-byte tokenize_fixed token
// graph, each with coded extra match lengths. It fails if the token rate,
// the long-match share or the literal share of a frame drifts from its hints,
// or if a row falls back to fewer hints.
TEST(ProfileWorkloadTest, lzLongMatchHintKeepsTheTokenBudget)
{
    const char* graphs[] = {
        kLzStructTokenGraph,
        "24:s8(6:s8(b),36:s2(6:s2(b),10:n1(b)),10:n4(b),10:n4(b),"
        "26:n4(10:n1(49:b(52:n2(b),b)),b))",
    };
    std::vector<ProfileRow> rows;
    for (const char* graph : graphs) {
        ProfileRow row{ .graph = graph, .decodedBytes = 8 * 65536 };
        row.hints.lzLiteralShare   = 0.4;
        row.hints.lzTokensPerElt   = 0.025;
        row.hints.lzLongMatchShare = 0.1;
        rows.push_back(row);
    }
    const ProfileFrames frames = makeProfileFrames(rows, { .fitSteps = 0 });
    ASSERT_EQ(frames.compressed.size(), rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        EXPECT_EQ(frames.rows[i].hintFallbackFrames, 0U) << graphs[i];
        const GraphHints h = measureProfileRow(frames.compressed[i]).hints;
        ASSERT_TRUE(h.lzTokensPerElt && h.lzLongMatchShare && h.lzLiteralShare);
        EXPECT_NEAR(*h.lzTokensPerElt, 0.025, 0.004) << graphs[i];
        EXPECT_NEAR(*h.lzLongMatchShare, 0.1, 0.03) << graphs[i];
        EXPECT_NEAR(*h.lzLiteralShare, 0.4, 0.05) << graphs[i];
    }
}

// The per-row refit and measureProfileRow() must count the same field_lz
// codecs: the field_lz hints leave out a field_lz under a tokenize alphabet,
// which takes lz_alphabet_literal_share. The graph has a field_lz on the
// tokenize indices and one under the alphabet. The test fails if the token
// rate or the offset share of the measured frame drifts from its hints,
// which happens when the refit counts the alphabet field_lz, or if the
// alphabet hint does not survive writeProfile() and parseProfile().
TEST(ProfileWorkloadTest, lzHintsAndRefitCountTheSameFieldLz)
{
    ProfileRow row{ .graph = "9:b(37:n8(1:n8(8:n8(24:s8(4:s8(b,b,b,b,b,b,b,"
                             "b),6:s2(b),10:n4(b),10:n4(b),10:n4(b)))),8:n2("
                             "24:s2(4:s2(b,b),7:s2(28:n2(b)),10:n4(b),10:n4(b)"
                             ",10:n4(b)))))",
                    .decodedBytes = 8 * 16384 };
    row.hints.tokenAlphabetShare     = 4000.0 / 16384;
    row.hints.lzLiteralShare         = 0.5;
    row.hints.lzTokensPerElt         = 0.1;
    row.hints.lzOffsetShare          = 0.8;
    row.hints.lzAlphabetLiteralShare = 0.9;
    const ProfileFrames frames = makeProfileFrames({ row }, { .fitSteps = 0 });
    ASSERT_EQ(frames.compressed.size(), 1U);
    EXPECT_EQ(frames.rows[0].hintFallbackFrames, 0U);
    const ProfileRow measured = measureProfileRow(frames.compressed[0]);
    const GraphHints& h       = measured.hints;
    ASSERT_TRUE(
            h.lzTokensPerElt && h.lzOffsetShare && h.lzAlphabetLiteralShare);
    EXPECT_NEAR(*h.lzTokensPerElt, 0.1, 0.015);
    EXPECT_NEAR(*h.lzOffsetShare, 0.8, 0.1);
    EXPECT_NEAR(*h.lzAlphabetLiteralShare, 0.9, 0.1);
    const std::vector<ProfileRow> parsed =
            parseProfile(writeProfile({ measured }));
    ASSERT_EQ(parsed.size(), 1U);
    ASSERT_TRUE(parsed[0].hints.lzAlphabetLiteralShare);
    EXPECT_NEAR(
            *parsed[0].hints.lzAlphabetLiteralShare,
            *h.lzAlphabetLiteralShare,
            1e-5);
}

// measureProfileRow() must read back the graph, the sizes, and the hints of
// frames that the hints made: the field_lz parse, a Huffman stream, a zstd
// stream from the sequence hints, and a tokenize alphabet. writeProfile() must
// write rows that parseProfile() reads back with every field. The test fails if
// a measured hint looks at the wrong codec output (such as an entropy codec's
// table instead of its bitstream) or a profile column is missing or misnamed.
TEST(ProfileWorkloadTest, measuredRowsGiveBackTheirHints)
{
    ProfileRow lz{ .graph = kLzStructTokenGraph, .decodedBytes = 8 * 65536 };
    lz.hints.lzLiteralShare = 0.6;
    lz.hints.lzTokensPerElt = 0.15;
    ProfileRow huf{ .graph = "50:b(28:n1(b),b)", .decodedBytes = 65536 };
    huf.hints.hufRatio         = 0.6;
    huf.hints.hufAlphabetShare = 0.002;
    ProfileRow zstd{ .graph = "22:b(b)", .decodedBytes = 65536 };
    zstd.hints.zstdSeqsPerKb    = 20;
    zstd.hints.zstdLiteralShare = 0.3;
    zstd.hints.zstdRepShare     = 0.2;
    zstd.hints.zstdShortShare   = 0.6;
    ProfileRow tok{ .graph        = "9:b(37:n4(10:n4(b),10:n1(b)))",
                    .decodedBytes = 65536 };
    tok.hints.tokenAlphabetShare       = 0.005;
    const std::vector<ProfileRow> rows = { lz, huf, zstd, tok };
    const ProfileFrames frames         = makeProfileFrames(rows);
    ASSERT_EQ(frames.compressed.size(), rows.size());

    std::vector<ProfileRow> measured;
    for (size_t i = 0; i < rows.size(); ++i) {
        measured.push_back(measureProfileRow(frames.compressed[i]));
        EXPECT_EQ(measured[i].graph, decodeGraphShape(frames.compressed[i]));
        EXPECT_EQ(measured[i].decodedBytes, rows[i].decodedBytes);
        EXPECT_EQ(measured[i].frameBytes, frames.compressed[i].size());
    }
    const GraphHints& m0 = measured[0].hints;
    ASSERT_TRUE(
            m0.lzLiteralShare && m0.lzTokensPerElt && m0.lzOffsetShare
            && m0.fseRatio);
    EXPECT_NEAR(*m0.lzLiteralShare, 0.6, 0.1);
    EXPECT_NEAR(*m0.lzTokensPerElt, 0.15, 0.05);
    ASSERT_TRUE(
            measured[1].hints.hufRatio && measured[1].hints.hufAlphabetShare);
    EXPECT_NEAR(*measured[1].hints.hufRatio, 0.6, 0.1);
    EXPECT_NEAR(*measured[1].hints.hufAlphabetShare, 0.002, 0.001);
    const GraphHints& m2 = measured[2].hints;
    ASSERT_TRUE(m2.zstdSeqsPerKb && m2.zstdLiteralShare && m2.zstdRepShare);
    EXPECT_NEAR(*m2.zstdSeqsPerKb, 20, 10);
    EXPECT_NEAR(*m2.zstdLiteralShare, 0.3, 0.1);
    EXPECT_GT(*m2.zstdRepShare, 0.1);
    ASSERT_TRUE(m2.zstdShortShare);
    EXPECT_NEAR(*m2.zstdShortShare, 0.6, 0.15);
    ASSERT_TRUE(measured[3].hints.tokenAlphabetShare);
    EXPECT_NEAR(*measured[3].hints.tokenAlphabetShare, 0.005, 0.002);

    for (size_t i = 0; i < measured.size(); ++i) {
        measured[i].count    = i + 2;
        measured[i].workload = static_cast<uint32_t>(i + 1);
    }

    const std::vector<ProfileRow> parsed = parseProfile(writeProfile(measured));
    ASSERT_EQ(parsed.size(), measured.size());
    const auto hintsOf = [](const GraphHints& h) {
        return std::vector<const std::optional<double>*>{
            &h.lzLiteralShare,     &h.lzTokensPerElt,
            &h.lzOffsetShare,      &h.lzOffsetBits,
            &h.lzLongMatchShare,   &h.lzAlphabetLiteralShare,
            &h.tokenAlphabetShare, &h.fseRatio,
            &h.fseAlphabetShare,   &h.hufRatio,
            &h.hufAlphabetShare,   &h.zstdRatio,
            &h.zstdSeqsPerKb,      &h.zstdLiteralShare,
            &h.zstdRepShare,       &h.zstdNearShare,
            &h.zstdShortShare,     &h.zstdLongShare,
            &h.zstdNearByteShare,  &h.zstdLiteralAlphabetShare
        };
    };
    for (size_t i = 0; i < parsed.size(); ++i) {
        EXPECT_EQ(parsed[i].graph, measured[i].graph);
        EXPECT_EQ(parsed[i].decodedBytes, measured[i].decodedBytes);
        EXPECT_EQ(parsed[i].frameBytes, measured[i].frameBytes);
        EXPECT_EQ(parsed[i].count, measured[i].count);
        EXPECT_EQ(parsed[i].workload, measured[i].workload);
        const auto got  = hintsOf(parsed[i].hints);
        const auto want = hintsOf(measured[i].hints);
        for (size_t k = 0; k < want.size(); ++k) {
            ASSERT_EQ(got[k]->has_value(), want[k]->has_value())
                    << "row " << i << " hint " << k;
            if (want[k]->has_value()) {
                EXPECT_NEAR(**got[k], **want[k], 1e-5 * (1 + **want[k]))
                        << "row " << i << " hint " << k;
            }
        }
    }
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
