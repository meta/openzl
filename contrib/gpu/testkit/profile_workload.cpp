// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/testkit/profile_workload.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

#include "contrib/gpu/testkit/frame_factory.h"
#include "contrib/gpu/testkit/frame_verifier.h"
#include "contrib/gpu/testkit/graph_builders.h"
#include "contrib/gpu/testkit/graph_data.h"
#include "contrib/gpu/testkit/graph_from_text.h"
#include "contrib/gpu/testkit/graph_text.h"
#include "contrib/gpu/testkit/nimble_graph.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/CParam.hpp"
#include "openzl/openzl.hpp"
#include "openzl/shared/bits.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_reflection.h"

namespace openzl::gpu::testkit {

namespace {

// The sum of the bit lengths of the values of `data`, a numeric stream.
double bitLengthSum(const ZL_DataInfo* data)
{
    const size_t n     = ZL_DataInfo_getNumElts(data);
    const size_t width = ZL_DataInfo_getEltWidth(data);
    const auto* p = static_cast<const uint8_t*>(ZL_DataInfo_getDataPtr(data));
    if (p == nullptr || width == 0 || width > 8) {
        return 0;
    }
    double sum = 0;
    for (size_t i = 0; i < n; ++i) {
        uint64_t v = 0;
        std::memcpy(&v, p + i * width, width);
        sum += v == 0 ? 0 : 64 - ZL_clz64(v);
    }
    return sum;
}

// True if `stream` comes, through any chain of codecs, from the alphabet
// output of a tokenize codec, so that a codec whose input it is works under
// a tokenize alphabet. Reflection names the codec whose output a stream is
// as its producer, and lists a tokenize codec's outputs as the indices at 0
// and the alphabet at 1.
bool underAlphabet(const ZL_DataInfo* stream)
{
    const ZL_DataInfo* at = stream;
    // A chain is no longer than the codec count; the bound guards a cycle.
    for (int depth = 0; at != nullptr && depth < 1024; ++depth) {
        const ZL_CodecInfo* producer = ZL_DataInfo_getProducerCodec(at);
        if (producer == nullptr) {
            return false;
        }
        if (ZL_CodecInfo_isStandardCodec(producer)
            && (ZL_CodecInfo_getCodecID(producer)
                        == ZL_StandardTransformID_tokenize_fixed
                || ZL_CodecInfo_getCodecID(producer)
                        == ZL_StandardTransformID_tokenize_numeric)
            && ZL_CodecInfo_getNumOutputs(producer) == 2
            && ZL_CodecInfo_getOutput(producer, 1) == at) {
            return true;
        }
        at = ZL_CodecInfo_getNumInputs(producer) == 1
                ? ZL_CodecInfo_getInput(producer, 0)
                : nullptr;
    }
    return false;
}

std::vector<std::string> splitFields(std::string_view line, char separator)
{
    std::vector<std::string> fields(1);
    bool quoted = false;
    for (size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (separator == ',' && c == '"') {
            if (quoted && i + 1 < line.size() && line[i + 1] == '"') {
                fields.back() += '"';
                ++i;
            } else {
                quoted = !quoted;
            }
        } else if (c == separator && !quoted) {
            fields.emplace_back();
        } else {
            fields.back() += c;
        }
    }
    if (quoted) {
        throw std::invalid_argument("unterminated quote");
    }
    return fields;
}

size_t parseCount(const std::string& field, const std::string& column)
{
    size_t value         = 0;
    const char* end      = field.data() + field.size();
    const auto [at, err] = std::from_chars(field.data(), end, value);
    if (err != std::errc{} || at != end) {
        throw std::invalid_argument(
                column + " is not a number: \"" + field + "\"");
    }
    return value;
}

// A hint field: empty keeps the default model. The value must be in
// [0, most], and above 0 unless `zeroOk`.
std::optional<double> parseHint(
        const std::string& field,
        const std::string& column,
        bool zeroOk,
        double most = 1)
{
    if (field.empty()) {
        return std::nullopt;
    }
    double value         = 0;
    const char* end      = field.data() + field.size();
    const auto [at, err] = std::from_chars(field.data(), end, value);
    if (err != std::errc{} || at != end) {
        throw std::invalid_argument(
                column + " is not a number: \"" + field + "\"");
    }
    if (!((zeroOk ? value >= 0 : value > 0) && value <= most)) {
        throw std::invalid_argument(
                column + " is out of range: \"" + field + "\"");
    }
    return value;
}

// The index of each column that ProfileRow reads.
struct Columns {
    size_t graph;
    size_t decodedBytes;
    std::optional<size_t> frameBytes;
    std::optional<size_t> count;
    std::optional<size_t> workload;
    std::optional<size_t> lzLiteralShare;
    std::optional<size_t> lzTokensPerElt;
    std::optional<size_t> lzOffsetShare;
    std::optional<size_t> lzOffsetBits;
    std::optional<size_t> lzLongMatchShare;
    std::optional<size_t> lzAlphabetLiteralShare;
    std::optional<size_t> tokenAlphabetShare;
    std::optional<size_t> fseRatio;
    std::optional<size_t> fseAlphabetShare;
    std::optional<size_t> hufRatio;
    std::optional<size_t> hufAlphabetShare;
    std::optional<size_t> zstdRatio;
    std::optional<size_t> zstdSeqsPerKb;
    std::optional<size_t> zstdLiteralShare;
    std::optional<size_t> zstdRepShare;
    std::optional<size_t> zstdNearShare;
    std::optional<size_t> zstdShortShare;
    std::optional<size_t> zstdLongShare;
    std::optional<size_t> zstdNearByteShare;
    std::optional<size_t> zstdLiteralAlphabetShare;
};

Columns findColumns(const std::vector<std::string>& header)
{
    const auto find = [&](std::string_view name) -> std::optional<size_t> {
        const auto it = std::find(header.begin(), header.end(), name);
        if (it == header.end()) {
            return std::nullopt;
        }
        return static_cast<size_t>(it - header.begin());
    };
    const auto graph        = find("graph");
    const auto decodedBytes = find("decoded_bytes");
    if (!graph || !decodedBytes) {
        throw std::invalid_argument(
                "the header needs the columns graph and decoded_bytes");
    }
    return { .graph                    = *graph,
             .decodedBytes             = *decodedBytes,
             .frameBytes               = find("frame_bytes"),
             .count                    = find("count"),
             .workload                 = find("workload"),
             .lzLiteralShare           = find("lz_literal_share"),
             .lzTokensPerElt           = find("lz_tokens_per_elt"),
             .lzOffsetShare            = find("lz_offset_share"),
             .lzOffsetBits             = find("lz_offset_bits"),
             .lzLongMatchShare         = find("lz_long_match_share"),
             .lzAlphabetLiteralShare   = find("lz_alphabet_literal_share"),
             .tokenAlphabetShare       = find("tok_alphabet_share"),
             .fseRatio                 = find("fse_ratio"),
             .fseAlphabetShare         = find("fse_alphabet_share"),
             .hufRatio                 = find("huf_ratio"),
             .hufAlphabetShare         = find("huf_alphabet_share"),
             .zstdRatio                = find("zstd_ratio"),
             .zstdSeqsPerKb            = find("zstd_seqs_per_kb"),
             .zstdLiteralShare         = find("zstd_literal_share"),
             .zstdRepShare             = find("zstd_rep_share"),
             .zstdNearShare            = find("zstd_near_share"),
             .zstdShortShare           = find("zstd_short_share"),
             .zstdLongShare            = find("zstd_long_share"),
             .zstdNearByteShare        = find("zstd_near_byte_share"),
             .zstdLiteralAlphabetShare = find("zstd_literal_alphabet_share") };
}

ProfileRow parseRow(const std::vector<std::string>& fields, const Columns& c)
{
    const auto field = [&](size_t index) -> const std::string& {
        if (index >= fields.size()) {
            throw std::invalid_argument("missing fields");
        }
        return fields[index];
    };
    ProfileRow row;
    row.graph        = field(c.graph);
    row.decodedBytes = parseCount(field(c.decodedBytes), "decoded_bytes");
    if (c.frameBytes && !field(*c.frameBytes).empty()) {
        row.frameBytes = parseCount(field(*c.frameBytes), "frame_bytes");
    }
    if (c.count) {
        row.count = parseCount(field(*c.count), "count");
    }
    if (c.workload) {
        const size_t workload = parseCount(field(*c.workload), "workload");
        if (workload > UINT32_MAX) {
            throw std::invalid_argument("workload is too large");
        }
        row.workload = static_cast<uint32_t>(workload);
    }
    if (c.lzLiteralShare) {
        row.hints.lzLiteralShare =
                parseHint(field(*c.lzLiteralShare), "lz_literal_share", true);
    }
    if (c.lzTokensPerElt) {
        row.hints.lzTokensPerElt =
                parseHint(field(*c.lzTokensPerElt), "lz_tokens_per_elt", false);
    }
    if (c.lzOffsetShare) {
        row.hints.lzOffsetShare =
                parseHint(field(*c.lzOffsetShare), "lz_offset_share", true);
    }
    if (c.lzOffsetBits) {
        row.hints.lzOffsetBits =
                parseHint(field(*c.lzOffsetBits), "lz_offset_bits", false, 32);
    }
    if (c.lzLongMatchShare) {
        row.hints.lzLongMatchShare = parseHint(
                field(*c.lzLongMatchShare), "lz_long_match_share", true);
    }
    if (c.lzAlphabetLiteralShare) {
        row.hints.lzAlphabetLiteralShare = parseHint(
                field(*c.lzAlphabetLiteralShare),
                "lz_alphabet_literal_share",
                true);
    }
    if (c.tokenAlphabetShare) {
        row.hints.tokenAlphabetShare = parseHint(
                field(*c.tokenAlphabetShare), "tok_alphabet_share", false);
    }
    const auto ratio = [&](std::optional<size_t> column, const char* name) {
        return column ? parseHint(field(*column), name, false, kMaxCodecRatio)
                      : std::nullopt;
    };
    const auto share = [&](std::optional<size_t> column, const char* name) {
        return column ? parseHint(field(*column), name, false) : std::nullopt;
    };
    row.hints.fseRatio = ratio(c.fseRatio, "fse_ratio");
    row.hints.fseAlphabetShare =
            share(c.fseAlphabetShare, "fse_alphabet_share");
    row.hints.hufRatio = ratio(c.hufRatio, "huf_ratio");
    row.hints.hufAlphabetShare =
            share(c.hufAlphabetShare, "huf_alphabet_share");
    row.hints.zstdRatio     = ratio(c.zstdRatio, "zstd_ratio");
    row.hints.zstdSeqsPerKb = c.zstdSeqsPerKb
            ? parseHint(field(*c.zstdSeqsPerKb), "zstd_seqs_per_kb", true, 1024)
            : std::nullopt;
    const auto zeroOkShare  = [&](std::optional<size_t> column,
                                 const char* name) {
        return column ? parseHint(field(*column), name, true) : std::nullopt;
    };
    row.hints.zstdLiteralShare =
            zeroOkShare(c.zstdLiteralShare, "zstd_literal_share");
    row.hints.zstdRepShare  = zeroOkShare(c.zstdRepShare, "zstd_rep_share");
    row.hints.zstdNearShare = zeroOkShare(c.zstdNearShare, "zstd_near_share");
    row.hints.zstdShortShare =
            zeroOkShare(c.zstdShortShare, "zstd_short_share");
    row.hints.zstdLongShare = zeroOkShare(c.zstdLongShare, "zstd_long_share");
    row.hints.zstdNearByteShare =
            zeroOkShare(c.zstdNearByteShare, "zstd_near_byte_share");
    row.hints.zstdLiteralAlphabetShare =
            share(c.zstdLiteralAlphabetShare, "zstd_literal_alphabet_share");
    return row;
}

openzl::Input rootInput(const GraphNode& node, std::string_view data)
{
    if (node.type == 'v') {
        throw std::invalid_argument("string root streams are not supported");
    }
    if (node.type != 'b' && node.width == 0) {
        throw std::invalid_argument("zero element width");
    }
    if (node.type != 'b' && data.size() % node.width != 0) {
        throw std::invalid_argument(
                "the input does not fill elements of "
                + std::to_string(node.width) + " bytes");
    }
    switch (node.type) {
        case 'n':
            return openzl::Input::refNumeric(
                    data.data(), node.width, data.size() / node.width);
        case 's':
            return openzl::Input::refStruct(
                    data.data(), node.width, data.size() / node.width);
        default:
            return openzl::Input::refSerial(data.data(), data.size());
    }
}

std::mt19937_64
rowRng(uint64_t seed, size_t row, size_t frame, size_t attempt = 0)
{
    // seed_seq keeps the low 32 bits of each value, so the seed takes two.
    std::seed_seq seq{ seed & 0xffffffffU,
                       seed >> 32,
                       static_cast<uint64_t>(row),
                       static_cast<uint64_t>(frame),
                       static_cast<uint64_t>(attempt) };
    return std::mt19937_64{ seq };
}

// The entropy of each attempt at a frame. A codec can reject the streams of
// one draw, for example FSE on fewer than 2 match codes, or Huffman on a lane
// that comes out constant. Later attempts draw again, then move toward more
// matches and repeats, then toward fewer.
std::vector<double> attemptEntropies(double entropy)
{
    return { entropy,     entropy, entropy,           entropy / 2,
             entropy / 4, 0,       (entropy + 1) / 2, 1 };
}

struct Frame {
    std::string raw;
    std::string compressed;
};

// The hints of each attempt at a frame. A codec can reject every draw of a
// hinted stream, such as Huffman on a stream that is almost one value, or a
// tokenize alphabet that the hinted parse cannot hold. So attempts 2 to 5
// drop the entropy-codec hints, from the fitted entropy on, and the last
// attempts drop every hint.
GraphHints attemptHints(GraphHints hints, size_t attempt)
{
    if (attempt >= 6) {
        return {};
    }
    if (attempt >= 2) {
        hints.fseRatio                 = std::nullopt;
        hints.fseAlphabetShare         = std::nullopt;
        hints.hufRatio                 = std::nullopt;
        hints.hufAlphabetShare         = std::nullopt;
        hints.zstdRatio                = std::nullopt;
        hints.zstdSeqsPerKb            = std::nullopt;
        hints.zstdLiteralShare         = std::nullopt;
        hints.zstdRepShare             = std::nullopt;
        hints.zstdNearShare            = std::nullopt;
        hints.zstdShortShare           = std::nullopt;
        hints.zstdLongShare            = std::nullopt;
        hints.zstdNearByteShare        = std::nullopt;
        hints.zstdLiteralAlphabetShare = std::nullopt;
    }
    return hints;
}

// How many hints of `h` are set.
size_t setHints(const GraphHints& h)
{
    size_t n = 0;
    for (const auto* hint :
         { &h.lzLiteralShare,     &h.lzTokensPerElt,
           &h.lzOffsetShare,      &h.lzOffsetBits,
           &h.lzLongMatchShare,   &h.lzAlphabetLiteralShare,
           &h.tokenAlphabetShare, &h.fseRatio,
           &h.fseAlphabetShare,   &h.hufRatio,
           &h.hufAlphabetShare,   &h.zstdRatio,
           &h.zstdSeqsPerKb,      &h.zstdLiteralShare,
           &h.zstdRepShare,       &h.zstdNearShare,
           &h.zstdShortShare,     &h.zstdLongShare,
           &h.zstdNearByteShare,  &h.zstdLiteralAlphabetShare }) {
        n += hint->has_value() ? 1 : 0;
    }
    return n;
}

// The field_lz parse of `frame`: tokens per element and explicit offsets per
// token, over the same field_lz codecs as measureProfileRow() (see
// fieldLzTotals()), each empty if the frame has no such field_lz.
struct LzParse {
    std::optional<double> tokensPerElt;
    std::optional<double> offsetShare;
};

LzParse lzParseOf(const std::string& frame)
{
    std::unique_ptr<ZL_ReflectionCtx, void (*)(ZL_ReflectionCtx*)> rctx{
        ZL_ReflectionCtx_create(), ZL_ReflectionCtx_free
    };
    if (!rctx
        || ZL_isError(ZL_ReflectionCtx_setCompressedFrame(
                rctx.get(), frame.data(), frame.size()))) {
        return {};
    }
    const FieldLzTotals lz = fieldLzTotals(rctx.get());
    LzParse parse;
    if (lz.elts > 0 && lz.tokens > 0) {
        parse.tokensPerElt =
                static_cast<double>(lz.tokens) / static_cast<double>(lz.elts);
        parse.offsetShare = static_cast<double>(lz.offsets)
                / static_cast<double>(lz.tokens);
    }
    return parse;
}

// field_lz also finds matches that the plan did not place, such as repeats
// in skewed literals, which adds tokens and new offsets. If frame 0 of a row
// measures more than this factor of a hinted field_lz token or offset value,
// or less than its inverse, the row's later frames, and frame 0 once more,
// plan for the hint times the ratio of hinted to measured.
constexpr double kLzRefit = 1.1;

// The fit draws come from another stream than the frame draws, so that a
// frame does not replay the draws of a failed fit step.
constexpr size_t kFitStream = ~size_t{ 0 };

// Makes frame `j` of a row, and checks its graph and its decode.
Frame makeCheckedFrame(
        const GraphNode& node,
        const std::string& expect,
        size_t decodedBytes,
        double entropy,
        std::mt19937_64 rng,
        const EntropyCodecs& codecs,
        const GraphHints& hints)
{
    Frame frame;
    frame.raw = makeGraphInput(node, decodedBytes, entropy, rng, hints);
    if (frame.raw.size() != decodedBytes) {
        throw std::logic_error("the generator made the wrong number of bytes");
    }
    frame.compressed        = compressWithGraph(node, frame.raw, codecs);
    const std::string shape = decodeGraphShape(frame.compressed);
    if (shape != expect) {
        throw std::runtime_error("the frame has graph " + shape);
    }
    if (!decompressedEquals(frame.compressed, rootInput(node, frame.raw))) {
        throw std::runtime_error("the frame does not decode to its input");
    }
    return frame;
}

struct RowFrames {
    ProfileRowResult result;
    std::vector<std::string> raw;
    std::vector<std::string> compressed;
};

// The compressed size of frame 0 of a row at `entropy`, from the first
// draw that the codecs accept. Throws what the last draw throws.
size_t trialBytes(
        const ProfileRow& row,
        const GraphNode& node,
        size_t index,
        double entropy,
        const ProfileOptions& options)
{
    constexpr size_t kDraws = 3;
    for (size_t draw = 0;; ++draw) {
        try {
            std::mt19937_64 rng = rowRng(options.seed, index, kFitStream, draw);
            const std::string raw = makeGraphInput(
                    node, row.decodedBytes, entropy, rng, row.hints);
            return compressWithGraph(node, raw, options.codecs).size();
        } catch (const std::invalid_argument&) {
            throw;
        } catch (const std::exception&) {
            if (draw + 1 == kDraws) {
                throw;
            }
        }
    }
}

// Bisects the entropy so that frame 0 of the row compresses to about
// row.frameBytes. A larger entropy gives a larger frame. If the codecs reject
// every draw at one step, the fit stops at the entropy it reached.
double fitEntropy(
        const ProfileRow& row,
        const GraphNode& node,
        size_t index,
        const ProfileOptions& options)
{
    if (!row.frameBytes || options.fitSteps == 0) {
        return options.entropy;
    }
    double low  = 0;
    double high = 1;
    // The last entropy whose trial built a frame.
    std::optional<double> built;
    for (size_t step = 0; step < options.fitSteps; ++step) {
        const double mid = (low + high) / 2;
        size_t bytes     = 0;
        try {
            bytes = trialBytes(row, node, index, mid, options);
        } catch (const std::invalid_argument&) {
            throw;
        } catch (const std::exception&) {
            return built.value_or(mid);
        }
        built = mid;
        if (bytes < *row.frameBytes) {
            low = mid;
        } else {
            high = mid;
        }
    }
    return (low + high) / 2;
}

// Remakes frame 0 at a corrected `member` hint if frame 0 measures more than
// kLzRefit away from it, and keeps the remade frame and the corrected hint if
// they come closer.
void refitLzHint(
        Frame& frame,
        GraphHints& hints,
        std::optional<double> GraphHints::* member,
        std::optional<double> LzParse::* measured,
        double most,
        const GraphNode& node,
        const std::string& expect,
        size_t decodedBytes,
        double entropy,
        const std::mt19937_64& rng,
        const EntropyCodecs& codecs,
        const GraphHints& frameHints)
{
    const double want = *(hints.*member);
    // A zero target, such as lz_offset_share 0, has no ratio to correct by.
    if (want <= 0) {
        return;
    }
    const std::optional<double> got = lzParseOf(frame.compressed).*measured;
    if (!got || *got <= 0
        || (*got <= want * kLzRefit && *got * kLzRefit >= want)) {
        return;
    }
    GraphHints corrected = frameHints;
    corrected.*member    = std::clamp(want * want / *got, 1e-6, most);
    try {
        Frame again = makeCheckedFrame(
                node, expect, decodedBytes, entropy, rng, codecs, corrected);
        const std::optional<double> now = lzParseOf(again.compressed).*measured;
        if (now && *now > 0
            && std::abs(std::log(*now / want))
                    < std::abs(std::log(*got / want))) {
            frame         = std::move(again);
            hints.*member = corrected.*member;
        }
    } catch (const std::invalid_argument&) {
        throw;
    } catch (const std::exception&) {
        // Keep the first frame and the hint.
    }
}

RowFrames makeRowFrames(
        const ProfileRow& row,
        size_t index,
        const ProfileOptions& options)
{
    RowFrames out;
    try {
        const GraphNode node = parseGraphText(row.graph);
        const std::string expect =
                graphShape(withEntropyCodecs(node, options.codecs));
        out.result.entropy = fitEntropy(row, node, index, options);
        // The attempts without entropy-codec hints refit the entropy without
        // them, once a frame needs them: a hinted fit can fail every trial.
        std::optional<double> plainEntropy;
        GraphHints hints = row.hints;
        for (size_t j = 0; j < row.count; ++j) {
            const std::vector<double> entropies =
                    attemptEntropies(out.result.entropy);
            for (size_t attempt = 0;; ++attempt) {
                try {
                    double entropy = entropies[attempt];
                    if (attempt >= 2 && attempt < 6) {
                        if (!plainEntropy) {
                            ProfileRow plain = row;
                            plain.hints      = attemptHints(row.hints, 2);
                            plainEntropy =
                                    setHints(plain.hints) < setHints(row.hints)
                                    ? fitEntropy(plain, node, index, options)
                                    : out.result.entropy;
                        }
                        entropy = attemptEntropies(*plainEntropy)[attempt];
                    }
                    Frame frame = makeCheckedFrame(
                            node,
                            expect,
                            row.decodedBytes,
                            entropy,
                            rowRng(options.seed, index, j, attempt),
                            options.codecs,
                            attemptHints(hints, attempt));
                    if (j == 0 && attempt < 2) {
                        const std::pair<
                                std::optional<double> GraphHints::*,
                                std::optional<double> LzParse::*>
                                refits[] = {
                                    { &GraphHints::lzTokensPerElt,
                                      &LzParse::tokensPerElt },
                                    { &GraphHints::lzOffsetShare,
                                      &LzParse::offsetShare },
                                };
                        for (const auto& [member, measured] : refits) {
                            if (hints.*member) {
                                refitLzHint(
                                        frame,
                                        hints,
                                        member,
                                        measured,
                                        1.0,
                                        node,
                                        expect,
                                        row.decodedBytes,
                                        entropy,
                                        rowRng(options.seed, index, j, attempt),
                                        options.codecs,
                                        attemptHints(hints, attempt));
                            }
                        }
                    }
                    out.result.frameBytes += frame.compressed.size();
                    if (entropy != out.result.entropy) {
                        ++out.result.otherEntropyFrames;
                    }
                    if (setHints(attemptHints(row.hints, attempt))
                        < setHints(row.hints)) {
                        ++out.result.hintFallbackFrames;
                    }
                    out.raw.push_back(std::move(frame.raw));
                    out.compressed.push_back(std::move(frame.compressed));
                    break;
                } catch (const std::invalid_argument&) {
                    throw;
                } catch (const std::exception&) {
                    if (attempt + 1 == entropies.size()) {
                        throw;
                    }
                }
            }
        }
        out.result.frames = out.compressed.size();
    } catch (const std::exception& e) {
        out.result.error              = e.what();
        out.result.frames             = 0;
        out.result.otherEntropyFrames = 0;
        out.result.hintFallbackFrames = 0;
        out.result.frameBytes         = 0;
        out.raw.clear();
        out.compressed.clear();
    }
    return out;
}

} // namespace

FieldLzTotals fieldLzTotals(const ZL_ReflectionCtx* rctx)
{
    FieldLzTotals t;
    for (size_t i = 0; i < ZL_ReflectionCtx_getNumCodecs_lastChunk(rctx); ++i) {
        const ZL_CodecInfo* c = ZL_ReflectionCtx_getCodec_lastChunk(rctx, i);
        if (!ZL_CodecInfo_isStandardCodec(c)
            || ZL_CodecInfo_getCodecID(c) != ZL_StandardTransformID_field_lz
            || ZL_CodecInfo_getNumInputs(c) != 1
            || ZL_CodecInfo_getNumOutputs(c) != 5) {
            continue;
        }
        // Reflection lists field_lz's outputs in reverse slot order: extra
        // match lengths at 0, offsets at 2, tokens at 3, literals at 4.
        const ZL_DataInfo* in = ZL_CodecInfo_getInput(c, 0);
        const uint64_t literals =
                ZL_DataInfo_getNumElts(ZL_CodecInfo_getOutput(c, 4));
        if (underAlphabet(in)) {
            t.alphabetElts += ZL_DataInfo_getNumElts(in);
            t.alphabetLiterals += literals;
            continue;
        }
        t.elts += ZL_DataInfo_getNumElts(in);
        t.literals += literals;
        t.tokens += ZL_DataInfo_getNumElts(ZL_CodecInfo_getOutput(c, 3));
        t.offsets += ZL_DataInfo_getNumElts(ZL_CodecInfo_getOutput(c, 2));
        t.offsetBitSum += bitLengthSum(ZL_CodecInfo_getOutput(c, 2));
        t.longMatches += ZL_DataInfo_getNumElts(ZL_CodecInfo_getOutput(c, 0));
    }
    return t;
}

std::vector<ProfileRow> parseProfile(std::string_view text)
{
    std::vector<ProfileRow> rows;
    std::optional<Columns> columns;
    char separator = ',';
    size_t lineNo  = 0;
    size_t begin   = 0;
    while (begin < text.size()) {
        size_t end = text.find('\n', begin);
        if (end == std::string_view::npos) {
            end = text.size();
        }
        std::string_view line = text.substr(begin, end - begin);
        begin                 = end + 1;
        ++lineNo;
        if (!line.empty() && line.back() == '\r') {
            line.remove_suffix(1);
        }
        if (line.empty()) {
            continue;
        }
        try {
            if (!columns) {
                separator =
                        line.find('\t') != std::string_view::npos ? '\t' : ',';
                columns = findColumns(splitFields(line, separator));
                continue;
            }
            rows.push_back(parseRow(splitFields(line, separator), *columns));
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument(
                    "profile line " + std::to_string(lineNo) + ": " + e.what());
        }
    }
    if (!columns) {
        throw std::invalid_argument("the profile has no header");
    }
    return rows;
}

std::vector<ProfileRow> readProfile(const std::string& path)
{
    std::ifstream file{ path, std::ios::binary };
    if (!file) {
        throw std::runtime_error("cannot read " + path);
    }
    std::string text;
    std::array<char, 64 * 1024> chunk{};
    while (file.read(chunk.data(), chunk.size()) || file.gcount() > 0) {
        text.append(chunk.data(), static_cast<size_t>(file.gcount()));
    }
    if (file.bad()) {
        throw std::runtime_error("cannot read " + path);
    }
    return parseProfile(text);
}

std::string compressWithGraph(
        const GraphNode& node,
        std::string_view data,
        const EntropyCodecs& codecs)
{
    const NimbleCompressParams params;
    openzl::Compressor compressor;
    compressor.setParameter(
            openzl::CParam::CompressionLevel, params.compressionLevel);
    return makeFrameWithGraph(
            compressor,
            buildGraphFromText(compressor, node, codecs),
            rootInput(node, data),
            params.formatVersion);
}

ProfileFrames makeProfileFrames(
        const std::vector<ProfileRow>& rows,
        const ProfileOptions& options)
{
    // The frames stay in memory, so a profile's decoded bytes have a limit.
    uint64_t total = 0;
    for (const ProfileRow& row : rows) {
        // A row of count 0 still builds one trial frame for the fit.
        // Each frame costs at least kFrameCost bytes of memory.
        constexpr uint64_t kFrameCost = 64;
        const uint64_t frames         = std::max<uint64_t>(row.count, 1);
        const uint64_t bytes = std::max<uint64_t>(row.decodedBytes, kFrameCost);
        if (bytes > kMaxProfileBytes / frames) {
            throw std::invalid_argument("a profile row has too many bytes");
        }
        total += frames * bytes;
        if (total > kMaxProfileBytes) {
            throw std::invalid_argument("the profile has too many bytes");
        }
    }
    std::vector<RowFrames> made(rows.size());
    std::atomic<size_t> next{ 0 };
    const auto work = [&] {
        for (size_t i = next++; i < rows.size(); i = next++) {
            made[i] = makeRowFrames(rows[i], i, options);
        }
    };
    const size_t threads =
            std::max<size_t>(1, std::min(options.threads, rows.size()));
    std::vector<std::thread> pool;
    {
        // Joins the started workers if starting another one throws.
        struct JoinAll {
            std::vector<std::thread>& threads;
            ~JoinAll()
            {
                for (std::thread& thread : threads) {
                    if (thread.joinable()) {
                        thread.join();
                    }
                }
            }
        } joinAll{ pool };
        for (size_t t = 1; t < threads; ++t) {
            pool.emplace_back(work);
        }
        work();
    }

    ProfileFrames frames;
    frames.rows.reserve(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        for (size_t j = 0; j < made[i].compressed.size(); ++j) {
            frames.row.push_back(i);
            frames.workload.push_back(rows[i].workload);
            frames.raw.push_back(std::move(made[i].raw[j]));
            frames.compressed.push_back(std::move(made[i].compressed[j]));
        }
        frames.rows.push_back(std::move(made[i].result));
    }
    return frames;
}

} // namespace openzl::gpu::testkit
