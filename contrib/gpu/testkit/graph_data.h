// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>

#include "contrib/gpu/testkit/graph_text.h"

// Synthetic input for a graph built from decode graph text (see
// graph_from_text.h). The generator makes the input of each codec from the
// streams that its subtree expects, and inverts the structural codecs:
// transpose_split interleaves the lanes, delta sums the deltas, tokenize
// looks up the indices in an alphabet, splitn joins its blocks, and field_lz
// places runs and copies between literals. So a constant lane is constant, a
// tokenize index has the width of the text, and each stream of the frame
// comes from the model of the codec that codes it.

namespace openzl::gpu::testkit {

// The largest output-to-input ratio that a codec-ratio hint can take. Small
// streams of incompressible data can come out larger than their input.
inline constexpr double kMaxCodecRatio = 4;

// A draw that the generator cannot fill, such as a stream that comes out
// too short for its codec. Another draw or entropy can succeed. Graph text
// that the generator can never fill throws std::invalid_argument instead.
class DrawRejected : public std::runtime_error {
   public:
    using std::runtime_error::runtime_error;
};

// Measured structure of a frame that a profile can give, so that the frames
// match it more closely than the entropy alone does. Each field is the
// frame's aggregate over all codecs of that kind; an empty field keeps the
// generator's default model.
//
// The field_lz hints set the parse of every field_lz except one under a
// tokenize alphabet, which takes lz_alphabet_literal_share instead. With
// tokenize_fixed on 1-byte indices, matches take one or two short lengths, so
// the tokens keep few distinct values. With other token codecs, copies spread
// around the hinted mean length, and a hinted literal share packs them
// densely enough to reach it. Coded extra match lengths add a few long runs
// of varied length, as many as lz_long_match_share asks for. lz_offset_share
// sets how many matches code a new offset
// instead of a repeat offset, and lz_offset_bits how far back the copies
// read. The alphabet hint stays inside the range of alphabet sizes that the
// index width allows.
//
// The entropy-codec hints replace the entropy for the streams of those codecs.
// An FSE or Huffman stream draws from about the hinted share of distinct
// symbols, with a Zipf skew whose Shannon entropy gives the hinted ratio; a
// draw can miss rare symbols. A zstd stream takes the window mix whose zstd
// compression of the first 128 KiB gives the hinted ratio. Short streams come
// out less compressible than the hint, because the codec headers take a
// larger share of them. With the zstd sequence hints, a zstd stream is
// literals and copies of earlier bytes at the hinted rates and match shares
// instead, and the literal bytes take the skew that gives the hinted ratio:
// a share of them comes from zstd_literal_alphabet_share * 256 common values
// (256 without the hint).
// The sequence model needs both zstd_seqs_per_kb and zstd_literal_share; the
// five match-shape hints apply only with them.
struct GraphHints {
    // Share of field_lz elements that are literals, in [0, 1].
    std::optional<double> lzLiteralShare;
    // field_lz sequences (tokens) per element, in (0, 1].
    std::optional<double> lzTokensPerElt;
    // field_lz offsets per token, in [0, 1]: the share of sequences whose
    // match codes a new offset instead of a repeat offset.
    std::optional<double> lzOffsetShare;
    // Mean bit length of the offsets that field_lz codes, in (0, 32]. It
    // sets how far back the copies read.
    std::optional<double> lzOffsetBits;
    // field_lz extra match lengths per token: the share of matches longer
    // than the 4-bit match length code, in [0, 1].
    std::optional<double> lzLongMatchShare;
    // Literals per input element of the field_lz codecs under a tokenize
    // alphabet, which the other field_lz hints leave out, in [0, 1].
    std::optional<double> lzAlphabetLiteralShare;
    // tokenize alphabet size divided by the tokenized element count, in
    // (0, 1].
    std::optional<double> tokenAlphabetShare;
    // Output bytes divided by input bytes of the fse_v2 codecs, in
    // (0, kMaxCodecRatio].
    std::optional<double> fseRatio;
    // Distinct input symbols divided by input symbols of the fse_v2 codecs,
    // in (0, 1].
    std::optional<double> fseAlphabetShare;
    // The same two values for the Huffman codecs: huffman_v2,
    // huffman_struct_v2, and pivco_huffman.
    std::optional<double> hufRatio;
    std::optional<double> hufAlphabetShare;
    // Output bytes divided by input bytes of the zstd codecs, in
    // (0, kMaxCodecRatio].
    std::optional<double> zstdRatio;
    // zstd sequences per KiB of zstd input, in [0, 1024], and the share of
    // zstd input bytes that zstd codes as literals, in [0, 1].
    std::optional<double> zstdSeqsPerKb;
    std::optional<double> zstdLiteralShare;
    // Shares of zstd matches that reuse a recent offset, and of zstd matches
    // that read from fewer than 16 bytes back without a reused offset. Each
    // is in [0, 1], and together they are at most 1.
    std::optional<double> zstdRepShare;
    std::optional<double> zstdNearShare;
    // Shares of zstd matches of 4 to 7 bytes and of 32 bytes or more, and
    // share of zstd matched bytes in the near matches, each in [0, 1].
    std::optional<double> zstdShortShare;
    std::optional<double> zstdLongShare;
    std::optional<double> zstdNearByteShare;
    // The effective number of zstd literal byte values, 2 to the power of
    // their entropy in bits, as a share of 256, in (0, 1].
    std::optional<double> zstdLiteralAlphabetShare;
};

// Returns `bytes` bytes of input for the root stream of `node`. `entropy` in
// [0, 1] sets how much of the data the codecs can remove: 0 gives the most
// compressible data that the graph allows, and 1 the least. `hints` sets the
// field_lz parse, the tokenize alphabet sizes, and the streams of the FSE,
// Huffman, and zstd codecs where given (see GraphHints). The bytes
// depend only on the arguments and the state of `rng`. Throws
// std::invalid_argument if `bytes` is not a multiple of the element width of
// `node`, if `entropy` or a hint is out of range, or if the generator does
// not know a codec of a subtree that it makes data for. Throws DrawRejected
// if a stream of this draw is too short for its codec, such as 2-byte
// tokenize indices for fewer than 257 values.
std::string makeGraphInput(
        const GraphNode& node,
        size_t bytes,
        double entropy,
        std::mt19937_64& rng,
        const GraphHints& hints = {});

} // namespace openzl::gpu::testkit
