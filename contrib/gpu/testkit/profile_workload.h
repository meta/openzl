// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "contrib/gpu/testkit/graph_builders.h"
#include "contrib/gpu/testkit/graph_data.h"
#include "contrib/gpu/testkit/graph_text.h"
#include "openzl/zl_reflection.h"

// Synthetic workloads from a profile: a table of decode graphs and frame
// sizes, such as a census of real frames. Each frame takes the graph of its
// row (see graph_from_text.h) and synthetic data for that graph (see
// graph_data.h). A profile row holds graph text, sizes, a frame count, a
// workload label, and GraphHints statistics (shares, ratios and rates of
// the frame's streams). It holds no stream contents, so the frames hold no
// data of the files that the profile describes.

namespace openzl::gpu::testkit {

struct ProfileRow {
    // A graph can specify one encoder setting per node, after its type.
    // Examples: 34:b{bits=13}(10:n2(b)), 53:n4{divisor=7}(10:n4(b)),
    // 63:n2{widths=7+8+1}(10:n1(b),10:n1(b),10:n1(b)), 62:b{level=1}(b),
    // 64:n4{preset=0}(10:n1(b),b) or 64:n2{custom=0+16+240}(10:n1(b),b).
    // Bitunpack defaults to the full child width. Its input must leave less
    // than one unused byte. Expanding bitunpack intermediates are capped at
    // 64x the root size and 256 MiB (checked conservatively before generation
    // from root size and transpose lane division, including beneath leaf-model
    // codecs whose generator skips child recursion). Divide by defaults to the
    // GCD; an automatic divisor does not support constrained child codecs
    // (explicit divisor > 1, partition, partial-coverage bitSplit,
    // quantize_offsets, or range_pack with output width > 1 or narrower than
    // its input). LZ4 uses the compressor level by default. A partition needs
    // a preset (0, 1 or 2) or the first value followed by bucket sizes, and a
    // stored offset stream. BitSplit needs field widths, least significant
    // first, and one common successor graph across all fields (direct storage
    // or one shared width-compatible graph). Narrowing parents (bitunpack,
    // bitSplit, divide_by, partition, float16 deconstruction) reject
    // constrained subtrees whose invariants cannot be preserved within their
    // bit or range bounds. Float deconstruction uses the sign/fraction width:
    // 1 byte for BF16, 2 for F16, 3 for F32. Zigzag uses the numeric stream
    // width.
    std::string graph;
    // Decoded bytes of each frame.
    size_t decodedBytes = 0;
    // The compressed size to aim for. Without it, the frames take
    // ProfileOptions::entropy.
    std::optional<size_t> frameBytes;
    // Frames of this row.
    size_t count = 1;
    // A label for batching: the workload that the frame belongs to.
    uint32_t workload = 0;
    // Measured structure of the frame, if the profile has it (see
    // GraphHints).
    GraphHints hints;
};

// field_lz parse totals of a frame's last chunk, apart for the field_lz codecs
// under a tokenize alphabet and the others. measureProfileRow() and the
// per-row refit of makeProfileFrames() both count with it, so a hint and its
// refit describe the same codecs.
struct FieldLzTotals {
    uint64_t elts             = 0;
    uint64_t literals         = 0;
    uint64_t tokens           = 0;
    uint64_t offsets          = 0;
    uint64_t longMatches      = 0;
    double offsetBitSum       = 0;
    uint64_t alphabetElts     = 0;
    uint64_t alphabetLiterals = 0;
};

// Counts the field_lz codecs of the frame that `rctx` holds.
FieldLzTotals fieldLzTotals(const ZL_ReflectionCtx* rctx);

// Parses a profile: a header line, then one row per line. The separator is a
// tab if the header has one, and a comma otherwise. A comma-separated field
// can be quoted with '"', which graph text with commas needs. Columns are
// found by header name: `graph` and `decoded_bytes` are required, and
// `frame_bytes`, `count`, `workload`, and the GraphHints columns
// `lz_literal_share`, `lz_tokens_per_elt`, `lz_offset_share`,
// `lz_offset_bits`, `lz_long_match_share`, `lz_alphabet_literal_share`,
// `tok_alphabet_share`,
// `fse_ratio`, `fse_alphabet_share`, `huf_ratio`, `huf_alphabet_share`, and
// `zstd_ratio`, `zstd_seqs_per_kb`, `zstd_literal_share`, `zstd_rep_share`,
// `zstd_near_share`, `zstd_short_share`, `zstd_long_share`,
// `zstd_near_byte_share`, and `zstd_literal_alphabet_share` are
// optional; an empty hint field keeps the default model. Other columns are
// ignored, so a frame census such as frame, data_type, decoded_bytes,
// frame_bytes, graph reads as one row per frame. Throws std::invalid_argument
// with the line number if the text is not valid.
std::vector<ProfileRow> parseProfile(std::string_view text);

// parseProfile() of the file at `path`. Throws std::runtime_error if the file
// cannot be read.
std::vector<ProfileRow> readProfile(const std::string& path);

// Compresses `data` with the graph of `node` and `codecs`, at the format
// version and compression level of NimbleCompressParams. The root stream
// takes the type of `node`. Throws openzl::Exception if a codec rejects its
// input.
std::string compressWithGraph(
        const GraphNode& node,
        std::string_view data,
        const EntropyCodecs& codecs = {});

struct ProfileOptions {
    uint64_t seed  = 1;
    size_t threads = 1;
    EntropyCodecs codecs;
    // The entropy of rows without frame_bytes (see makeGraphInput()).
    double entropy = 0.5;
    // Bisection steps that fit the entropy of a row with frame_bytes. 0 keeps
    // `entropy` for every row.
    size_t fitSteps = 6;
};

struct ProfileRowResult {
    // Empty if the row has frames. Otherwise why the row has none: graph
    // text that the builder or the generator does not support, a codec that
    // rejects the data, or a frame whose decode graph differs from the row.
    std::string error;
    size_t frames = 0;
    // The entropy that the fit chose for the row. A frame whose draws the
    // codecs reject at this entropy uses another entropy of the attempt list.
    double entropy = 0;
    // Frames of the row that use an entropy other than `entropy`.
    size_t otherEntropyFrames = 0;
    // Frames of the row that drop some or all of its set hints, because the
    // codecs rejected every hinted draw.
    size_t hintFallbackFrames = 0;
    // Compressed bytes of the row's frames.
    size_t frameBytes = 0;
};

struct ProfileFrames {
    // Each frame's row in the profile, workload, raw bytes, and frame.
    std::vector<size_t> row;
    std::vector<uint32_t> workload;
    std::vector<std::string> raw;
    std::vector<std::string> compressed;
    // One result for each row of the profile.
    std::vector<ProfileRowResult> rows;
};

// The most decoded bytes that makeProfileFrames() makes for one profile.
inline constexpr uint64_t kMaxProfileBytes = uint64_t{ 16 } << 30;

// Makes the frames of `rows`, in row order. Each frame decodes to its raw
// bytes. Its decodeGraphShape() matches the row after withEntropyCodecs()
// and removal of encoder settings. A row that fails keeps no frames and reports
// its error in ProfileFrames::rows; other rows go on. Rows fail for graph text
// with several root streams, custom codecs, string streams, or a split codec
// whose blocks have different graphs. Throws std::invalid_argument, and makes
// no frames, if the rows hold more than kMaxProfileBytes. The frames depend
// on `options.seed` and not on `options.threads`.
ProfileFrames makeProfileFrames(
        const std::vector<ProfileRow>& rows,
        const ProfileOptions& options = {});

} // namespace openzl::gpu::testkit
