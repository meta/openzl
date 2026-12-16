// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <string>
#include <vector>

#include "contrib/gpu/testkit/profile_workload.h"

namespace openzl::gpu::testkit {

// Measures one compressed OpenZL frame as a profile row: its decode graph, its
// decoded and compressed sizes, and the GraphHints that describe its streams.
// Each hint aggregates every codec of its kind in the last chunk of the frame.
// A hint stays empty when the frame has no such codec. The zstd match-shape
// hints (zstdRepShare, zstdNearShare, zstdShortShare, zstdLongShare,
// zstdNearByteShare, zstdLiteralAlphabetShare) come
// from a re-parse of each zstd input with libzstd's ZSTD_generateSequences()
// at compression level 4 (NimbleCompressParams), the level of testkit
// frames, not from the stored zstd stream, and skip inputs shorter than 16
// bytes. libzstd 1.5.6 deprecates ZSTD_generateSequences(); it is still in
// 1.5.7. zstdSeqsPerKb and zstdLiteralShare stay empty if a stored zstd
// stream does not parse to its last block. Takes single-output frames with
// standard codecs, as profiles describe. Throws std::invalid_argument for
// any other frame, valid or not.
ProfileRow measureProfileRow(const std::string& frame);

// Writes `rows` as a tab-separated profile that parseProfile() reads back:
// graph, decoded_bytes, frame_bytes, count, workload, and every GraphHints
// column.
std::string writeProfile(const std::vector<ProfileRow>& rows);

} // namespace openzl::gpu::testkit
