// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "contrib/gpu/src/common/jump_table_format.hpp"
#include "contrib/gpu/src/common/result.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

/**
 * EXPERIMENTAL: the decoded form of a jump table (see `gpu_jump_table.h`): the
 * frame's chunk directory. The layout comment at the top of
 * `jump_table_format.hpp` describes the wire format.
 */
struct JumpTable {
    struct Chunk {
        /// Total chunk size, including its formal header and checksums.
        size_t size;
        size_t formalHeaderSize;
        /// Bytes of the transform headers, right after the formal header.
        size_t transformHeadersSize;
    };

    /// Bytes of the frame before its trailer.
    size_t frameSize       = 0;
    size_t frameHeaderSize = 0;
    std::vector<Chunk> chunks;

    bool operator==(const JumpTable& other) const;
};

/**
 * Builds the jump table of @p frame_h from a walk of its headers: the frame
 * header size, and for each chunk its size, its formal header size, and the
 * size of the transform headers that core decodes from its formal header.
 *
 * @param frame_h One complete frame in host memory, without a trailer.
 * @returns The table, @c formatVersion_unsupported if the frame's format is
 * older than @c jump_table::kJumpTableMinFormatVersion, or the error of a
 * frame that the walk rejects (see @c parseHostFrame), such as bytes after the
 * end-of-frame marker.
 * @throws std::bad_alloc or openzl::Exception if an allocation fails.
 */
Result<JumpTable> buildJumpTable(poly::span<const std::byte> frame_h);

/**
 * Encodes the chunk directory of @p table as the payload of its record: the
 * chunk count, then the offset, the transform headers offset, and the headers
 * size of each chunk, then the offset of the end-of-frame marker as the
 * chunks' end offset. The offsets are running sums of the frame header size
 * and the chunk sizes, so the size of the last chunk is not written. It
 * writes the payload with @c encodeChunkDirectoryEntries. @p table must have a
 * frame size of at least 1.
 *
 * @throws std::bad_alloc if an allocation fails.
 */
std::vector<std::byte> encodeChunkDirectory(const JumpTable& table);

/** One entry of a chunk directory payload, as the payload holds it. */
struct ChunkDirectoryEntry {
    uint64_t offset;
    uint64_t transformHeadersOffset;
    uint64_t headersSize;
};

/**
 * Encodes a chunk directory payload from @p chunkCount, @p entries, and
 * @p chunksEndOffset, with no check. This function and
 * @c jump_table::ChunkDirectory are the only code that knows the layout of the
 * payload. @c encodeChunkDirectory calls it, and a test uses it to write a
 * payload that a reader must reject, such as a count that differs from the
 * number of entries.
 *
 * @throws std::bad_alloc if an allocation fails.
 */
std::vector<std::byte> encodeChunkDirectoryEntries(
        uint64_t chunkCount,
        poly::span<const ChunkDirectoryEntry> entries,
        uint64_t chunksEndOffset);

/**
 * Encodes @p table as a trailer: the lead-in, the chunk directory record, and
 * a tail of version @c jump_table::kVersion with reserved bytes of 0.
 *
 * @returns The trailer, or @c parameter_invalid if @p table does not describe
 * a directory that a reader accepts: it has no chunks, its frame header size
 * is 0, a chunk offset or a headers size does not fit in a size_t, the chunks
 * do not end at the end-of-frame marker (the last byte of the frame), a formal
 * header has fewer than @c jump_table::kMinChunkHeaderSize bytes, or the
 * headers of a chunk do not fit in the chunk.
 * @throws std::bad_alloc if an allocation fails.
 */
Result<std::vector<std::byte>> encodeJumpTable(const JumpTable& table);

/**
 * Parses the records of a trailer whose tail is @p tail, behind a frame of
 * @p frameSize bytes.
 *
 * @param records_h The @c tail.recordsSize bytes between the lead-in and the
 * tail.
 * @returns The table, @c parameter_invalid if @p records_h does not hold
 * @c tail.recordsSize bytes, @c std::nullopt if every record is well framed
 * and none is a chunk directory, @c formatVersion_unsupported if the version is
 * not
 * @c jump_table::kVersion or a reserved byte is not 0, or
 * @c temporaryLibraryLimitation if the checksum does not match, a record is
 * malformed (see @c jump_table::RecordReader), or the chunk directory is
 * malformed or does not fill the frame.
 * @throws std::bad_alloc if an allocation fails.
 */
Result<std::optional<JumpTable>> parseJumpTableRecords(
        poly::span<const std::byte> records_h,
        const jump_table::Tail& tail,
        size_t frameSize);

/**
 * Reads the jump table of @p src_h, a frame followed by its trailer (see
 * @c jump_table::findJumpTable).
 *
 * @returns The table, @c std::nullopt if the source has no trailer or the
 * trailer has no chunk directory, @c formatVersion_unsupported for a trailer
 * that this reader cannot use, @c temporaryLibraryLimitation for a trailer
 * that is not removable, or the error of @c parseJumpTableRecords.
 * @throws std::bad_alloc if an allocation fails.
 */
Result<std::optional<JumpTable>> readJumpTable(
        poly::span<const std::byte> src_h);

/**
 * The size of @p src_h without its trailer, which core can decode, by the
 * removal rule (see @c jump_table::frameEnd), whatever the trailer's version
 * and reserved bytes. It returns the whole size for a source without a
 * trailer, such as a frame older than
 * @c jump_table::kJumpTableMinFormatVersion, and for a source whose trailer is
 * not removable, which core then rejects.
 */
size_t frameSizeWithoutJumpTable(poly::span<const std::byte> src_h);

} // namespace openzl::gpu
