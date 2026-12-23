// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

// A caller can compile this header with NVRTC as C++17, with no CUDA C++
// library. Such a caller gives the fixed-width integer types for these two
// includes, as a run-time compiler such as jitify does. So the header
// includes no other header.
#include <cstddef>
#include <cstdint>

// Host and device readers share these helpers. Core's ZL_readLE32 and
// ZL_readLE64 are host-only, so device code cannot call them.
// Other device compilers can supply their own function attributes.
#ifndef ZL_GPU_JT_HOST_DEVICE
#    ifdef __CUDACC__
#        define ZL_GPU_JT_HOST_DEVICE __host__ __device__
#    else
#        define ZL_GPU_JT_HOST_DEVICE
#    endif
#endif

namespace openzl::gpu::jump_table {

/**
 * Layout of a frame with a trailer:
 *
 *   [frame, which ends with its 0x00 end-of-frame marker][trailer]
 *   trailer = [lead-in][records][tail]
 *
 * A frame has at most one trailer. Only a frame of format
 * @c kJumpTableMinFormatVersion or later can have one. All fields are
 * little-endian. The lead-in is @c kLeadInSize bytes:
 *
 *   u32    magic: @c kMagic
 *   u64    recordsSize: bytes of the records
 *
 * The tail is @c kTailSize bytes:
 *
 *   u64    recordsSize: the same value as in the lead-in
 *   u8     version: @c kVersion. Value 0 is invalid.
 *   u8[3]  reserved: 0
 *   u32    checksum: the low 32 bits of the unseeded XXH3_64bits(records)
 *   u32    magic: @c kMagic
 *
 * So a trailer has @c kLeadInSize + recordsSize + @c kTailSize bytes. The
 * lead-in lets a reader that walks the frame from its start skip the trailer.
 *
 * Removal rule (see @c findJumpTable): a source of a frame that can have a
 * trailer ends with a trailer if its last 4 bytes hold the magic, the records
 * size of the tail leaves room for the lead-in, the tail, and the
 * end-of-frame marker, the lead-in at the offset that the records size gives
 * holds the magic and the same records size, and the byte before the lead-in
 * is 0. The frame then ends at the lead-in. The rule checks nothing else: not
 * the version, the reserved bytes, the checksum, or the records. A source that
 * ends with the magic but fails another check has a trailer that a reader
 * cannot remove.
 *
 * A reader accepts a table only if the version is @c kVersion, the reserved
 * bytes are 0, and the checksum matches. A reader can check the bounds of the
 * records first and verify the checksum later: for example, it can size a
 * copy of the trailer from the records and verify the checksum on the copy. A
 * reader checks each fact that it uses against the frame.
 *
 * Each record is a @c kRecordHeaderSize -byte header and a payload, with no
 * padding:
 *
 *   u64    tag
 *   u64    payloadSize: bytes of the payload, which must fit in the records
 *   u8[payloadSize] payload
 *
 * Tags strictly increase, so each tag occurs at most once, and the chunk
 * directory (tag 0) comes first. A tag that does not increase makes the
 * trailer malformed. A reader skips a record whose tag it does not
 * know, so a writer can add records without a new version. A trailer without
 * a chunk directory gives the frame no table.
 *
 * The chunk directory payload is @c kDirectoryCountSize +
 * @c kDirectoryEntrySize x chunkCount + @c kDirectoryEndSize bytes, and all
 * its offsets are from the start of the frame:
 *
 *   u64    chunkCount: at least 1
 *   then for each chunk:
 *   u64    offset: the start of the chunk and of its formal header. The first
 *          offset is the frame header size.
 *   u64    transformHeadersOffset: the end of the formal header, where the
 *          chunk's transform headers start
 *   u64    headersSize: bytes of the formal header and the transform headers
 *   then:
 *   u64    chunksEndOffset: the end of the last chunk, which is the offset of
 *          the end-of-frame marker, the last byte of the frame
 *
 * So the formal header is [offset, transformHeadersOffset), and the transform
 * headers are [transformHeadersOffset, offset + headersSize). A chunk without
 * transform headers has transformHeadersOffset == offset + headersSize. The
 * u64 right after an entry is the end of its chunk: the next entry's offset,
 * or chunksEndOffset after the last entry. So a reader finds the extent of any
 * chunk from its entry and the u64 after it, without reading the other
 * entries. A chunk holds its formal header, its transform
 * headers, its stored streams, and its checksums.
 *
 * A reader checks that the payload size matches the count, that
 * chunksEndOffset is the offset of the end-of-frame marker, that the offsets
 * are greater than 0 and strictly increase, that each formal header has at
 * least @c kMinChunkHeaderSize bytes, and that the transform headers end
 * inside their chunk (see @c ChunkDirectory). A reader that decodes a formal
 * header also checks that core decodes the formal header size and the
 * transform headers size that the directory gives. So a trailer whose only
 * record is the chunk directory has @c kDirectoryTrailerBaseSize +
 * @c kDirectoryEntrySize x chunkCount bytes.

 */

/// The trailer magic, as a little-endian u32. It starts the lead-in and ends
/// the tail. Every reader, remover, and writer uses this constant.
inline constexpr uint32_t kMagic    = 0x52544C5AU;
inline constexpr size_t kLeadInSize = 12;
inline constexpr size_t kTailSize   = 20;
inline constexpr uint8_t kVersion   = 1;
/// Bytes of the reserved field of the tail.
inline constexpr size_t kReservedSize = 3;

/// Offsets of the fields in the lead-in.
inline constexpr size_t kLeadInMagicOffset       = 0;
inline constexpr size_t kLeadInRecordsSizeOffset = 4;
/// Offsets of the fields in the tail.
inline constexpr size_t kTailRecordsSizeOffset = 0;
inline constexpr size_t kTailVersionOffset     = 8;
inline constexpr size_t kTailReservedOffset    = 9;
inline constexpr size_t kTailChecksumOffset    = 12;
inline constexpr size_t kTailMagicOffset       = 16;

/**
 * The first OpenZL format version whose frames can have a trailer. Every
 * reader, remover, and writer of trailers checks it. It equals core's
 * @c ZL_CHUNK_VERSION_MIN, the first format with an end-of-frame marker, for
 * now, and moves to the format that core assigns to trailers. `jump_table.cpp`
 * checks the value against core.
 */
inline constexpr uint32_t kJumpTableMinFormatVersion = 21;
/// Core's @c ZL_MAX_FORMAT_VERSION. `jump_table.cpp` checks it against core.
inline constexpr uint32_t kMaxFrameFormatVersion = 28;
/// Bytes of the magic number at the start of every OpenZL frame.
inline constexpr uint64_t kFrameMagicSize = 4;
/// The magic number of a frame of format v is this value plus v: core's
/// @c ZSTRONG_MAGIC_NUMBER_BASE. `jump_table.cpp` checks it against core.
inline constexpr uint32_t kFrameMagicBase = 0xD7B1A5C0U;

/// Bytes of a record header: the u64 tag and the u64 payload size.
inline constexpr size_t kRecordHeaderSize = 16;

/// Record tags. Values are part of the format and never change.
enum class Tag : uint64_t {
    /// The chunk directory (see the layout above). The GPU decoder needs this
    /// record.
    ChunkDirectory = 0,
};

/// The fewest bytes of a chunk's formal header: core's
/// @c CHUNK_HEADER_SIZE_MIN. `jump_table.cpp` checks it against core.
inline constexpr uint64_t kMinChunkHeaderSize = 2;

/// Bytes of the chunk count at the start of a chunk directory payload.
inline constexpr size_t kDirectoryCountSize = 8;
/// Bytes of one chunk's entry in the payload: its offset, the offset of its
/// transform headers, and its headers size.
inline constexpr size_t kDirectoryEntrySize = 24;
/// Bytes of the chunks' end offset after the last entry.
inline constexpr size_t kDirectoryEndSize = 8;
/// Bytes of a trailer with only a chunk directory, without its entries.
inline constexpr size_t kDirectoryTrailerBaseSize = kLeadInSize
        + kRecordHeaderSize + kDirectoryCountSize + kDirectoryEndSize
        + kTailSize;

/** The fixed tail of a trailer. */
struct Tail {
    uint64_t recordsSize;
    uint8_t version;
    uint8_t reserved[kReservedSize];
    uint32_t checksum;
    uint32_t magic;
};

/// Reads a little-endian u32 one byte at a time, so @p src needs no
/// alignment.
ZL_GPU_JT_HOST_DEVICE inline uint32_t readLE32(const uint8_t* src)
{
    return static_cast<uint32_t>(src[0]) | (static_cast<uint32_t>(src[1]) << 8)
            | (static_cast<uint32_t>(src[2]) << 16)
            | (static_cast<uint32_t>(src[3]) << 24);
}

/// Reads a little-endian u64 one byte at a time, so @p src needs no
/// alignment.
ZL_GPU_JT_HOST_DEVICE inline uint64_t readLE64(const uint8_t* src)
{
    return static_cast<uint64_t>(readLE32(src))
            | (static_cast<uint64_t>(readLE32(src + 4)) << 32);
}

/// Decodes the @c kTailSize bytes at @p src.
ZL_GPU_JT_HOST_DEVICE inline Tail readTail(const uint8_t* src)
{
    // Callers can compile this header as C++17, without designated
    // initializers.
    Tail tail{};
    tail.recordsSize = readLE64(src + kTailRecordsSizeOffset);
    tail.version     = src[kTailVersionOffset];
    for (size_t i = 0; i < kReservedSize; ++i) {
        tail.reserved[i] = src[kTailReservedOffset + i];
    }
    tail.checksum = readLE32(src + kTailChecksumOffset);
    tail.magic    = readLE32(src + kTailMagicOffset);
    return tail;
}

/// Whether a reader of this version can use the records behind @p tail: the
/// version is @c kVersion and the reserved bytes are 0.
ZL_GPU_JT_HOST_DEVICE inline bool isSupported(const Tail& tail)
{
    return tail.version == kVersion && tail.reserved[0] == 0
            && tail.reserved[1] == 0 && tail.reserved[2] == 0;
}

/**
 * Whether the frame at @p src, of at least @p size bytes, can have a trailer:
 * its magic number names a format from @c kJumpTableMinFormatVersion to the
 * newest format that core decodes.
 */
ZL_GPU_JT_HOST_DEVICE inline bool canHaveTrailer(
        const uint8_t* src,
        uint64_t size)
{
    if (size < kFrameMagicSize) {
        return false;
    }
    const uint32_t magic = readLE32(src);
    return magic >= kFrameMagicBase + kJumpTableMinFormatVersion
            && magic <= kFrameMagicBase + kMaxFrameFormatVersion;
}

/** Whether a source has a trailer, and whether a reader can use it. */
enum class TrailerStatus : uint32_t {
    /// The source has a trailer of a version that this reader knows.
    Found = 0,
    /// The source does not end with the magic, or its frame cannot have a
    /// trailer.
    None = 1,
    /// The source has a trailer with an unknown version or nonzero reserved
    /// bytes.
    Unsupported = 2,
    /// The source ends with the magic, but the records size, the lead-in, or
    /// the byte before the lead-in fails the removal rule, so no reader can
    /// remove the trailer.
    NotRemovable = 3,
};

/** Where the trailer of a source is. */
struct TrailerLocation {
    TrailerStatus status;
    /// Set if the source has a trailer (@c TrailerStatus::Found or
    /// @c TrailerStatus::Unsupported).
    Tail tail;
    /// Offset of the records in the source, if it has a trailer.
    uint64_t recordsOffset;
    /// Bytes of the frame before its trailer, where the lead-in starts. The
    /// whole source if it has no trailer that a reader can remove.
    uint64_t frameSize;
};

/**
 * Finds the trailer of the @p srcSize -byte source at @p src by the removal
 * rule (see the layout above), from the end. It reads the frame's magic, the
 * tail, the lead-in, and the byte before the lead-in.
 */
ZL_GPU_JT_HOST_DEVICE inline TrailerLocation findJumpTable(
        const uint8_t* src,
        uint64_t srcSize)
{
    TrailerLocation location{};
    location.status    = TrailerStatus::None;
    location.frameSize = srcSize;
    if (!canHaveTrailer(src, srcSize)
        || readLE32(src + srcSize - 4) != kMagic) {
        return location;
    }
    location.status                = TrailerStatus::NotRemovable;
    const uint64_t trailerOverhead = kLeadInSize + kTailSize;
    // The frame keeps at least its end-of-frame marker.
    if (srcSize < trailerOverhead + 1) {
        return location;
    }
    const Tail tail = readTail(src + srcSize - kTailSize);
    // The records size is checked against the source before any sum, so no
    // sum wraps.
    if (tail.recordsSize > srcSize - trailerOverhead - 1) {
        return location;
    }
    const uint64_t frameSize    = srcSize - trailerOverhead - tail.recordsSize;
    const uint8_t* const leadIn = src + frameSize;
    if (readLE32(leadIn + kLeadInMagicOffset) != kMagic
        || readLE64(leadIn + kLeadInRecordsSizeOffset) != tail.recordsSize
        || src[frameSize - 1] != 0) {
        return location;
    }
    location.status        = isSupported(tail) ? TrailerStatus::Found
                                               : TrailerStatus::Unsupported;
    location.tail          = tail;
    location.recordsOffset = frameSize + kLeadInSize;
    location.frameSize     = frameSize;
    return location;
}

/**
 * The bytes of the @p srcSize -byte source at @p src before its trailer, by
 * the removal rule, whatever the trailer's version and reserved bytes. The
 * whole source if it has no trailer, or a trailer that no reader can remove.
 */
ZL_GPU_JT_HOST_DEVICE inline uint64_t frameEnd(
        const uint8_t* src,
        uint64_t srcSize)
{
    return findJumpTable(src, srcSize).frameSize;
}

/** One record of a trailer. */
struct Record {
    uint64_t tag;
    const uint8_t* payload;
    uint64_t size;
};

/** How a step of @c RecordReader ended. */
enum class RecordStep : uint32_t {
    /// The reader read the next record.
    Record = 0,
    /// The reader read every record.
    End = 1,
    /// A record header or a payload runs past the records, or a tag is not
    /// greater than the tag before it.
    Malformed = 2,
};

/** Reads the records of a trailer in order and checks their framing. */
class RecordReader {
   public:
    ZL_GPU_JT_HOST_DEVICE RecordReader(const uint8_t* records, uint64_t size)
            : pos_(records), end_(records + size)
    {
    }

    /// Reads the next record into @p record.
    ZL_GPU_JT_HOST_DEVICE RecordStep next(Record& record)
    {
        if (pos_ == end_) {
            return RecordStep::End;
        }
        if (static_cast<uint64_t>(end_ - pos_) < kRecordHeaderSize) {
            return RecordStep::Malformed;
        }
        const uint64_t tag  = readLE64(pos_);
        const uint64_t size = readLE64(pos_ + 8);
        if ((hasTag_ && tag <= lastTag_)
            || size > static_cast<uint64_t>(end_ - pos_) - kRecordHeaderSize) {
            return RecordStep::Malformed;
        }
        pos_ += kRecordHeaderSize;
        hasTag_        = true;
        lastTag_       = tag;
        record.tag     = tag;
        record.payload = pos_;
        record.size    = size;
        pos_ += size;
        return RecordStep::Record;
    }

   private:
    const uint8_t* pos_;
    const uint8_t* end_;
    /// Whether a record came before, and its tag. The first record can have
    /// any tag, and each later tag must be greater than the tag before it.
    bool hasTag_      = false;
    uint64_t lastTag_ = 0;
};

/** Whether the records of a trailer hold a record of one tag. */
enum class RecordStatus : uint32_t {
    Found = 0,
    /// Every record is well framed, and none has the tag.
    Absent = 1,
    /// A record is malformed (see @c RecordStep::Malformed).
    Malformed = 2,
};

/**
 * Checks the framing of the @p size bytes of records at @p records, and finds
 * the record of @p tag among them. On @c RecordStatus::Found, @p found holds
 * it.
 */
ZL_GPU_JT_HOST_DEVICE inline RecordStatus
findRecord(const uint8_t* records, uint64_t size, Tag tag, Record& found)
{
    RecordReader reader{ records, size };
    bool hasTag = false;
    Record record{};
    while (true) {
        const RecordStep step = reader.next(record);
        if (step == RecordStep::End) {
            return hasTag ? RecordStatus::Found : RecordStatus::Absent;
        }
        if (step == RecordStep::Malformed) {
            return RecordStatus::Malformed;
        }
        if (record.tag == static_cast<uint64_t>(tag)) {
            hasTag = true;
            found  = record;
        }
    }
}

/** One chunk of a chunk directory, with its derived sizes. */
struct DirectoryChunk {
    uint64_t offset;
    uint64_t size;
    /// Bytes of the formal header, at @c offset.
    uint64_t formalHeaderSize;
    /// Bytes of the transform headers, right after the formal header.
    uint64_t transformHeadersSize;
};

/**
 * Decodes the payload of a chunk directory record (see the layout above).
 * Host and device readers use it, and @c encodeChunkDirectoryEntries writes
 * what it reads. These two are the only code that knows the layout of the
 * payload.
 */
class ChunkDirectory {
   public:
    /**
     * Opens the @p size -byte payload at @p payload of the directory of a
     * frame of @p frameSize bytes, without its trailer.
     *
     * @returns false if the payload size differs from the size that the count
     * gives, if the count is 0 or larger than the frame can hold (the frame
     * header and the end-of-frame marker take at least one byte each, and
     * each chunk at least @c kMinChunkHeaderSize bytes), if the chunks' end
     * offset is not the offset of the end-of-frame marker, or if the first
     * offset, the frame header size, is 0 or not before the marker.
     */
    ZL_GPU_JT_HOST_DEVICE bool
    open(const uint8_t* payload, uint64_t size, uint64_t frameSize)
    {
        constexpr uint64_t fixedSize = kDirectoryCountSize + kDirectoryEndSize;
        if (size < fixedSize || (size - fixedSize) % kDirectoryEntrySize != 0) {
            return false;
        }
        const uint64_t count = readLE64(payload);
        // The bound comes before any reservation or walk of the chunks.
        if (count == 0 || count != (size - fixedSize) / kDirectoryEntrySize
            || frameSize < 2 || count > (frameSize - 2) / kMinChunkHeaderSize
            || readLE64(
                       payload + kDirectoryCountSize
                       + count * kDirectoryEntrySize)
                    != frameSize - 1) {
            return false;
        }
        const uint64_t frameHeaderSize =
                readLE64(payload + kDirectoryCountSize);
        if (frameHeaderSize == 0 || frameHeaderSize >= frameSize - 1) {
            return false;
        }
        entries_      = payload + kDirectoryCountSize;
        numChunks_    = count;
        markerOffset_ = frameSize - 1;
        return true;
    }

    ZL_GPU_JT_HOST_DEVICE uint64_t numChunks() const
    {
        return numChunks_;
    }

    /// The frame header size, which is the offset of the first chunk: from 1
    /// to the byte before the end-of-frame marker, as @c open checks.
    ZL_GPU_JT_HOST_DEVICE uint64_t frameHeaderSize() const
    {
        return readLE64(entries_);
    }

    /**
     * Reads chunk @p i, which must be below @c numChunks, into @p chunk.
     *
     * @returns false if the chunk's offset is 0 or not below the next chunk's
     * offset, if the chunk ends after the end-of-frame marker, if its formal
     * header has fewer than @c kMinChunkHeaderSize bytes, or if its transform
     * headers start after their end or end after the chunk.
     */
    ZL_GPU_JT_HOST_DEVICE bool chunk(uint64_t i, DirectoryChunk& chunk) const
    {
        const uint8_t* const entry = entries_ + i * kDirectoryEntrySize;
        const uint64_t offset      = readLE64(entry);
        // The next entry's offset, or the chunks' end offset after the last
        // entry, which open checked.
        const uint64_t end = readLE64(entry + kDirectoryEntrySize);
        const uint64_t transformHeadersOffset = readLE64(entry + 8);
        const uint64_t headersSize            = readLE64(entry + 16);
        // Each check keeps the values of the later ones inside the chunk, so
        // no difference wraps.
        if (offset == 0 || offset >= end || end > markerOffset_
            || headersSize > end - offset || transformHeadersOffset <= offset
            || transformHeadersOffset - offset < kMinChunkHeaderSize
            || transformHeadersOffset - offset > headersSize) {
            return false;
        }
        chunk.offset               = offset;
        chunk.size                 = end - offset;
        chunk.formalHeaderSize     = transformHeadersOffset - offset;
        chunk.transformHeadersSize = headersSize - chunk.formalHeaderSize;
        return true;
    }

   private:
    const uint8_t* entries_ = nullptr;
    uint64_t numChunks_     = 0;
    /// Offset of the end-of-frame marker, where the last chunk ends.
    uint64_t markerOffset_ = 0;
};

/**
 * The bytes that core's frame-header parser reads at least, also for a
 * shorter header: core's @c FRAME_HEADER_SIZE_MIN. A gather copies them, so
 * the host can check the frame header.
 */
inline constexpr uint64_t kFrameHeadMinSize = 9;

/** What a gather copies from each frame. */
enum class GatherMode : uint32_t {
    /**
     * The trailer and the bytes that its chunk directory locates, back to
     * back: the trailer (lead-in, records, and tail), the frame head, the
     * headers of each chunk (its formal header and its transform headers, as
     * the directory sizes them), in chunk order, and the end-of-frame marker.
     * The frame head is the first max(frame header size,
     * @c kFrameHeadMinSize) bytes of the frame, but at most the frame (see
     * @c planHeadsGather).
     */
    Heads = 0,
    /// The frame's ranges of the gather's range list, back to back, in their
    /// order.
    Ranges = 1,
};

/** One range of a frame, for a gather in @c GatherMode::Ranges. */
struct GatherRange {
    /// Offset from the start of the frame.
    uint64_t offset;
    uint64_t size;
};

/**
 * One frame of a gather. The host fills it, and the runtime gives it to its
 * gather kernel.
 */
struct GatherFrame {
    /// The frame in device memory.
    const uint8_t* src_d;
    /// Size of the frame and its trailer.
    uint64_t srcSize;
    /// Offset of the frame's gathered bytes in the gather's data.
    uint64_t base;
    /// Bytes of the gather's data that the frame can use at @c base.
    uint64_t capacity;
    /// @c GatherMode::Ranges: the index of the frame's first range in the
    /// gather's range list, and the number of its ranges.
    uint64_t firstRange;
    uint64_t numRanges;
};

/** How the gather of one frame ended. */
enum class GatherStatus : uint32_t {
    Ok = 0,
    /// The frame has no table that a gather can use: it has no trailer (see
    /// @c findJumpTable), or the first record of its trailer is no chunk
    /// directory (see @c locateHeads).
    NoTable = 1,
    /// The trailer is not removable (see @c TrailerStatus::NotRemovable), its
    /// first record or the chunk directory is malformed, or a range lies
    /// outside the frame.
    Corrupt = 2,
    /// The bytes to copy do not fit in the frame's capacity.
    Overflow = 3,
    /// The trailer has an unknown version or nonzero reserved bytes (see
    /// @c TrailerStatus).
    Unsupported = 4,
};

/**
 * The gather result of one frame. On @c GatherStatus::Ok, the @c size bytes at
 * the frame's base hold what the mode copies (see @c GatherMode). On
 * @c GatherStatus::Overflow, @c size is the capacity that the frame needs.
 */
struct GatherSlot {
    uint32_t status;
    /// @c GatherMode::Heads: the records size of the trailer.
    uint64_t recordsSize;
    uint64_t size;
    /// @c GatherMode::Heads: the bytes of the frame before its trailer.
    uint64_t frameSize;
};

/** What a gather in @c GatherMode::Heads copies from one frame. */
struct HeadsGather {
    GatherStatus status;
    uint64_t recordsSize;
    /// Offset of the trailer in the source, where its lead-in starts.
    uint64_t trailerOffset;
    /// Bytes of the frame before its trailer.
    uint64_t frameSize;
    /// Bytes of the frame head to copy.
    uint64_t frameHeadSize;
    /// The chunk directory, in the source. @c locateHeads opens it, and
    /// @c planHeadsGather checks every chunk.
    ChunkDirectory directory;
    /// Bytes to copy.
    uint64_t size;
};

/**
 * Finds the trailer and the chunk directory of the frame at @p src, the first
 * step of @c planHeadsGather. It applies the removal rule (see
 * @c findJumpTable) and reads only the first record: tags strictly increase,
 * so a chunk directory is the first record if the trailer has one. On
 * @c GatherStatus::Ok, the directory is open, and @c size counts the trailer
 * and the frame head but no chunk headers yet. The host checks the framing of
 * every record, and the checksum, from the gathered bytes.
 */
ZL_GPU_JT_HOST_DEVICE inline HeadsGather locateHeads(
        const uint8_t* src,
        uint64_t srcSize)
{
    HeadsGather gather{};
    gather.status                  = GatherStatus::NoTable;
    const TrailerLocation location = findJumpTable(src, srcSize);
    if (location.status == TrailerStatus::None) {
        return gather;
    }
    if (location.status == TrailerStatus::Unsupported) {
        gather.status = GatherStatus::Unsupported;
        return gather;
    }
    if (location.status != TrailerStatus::Found) {
        gather.status = GatherStatus::Corrupt;
        return gather;
    }
    RecordReader reader{ src + location.recordsOffset,
                         location.tail.recordsSize };
    Record first{};
    const RecordStep step = reader.next(first);
    if (step == RecordStep::End
        || (step == RecordStep::Record
            && first.tag != static_cast<uint64_t>(Tag::ChunkDirectory))) {
        return gather;
    }
    gather.status = GatherStatus::Corrupt;
    ChunkDirectory directory;
    if (step != RecordStep::Record
        || !directory.open(first.payload, first.size, location.frameSize)) {
        return gather;
    }
    const uint64_t headSize = directory.frameHeaderSize() > kFrameHeadMinSize
            ? directory.frameHeaderSize()
            : kFrameHeadMinSize;
    gather.status           = GatherStatus::Ok;
    gather.frameHeadSize =
            headSize < location.frameSize ? headSize : location.frameSize;
    gather.recordsSize   = location.tail.recordsSize;
    gather.trailerOffset = location.frameSize;
    gather.frameSize     = location.frameSize;
    gather.directory     = directory;
    gather.size          = kLeadInSize + location.tail.recordsSize + kTailSize
            + gather.frameHeadSize;
    return gather;
}

/**
 * Finds what a gather in @c GatherMode::Heads copies from the frame at
 * @p src: @c locateHeads, then a check of every chunk of the directory, which
 * keeps each chunk's headers inside the chunk and each chunk inside the frame.
 * A chunk that fails its check makes the frame @c GatherStatus::Corrupt. The
 * CUDA gather kernel makes the same checks, one entry per lane.
 */
ZL_GPU_JT_HOST_DEVICE inline HeadsGather planHeadsGather(
        const uint8_t* src,
        uint64_t srcSize)
{
    HeadsGather gather = locateHeads(src, srcSize);
    if (gather.status != GatherStatus::Ok) {
        return gather;
    }
    uint64_t headersBytes = 0;
    for (uint64_t i = 0; i < gather.directory.numChunks(); ++i) {
        DirectoryChunk chunk{};
        if (!gather.directory.chunk(i, chunk)) {
            gather.status = GatherStatus::Corrupt;
            return gather;
        }
        // The chunks lie apart inside the frame, so the sum stays below the
        // frame size.
        headersBytes += chunk.formalHeaderSize + chunk.transformHeadersSize;
    }
    // The marker is the last byte of the frame.
    gather.size += headersBytes + 1;
    return gather;
}

/**
 * Checks @p range of a frame of @p srcSize bytes, for a gather in
 * @c GatherMode::Ranges, which copies only ranges inside the source.
 */
ZL_GPU_JT_HOST_DEVICE inline bool rangeFits(
        const GatherRange& range,
        uint64_t srcSize)
{
    return range.offset <= srcSize && range.size <= srcSize - range.offset;
}

} // namespace openzl::gpu::jump_table
