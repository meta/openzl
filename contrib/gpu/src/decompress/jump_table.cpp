// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/decompress/jump_table.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <new>
#include <utility>

#include "contrib/gpu/src/common/jump_table_format.hpp"
#include "contrib/gpu/src/common/result.hpp"
#include "contrib/gpu/src/decompress/gpu_decompress.hpp"
#include "contrib/gpu/src/decompress/gpu_jump_table.h"
#include "openzl/common/errors_internal.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/DCtx.hpp"
#include "openzl/cpp/Exception.hpp"
#include "openzl/decompress/dctx2.h"
#include "openzl/decompress/decode_frameheader.h"
#include "openzl/shared/bits.h"
#include "openzl/shared/mem.h"
#include "openzl/shared/overflow.h"
#include "openzl/shared/xxhash.h"
#include "openzl/zl_decompress.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

namespace jt = jump_table;

// jump_table_format.hpp holds copies of these core constants, because device
// code cannot include core's headers. It also reads the frame magic as
// little-endian, which is core's canonical byte order.
static_assert(
        ZL_CANONICAL_ENDIANNESS_IS_LITTLE,
        "The trailer reads the frame magic as little-endian");
static_assert(jt::kFrameMagicBase == ZSTRONG_MAGIC_NUMBER_BASE);
static_assert(jt::kMaxFrameFormatVersion == ZL_MAX_FORMAT_VERSION);
static_assert(jt::kJumpTableMinFormatVersion == ZL_CHUNK_VERSION_MIN);
// The chunk directory decodes each value as a uint64_t into a size_t field.
static_assert(sizeof(size_t) >= sizeof(uint64_t));
static_assert(jt::kMinChunkHeaderSize == CHUNK_HEADER_SIZE_MIN);
static_assert(
        jt::kDirectoryTrailerBaseSize == 64,
        "A trailer whose only record is the chunk directory has 64 + 24 x "
        "chunkCount bytes");

using FrameInfoPtr =
        std::unique_ptr<ZL_FrameInfo, decltype(&ZL_FrameInfo_free)>;

/// The low 32 bits of XXH3_64bits, as core's frame checksums.
uint32_t checksumOf(poly::span<const std::byte> bytes_h)
{
    return static_cast<uint32_t>(XXH3_64bits(bytes_h.data(), bytes_h.size()));
}

void appendRecord(
        std::vector<std::byte>& dst,
        jt::Tag tag,
        const std::vector<std::byte>& payload)
{
    const size_t pos = dst.size();
    dst.resize(pos + jt::kRecordHeaderSize);
    ZL_writeLE64(dst.data() + pos, static_cast<uint64_t>(tag));
    ZL_writeLE64(dst.data() + pos + 8, payload.size());
    dst.insert(dst.end(), payload.begin(), payload.end());
}

ZL_Report parseChunkDirectory(
        poly::span<const std::byte> payload_h,
        JumpTable& table)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    jt::ChunkDirectory directory;
    ZL_ERR_IF(
            !directory.open(
                    reinterpret_cast<const uint8_t*>(payload_h.data()),
                    payload_h.size(),
                    table.frameSize),
            temporaryLibraryLimitation,
            "Malformed chunk directory");
    table.frameHeaderSize = directory.frameHeaderSize();
    table.chunks.reserve(directory.numChunks());
    for (uint64_t i = 0; i < directory.numChunks(); ++i) {
        jt::DirectoryChunk chunk{};
        ZL_ERR_IF(
                !directory.chunk(i, chunk),
                temporaryLibraryLimitation,
                "Malformed chunk directory entry");
        table.chunks.push_back(
                { .size                 = chunk.size,
                  .formalHeaderSize     = chunk.formalHeaderSize,
                  .transformHeadersSize = chunk.transformHeadersSize });
    }
    return ZL_returnSuccess();
}

/**
 * The size of the transform headers of each chunk of @p table, the table of
 * @p frame_h, as core decodes them from the frame header and the chunk's
 * formal header. One context decodes every chunk.
 *
 * @returns The sizes, in chunk order, or an error of core, such as
 * @c allocation. A @c Result keeps no detail that points into the context,
 * which dies on return.
 * @throws std::bad_alloc or openzl::Exception if an allocation fails.
 */
Result<std::vector<size_t>> transformHeadersSizesOf(
        poly::span<const std::byte> frame_h,
        const JumpTable& table)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const FrameInfoPtr frameInfo{
        ZL_FrameInfo_create(frame_h.data(), frame_h.size()), ZL_FrameInfo_free
    };
    // The walk decoded the frame header, so only an allocation can fail here.
    ZL_ERR_IF_NULL(frameInfo.get(), allocation);
    openzl::DCtx dctx;
    std::vector<size_t> sizes;
    sizes.reserve(table.chunks.size());
    size_t offset = table.frameHeaderSize;
    for (const JumpTable::Chunk& chunk : table.chunks) {
        ZL_ERR_IF_ERR(DCTX_initFromFrameInfo(dctx.get(), frameInfo.get()));
        ZL_ERR_IF_ERR(DCTX_prepareFrameChunkFromHeader(
                dctx.get(),
                frame_h.data() + offset,
                chunk.formalHeaderSize,
                frame_h.data() + offset,
                chunk.size));
        const DFH_Struct* const frameHeader = DCtx_getFrameHeader(dctx.get());
        ZL_ERR_IF_NULL(frameHeader, logicError);
        // Core checks that the transform headers fit in the chunk.
        sizes.push_back(frameHeader->totalTHSize);
        offset += chunk.size;
    }
    return sizes;
}

/**
 * Checks that @p table describes a chunk directory that
 * @c jump_table::ChunkDirectory accepts, so the writer encodes no value that
 * wraps and no directory that every reader rejects.
 */
ZL_Report checkEncodable(const JumpTable& table)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF(
            table.chunks.empty() || table.frameSize == 0
                    || table.frameHeaderSize == 0,
            parameter_invalid,
            "A table needs chunks, a frame header, and an end-of-frame marker");
    size_t end = table.frameHeaderSize;
    for (const JumpTable::Chunk& chunk : table.chunks) {
        size_t headersSize = 0;
        ZL_ERR_IF(
                chunk.formalHeaderSize < jt::kMinChunkHeaderSize
                        || ZL_overflowAddST(
                                chunk.formalHeaderSize,
                                chunk.transformHeadersSize,
                                &headersSize)
                        || headersSize > chunk.size,
                parameter_invalid,
                "The headers of a chunk do not fit in the chunk");
        ZL_ERR_IF(
                ZL_overflowAddST(end, chunk.size, &end),
                parameter_invalid,
                "The chunk offsets do not fit in a size_t");
    }
    ZL_ERR_IF_NE(
            end,
            table.frameSize - 1,
            parameter_invalid,
            "The chunks do not end at the end-of-frame marker");
    return ZL_returnSuccess();
}

} // namespace

bool JumpTable::operator==(const JumpTable& other) const
{
    const auto sameChunk = [](const Chunk& lhs, const Chunk& rhs) {
        return lhs.size == rhs.size
                && lhs.formalHeaderSize == rhs.formalHeaderSize
                && lhs.transformHeadersSize == rhs.transformHeadersSize;
    };
    return frameSize == other.frameSize
            && frameHeaderSize == other.frameHeaderSize
            && std::equal(
                    chunks.begin(),
                    chunks.end(),
                    other.chunks.begin(),
                    other.chunks.end(),
                    sameChunk);
}

Result<JumpTable> buildJumpTable(poly::span<const std::byte> frame_h)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    // The walk gives its own code to input that is no frame, and
    // formatVersion_unsupported to a frame older than core's chunked format.
    Result<ParsedFrames> walked = parseHostFrame(frame_h);
    ZL_ERR_IF_ERR(walked.report());
    ZL_ERR_IF(
            !jt::canHaveTrailer(
                    reinterpret_cast<const uint8_t*>(frame_h.data()),
                    frame_h.size()),
            formatVersion_unsupported,
            "Only a frame of format %u or later can have a trailer",
            unsigned{ jt::kJumpTableMinFormatVersion });
    const ParsedFrames& parsed = walked.value();
    ZL_ERR_IF_NE(parsed.frames.size(), 1, logicError);

    JumpTable table;
    table.frameSize       = frame_h.size();
    table.frameHeaderSize = parsed.frames.front().frameHeaderSize;
    table.chunks.reserve(parsed.chunks.size());
    for (const GPUChunk& chunk : parsed.chunks) {
        table.chunks.push_back(
                { .size                 = chunk.chunkSize,
                  .formalHeaderSize     = chunk.chunkHeaderSize,
                  .transformHeadersSize = 0 });
    }
    Result<std::vector<size_t>> sizes = transformHeadersSizesOf(frame_h, table);
    ZL_ERR_IF_ERR(sizes.report());
    for (size_t i = 0; i < table.chunks.size(); ++i) {
        table.chunks[i].transformHeadersSize = sizes.value()[i];
    }
    return table;
}

std::vector<std::byte> encodeChunkDirectoryEntries(
        uint64_t chunkCount,
        poly::span<const ChunkDirectoryEntry> entries,
        uint64_t chunksEndOffset)
{
    std::vector<std::byte> payload(
            jt::kDirectoryCountSize + jt::kDirectoryEntrySize * entries.size()
            + jt::kDirectoryEndSize);
    std::byte* pos = payload.data();
    ZL_writeLE64(pos, chunkCount);
    pos += jt::kDirectoryCountSize;
    for (const ChunkDirectoryEntry& entry : entries) {
        ZL_writeLE64(pos, entry.offset);
        ZL_writeLE64(pos + 8, entry.transformHeadersOffset);
        ZL_writeLE64(pos + 16, entry.headersSize);
        pos += jt::kDirectoryEntrySize;
    }
    ZL_writeLE64(pos, chunksEndOffset);
    return payload;
}

std::vector<std::byte> encodeChunkDirectory(const JumpTable& table)
{
    std::vector<ChunkDirectoryEntry> entries;
    entries.reserve(table.chunks.size());
    uint64_t offset = table.frameHeaderSize;
    for (const JumpTable::Chunk& chunk : table.chunks) {
        entries.push_back(
                { .offset                 = offset,
                  .transformHeadersOffset = offset + chunk.formalHeaderSize,
                  .headersSize            = chunk.formalHeaderSize
                          + chunk.transformHeadersSize });
        offset += chunk.size;
    }
    return encodeChunkDirectoryEntries(
            entries.size(), entries, table.frameSize - 1);
}

Result<std::vector<std::byte>> encodeJumpTable(const JumpTable& table)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_ERR(checkEncodable(table));
    const std::vector<std::byte> directory = encodeChunkDirectory(table);
    std::vector<std::byte> records;
    appendRecord(records, jt::Tag::ChunkDirectory, directory);
    const uint64_t recordsSize = records.size();

    std::array<std::byte, jt::kLeadInSize> leadIn{};
    ZL_writeLE32(leadIn.data() + jt::kLeadInMagicOffset, jt::kMagic);
    ZL_writeLE64(leadIn.data() + jt::kLeadInRecordsSizeOffset, recordsSize);
    // The reserved bytes stay 0.
    std::array<std::byte, jt::kTailSize> tail{};
    ZL_writeLE64(tail.data() + jt::kTailRecordsSizeOffset, recordsSize);
    tail[jt::kTailVersionOffset] = std::byte{ jt::kVersion };
    ZL_writeLE32(tail.data() + jt::kTailChecksumOffset, checksumOf(records));
    ZL_writeLE32(tail.data() + jt::kTailMagicOffset, jt::kMagic);

    std::vector<std::byte> trailer;
    trailer.reserve(jt::kLeadInSize + records.size() + jt::kTailSize);
    trailer.insert(trailer.end(), leadIn.begin(), leadIn.end());
    trailer.insert(trailer.end(), records.begin(), records.end());
    trailer.insert(trailer.end(), tail.begin(), tail.end());
    return trailer;
}

Result<std::optional<JumpTable>> parseJumpTableRecords(
        poly::span<const std::byte> records_h,
        const jump_table::Tail& tail,
        size_t frameSize)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_NE(records_h.size(), tail.recordsSize, parameter_invalid);
    ZL_ERR_IF(
            !jt::isSupported(tail),
            formatVersion_unsupported,
            "The trailer has version %u and reserved bytes %u, %u, %u",
            unsigned{ tail.version },
            unsigned{ tail.reserved[0] },
            unsigned{ tail.reserved[1] },
            unsigned{ tail.reserved[2] });
    ZL_ERR_IF_NE(
            checksumOf(records_h),
            tail.checksum,
            temporaryLibraryLimitation,
            "Trailer checksum mismatch");

    const auto* const records =
            reinterpret_cast<const uint8_t*>(records_h.data());
    jt::Record directory{};
    switch (jt::findRecord(
            records, records_h.size(), jt::Tag::ChunkDirectory, directory)) {
        case jt::RecordStatus::Found:
            break;
        case jt::RecordStatus::Absent:
            return std::optional<JumpTable>{};
        case jt::RecordStatus::Malformed:
        default:
            ZL_ERR(temporaryLibraryLimitation, "Malformed trailer record");
    }
    JumpTable table;
    table.frameSize = frameSize;
    ZL_ERR_IF_ERR(parseChunkDirectory(
            { reinterpret_cast<const std::byte*>(directory.payload),
              static_cast<size_t>(directory.size) },
            table));
    return std::optional<JumpTable>{ std::move(table) };
}

Result<std::optional<JumpTable>> readJumpTable(
        poly::span<const std::byte> src_h)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const jt::TrailerLocation location = jt::findJumpTable(
            reinterpret_cast<const uint8_t*>(src_h.data()), src_h.size());
    switch (location.status) {
        case jt::TrailerStatus::Found:
            break;
        case jt::TrailerStatus::None:
            return std::optional<JumpTable>{};
        case jt::TrailerStatus::Unsupported:
            ZL_ERR(formatVersion_unsupported,
                   "The source has a trailer that this reader cannot use");
        case jt::TrailerStatus::NotRemovable:
        default:
            ZL_ERR(temporaryLibraryLimitation,
                   "The source ends with the trailer magic, but its trailer "
                   "is not removable");
    }
    // findJumpTable bounded the records by the source, and a size_t holds a
    // u64 (see the static_assert above).
    return parseJumpTableRecords(
            src_h.subspan(
                    static_cast<size_t>(location.recordsOffset),
                    static_cast<size_t>(location.tail.recordsSize)),
            location.tail,
            static_cast<size_t>(location.frameSize));
}

size_t frameSizeWithoutJumpTable(poly::span<const std::byte> src_h)
{
    return jt::frameEnd(
            reinterpret_cast<const uint8_t*>(src_h.data()), src_h.size());
}

} // namespace openzl::gpu

namespace {

/**
 * Builds and encodes the jump table of a C API frame. A frame of one chunk
 * gets no trailer, because a reader finds its only chunk right after the
 * frame header.
 */
openzl::gpu::Result<std::vector<std::byte>> encodedJumpTableOf(
        const void* frame_h,
        size_t frameSize)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF(frame_h == nullptr && frameSize > 0, parameter_invalid);
    openzl::gpu::Result<openzl::gpu::JumpTable> table =
            openzl::gpu::buildJumpTable(
                    { static_cast<const std::byte*>(frame_h), frameSize });
    ZL_ERR_IF_ERR(table.report());
    if (table.value().chunks.size() < 2) {
        return std::vector<std::byte>{};
    }
    openzl::gpu::Result<std::vector<std::byte>> trailer =
            openzl::gpu::encodeJumpTable(table.value());
    ZL_ERR_IF_ERR(trailer.report());
    return std::move(trailer).value();
}

} // namespace

extern "C" ZL_Report ZL_GPU_jumpTableSize(const void* frame_h, size_t frameSize)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    try {
        openzl::gpu::Result<std::vector<std::byte>> const trailer =
                encodedJumpTableOf(frame_h, frameSize);
        ZL_ERR_IF_ERR(trailer.report());
        return ZL_returnValue(trailer.value().size());
    } catch (const std::bad_alloc&) {
        ZL_ERR(allocation, "Jump table allocation failed");
    } catch (const openzl::Exception&) {
        // The C++ layers throw it only for a failed allocation.
        ZL_ERR(allocation, "Jump table allocation failed");
    } catch (...) {
        ZL_ERR(logicError, "Jump table failed with an exception");
    }
}

extern "C" ZL_Report ZL_GPU_writeJumpTable(
        void* dst_h,
        size_t dstCapacity,
        const void* frame_h,
        size_t frameSize)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    try {
        openzl::gpu::Result<std::vector<std::byte>> const trailer =
                encodedJumpTableOf(frame_h, frameSize);
        ZL_ERR_IF_ERR(trailer.report());
        const std::vector<std::byte>& bytes = trailer.value();
        if (bytes.empty()) {
            return ZL_returnValue(0);
        }
        ZL_ERR_IF_GT(bytes.size(), dstCapacity, dstCapacity_tooSmall);
        ZL_ERR_IF_NULL(dst_h, parameter_invalid);
        std::copy(bytes.begin(), bytes.end(), static_cast<std::byte*>(dst_h));
        return ZL_returnValue(bytes.size());
    } catch (const std::bad_alloc&) {
        ZL_ERR(allocation, "Jump table allocation failed");
    } catch (const openzl::Exception&) {
        // The C++ layers throw it only for a failed allocation.
        ZL_ERR(allocation, "Jump table allocation failed");
    } catch (...) {
        ZL_ERR(logicError, "Jump table failed with an exception");
    }
}

extern "C" ZL_Report ZL_GPU_getFrameSizeWithoutJumpTable(
        const void* src_h,
        size_t srcSize)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF(src_h == nullptr && srcSize > 0, parameter_invalid);
    return ZL_returnValue(
            openzl::gpu::frameSizeWithoutJumpTable(
                    { static_cast<const std::byte*>(src_h), srcSize }));
}
