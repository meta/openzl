// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/decompress/jump_table_fetch.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <utility>

#include "contrib/gpu/src/common/executor.hpp"
#include "contrib/gpu/src/common/jump_table_format.hpp"
#include "contrib/gpu/src/common/result.hpp"
#include "contrib/gpu/src/decompress/gpu_decompress.hpp"
#include "contrib/gpu/src/decompress/jump_table.hpp"
#include "contrib/gpu/src/device/backend.hpp"
#include "contrib/gpu/src/planning/decode_plan.hpp"
#include "contrib/gpu/src/planning/decode_planner.hpp"
#include "openzl/common/errors_internal.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/DCtx.hpp"
#include "openzl/decompress/dctx2.h"
#include "openzl/decompress/decode_frameheader.h"
#include "openzl/shared/overflow.h"
#include "openzl/zl_common_types.h"
#include "openzl/zl_decompress.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_errors_types.h"

namespace openzl::gpu {

namespace jt = jump_table;

namespace {

static_assert(
        jt::kFrameHeadMinSize == FRAME_HEADER_SIZE_MIN,
        "The gather copies the bytes that core's frame-header parser reads");

// openzl::FrameInfo reports a corrupt header by throwing, and the fetch
// leaves the rejection of such a frame to planning.
using FrameInfoPtr =
        std::unique_ptr<ZL_FrameInfo, decltype(&ZL_FrameInfo_free)>;

/// Makes room for @p count more elements of @p v. The capacity at least
/// doubles, so appending frames one at a time stays linear in the number of
/// frames.
template <typename T>
void reserveMore(std::vector<T>& v, size_t count)
{
    if (v.capacity() - v.size() < count) {
        v.reserve(std::max(v.size() + count, 2 * v.capacity()));
    }
}

/**
 * Places the frames of one gather back to back in its data, each at the
 * offset after the capacity of the frame before it.
 *
 * @returns The bytes of data that the gather needs.
 */
ZL_Report layOut(poly::span<jt::GatherFrame> frames)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t dataSize = 0;
    for (jt::GatherFrame& frame : frames) {
        frame.base = dataSize;
        ZL_ERR_IF(
                frame.capacity > SIZE_MAX
                        || ZL_overflowAddST(
                                dataSize,
                                static_cast<size_t>(frame.capacity),
                                &dataSize),
                allocation);
    }
    return ZL_returnValue(dataSize);
}

/// Runs one gather in @p mode of @p frames, laid out by @c layOut.
ZL_Report gather(
        const Stream& stream,
        jt::GatherMode mode,
        poly::span<jt::GatherFrame> frames,
        poly::span<const jt::GatherRange> ranges,
        GatheredJumpTables& gathered)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_TRY_LET_CONST(size_t, dataSize, layOut(frames));
    ZL_ERR_IF_ERR(
            stream.gatherJumpTables(mode, frames, ranges, dataSize, gathered));
    ZL_ERR_IF_NE(gathered.slots_h.size(), frames.size(), logicError);
    ZL_ERR_IF_LT(gathered.data_h.size(), dataSize, logicError);
    return ZL_returnSuccess();
}

/** Bytes of a frame in host memory, at an offset into the frame. */
struct Piece {
    size_t offset;
    poly::span<const std::byte> bytes_h;
};

/// The outcome of a frame whose gathered table does not parse with @p code.
FetchOutcome outcomeOf(ZL_ErrorCode code)
{
    return code == ZL_ErrorCode_formatVersion_unsupported
            ? FetchOutcome::Unsupported
            : FetchOutcome::Corrupt;
}

/**
 * Appends @p piece to @p ranges and @p bytes_h. The last range must start at
 * or before @p piece. It extends the last range if @p piece touches or
 * overlaps it, and copies only the bytes past its end.
 */
void appendInOrder(
        const Piece& piece,
        std::vector<ByteRange>& ranges,
        std::vector<std::byte>& bytes_h)
{
    if (piece.bytes_h.empty()) {
        return;
    }
    size_t skip = 0;
    if (!ranges.empty()
        && piece.offset <= ranges.back().offset + ranges.back().size) {
        ByteRange& last = ranges.back();
        skip            = std::min(
                last.offset + last.size - piece.offset, piece.bytes_h.size());
        last.size += piece.bytes_h.size() - skip;
    } else {
        ranges.push_back(
                { .offset = piece.offset, .size = piece.bytes_h.size() });
    }
    bytes_h.insert(
            bytes_h.end(),
            piece.bytes_h.begin() + static_cast<ptrdiff_t>(skip),
            piece.bytes_h.end());
}

/**
 * Sets the ranges and the bytes of @p fetched from @p bytes_h, the gathered
 * bytes after the trailer: the frame head of @p headSize bytes, the headers of
 * each chunk, and the end-of-frame marker (see
 * @c jump_table::GatherMode::Heads).
 *
 * @returns Success, or @c logicError if the bytes do not fill the layout.
 */
ZL_Report readHeads(
        poly::span<const std::byte> bytes_h,
        size_t headSize,
        FetchedFrame& fetched)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const JumpTable& table = fetched.table;
    fetched.bytes_h.reserve(bytes_h.size());
    fetched.ranges.reserve(2 + table.chunks.size());
    appendInOrder(
            { .offset = 0, .bytes_h = bytes_h.first(headSize) },
            fetched.ranges,
            fetched.bytes_h);
    size_t pos    = headSize;
    size_t offset = table.frameHeaderSize;
    for (const JumpTable::Chunk& chunk : table.chunks) {
        const size_t headersSize =
                chunk.formalHeaderSize + chunk.transformHeadersSize;
        appendInOrder(
                { .offset  = offset,
                  .bytes_h = bytes_h.subspan(pos, headersSize) },
                fetched.ranges,
                fetched.bytes_h);
        pos += headersSize;
        offset += chunk.size;
    }
    ZL_ERR_IF_NE(pos + 1, bytes_h.size(), logicError);
    appendInOrder(
            { .offset = table.frameSize - 1, .bytes_h = bytes_h.last(1) },
            fetched.ranges,
            fetched.bytes_h);
    return ZL_returnSuccess();
}

/**
 * The bytes of the frame head that the gather copies for @p table: the frame
 * header, and at least the bytes that core's header parser reads, within the
 * frame.
 */
size_t headSizeOf(const JumpTable& table)
{
    return std::min(
            table.frameSize,
            std::max(
                    table.frameHeaderSize,
                    static_cast<size_t>(jt::kFrameHeadMinSize)));
}

/**
 * Reads the gathered bytes of @p frame, which @p slot describes: checks the
 * table, and sets the frame's ranges and bytes from the heads that its chunk
 * directory locates.
 */
ZL_Report readGathered(
        const jt::GatherFrame& frame,
        const jt::GatherSlot& slot,
        poly::span<const std::byte> data_h,
        FetchedFrame& fetched)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    switch (static_cast<jt::GatherStatus>(slot.status)) {
        case jt::GatherStatus::Ok:
            break;
        case jt::GatherStatus::NoTable:
            fetched.outcome = FetchOutcome::NoTable;
            return ZL_returnSuccess();
        case jt::GatherStatus::Corrupt:
            fetched.outcome = FetchOutcome::Corrupt;
            return ZL_returnSuccess();
        case jt::GatherStatus::Unsupported:
            fetched.outcome = FetchOutcome::Unsupported;
            return ZL_returnSuccess();
        case jt::GatherStatus::Overflow:
        default:
            ZL_ERR(logicError, "Unexpected gather status %u", slot.status);
    }
    // The gather applied the removal rule, so the records lie inside the
    // source. Each check comes before the sum that it bounds.
    ZL_ERR_IF(
            slot.recordsSize > frame.srcSize || slot.frameSize > frame.srcSize
                    || frame.base > data_h.size() || slot.size > frame.capacity
                    || frame.capacity > data_h.size() - frame.base,
            logicError,
            "The gathered bytes do not match their frame");
    const uint64_t trailerSize =
            jt::kLeadInSize + slot.recordsSize + jt::kTailSize;
    ZL_ERR_IF(
            slot.size < trailerSize
                    || frame.srcSize - slot.frameSize != trailerSize,
            logicError,
            "The gathered bytes do not match their frame");
    const poly::span<const std::byte> bytes_h = data_h.subspan(
            static_cast<size_t>(frame.base), static_cast<size_t>(slot.size));
    const auto* const leadIn = reinterpret_cast<const uint8_t*>(bytes_h.data());
    const jt::Tail tail =
            jt::readTail(leadIn + jt::kLeadInSize + slot.recordsSize);
    // The gather applied the removal rule, so the copies hold both magics and
    // the same records size.
    ZL_ERR_IF(
            jt::readLE32(leadIn + jt::kLeadInMagicOffset) != jt::kMagic
                    || jt::readLE64(leadIn + jt::kLeadInRecordsSizeOffset)
                            != slot.recordsSize
                    || tail.magic != jt::kMagic
                    || tail.recordsSize != slot.recordsSize,
            logicError,
            "The gathered trailer does not match its slot");
    Result<std::optional<JumpTable>> table = parseJumpTableRecords(
            bytes_h.subspan(
                    jt::kLeadInSize, static_cast<size_t>(slot.recordsSize)),
            tail,
            static_cast<size_t>(slot.frameSize));
    if (table.isError()) {
        const ZL_ErrorCode code = ZL_errorCode(table.report());
        if (code == ZL_ErrorCode_temporaryLibraryLimitation
            || code == ZL_ErrorCode_formatVersion_unsupported) {
            fetched.outcome = outcomeOf(code);
            return ZL_returnSuccess();
        }
        ZL_ERR_IF_ERR(table.report());
    }
    // The gather found the same chunk directory.
    ZL_ERR_IF(
            !table.value().has_value(),
            logicError,
            "The gathered table does not match the gather");
    const JumpTable& parsed = *table.value();
    const size_t headSize   = headSizeOf(parsed);
    // One byte for the end-of-frame marker. The chunks lie apart inside the
    // frame, so the sum stays below the source size.
    uint64_t expected = trailerSize + headSize + 1;
    for (const JumpTable::Chunk& chunk : parsed.chunks) {
        expected += chunk.formalHeaderSize + chunk.transformHeadersSize;
    }
    ZL_ERR_IF_NE(
            expected,
            slot.size,
            logicError,
            "The gathered bytes do not match the chunk directory");
    fetched.table = std::move(*table.value());
    ZL_ERR_IF_ERR(readHeads(
            bytes_h.subspan(static_cast<size_t>(trailerSize)),
            headSize,
            fetched));
    fetched.outcome = FetchOutcome::Gathered;
    return ZL_returnSuccess();
}

/// A place in the fetched ranges of a frame, for reads at offsets that do not
/// decrease.
struct RangeCursor {
    /// The first range that a later read can lie in.
    size_t range = 0;
    /// The position of that range's bytes in @c FetchedFrame::bytes_h.
    size_t pos = 0;
};

/**
 * The bytes of @p fetched at @p offset, if one fetched range holds all
 * @p size of them, or an empty span. The search starts at @p cursor and moves
 * it to the range that holds the bytes, so reads at offsets that do not
 * decrease take time linear in the number of ranges in all.
 */
poly::span<const std::byte> fetchedBytes(
        const FetchedFrame& fetched,
        size_t offset,
        size_t size,
        RangeCursor& cursor)
{
    for (; cursor.range < fetched.ranges.size(); ++cursor.range) {
        const ByteRange& range = fetched.ranges[cursor.range];
        if (offset < range.offset) {
            return {};
        }
        if (offset - range.offset <= range.size
            && size <= range.size - (offset - range.offset)) {
            return poly::span<const std::byte>{ fetched.bytes_h }.subspan(
                    cursor.pos + (offset - range.offset), size);
        }
        cursor.pos += range.size;
    }
    return {};
}

/// Sorts @p ranges, merges the ones that overlap or touch, and drops the empty
/// ones.
std::vector<ByteRange> normalizeByteRanges(std::vector<ByteRange> ranges)
{
    std::sort(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) {
        return a.offset < b.offset;
    });
    std::vector<ByteRange> merged;
    merged.reserve(ranges.size());
    for (const ByteRange& range : ranges) {
        if (range.size == 0) {
            continue;
        }
        if (!merged.empty()
            && range.offset <= merged.back().offset + merged.back().size) {
            ByteRange& last = merged.back();
            last.size =
                    std::max(last.offset + last.size, range.offset + range.size)
                    - last.offset;
        } else {
            merged.push_back(range);
        }
    }
    return merged;
}

/** What the check of one frame's chunk headers found. */
enum class HeadersCheck {
    /// Core decodes the sizes that the directory gives for every chunk.
    Match,
    /// Core rejects a chunk header, or decodes a size that differs from the
    /// directory.
    Mismatch,
    /// The frame head does not decode as the frame header that the table
    /// sizes, so planning rejects the frame first.
    Skipped,
};

/**
 * Checks each formal header of @p fetched, a frame with
 * @c FetchOutcome::Gathered whose device copy is at @p src_d, against its
 * chunk directory: core must decode the formal header size and the transform
 * headers size that the directory gives. It appends to @p reads the first and
 * last bytes of each stored stream that a codec planner reads (see
 * @c findStoredPlanningBytes), as offsets from the start of the frame. It
 * reuses @p dctx for every chunk, and stops at the first chunk that does not
 * match.
 *
 * @returns Success with the result in @p check, @c allocation if core cannot
 * allocate while it decodes a header, or @c logicError if a read lies outside
 * its chunk.
 */
ZL_Report checkChunkHeaders(
        const std::byte* src_d,
        const FetchedFrame& fetched,
        openzl::DCtx& dctx,
        std::vector<ByteRange>& reads,
        HeadersCheck& check)
{
    // The fetch keeps only the code of core's errors, so a scope with dctx
    // would only allocate dynamic error info in dctx.
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    check                  = HeadersCheck::Skipped;
    const JumpTable& table = fetched.table;
    RangeCursor cursor;
    // Core's parser reads at least FRAME_HEADER_SIZE_MIN bytes, also for a
    // shorter header, and the gather copies them.
    const poly::span<const std::byte> head_h =
            fetchedBytes(fetched, 0, headSizeOf(table), cursor);
    const ZL_Report headerSize = ZL_getHeaderSize(head_h.data(), head_h.size());
    if (head_h.empty() || ZL_isError(headerSize)
        || ZL_validResult(headerSize) != table.frameHeaderSize) {
        ZL_ERR_IF(
                !head_h.empty() && ZL_isError(headerSize)
                        && ZL_errorCode(headerSize) == ZL_ErrorCode_allocation,
                allocation);
        return ZL_returnSuccess();
    }
    const FrameInfoPtr frameInfo{
        ZL_FrameInfo_create(head_h.data(), head_h.size()), ZL_FrameInfo_free
    };
    // The header size decoded, so only an allocation can fail here.
    ZL_ERR_IF_NULL(frameInfo.get(), allocation);
    ZL_ERR_IF_ERR(ZL_DCtx_setParameter(
            dctx.get(), ZL_DParam_enableCodecFusion, ZL_TernaryParam_disable));
    // One initialization serves every chunk, as in the frame walk: core
    // clears the state of a chunk when it prepares the next one.
    ZL_ERR_IF_ERR(DCTX_initFromFrameInfo(dctx.get(), frameInfo.get()));
    size_t offset = table.frameHeaderSize;
    for (const JumpTable::Chunk& chunk : table.chunks) {
        const poly::span<const std::byte> formal_h =
                fetchedBytes(fetched, offset, chunk.formalHeaderSize, cursor);
        ZL_ERR_IF(formal_h.empty(), logicError, "A formal header is missing");
        const ZL_Report decoded = DCTX_prepareFrameChunkFromHeader(
                dctx.get(),
                formal_h.data(),
                formal_h.size(),
                src_d + offset,
                chunk.size);
        if (ZL_isError(decoded)) {
            ZL_ERR_IF_EQ(
                    ZL_errorCode(decoded), ZL_ErrorCode_allocation, allocation);
            check = HeadersCheck::Mismatch;
            return ZL_returnSuccess();
        }
        const DFH_Struct* const frameHeader = DCtx_getFrameHeader(dctx.get());
        ZL_ERR_IF_NULL(frameHeader, logicError);
        if (ZL_validResult(decoded) != chunk.formalHeaderSize
            || frameHeader->totalTHSize != chunk.transformHeadersSize) {
            check = HeadersCheck::Mismatch;
            return ZL_returnSuccess();
        }
        for (const StoredPlanningBytes& stored :
             findStoredPlanningBytes(*dctx.get(), src_d + offset)) {
            for (const ByteRange& range : { stored.prefix, stored.suffix }) {
                ZL_ERR_IF(
                        range.offset > chunk.size
                                || range.size > chunk.size - range.offset,
                        logicError,
                        "A planning read lies outside its chunk");
                reads.push_back(
                        { .offset = offset + range.offset,
                          .size   = range.size });
            }
        }
        offset += chunk.size;
    }
    check = HeadersCheck::Match;
    return ZL_returnSuccess();
}

/**
 * Checks the chunk headers of each frame of @p fetched with
 * @c FetchOutcome::Gathered (see @c checkChunkHeaders), and lists the stored
 * stream bytes that planning reads from it in @p reads. A frame whose headers
 * do not match its directory gets @c FetchOutcome::Corrupt. Each frame takes
 * one context of @p pool for all its chunks and returns it at the end. The
 * frames run as tasks of @p executor.
 *
 * @returns Success, or the first error of a frame, such as @c allocation.
 * @throws std::bad_alloc or openzl::Exception if an allocation fails.
 */
ZL_Report checkFrames(
        poly::span<const poly::span<const std::byte>> srcs,
        std::vector<FetchedFrame>& fetched,
        DCtxPool& pool,
        const Executor& executor,
        std::vector<std::vector<ByteRange>>& reads)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    std::vector<size_t> gathered;
    for (size_t f = 0; f < fetched.size(); ++f) {
        if (fetched[f].outcome == FetchOutcome::Gathered) {
            gathered.push_back(f);
        }
    }
    // The pool is not thread-safe, so the calling thread takes and returns
    // every context.
    std::vector<openzl::DCtx> dctxs;
    dctxs.reserve(gathered.size());
    for (size_t i = 0; i < gathered.size(); ++i) {
        dctxs.push_back(pool.take());
    }
    std::vector<ZL_Report> reports(gathered.size(), ZL_returnSuccess());
    std::vector<HeadersCheck> checks(gathered.size(), HeadersCheck::Skipped);
    auto check = [&](size_t i) {
        const size_t f = gathered[i];
        reports[i]     = checkChunkHeaders(
                srcs[f].data(), fetched[f], dctxs[i], reads[f], checks[i]);
    };
    executor.parallelFor(gathered.size(), check);
    pool.giveBack(dctxs);
    for (size_t i = 0; i < gathered.size(); ++i) {
        ZL_ERR_IF_ERR(reports[i]);
        const size_t f = gathered[i];
        if (checks[i] == HeadersCheck::Mismatch) {
            fetched.at(f) = FetchedFrame{ .outcome = FetchOutcome::Corrupt };
        }
        // Planning rejects a frame that skipped its check before it reads
        // any stored stream.
        if (checks[i] != HeadersCheck::Match) {
            reads.at(f).clear();
        }
        reads.at(f) = normalizeByteRanges(std::move(reads.at(f)));
    }
    return ZL_returnSuccess();
}

/**
 * Adds @p gathered_h, the bytes of the sorted and disjoint @p reads, to the
 * ranges and the bytes of @p fetched.
 */
void addReads(
        poly::span<const ByteRange> reads,
        poly::span<const std::byte> gathered_h,
        FetchedFrame& fetched)
{
    std::vector<Piece> pieces;
    pieces.reserve(fetched.ranges.size() + reads.size());
    size_t pos = 0;
    for (const ByteRange& range : fetched.ranges) {
        pieces.push_back(
                { .offset  = range.offset,
                  .bytes_h = poly::span<const std::byte>{ fetched.bytes_h }
                                     .subspan(pos, range.size) });
        pos += range.size;
    }
    pos = 0;
    for (const ByteRange& range : reads) {
        pieces.push_back(
                { .offset  = range.offset,
                  .bytes_h = gathered_h.subspan(pos, range.size) });
        pos += range.size;
    }
    std::stable_sort(
            pieces.begin(), pieces.end(), [](const auto& a, const auto& b) {
                return a.offset < b.offset;
            });
    std::vector<ByteRange> ranges;
    std::vector<std::byte> bytes_h;
    ranges.reserve(pieces.size());
    bytes_h.reserve(fetched.bytes_h.size() + gathered_h.size());
    for (const Piece& piece : pieces) {
        appendInOrder(piece, ranges, bytes_h);
    }
    fetched.ranges  = std::move(ranges);
    fetched.bytes_h = std::move(bytes_h);
}

/**
 * Copies @p reads of each frame of @p srcs that has reads in one gather of
 * exact sizes, and adds them to the frame's fetched bytes. A batch without
 * reads takes no gather.
 *
 * @returns The number of frames that the gather copied, or the error of the
 * gather.
 */
ZL_Report gatherReads(
        const Stream& stream,
        poly::span<const poly::span<const std::byte>> srcs,
        poly::span<const std::vector<ByteRange>> reads,
        std::vector<FetchedFrame>& fetched)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    std::vector<size_t> withReads;
    std::vector<jt::GatherFrame> frames;
    std::vector<jt::GatherRange> ranges;
    for (size_t f = 0; f < srcs.size(); ++f) {
        if (reads[f].empty()) {
            continue;
        }
        jt::GatherFrame frame{
            .src_d      = reinterpret_cast<const uint8_t*>(srcs[f].data()),
            .srcSize    = srcs[f].size(),
            .base       = 0,
            .capacity   = 0,
            .firstRange = ranges.size(),
            .numRanges  = reads[f].size(),
        };
        for (const ByteRange& read : reads[f]) {
            // The reads lie apart inside the frame, so the sum stays below the
            // frame size.
            frame.capacity += read.size;
            ranges.push_back({ .offset = read.offset, .size = read.size });
        }
        withReads.push_back(f);
        frames.push_back(frame);
    }
    if (frames.empty()) {
        return ZL_returnValue(0);
    }
    GatheredJumpTables gathered;
    ZL_ERR_IF_ERR(
            gather(stream, jt::GatherMode::Ranges, frames, ranges, gathered));
    for (size_t i = 0; i < frames.size(); ++i) {
        const jt::GatherSlot& slot = gathered.slots_h[i];
        ZL_ERR_IF(
                static_cast<jt::GatherStatus>(slot.status)
                                != jt::GatherStatus::Ok
                        || slot.size != frames[i].capacity,
                logicError,
                "The gather of checked ranges failed");
        const size_t f = withReads[i];
        addReads(
                reads[f],
                gathered.data_h.subspan(
                        static_cast<size_t>(frames[i].base),
                        static_cast<size_t>(slot.size)),
                fetched.at(f));
    }
    return ZL_returnValue(frames.size());
}

/** The checksum settings of a frame header. */
struct ChecksumFlags {
    bool compressed = false;
    bool content    = false;
};

/**
 * Sets @p flags to the checksum settings of the frame header at the start of
 * @p head_h, the gathered frame head, as @c parseFrames reads them for a frame
 * that it walks. A head that does not decode gives no settings: planning
 * decodes the same bytes and rejects the frame.
 *
 * @returns Success, or @c allocation if core cannot allocate while it decodes
 * the header.
 */
ZL_Report checksumFlagsOf(
        poly::span<const std::byte> head_h,
        ChecksumFlags& flags)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    flags                      = {};
    const ZL_Report headerSize = ZL_getHeaderSize(head_h.data(), head_h.size());
    if (ZL_isError(headerSize)) {
        ZL_ERR_IF_EQ(
                ZL_errorCode(headerSize), ZL_ErrorCode_allocation, allocation);
        return ZL_returnSuccess();
    }
    const FrameInfoPtr frameInfo{
        ZL_FrameInfo_create(head_h.data(), head_h.size()), ZL_FrameInfo_free
    };
    // The header size decoded, so only an allocation can fail here.
    ZL_ERR_IF_NULL(frameInfo.get(), allocation);
    flags.compressed = FrameInfo_hasCompressedChecksum(frameInfo.get()) != 0;
    flags.content    = FrameInfo_hasContentChecksum(frameInfo.get()) != 0;
    return ZL_returnSuccess();
}

} // namespace

Result<std::vector<FetchedFrame>> fetchJumpTables(
        const Stream& stream,
        poly::span<const poly::span<const std::byte>> srcs,
        DCtxPool& pool,
        const Executor& executor,
        FetchCounts& counts)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    counts = FetchCounts{};
    ZL_TRY_LET_CONST(size_t, canGather, stream.canGatherJumpTables());
    ZL_ERR_IF_EQ(
            canGather, 0, logicError, "The device cannot gather jump tables");
    if (srcs.empty()) {
        return std::vector<FetchedFrame>{};
    }
    ZL_ERR_IF_GT(srcs.size(), UINT32_MAX, parameter_invalid);
    std::vector<jt::GatherFrame> frames;
    frames.reserve(srcs.size());
    for (const poly::span<const std::byte> src : srcs) {
        ZL_ERR_IF_NULL(src.data(), parameter_invalid, "A frame has no address");
        frames.push_back(
                { .src_d      = reinterpret_cast<const uint8_t*>(src.data()),
                  .srcSize    = src.size(),
                  .base       = 0,
                  .capacity   = firstGatherCapacity(src.size()),
                  .firstRange = 0,
                  .numRanges  = 0 });
    }
    std::vector<FetchedFrame> fetched(srcs.size());
    std::vector<size_t> overflowed;
    std::vector<jt::GatherFrame> again;
    {
        GatheredJumpTables first;
        ZL_ERR_IF_ERR(gather(stream, jt::GatherMode::Heads, frames, {}, first));
        for (size_t f = 0; f < frames.size(); ++f) {
            const jt::GatherSlot& slot = first.slots_h[f];
            if (static_cast<jt::GatherStatus>(slot.status)
                == jt::GatherStatus::Overflow) {
                // The gather copies the trailer, the frame head, which holds
                // at most the frame, and the chunk headers, which lie apart
                // inside the frame.
                ZL_ERR_IF_GT(slot.size / 2, frames[f].srcSize, logicError);
                overflowed.push_back(f);
                again.push_back(frames[f]);
                again.back().capacity = slot.size;
                continue;
            }
            ZL_ERR_IF_ERR(
                    readGathered(frames[f], slot, first.data_h, fetched[f]));
        }
        // The fetched frames own copies of their bytes, so the staging of
        // this gather goes back before the next gather, which can reuse it.
    }
    if (!overflowed.empty()) {
        // The frames whose heads do not fit the first estimate gather again
        // with their exact sizes.
        GatheredJumpTables exact;
        ZL_ERR_IF_ERR(gather(stream, jt::GatherMode::Heads, again, {}, exact));
        for (size_t i = 0; i < again.size(); ++i) {
            ZL_ERR_IF_ERR(readGathered(
                    again[i],
                    exact.slots_h[i],
                    exact.data_h,
                    fetched[overflowed[i]]));
        }
        counts.regathered = overflowed.size();
    }
    std::vector<std::vector<ByteRange>> reads(srcs.size());
    ZL_ERR_IF_ERR(checkFrames(srcs, fetched, pool, executor, reads));
    ZL_TRY_LET_CONST(
            size_t, withReads, gatherReads(stream, srcs, reads, fetched));
    counts.readsGathered = withReads;
    return fetched;
}

ZL_Report appendFetchedFrame(
        const std::byte* src_d,
        FetchedFrame fetched,
        ParsedFrames& frames)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_NULL(src_d, parameter_invalid, "The frame has no device copy");
    ZL_ERR_IF(
            fetched.outcome != FetchOutcome::Gathered,
            parameter_invalid,
            "The frame has no fetched jump table");
    const JumpTable& table = fetched.table;
    ZL_ERR_IF(
            table.chunks.empty(), parameter_invalid, "The table has no chunks");

    // Allocate everything first, so an allocation failure changes nothing.
    std::vector<GPUChunk> chunks;
    chunks.reserve(table.chunks.size());
    const size_t frameIdx = frames.frames.size();
    size_t chunkOffset    = table.frameHeaderSize;
    for (const JumpTable::Chunk& chunk : table.chunks) {
        chunks.push_back(
                { .frameIdx        = frameIdx,
                  .chunkOffset     = chunkOffset,
                  .chunkSize       = chunk.size,
                  .chunkHeaderSize = chunk.formalHeaderSize });
        chunkOffset += chunk.size;
    }
    size_t rangesSize = 0;
    for (const ByteRange& range : fetched.ranges) {
        ZL_ERR_IF(
                ZL_overflowAddST(rangesSize, range.size, &rangesSize),
                parameter_invalid,
                "The fetched bytes do not match the fetched ranges");
    }
    ZL_ERR_IF_NE(
            rangesSize,
            fetched.bytes_h.size(),
            parameter_invalid,
            "The fetched bytes do not match the fetched ranges");
    // A move keeps the buffer, so the ranges below stay valid in owned_h.
    const std::byte* pos_h = fetched.bytes_h.data();
    std::vector<HostRange> ranges_h;
    ranges_h.reserve(fetched.ranges.size());
    for (const ByteRange& range : fetched.ranges) {
        ranges_h.push_back(
                { .offset = range.offset, .bytes_h = { pos_h, range.size } });
        pos_h += range.size;
    }
    // The decode checks the checksums that the gathered frame head selects,
    // as for a frame that planning walks.
    ChecksumFlags checksums;
    ZL_ERR_IF_ERR(checksumFlagsOf(
            !ranges_h.empty() && ranges_h.front().offset == 0
                    ? ranges_h.front().bytes_h
                    : poly::span<const std::byte>{},
            checksums));
    reserveMore(frames.frames, 1);
    reserveMore(frames.chunks, chunks.size());
    reserveMore(frames.owned_h, 1);

    frames.owned_h.push_back(std::move(fetched.bytes_h));
    frames.frames.push_back(
            { .frameHeaderSize       = table.frameHeaderSize,
              .frameSize             = table.frameSize,
              .src_d                 = src_d,
              .ranges_h              = std::move(ranges_h),
              .hasCompressedChecksum = checksums.compressed,
              .hasContentChecksum    = checksums.content,
              .fromJumpTable         = true });
    frames.chunks.insert(frames.chunks.end(), chunks.begin(), chunks.end());
    return ZL_returnValue(table.frameSize);
}

} // namespace openzl::gpu
