// Copyright (c) Meta Platforms, Inc. and affiliates.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <new>
#include <optional>
#include <utility>
#include <vector>

#include "contrib/gpu/src/allocation/decode_resources.hpp"
#include "contrib/gpu/src/decompress/gpu_decompress.hpp"
#include "contrib/gpu/src/decompress/jump_table.hpp"
#include "contrib/gpu/src/decompress/jump_table_fetch.hpp"
#include "contrib/gpu/src/device/backend.hpp"
#include "contrib/gpu/src/device/platform.hpp"
#include "contrib/gpu/src/execution/decode_executor.hpp"
#include "contrib/gpu/src/planning/decode_plan.hpp"
#include "contrib/gpu/src/planning/decode_planner.hpp"
#include "openzl/common/assertion.h"
#include "openzl/common/errors_internal.h"
#include "openzl/common/opaque.h"
#include "openzl/common/operation_context.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/DCtx.hpp"
#include "openzl/cpp/Exception.hpp"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/decompress/dctx2.h"
#include "openzl/decompress/decode_frameheader.h"
#include "openzl/shared/mem.h"
#include "openzl/shared/overflow.h"
#include "openzl/shared/xxhash.h"
#include "openzl/zl_data.h"
#include "openzl/zl_decompress.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {

namespace {

// openzl::FrameInfo reports a corrupt header by throwing, and this code must
// not throw.
using FrameInfoPtr =
        std::unique_ptr<ZL_FrameInfo, decltype(&ZL_FrameInfo_free)>;

/**
 * Checks the device status buffers of a call of @p numFrames frames. Kernels
 * set them with atomics, and the low 32 bits of the word hold a frame index.
 */
ZL_Report checkFailureOutputs(const FailureOutputs& failure, size_t numFrames)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF(
            !hasValidStatusOutputs(failure),
            parameter_invalid,
            "The failure word or the frame status array is null or "
            "unaligned");
    ZL_ERR_IF_GT(
            numFrames,
            UINT32_MAX,
            parameter_invalid,
            "A call takes at most UINT32_MAX frames");
    return ZL_returnSuccess();
}

FailureOutputs failureOutputsOf(const ZL_GPU_DecodeStatus& status)
{
    return { .word_d          = status.failure_d,
             .frameStatuses_d = status.frameStatuses_d };
}

/**
 * The codes of a broken frame: the CPU decoder rejects the frame too, with the
 * same buffer. Core's parser of the frame header, the chunk list, and the
 * decode graph returns them for bytes that no valid frame holds, and so do
 * the checks of the GPU planners that repeat a check of core's decoders, such
 * as equal element counts or stream sizes that fit their frame. A declared
 * output that does not fit in its buffer gives @c dstCapacity_tooSmall. Every
 * other code means that only the GPU path cannot decode the frame, so the CPU
 * must decode it. When in doubt, a code does not belong here: a frame that the
 * CPU can decode must never be reported as broken. @c graph_invalid is not
 * here: core also returns it for a custom transform that the GPU decoder's
 * core contexts do not register, and a CPU decoder with that transform
 * decodes the frame. Parsing and preparation report any other
 * @c graph_invalid as @c corruption (see graphInvalidError()), and give a code
 * of this list to the other rejections of core's parsers that no decoder
 * setting can change (see coreFrameHeaderError() and coreChunkHeaderError()).
 * So the code alone gives the kind of a frame. A checksum that the decode
 * verifies and finds wrong gives @c compressedChecksumWrong or
 * @c contentChecksumWrong. For a frame whose bytes changed, the CPU decoder
 * with the same checksum settings rejects the frame too (see
 * ZL_GPU_DCtx_decompress for the limit of @c contentChecksumWrong).
 */
constexpr uint32_t kBrokenFrameCodes[] = {
    ZL_ErrorCode_srcSize_tooSmall,         ZL_ErrorCode_srcSize_tooLarge,
    ZL_ErrorCode_header_unknown,           ZL_ErrorCode_corruption,
    ZL_ErrorCode_nodeRegen_countIncorrect, ZL_ErrorCode_internalBuffer_tooSmall,
    ZL_ErrorCode_dstCapacity_tooSmall,     ZL_ErrorCode_compressedChecksumWrong,
    ZL_ErrorCode_contentChecksumWrong,
};

/**
 * The status of a frame that planning rejects with @p report. GPU planning
 * itself never returns @c GENERIC. Core's decoding helpers return it only for
 * bytes that no valid frame holds, such as a varint that runs past its end,
 * a bit width above 32, or an output count of 0, and the CPU decoder runs the
 * same helpers on the same bytes. So such a frame is corrupt.
 */
uint32_t frameStatusOf(ZL_Report report)
{
    const ZL_ErrorCode code = ZL_errorCode(report);
    return code == ZL_ErrorCode_GENERIC ? ZL_ErrorCode_corruption : code;
}

/**
 * Whether the compressed checksum at the end of @p chunk_h, the bytes of one
 * chunk, does not match the bytes before it, hashed on the host as core
 * hashes them. A chunk shorter than a checksum has no wrong checksum.
 */
bool compressedChecksumIsWrong(poly::span<const std::byte> chunk_h)
{
    if (chunk_h.size() < 4) {
        return false;
    }
    const size_t hashed = chunk_h.size() - 4;
    return static_cast<uint32_t>(XXH3_64bits(chunk_h.data(), hashed))
            != ZL_readLE32(chunk_h.data() + hashed);
}

} // namespace

bool isBrokenFrameCode(uint32_t code)
{
    // A hand-built status can be any value, so it is not converted to the
    // enum.
    return std::find(
                   std::begin(kBrokenFrameCodes),
                   std::end(kBrokenFrameCodes),
                   code)
            != std::end(kBrokenFrameCodes);
}

namespace {

/**
 * The failure word value of the first broken frame that planning rejected,
 * in frame order, or 0 if there is none. The value has the layout of
 * @c ZL_GPU_DecodeStatus::failure_d. An empty @p frameStatuses_h means that
 * every frame planned.
 */
uint64_t planningFailureOf(poly::span<const uint32_t> frameStatuses_h)
{
    for (size_t f = 0; f < frameStatuses_h.size(); ++f) {
        if (isBrokenFrameCode(frameStatuses_h[f])) {
            return (uint64_t{ frameStatuses_h[f] } << 32) | f;
        }
    }
    return 0;
}

/**
 * Writes to the caller's host array, if there is one, the code of each frame
 * that the CPU must decode, and 0 for every other frame. An empty
 * @p frameStatuses_h means that every frame planned.
 */
void writeCpuFallback(
        const ZL_GPU_DecodeStatus& status,
        poly::span<const uint32_t> frameStatuses_h,
        size_t numFrames)
{
    ZL_ASSERT(frameStatuses_h.empty() || frameStatuses_h.size() == numFrames);
    if (status.cpuFallback_h == nullptr) {
        return;
    }
    for (size_t f = 0; f < numFrames; ++f) {
        const uint32_t code = frameStatuses_h.empty() ? 0 : frameStatuses_h[f];
        status.cpuFallback_h[f] = isBrokenFrameCode(code) ? 0 : code;
    }
}

/**
 * Whether @p code is the code of an error of the frame or frames that caused
 * it, which the call rejects, and not of an error of the whole call. Bad
 * arguments, a failed allocation, and a bug fail the call. A buffer that is
 * too small for its frame's output rejects the frame, because a corrupt header
 * can declare a large output.
 */
bool isFrameErrorCode(uint32_t code)
{
    // A hand-built status can be any value, and a value outside the enum's
    // range cannot be converted to ZL_ErrorCode, so the codes convert instead.
    return code != ZL_ErrorCode_no_error && code != ZL_ErrorCode_allocation
            && code != ZL_ErrorCode_logicError
            && code != ZL_ErrorCode_parameter_invalid;
}

/// Whether @p report is an error that @c isFrameErrorCode accepts.
bool isFrameError(ZL_Report report)
{
    return isFrameErrorCode(ZL_errorCode(report));
}

} // namespace

namespace {

/**
 * Reads ranges of a batch's frames from their host ranges. It finds every range
 * in the same way, whatever produced the frame's host ranges.
 */
class FrameReader {
   public:
    explicit FrameReader(const ParsedFrames& frames) : frames_(frames) {}

    /// The host bytes at @p offset of frame @p frameIdx, of @p size bytes, or
    /// an empty span if the frame does not exist or no single host range of
    /// the frame holds all of them.
    poly::span<const std::byte>
    find(size_t frameIdx, size_t offset, size_t size) const
    {
        if (frameIdx >= frames_.frames.size()) {
            return {};
        }
        const std::vector<HostRange>& ranges_h =
                frames_.frames[frameIdx].ranges_h;
        // The last range that starts at or before offset.
        const auto after = std::upper_bound(
                ranges_h.begin(),
                ranges_h.end(),
                offset,
                [](size_t value, const HostRange& range) {
                    return value < range.offset;
                });
        if (after == ranges_h.begin()) {
            return {};
        }
        const HostRange& range = *(after - 1);
        const size_t skip      = offset - range.offset;
        if (skip > range.bytes_h.size() || size > range.bytes_h.size() - skip) {
            return {};
        }
        return range.bytes_h.subspan(skip, size);
    }

    /**
     * The address of @p chunk that its DCTX parses from: the chunk in the host
     * range that holds all of it, or else the chunk in the frame's device copy.
     * The DCTX never reads through it. Planning reads every byte through
     * @c read.
     *
     * @returns Success, @c parameter_invalid if no single host range holds
     * the chunk and the frame has no device copy, or @c logicError if the
     * chunk names a frame that does not exist.
     */
    ZL_Report chunkStart(const GPUChunk& chunk, const std::byte*& start) const
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        const poly::span<const std::byte> chunk_h =
                find(chunk.frameIdx, chunk.chunkOffset, chunk.chunkSize);
        if (!chunk_h.empty()) {
            start = chunk_h.data();
            return ZL_returnSuccess();
        }
        // checkBatch rejects a chunk of a frame that does not exist.
        ZL_ERR_IF_GE(chunk.frameIdx, frames_.frames.size(), logicError);
        const std::byte* const src_d = frames_.frames[chunk.frameIdx].src_d;
        ZL_ERR_IF_NULL(
                src_d,
                parameter_invalid,
                "A chunk outside every host range needs a device copy");
        start = src_d + chunk.chunkOffset;
        return ZL_returnSuccess();
    }

    /**
     * Reads the bytes at @p offset of frame @p frameIdx into @p dst_h.
     *
     * @returns Success, or an error if no single host range of the frame
     * holds the bytes: @c temporaryLibraryLimitation for a frame from its
     * jump table, whose table gives the frame's size and whose host ranges
     * hold only the gathered bytes (see @c ZL_GPU_Frame); otherwise
     * @c corruption if the frame ends before the bytes, and
     * @c parameter_invalid for a batch that a caller built. A corrupt frame
     * can name bytes past its end.
     */
    ZL_Report read(poly::span<std::byte> dst_h, size_t frameIdx, size_t offset)
            const
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        if (dst_h.empty()) {
            return ZL_returnSuccess();
        }
        const poly::span<const std::byte> src_h =
                find(frameIdx, offset, dst_h.size());
        if (src_h.empty()) {
            const bool inBatch = frameIdx < frames_.frames.size();
            ZL_ERR_IF(
                    inBatch && frames_.frames[frameIdx].fromJumpTable,
                    temporaryLibraryLimitation,
                    "The gathered bytes miss bytes that planning reads");
            const size_t frameSize =
                    inBatch ? frames_.frames[frameIdx].frameSize : 0;
            ZL_ERR_IF(
                    offset > frameSize || dst_h.size() > frameSize - offset,
                    corruption,
                    "The frame ends before bytes that planning reads");
            ZL_ERR(parameter_invalid,
                   "No host range of the frame holds bytes that planning "
                   "reads");
        }
        std::memcpy(dst_h.data(), src_h.data(), dst_h.size());
        return ZL_returnSuccess();
    }

   private:
    const ParsedFrames& frames_;
};

/**
 * The error for @p report, the result of core's parser of a frame header.
 * Core's CPU decoder runs the same parser, and no decoder setting changes its
 * limits: they depend only on the format version (`limits.c`). So a frame
 * that the parser rejects is broken, and its code must be on the broken list:
 * - `temporaryLibraryLimitation` (an output of unknown size) and
 *   `outputs_tooNumerous` (more outputs than the format version allows) become
 *   `corruption`.
 * - `formatVersion_unsupported` (a magic number of no version that core
 *   supports) becomes `header_unknown`. The GPU decoder's own minimum version
 *   is a different check, which leaves the frame to the CPU.
 * Other results pass through.
 */
ZL_Report coreFrameHeaderError(ZL_Report report)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (!ZL_isError(report)) {
        return report;
    }
    const ZL_ErrorCode code = ZL_errorCode(report);
    ZL_ERR_IF(
            code == ZL_ErrorCode_temporaryLibraryLimitation
                    || code == ZL_ErrorCode_outputs_tooNumerous,
            corruption,
            "Core's frame-header parser rejects the frame: %s",
            ZL_ErrorCode_toString(code));
    ZL_ERR_IF_EQ(
            code,
            ZL_ErrorCode_formatVersion_unsupported,
            header_unknown,
            "The magic number names no format version that core supports");
    return report;
}

/**
 * The error for a chunk header that core's parser rejects with @p code, if the
 * code is @c temporaryLibraryLimitation (more nodes or streams than the format
 * version allows), @c formatVersion_unsupported (a standard transform or a
 * stream count that the frame's format version does not allow), or
 * @c invalidTransform (a standard transform ID that this build of core does
 * not have). These rules depend only on the frame's bytes and the build of
 * core, and the CPU decoder parses every chunk header with the same parser,
 * so the frame is broken (@c corruption). @returns success for every other
 * code.
 */
ZL_Report coreChunkHeaderError(ZL_ErrorCode code)
{
    // No context is in scope: the caller keeps the error of core's parser.
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF(
            code == ZL_ErrorCode_temporaryLibraryLimitation
                    || code == ZL_ErrorCode_formatVersion_unsupported
                    || code == ZL_ErrorCode_invalidTransform,
            corruption,
            "Core's chunk-header parser rejects a limit of the format "
            "version or of this build of core: %s",
            ZL_ErrorCode_toString(code));
    return ZL_returnSuccess();
}

/**
 * Checks that a rejected frame has no header, no host ranges, and the code of
 * a frame error, not of a call error, that each other frame has host ranges,
 * that they have addresses, are sorted and disjoint, and are inside the frame,
 * and that every header and chunk is inside its frame and no chunk names a
 * rejected frame.
 */
ZL_Report checkBatch(const ParsedFrames& frames)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    for (const ParsedFrame& frame : frames.frames) {
        if (frame.status != 0) {
            ZL_ERR_IF(
                    frame.frameHeaderSize != 0 || !frame.ranges_h.empty()
                            || frame.fromJumpTable,
                    parameter_invalid,
                    "A rejected frame has no header, no host ranges, and no "
                    "jump table");
            ZL_ERR_IF(
                    !isFrameErrorCode(frame.status),
                    parameter_invalid,
                    "A rejected frame has the code of a call error");
            continue;
        }
        ZL_ERR_IF(
                frame.frameHeaderSize == 0
                        || frame.frameHeaderSize > frame.frameSize,
                parameter_invalid);
        ZL_ERR_IF(
                frame.ranges_h.empty(),
                parameter_invalid,
                "A frame has no host range");
        ZL_ERR_IF(
                frame.fromJumpTable && frame.src_d == nullptr,
                parameter_invalid,
                "A frame from its jump table needs a device copy");
        ZL_ERR_IF_GT(
                frame.trailerSize,
                SIZE_MAX - frame.frameSize,
                parameter_invalid,
                "A frame and its trailer overrun the address space");
        size_t end = 0;
        for (const HostRange& range : frame.ranges_h) {
            ZL_ERR_IF(
                    range.bytes_h.data() == nullptr,
                    parameter_invalid,
                    "A host range has no address");
            ZL_ERR_IF(
                    range.offset < end || range.bytes_h.size() > frame.frameSize
                            || range.offset
                                    > frame.frameSize - range.bytes_h.size(),
                    parameter_invalid,
                    "Host ranges must be sorted, disjoint, and inside their "
                    "frame");
            end = range.offset + range.bytes_h.size();
        }
    }
    for (const GPUChunk& chunk : frames.chunks) {
        ZL_ERR_IF_GE(chunk.frameIdx, frames.frames.size(), parameter_invalid);
        ZL_ERR_IF_NE(
                frames.frames[chunk.frameIdx].status,
                0,
                parameter_invalid,
                "A chunk names a rejected frame");
        const size_t frameSize = frames.frames[chunk.frameIdx].frameSize;
        ZL_ERR_IF(
                chunk.chunkHeaderSize == 0
                        || chunk.chunkHeaderSize > chunk.chunkSize
                        || chunk.chunkSize > frameSize
                        || chunk.chunkOffset > frameSize - chunk.chunkSize,
                parameter_invalid,
                "A chunk is outside its frame");
    }
    return ZL_returnSuccess();
}

struct StagedHeaders {
    // frameHeaders_h and chunkHeaders_h point into storage_h. A move keeps the
    // vector's buffer, so the spans stay valid, but a copy would leave them
    // pointing into the source object. Only move construction is used, so
    // assignment stays deleted.
    StagedHeaders()                                = default;
    StagedHeaders(const StagedHeaders&)            = delete;
    StagedHeaders& operator=(const StagedHeaders&) = delete;
    StagedHeaders(StagedHeaders&&)                 = default;
    StagedHeaders& operator=(StagedHeaders&&)      = delete;
    ~StagedHeaders()                               = default;

    // TODO: Explore context-owned pinned staging if header-copy latency
    // becomes worth amortizing.
    std::vector<std::byte> storage_h;
    std::vector<poly::span<const std::byte>> frameHeaders_h;
    /// One formal chunk header per chunk, in chunk order.
    std::vector<poly::span<const std::byte>> chunkHeaders_h;
};

/// The number of bytes in the host ranges of @p frame. @c checkBatch has
/// checked that they are disjoint and inside the frame.
size_t hostRangeBytes(const ParsedFrame& frame)
{
    size_t bytes = 0;
    for (const HostRange& range : frame.ranges_h) {
        bytes += range.bytes_h.size();
    }
    return bytes;
}

/**
 * Checks that the host ranges of each frame from its jump table can hold its
 * headers, before planning allocates staging for them. A table can give
 * header sizes up to the frame size, and a batch that a caller built can hold
 * far fewer bytes. A sum that does not fit a size_t rejects the frame too.
 */
ZL_Report checkGatheredHeaderBytes(
        size_t firstFrame,
        poly::span<const ParsedFrame> frames,
        poly::span<const GPUChunk> chunks)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const bool anyFromTable =
            std::any_of(frames.begin(), frames.end(), [](const ParsedFrame& f) {
                return f.fromJumpTable;
            });
    if (!anyFromTable) {
        return ZL_returnSuccess();
    }
    std::vector<size_t> headerBytes(frames.size(), 0);
    for (size_t f = 0; f < frames.size(); ++f) {
        headerBytes[f] = frames[f].frameHeaderSize;
    }
    for (const GPUChunk& chunk : chunks) {
        // planningTasksOf puts every chunk in the task of its frame.
        ZL_ERR_IF_LT(chunk.frameIdx, firstFrame, logicError);
        const size_t f = chunk.frameIdx - firstFrame;
        ZL_ERR_IF_GE(f, frames.size(), logicError);
        ZL_ERR_IF(
                frames[f].fromJumpTable
                        && ZL_overflowAddST(
                                headerBytes[f],
                                chunk.chunkHeaderSize,
                                &headerBytes[f]),
                temporaryLibraryLimitation,
                "The headers of the jump table's chunks do not fit a size");
    }
    for (size_t f = 0; f < frames.size(); ++f) {
        ZL_ERR_IF(
                frames[f].fromJumpTable
                        && headerBytes[f] > hostRangeBytes(frames[f]),
                temporaryLibraryLimitation,
                "The jump table sizes more header bytes than the host ranges "
                "hold");
    }
    return ZL_returnSuccess();
}

/// Reads every frame header and formal chunk header. @p frames start at frame
/// @p firstFrame of the batch. @c checkBatch has checked that each header is
/// inside its frame.
Result<StagedHeaders> readHeaders(
        const FrameReader& reader,
        size_t firstFrame,
        poly::span<const ParsedFrame> frames,
        poly::span<const GPUChunk> chunks)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_ERR(checkGatheredHeaderBytes(firstFrame, frames, chunks));

    size_t stagingSize = 0;
    for (const ParsedFrame& frame : frames) {
        ZL_ERR_IF(
                ZL_overflowAddST(
                        stagingSize, frame.frameHeaderSize, &stagingSize),
                allocation);
    }
    for (const GPUChunk& chunk : chunks) {
        ZL_ERR_IF(
                ZL_overflowAddST(
                        stagingSize, chunk.chunkHeaderSize, &stagingSize),
                allocation);
    }

    StagedHeaders stagedHeaders;
    stagedHeaders.frameHeaders_h.reserve(frames.size());
    stagedHeaders.chunkHeaders_h.reserve(chunks.size());

    // Allocate the host buffer before starting copies or creating views into
    // it, so its address cannot move.
    ZL_ERR_IF_GT(stagingSize, stagedHeaders.storage_h.max_size(), allocation);
    stagedHeaders.storage_h.resize(stagingSize);
    const poly::span<std::byte> storage_h{ stagedHeaders.storage_h };

    size_t offset = 0;
    for (size_t f = 0; f < frames.size(); ++f) {
        const poly::span<std::byte> header_h =
                storage_h.subspan(offset, frames[f].frameHeaderSize);
        ZL_ERR_IF_ERR(reader.read(header_h, firstFrame + f, 0));
        stagedHeaders.frameHeaders_h.emplace_back(header_h);
        offset += header_h.size();
    }
    for (const GPUChunk& chunk : chunks) {
        const poly::span<std::byte> header_h =
                storage_h.subspan(offset, chunk.chunkHeaderSize);
        ZL_ERR_IF_ERR(reader.read(header_h, chunk.frameIdx, chunk.chunkOffset));
        stagedHeaders.chunkHeaders_h.emplace_back(header_h);
        offset += header_h.size();
    }
    return stagedHeaders;
}

/**
 * Checks the frame header of @p frame, which comes from its jump table: its
 * format version must be one that the GPU decoder plans, and it must decode
 * to the size that the table gives. A version older than
 * @c ZL_CHUNK_VERSION_MIN gives @c formatVersion_unsupported, as for a frame
 * without a table. Every other failure gives @c temporaryLibraryLimitation,
 * because the table chose the bytes that core reads: the CPU decoder decides
 * whether the frame is broken.
 *
 * Core's parser reads at least @c FRAME_HEADER_SIZE_MIN bytes, also for a
 * shorter header, and the fetch gathers them.
 */
ZL_Report checkJumpTableHeaderSize(
        const FrameReader& reader,
        const ParsedFrame& frame,
        size_t frameIdx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_GE(
            frame.frameHeaderSize,
            frame.frameSize,
            temporaryLibraryLimitation,
            "The jump table gives a frame header that fills the frame");
    std::vector<std::byte> header_h(
            std::min(
                    frame.frameSize,
                    std::max(
                            frame.frameHeaderSize,
                            size_t{ FRAME_HEADER_SIZE_MIN })));
    ZL_ERR_IF_ERR(reader.read(header_h, frameIdx, 0));
    const ZL_Report formatVersion =
            ZL_getFormatVersionFromFrame(header_h.data(), header_h.size());
    ZL_ERR_IF(
            ZL_isError(formatVersion),
            temporaryLibraryLimitation,
            "Core reads no format version from a frame from its jump table");
    ZL_ERR_IF_LT(
            ZL_validResult(formatVersion),
            ZL_CHUNK_VERSION_MIN,
            formatVersion_unsupported);
    const ZL_Report headerSize =
            ZL_getHeaderSize(header_h.data(), header_h.size());
    ZL_ERR_IF(
            ZL_isError(headerSize)
                    && ZL_errorCode(headerSize) != ZL_ErrorCode_allocation,
            temporaryLibraryLimitation,
            "Core rejects the frame header that the jump table sizes: %s",
            ZL_ErrorCode_toString(ZL_errorCode(headerSize)));
    ZL_ERR_IF_ERR(headerSize);
    ZL_ERR_IF_NE(
            ZL_validResult(headerSize),
            frame.frameHeaderSize,
            temporaryLibraryLimitation,
            "The jump table gives another frame header size than the header");
    return ZL_returnSuccess();
}

/**
 * Decodes the header of each of @p frames, which @p stagedHeaders holds. The
 * frames start at index @p firstFrame of the batch that @p reader reads.
 */
Result<std::vector<FrameInfoPtr>> readFrameInfos(
        const StagedHeaders& stagedHeaders,
        poly::span<const ParsedFrame> frames,
        size_t firstFrame,
        const FrameReader& reader,
        bool headersDecoded)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_NE(
            stagedHeaders.frameHeaders_h.size(), frames.size(), logicError);
    std::vector<FrameInfoPtr> frameInfos;
    frameInfos.reserve(frames.size());
    for (size_t f = 0; f < frames.size(); ++f) {
        const poly::span<const std::byte> frameHeader_h =
                stagedHeaders.frameHeaders_h[f];
        // A frame that parsing rejected has no header and no chunks.
        if (frameHeader_h.empty()) {
            frameInfos.emplace_back(nullptr, ZL_FrameInfo_free);
            continue;
        }
        if (frames[f].fromJumpTable) {
            ZL_ERR_IF_ERR(checkJumpTableHeaderSize(
                    reader, frames[f], firstFrame + f));
        }
        FrameInfoPtr frameInfo{
            ZL_FrameInfo_create(frameHeader_h.data(), frameHeader_h.size()),
            ZL_FrameInfo_free,
        };
        // Core returns null both for a failed allocation and for a header that
        // it rejects. A header that parseFrames decoded, or that
        // checkJumpTableHeaderSize decoded above, is not rejected, and for
        // another header ZL_getHeaderSize gives the rejection's code.
        if (frameInfo == nullptr) {
            if (!headersDecoded && !frames[f].fromJumpTable) {
                ZL_ERR_IF_ERR(coreFrameHeaderError(ZL_getHeaderSize(
                        frameHeader_h.data(), frameHeader_h.size())));
            }
            ZL_ERR(allocation);
        }
        frameInfos.push_back(std::move(frameInfo));
    }
    return frameInfos;
}

/// Sizes @p prepared's planning-byte buffers and reads each prefix and suffix
/// of a stored stream that a planner reads.
ZL_Report readPlanningBytes(
        PreparedGPUChunk& prepared,
        const FrameReader& reader)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const std::vector<StoredPlanningBytes> found =
            findStoredPlanningBytes(*prepared.dctx->get(), prepared.chunkStart);
    if (found.empty()) {
        return ZL_returnSuccess();
    }
    size_t total = 0;
    for (const StoredPlanningBytes& stored : found) {
        for (const ByteRange range : { stored.prefix, stored.suffix }) {
            // Core points every stored stream into its chunk.
            ZL_ERR_IF(
                    range.offset > prepared.chunk.chunkSize
                            || range.size
                                    > prepared.chunk.chunkSize - range.offset,
                    logicError);
            total += range.size;
        }
    }
    // The spans below point into this buffer, so it must not grow later.
    prepared.planningBytesStorage_h.resize(total);
    prepared.streamPlanningBytes_h.assign(
            ZL_DCtx_getNumStreams(prepared.dctx->get()), {});
    size_t offset   = 0;
    const auto read = [&](ByteRange range,
                          poly::span<const std::byte>& bytes_h) {
        const poly::span<std::byte> dst_h{
            prepared.planningBytesStorage_h.data() + offset, range.size
        };
        offset += range.size;
        bytes_h = dst_h;
        return reader.read(
                dst_h,
                prepared.chunk.frameIdx,
                prepared.chunk.chunkOffset + range.offset);
    };
    for (const StoredPlanningBytes& stored : found) {
        StreamPlanningBytes& bytes =
                prepared.streamPlanningBytes_h.at(stored.slot);
        ZL_ERR_IF_ERR(read(stored.prefix, bytes.prefix_h));
        ZL_ERR_IF_ERR(read(stored.suffix, bytes.suffix_h));
    }
    return ZL_returnSuccess();
}

/**
 * The error for core's @c graph_invalid from the chunk that @p dctx last
 * prepared. Core returns that code for a custom transform that @p dctx does
 * not register, and also for a malformed graph of standard transforms. Only
 * the first can decode on a CPU that registers the transform, so the error is
 * @c temporaryLibraryLimitation if the graph names a custom transform, and
 * @c corruption otherwise. A graph with a custom transform that is also
 * malformed goes to the CPU as well, which rejects it.
 */
ZL_Report graphInvalidError(ZL_DCtx* dctx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(dctx);
    const DFH_Struct* const header = DCtx_getFrameHeader(dctx);
    for (size_t i = 0; i < VECTOR_SIZE(header->nodes); ++i) {
        ZL_ERR_IF(
                VECTOR_AT(header->nodes, i).trpid.trt == trt_custom,
                temporaryLibraryLimitation,
                "The GPU decoder has no custom transforms");
    }
    ZL_ERR(corruption, "The decode graph of this chunk is malformed");
}

/**
 * Checks the header size of @p chunk, a chunk of a frame from its jump table,
 * against @p decodedHeaderSize, the header size that core decodes from the
 * chunk's header. A header size that does not match gives
 * @c temporaryLibraryLimitation, so the CPU decoder, which ignores the table,
 * decides whether the frame is broken. A chunk of any other frame passes.
 */
ZL_Report checkJumpTableChunkHeaderSize(
        const ParsedFrame& frame,
        const GPUChunk& chunk,
        size_t decodedHeaderSize)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF(
            frame.fromJumpTable && decodedHeaderSize != chunk.chunkHeaderSize,
            temporaryLibraryLimitation,
            "The jump table gives a %zu-byte chunk header, and the header "
            "gives %zu bytes",
            chunk.chunkHeaderSize,
            decodedHeaderSize);
    return ZL_returnSuccess();
}

/**
 * The size of a chunk whose formal header has @p chunkHeaderSize bytes and
 * decodes to @p frameHeader: the formal header, the transform headers, the
 * stored streams, and 4 bytes for each checksum of the frame, which follow
 * the stored streams and which the device checks read there.
 *
 * @returns The size, or @c srcSize_tooSmall if the sum does not fit a size_t.
 */
ZL_Report expectedChunkSizeOf(
        size_t chunkHeaderSize,
        const DFH_Struct& frameHeader,
        const ZL_FrameInfo& frameInfo)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const size_t checksumBytes = 4
            * (size_t{ FrameInfo_hasCompressedChecksum(&frameInfo) != 0 }
               + size_t{ FrameInfo_hasContentChecksum(&frameInfo) != 0 });
    size_t size = chunkHeaderSize;
    ZL_ERR_IF(
            ZL_overflowAddST(size, frameHeader.totalTHSize, &size),
            srcSize_tooSmall);
    for (uint32_t s = 0; s < frameHeader.nbStoredStreams; ++s) {
        ZL_ERR_IF(
                ZL_overflowAddST(
                        size,
                        VECTOR_AT(frameHeader.storedStreamSizes, s),
                        &size),
                srcSize_tooSmall);
    }
    ZL_ERR_IF(ZL_overflowAddST(size, checksumBytes, &size), srcSize_tooSmall);
    return ZL_returnValue(size);
}

/**
 * Prepares @p prepared for planning after its context has decoded the chunk's
 * header: checks that the chunk's headers, stored streams, and checksums fill
 * the chunk exactly (see @c expectedChunkSizeOf), and reads the transform
 * headers and the planning bytes. Both the walked path and the directory path
 * call it, so they run the same checks.
 *
 * A chunk that is shorter than its parts gives @c srcSize_tooSmall, and a
 * longer one @c corruption. For a frame from its jump table, the chunk size
 * comes from the directory, its only source, so such a frame gives
 * @c temporaryLibraryLimitation, and the CPU decoder, which ignores the
 * trailer, decides whether the frame is broken. A sum that does not fit a
 * size_t gives @c srcSize_tooSmall on both paths.
 */
ZL_Report prepareTransformHeaders(
        const ZL_FrameInfo& frameInfo,
        const FrameReader& reader,
        const ParsedFrame& frame,
        PreparedGPUChunk& prepared)
{
    ZL_DCtx* const dctx = prepared.dctx->get();
    // The callers return these errors as Result<T>, which drops dynamic error
    // info, so a scope with dctx would only allocate that info in dctx.
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const GPUChunk& chunk               = prepared.chunk;
    const DFH_Struct* const frameHeader = DCtx_getFrameHeader(dctx);
    ZL_ERR_IF_NULL(frameHeader, logicError);
    ZL_TRY_LET_CONST(
            size_t,
            expectedChunkSize,
            expectedChunkSizeOf(
                    chunk.chunkHeaderSize, *frameHeader, frameInfo));
    if (chunk.chunkSize != expectedChunkSize) {
        ZL_ERR_IF(
                frame.fromJumpTable,
                temporaryLibraryLimitation,
                "The jump table gives a chunk of %zu bytes, and its parts fill "
                "%zu bytes",
                chunk.chunkSize,
                expectedChunkSize);
        ZL_ERR_IF_LT(chunk.chunkSize, expectedChunkSize, srcSize_tooSmall);
        ZL_ERR_IF_GT(chunk.chunkSize, expectedChunkSize, corruption);
    }
    // The read below fails for these bytes too, but only after the
    // allocation that a table can size up to the frame.
    ZL_ERR_IF(
            frame.fromJumpTable && frameHeader->totalTHSize != 0
                    && reader.find(chunk.frameIdx,
                                   chunk.chunkOffset + chunk.chunkHeaderSize,
                                   frameHeader->totalTHSize)
                               .empty(),
            temporaryLibraryLimitation,
            "No host range holds the transform headers of the chunk");
    prepared.transformHeaders_h.resize(frameHeader->totalTHSize);
    ZL_ERR_IF_ERR(reader.read(
            prepared.transformHeaders_h,
            chunk.frameIdx,
            chunk.chunkOffset + chunk.chunkHeaderSize));
    return readPlanningBytes(prepared, reader);
}

/// Clears the operation errors and the parameters of @p dctx, a context that
/// served an earlier chunk.
void resetForReuse(openzl::DCtx& dctx)
{
    ZL_OC_startOperation(
            ZL_GET_OPERATION_CONTEXT(dctx.get()), ZL_Operation_decompress);
    dctx.resetParameters();
}

/**
 * Prepares @p prepared for planning, in its lent context, which it resets,
 * or else in a new context. It reads @p frameInfo and writes only
 * @p prepared, so the chunks of a batch can be prepared at the same time.
 */
ZL_Report prepareChunk(
        const ZL_FrameInfo& frameInfo,
        poly::span<const std::byte> chunkHeader_h,
        const FrameReader& reader,
        const ParsedFrame& frame,
        PreparedGPUChunk& prepared)
{
    prepared.lentUnreached = false;
    if (prepared.dctx.has_value()) {
        resetForReuse(*prepared.dctx);
    } else {
        prepared.dctx.emplace();
    }
    ZL_DCtx* const dctx = prepared.dctx->get();
    // The callers return these errors as Result<T>, which drops dynamic error
    // info, so a scope with dctx would only allocate that info in dctx.
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const GPUChunk& chunk = prepared.chunk;

    ZL_ERR_IF_ERR(ZL_DCtx_setParameter(
            dctx, ZL_DParam_enableCodecFusion, ZL_TernaryParam_disable));
    ZL_ERR_IF_ERR(DCTX_initFromFrameInfo(dctx, &frameInfo));
    ZL_ERR_IF_ERR(reader.chunkStart(chunk, prepared.chunkStart));
    const ZL_Report fromHeader = DCTX_prepareFrameChunkFromHeader(
            dctx,
            chunkHeader_h.data(),
            chunkHeader_h.size(),
            prepared.chunkStart,
            chunk.chunkSize);
    if (ZL_isError(fromHeader)) {
        const ZL_ErrorCode code = ZL_errorCode(fromHeader);
        // The table chose the header bytes that core read, so the CPU decoder
        // decides whether the frame is broken.
        ZL_ERR_IF(
                frame.fromJumpTable && code != ZL_ErrorCode_allocation,
                temporaryLibraryLimitation,
                "Core rejects a chunk header that the jump table sizes: %s",
                ZL_ErrorCode_toString(code));
        if (code == ZL_ErrorCode_graph_invalid) {
            ZL_ERR_IF_ERR(graphInvalidError(dctx));
        }
        ZL_ERR_IF_ERR(coreChunkHeaderError(code));
        ZL_ERR_IF_ERR(fromHeader);
    }
    ZL_ERR_IF_ERR(checkJumpTableChunkHeaderSize(
            frame, chunk, ZL_validResult(fromHeader)));
    return prepareTransformHeaders(frameInfo, reader, frame, prepared);
}

/**
 * Checks that frame @p frameIdx, which comes from its jump table, has its
 * end-of-frame marker right before the table, as a walk of the whole frame
 * checks.
 */
ZL_Report checkEndOfFrameMarker(
        const FrameReader& reader,
        const ParsedFrame& frame,
        size_t frameIdx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    // checkBatch checked that the frame's header fits in it.
    ZL_ASSERT_GT(frame.frameSize, 0);
    std::byte marker{ 1 };
    ZL_ERR_IF_ERR(reader.read({ &marker, 1 }, frameIdx, frame.frameSize - 1));
    ZL_ERR_IF(
            marker != std::byte{ 0 },
            temporaryLibraryLimitation,
            "The byte before the jump table is no end-of-frame marker");
    return ZL_returnSuccess();
}

/**
 * Prepares @p chunks, the chunks of @p task, in order, with the contexts that
 * the pool lent them. It writes only @p chunks, so the tasks of a batch can
 * run at the same time.
 *
 * @param oneOutputPerFrame Whether the caller decodes only frames of one
 * output. A frame of more outputs then gets @c temporaryLibraryLimitation
 * before any of its chunks copies the frame info into a context, because
 * each copy grows with the outputs.
 */
ZL_Report prepareTask(
        const FrameReader& reader,
        const ParsedFrames& frames,
        const PlanningTask& task,
        bool oneOutputPerFrame,
        poly::span<PreparedGPUChunk> chunks)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const poly::span<const ParsedFrame> taskFrames =
            poly::span<const ParsedFrame>{ frames.frames }.subspan(
                    task.firstFrame, task.numFrames);
    Result<StagedHeaders> const stagedHeaders = readHeaders(
            reader,
            task.firstFrame,
            taskFrames,
            poly::span<const GPUChunk>{ frames.chunks }.subspan(
                    task.firstChunk, task.numChunks));
    if (stagedHeaders.isError()) {
        return stagedHeaders.report();
    }
    Result<std::vector<FrameInfoPtr>> const frameInfos = readFrameInfos(
            stagedHeaders.value(),
            taskFrames,
            task.firstFrame,
            reader,
            frames.headersDecoded);
    if (frameInfos.isError()) {
        return frameInfos.report();
    }
    // Check format version and checksum flags against the frame header; a
    // hand-built batch sets these fields itself.
    for (size_t i = 0; i < frameInfos.value().size(); ++i) {
        const ZL_FrameInfo* const info = frameInfos.value()[i].get();
        if (info == nullptr) {
            continue;
        }
        ZL_TRY_LET_CONST(
                size_t, formatVersion, ZL_FrameInfo_getFormatVersion(info));
        ZL_ERR_IF_LT(
                formatVersion, ZL_CHUNK_VERSION_MIN, formatVersion_unsupported);
        const ParsedFrame& frame = frames.frames.at(task.firstFrame + i);
        ZL_ERR_IF(
                frame.hasCompressedChecksum
                                != (FrameInfo_hasCompressedChecksum(info) != 0)
                        || frame.hasContentChecksum
                                != (FrameInfo_hasContentChecksum(info) != 0),
                parameter_invalid,
                "The checksum flags of a frame differ from its header");
    }
    for (size_t f = 0; f < taskFrames.size(); ++f) {
        if (taskFrames[f].fromJumpTable) {
            ZL_ERR_IF_ERR(checkEndOfFrameMarker(
                    reader, taskFrames[f], task.firstFrame + f));
        }
    }
    for (size_t f = 0; oneOutputPerFrame && f < taskFrames.size(); ++f) {
        const ZL_FrameInfo* const info = frameInfos.value()[f].get();
        if (info == nullptr) {
            continue;
        }
        ZL_TRY_LET_CONST(size_t, numOutputs, ZL_FrameInfo_getNumOutputs(info));
        ZL_ERR_IF_NE(
                numOutputs,
                1,
                temporaryLibraryLimitation,
                "GPU decoding supports frames with one output only");
    }
    for (size_t i = 0; i < chunks.size(); ++i) {
        // planningTasksOf puts every chunk in the task of its frame.
        const size_t f = chunks[i].chunk.frameIdx - task.firstFrame;
        ZL_ERR_IF_GE(f, taskFrames.size(), logicError);
        ZL_ERR_IF_ERR(prepareChunk(
                *frameInfos.value().at(f),
                stagedHeaders.value().chunkHeaders_h.at(i),
                reader,
                taskFrames[f],
                chunks[i]));
    }
    return ZL_returnSuccess();
}

/// One chunk to prepare for each entry of @c frames.chunks, without a context.
std::vector<PreparedGPUChunk> takeChunks(const ParsedFrames& frames)
{
    std::vector<PreparedGPUChunk> chunks;
    chunks.reserve(frames.chunks.size());
    for (const GPUChunk& chunk : frames.chunks) {
        chunks.push_back({ .chunk = chunk });
    }
    return chunks;
}

/**
 * Prepares the chunks of each of @p tasks in @p chunks, which @c takeChunks
 * gives, then calls @p planTask with the task index and its chunks in the
 * same executor task. The calling thread first lends the contexts of
 * @p pool, which is not thread-safe, to the chunks of @p tasks, so the tasks
 * share no state.
 *
 * @returns The result of each task, in task order.
 */
template <typename PlanTask>
std::vector<ZL_Report> prepareTasks(
        const FrameReader& reader,
        const ParsedFrames& frames,
        poly::span<const PlanningTask> tasks,
        bool oneOutputPerFrame,
        poly::span<PreparedGPUChunk> chunks,
        DCtxPool& pool,
        const Executor& executor,
        const PlanTask& planTask)
{
    std::vector<ZL_Report> reports(tasks.size(), ZL_returnSuccess());
    for (const PlanningTask& task : tasks) {
        pool.lend(chunks.subspan(task.firstChunk, task.numChunks));
    }
    auto run = [&](size_t t) {
        ZL_ASSERT_LT(t, tasks.size());
        const poly::span<PreparedGPUChunk> taskChunks =
                chunks.subspan(tasks[t].firstChunk, tasks[t].numChunks);
        reports[t] = prepareTask(
                reader, frames, tasks[t], oneOutputPerFrame, taskChunks);
        if (!ZL_isError(reports[t])) {
            reports[t] = planTask(t, taskChunks);
        }
    };
    executor.parallelFor(tasks.size(), run);
    return reports;
}

/**
 * Prepares the chunks of each of @p tasks, as @c prepareTasks does, with
 * contexts from @p pool.
 *
 * @returns One prepared chunk per entry of @c frames.chunks, or the error of
 * the first task that fails, after the contexts go back to @p pool.
 */
template <typename PlanTask>
Result<std::vector<PreparedGPUChunk>> prepareInTasks(
        const FrameReader& reader,
        const ParsedFrames& frames,
        poly::span<const PlanningTask> tasks,
        DCtxPool& pool,
        const Executor& executor,
        const PlanTask& planTask)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    std::vector<PreparedGPUChunk> chunks = takeChunks(frames);
    pool.beginLending();
    const std::vector<ZL_Report> reports = prepareTasks(
            reader, frames, tasks, false, chunks, pool, executor, planTask);
    for (const ZL_Report report : reports) {
        if (ZL_isError(report)) {
            pool.giveBack(chunks);
            ZL_ERR_IF_ERR(report);
        }
    }
    return chunks;
}

/**
 * The caller gives one buffer per frame, which receives the bytes of an output
 * but not its type. So GPU decoding supports only frames with one serial
 * output, and the caller decodes other frames on the CPU.
 */
ZL_Report requireOneSerialOutputPerFrame(const DecodePlan& plan)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    for (const PlannedFrame& frame : plan.frames) {
        // planDecode checked that every chunk of a frame has the frame's
        // outputs and output types.
        const size_t first = frame.chunks.begin;
        ZL_ERR_IF_NE(
                plan.numFinalOutputsOf(first),
                1,
                temporaryLibraryLimitation,
                "GPU decoding supports frames with one output only");
        ZL_ERR_IF_NE(
                plan.streams.at(plan.finalOutputOf(first, 0)).shape.type,
                ZL_Type_serial,
                temporaryLibraryLimitation,
                "GPU decoding supports serial outputs only");
    }
    return ZL_returnSuccess();
}

} // namespace

openzl::DCtx DCtxPool::take()
{
    if (dctxs_.empty()) {
        return openzl::DCtx{};
    }
    openzl::DCtx dctx = std::move(dctxs_.back());
    dctxs_.pop_back();
    resetForReuse(dctx);
    return dctx;
}

void DCtxPool::lend(poly::span<PreparedGPUChunk> chunks)
{
    for (PreparedGPUChunk& chunk : chunks) {
        if (dctxs_.empty()) {
            return;
        }
        if (!chunk.dctx.has_value()) {
            chunk.dctx.emplace(std::move(dctxs_.back()));
            dctxs_.pop_back();
            chunk.lentUnreached = true;
        }
    }
}

void DCtxPool::giveBack(poly::span<openzl::DCtx> dctxs)
{
    // push_back grows the vector geometrically, so many small returns stay
    // linear in the number of contexts.
    for (openzl::DCtx& dctx : dctxs) {
        dctxs_.push_back(std::move(dctx));
    }
}

void DCtxPool::giveBack(poly::span<PreparedGPUChunk> chunks)
{
    size_t unreached = 0;
    for (PreparedGPUChunk& chunk : chunks) {
        if (!chunk.dctx.has_value()) {
            continue;
        }
        if (chunk.lentUnreached) {
            ++unreached;
            continue;
        }
        dctxs_.push_back(std::move(*chunk.dctx));
        chunk.dctx.reset();
    }
    // The contexts that planning reached go back first, so a failed frame
    // whose loans the call replaced with new contexts does not grow the pool.
    for (PreparedGPUChunk& chunk : chunks) {
        if (unreached == 0) {
            break;
        }
        if (!chunk.dctx.has_value() || !chunk.lentUnreached) {
            continue;
        }
        --unreached;
        if (dctxs_.size() < lendingStart_) {
            dctxs_.push_back(std::move(*chunk.dctx));
        }
        chunk.dctx.reset();
        chunk.lentUnreached = false;
    }
}

ZL_Report PerCallDeviceMemoryProvider::acquire(
        const Stream& stream,
        size_t size,
        size_t alignment,
        std::byte*& block_d)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    void* allocated_d = nullptr;
    ZL_ERR_IF_ERR(stream.allocate(size, alignment, allocated_d));
    block_d = static_cast<std::byte*>(allocated_d);
    return ZL_returnSuccess();
}

void PerCallDeviceMemoryProvider::release(
        const Stream& stream,
        std::byte* block_d) noexcept
{
    if (block_d != nullptr) {
        stream.deallocate(block_d);
    }
}

Result<std::vector<PlanningTask>> planningTasksOf(const ParsedFrames& frames)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    std::vector<PlanningTask> tasks;
    size_t nextChunk = 0;
    for (size_t f = 0; f < frames.frames.size(); ++f) {
        const size_t firstChunk = nextChunk;
        while (nextChunk < frames.chunks.size()
               && frames.chunks[nextChunk].frameIdx == f) {
            ++nextChunk;
        }
        const size_t numChunks = nextChunk - firstChunk;
        // Frame 0 starts the first task; later frames without chunks stay in
        // the current task.
        if (tasks.empty()
            || (numChunks != 0 && tasks.back().numChunks != 0
                && tasks.back().numChunks + numChunks
                        > kChunksPerPlanningTask)) {
            tasks.push_back({ .firstFrame = f, .firstChunk = firstChunk });
        }
        ++tasks.back().numFrames;
        tasks.back().numChunks += numChunks;
    }
    ZL_ERR_IF_NE(
            nextChunk,
            frames.chunks.size(),
            parameter_invalid,
            "Chunks must come in increasing frame index and name a frame");
    return tasks;
}

Result<std::vector<PreparedGPUChunk>> prepareChunksForPlanning(
        const ParsedFrames& frames,
        DCtxPool& pool,
        const Executor& executor)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_ERR(checkBatch(frames));
    Result<std::vector<PlanningTask>> const tasks = planningTasksOf(frames);
    ZL_ERR_IF_ERR(tasks.report());
    return prepareInTasks(
            FrameReader{ frames },
            frames,
            tasks.value(),
            pool,
            executor,
            [](size_t, poly::span<PreparedGPUChunk>) {
                return ZL_returnSuccess();
            });
}

PreparedGpuChunkView viewOf(PreparedGPUChunk& chunk)
{
    return {
        .dctx                  = chunk.dctx->get(),
        .chunkStart            = chunk.chunkStart,
        .transformHeaders_h    = chunk.transformHeaders_h,
        .frameIndex            = chunk.chunk.frameIdx,
        .streamPlanningBytes_h = chunk.streamPlanningBytes_h,
    };
}

namespace {

/**
 * The plan for decompressing one @c ParsedFrames: one decode for each planning
 * task that plans. It holds no device address. Each decode points into the
 * staged transform headers of its task's chunks in @c chunks, which a move
 * keeps.
 */
struct DecompressPlan {
    std::vector<PreparedGPUChunk> chunks;
    std::vector<PlanningTask> tasks;
    /// One planned decode per planning task, in task order. Batch scratch is
    /// stored separately in @c merged rather than inside each decode's layout.
    std::vector<PlannedDecode> decodes;
    /// Merged kernel batches across @c decodes, one per (wave, kernel).
    MergedBatches merged;
    /// Empty when every frame plans. Otherwise one error code per input frame.
    std::vector<uint32_t> frameStatuses_h;
};

/**
 * Sets @p outputs to the buffer of each final output of @p decode, so that
 * frame i decodes into @c dsts_d[i].
 */
void outputsOf(
        const PlannedDecode& decode,
        poly::span<const poly::span<std::byte>> dsts_d,
        std::vector<poly::span<std::byte>>& outputs)
{
    // Every frame has one final output, so its first final output is its only
    // one.
    outputs.resize(decode.plan.numFinalOutputs());
    for (const PlannedFrame& frame : decode.plan.frames) {
        // Each planned frame names a frame of the batch, and dsts_d has one
        // buffer for each frame of the batch.
        ZL_ASSERT_LT(frame.frameIndex, dsts_d.size());
        ZL_ASSERT_LT(frame.firstFinalOutput, outputs.size());
        outputs[frame.firstFinalOutput] = dsts_d[frame.frameIndex];
    }
}

/**
 * Whether a chunk of @p chunks has a compressed checksum that does not match
 * its bytes, hashed on the host. A chunk whose bytes no single host range of
 * its frame holds is not checked.
 */
bool hasWrongCompressedChecksum(
        const ParsedFrames& frames,
        poly::span<const PreparedGPUChunk> chunks)
{
    const FrameReader reader{ frames };
    return std::any_of(
            chunks.begin(), chunks.end(), [&](const PreparedGPUChunk& c) {
                return compressedChecksumIsWrong(reader.find(
                        c.chunk.frameIdx,
                        c.chunk.chunkOffset,
                        c.chunk.chunkSize));
            });
}

/**
 * The error that rejects @p chunks, the chunks of one planning task, when the
 * planning of their decode fails with @p report at @p failedChunk (or
 * @c chunks.size() if no single chunk failed).
 *
 * The planners repeat checks of core's decoders, which core runs after it
 * checks a chunk's compressed checksum and before it parses later chunks. So if
 * the chunks belong to one broken frame and any chunk up through @p failedChunk
 * has a wrong compressed checksum, core reports @c compressedChecksumWrong, and
 * so does this function. Only this failure path hashes on the host. A chunk
 * that no single host range holds, such as a chunk of a frame from its jump
 * table, is not hashed: such a frame stays broken with the planner's code,
 * where core can report @c compressedChecksumWrong first. The chunks of
 * several frames keep @p report, because each of those frames then plans
 * alone.
 */
ZL_Report decodePlanningRejectionOf(
        const ParsedFrames& frames,
        const ChecksumChecks& checksums,
        poly::span<const PreparedGPUChunk> chunks,
        size_t failedChunk,
        ZL_Report report)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ASSERT(!chunks.empty());
    const size_t frame = chunks.front().chunk.frameIdx;
    ZL_ASSERT_LT(frame, frames.frames.size());
    const bool oneFrame = std::all_of(
            chunks.begin(), chunks.end(), [&](const PreparedGPUChunk& c) {
                return c.chunk.frameIdx == frame;
            });
    const size_t checkedCount =
            failedChunk < chunks.size() ? failedChunk + 1 : chunks.size();
    ZL_ERR_IF(
            oneFrame && checksums.compressed
                    && frames.frames[frame].hasCompressedChecksum
                    && isBrokenFrameCode(frameStatusOf(report))
                    && hasWrongCompressedChecksum(
                            frames, chunks.subspan(0, checkedCount)),
            compressedChecksumWrong,
            "A chunk of the frame fails its compressed checksum");
    return report;
}

/**
 * Plans the decode of @p chunks, the prepared chunks of one planning task,
 * with the checks of @p checksums that their frames in @p frames store, and
 * checks the buffer of each of its frames in @p dsts_d before any work uses
 * the buffer. With empty @p dsts_d, it checks no buffer.
 *
 * A failure of the decode planning returns as @c decodePlanningRejectionOf
 * describes. When planning succeeds, a buffer that is too small gives
 * @c dstCapacity_tooSmall also for a chunk with a wrong compressed checksum,
 * because core checks the buffers at the start of a frame, before any checksum.
 */
ZL_Report planTask(
        const DeviceKernelTable& kernels,
        const ParsedFrames& frames,
        const ChecksumChecks& checksums,
        poly::span<PreparedGPUChunk> chunks,
        poly::span<const poly::span<std::byte>> dsts_d,
        PlannedDecode& decode)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    std::vector<PreparedGpuChunkView> views;
    views.reserve(chunks.size());
    std::vector<ChunkChecksums> chunkChecksums;
    chunkChecksums.reserve(chunks.size());
    for (PreparedGPUChunk& chunk : chunks) {
        views.push_back(viewOf(chunk));
        ZL_ASSERT_LT(chunk.chunk.frameIdx, frames.frames.size());
        const ParsedFrame& frame = frames.frames[chunk.chunk.frameIdx];
        chunkChecksums.push_back(
                { .compressed =
                          checksums.compressed && frame.hasCompressedChecksum,
                  .content      = checksums.content && frame.hasContentChecksum,
                  .chunkSize    = chunk.chunk.chunkSize,
                  .afterContent = frame.hasCompressedChecksum ? 4u : 0u });
    }
    size_t failedChunk = views.size();
    Result<PlannedDecode> planned =
            planDecodeExecution(kernels, views, chunkChecksums, &failedChunk);
    if (planned.isError()) {
        return decodePlanningRejectionOf(
                frames, checksums, chunks, failedChunk, planned.report());
    }
    ZL_ERR_IF_ERR(requireOneSerialOutputPerFrame(planned.value().plan));
    // A plan without buffers checks them before its launch.
    if (!dsts_d.empty()) {
        std::vector<poly::span<std::byte>> outputs;
        outputsOf(planned.value(), dsts_d, outputs);
        ZL_ERR_IF_ERR(checkOutputBuffers(planned.value().layout, outputs));
    }
    decode = std::move(planned).value();
    return ZL_returnSuccess();
}

/// One planning task for each frame of @p task that has chunks.
std::vector<PlanningTask> framesAlone(
        const ParsedFrames& frames,
        const PlanningTask& task)
{
    std::vector<PlanningTask> alone;
    size_t c = task.firstChunk;
    for (size_t f = task.firstFrame; f < task.firstFrame + task.numFrames;
         ++f) {
        const size_t first = c;
        while (c < task.firstChunk + task.numChunks
               && frames.chunks.at(c).frameIdx == f) {
            ++c;
        }
        if (c != first) {
            alone.push_back(
                    { .firstFrame = f,
                      .numFrames  = 1,
                      .firstChunk = first,
                      .numChunks  = c - first });
        }
    }
    return alone;
}

/// Sorts @p tasks by their first frame, and @p decodes, the decode of each
/// task, with them.
void sortByFirstFrame(
        std::vector<PlanningTask>& tasks,
        std::vector<PlannedDecode>& decodes)
{
    ZL_ASSERT_EQ(tasks.size(), decodes.size());
    std::vector<size_t> order(tasks.size());
    for (size_t i = 0; i < order.size(); ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return tasks[a].firstFrame < tasks[b].firstFrame;
    });
    std::vector<PlanningTask> sortedTasks;
    std::vector<PlannedDecode> sortedDecodes;
    sortedTasks.reserve(order.size());
    sortedDecodes.reserve(order.size());
    for (const size_t i : order) {
        sortedTasks.push_back(tasks[i]);
        sortedDecodes.push_back(std::move(decodes[i]));
    }
    tasks   = std::move(sortedTasks);
    decodes = std::move(sortedDecodes);
}

/**
 * Rejects each frame of @p task that parsing did not reject, with the code of
 * @p report.
 */
void rejectFrames(
        const PlanningTask& task,
        ZL_Report report,
        size_t numFrames,
        std::vector<uint32_t>& frameStatuses_h)
{
    if (frameStatuses_h.empty()) {
        frameStatuses_h.resize(numFrames);
    }
    // planningTasksOf gives each task frames of the batch, and the caller
    // holds one status per frame.
    ZL_ASSERT_LE(task.firstFrame + task.numFrames, frameStatuses_h.size());
    for (size_t f = task.firstFrame; f < task.firstFrame + task.numFrames;
         ++f) {
        uint32_t& status = frameStatuses_h[f];
        if (status == 0) {
            status = frameStatusOf(report);
        }
    }
}

/**
 * Plans the decompression of @p frames with @p kernels, from host memory only.
 * The planning tasks run at the same time when @p executor is parallel.
 *
 * If a planning task fails with an error that @c isFrameError accepts, each
 * of its frames plans alone in one more round of @p executor, so the other
 * frames of the task still decode. A frame that fails alone is rejected with
 * its own error. Any other error of a task, or an error of the merge, fails
 * the call. A call without a failed task pays nothing extra.
 *
 * @param dsts_d The buffer of each frame, which @c planTask checks, or empty
 * for a plan that checks the buffers before its launch.
 * @param checksums The checksums that the decodes check, as @c planTask adds
 * them.
 */
Result<DecompressPlan> planDecompress(
        const DeviceKernelTable& kernels,
        const ParsedFrames& frames,
        poly::span<const poly::span<std::byte>> dsts_d,
        DCtxPool& pool,
        const Executor& executor,
        const ChecksumChecks& checksums)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_ERR(checkBatch(frames));
    ZL_ERR_IF(
            frames.frames.empty(),
            parameter_invalid,
            "No frames to decompress");
    Result<std::vector<PlanningTask>> allTasks = planningTasksOf(frames);
    ZL_ERR_IF_ERR(allTasks.report());
    // A frame of status 0 must be planned, so it needs a chunk to decode.
    std::vector<bool> hasChunk(frames.frames.size(), false);
    for (const GPUChunk& chunk : frames.chunks) {
        // checkBatch gives each chunk a frame of the batch.
        ZL_ERR_IF_GE(chunk.frameIdx, hasChunk.size(), logicError);
        hasChunk[chunk.frameIdx] = true;
    }
    DecompressPlan plan;
    for (size_t f = 0; f < frames.frames.size(); ++f) {
        const uint32_t status = frames.frames[f].status;
        if (status == 0) {
            ZL_ERR_IF(
                    !hasChunk[f],
                    parameter_invalid,
                    "A frame that parsing did not reject has no chunks");
            continue;
        }
        if (plan.frameStatuses_h.empty()) {
            plan.frameStatuses_h.resize(frames.frames.size());
        }
        plan.frameStatuses_h[f] = status;
    }
    // A task of frames that parsing rejected has no chunks to plan.
    std::vector<PlanningTask> tasks;
    for (const PlanningTask& task : allTasks.value()) {
        if (task.numChunks != 0) {
            tasks.push_back(task);
        }
    }
    plan.chunks = takeChunks(frames);
    pool.beginLending();
    std::vector<PlannedDecode> taskDecodes(tasks.size());
    const std::vector<ZL_Report> reports = prepareTasks(
            FrameReader{ frames },
            frames,
            tasks,
            true,
            plan.chunks,
            pool,
            executor,
            [&](size_t t, poly::span<PreparedGPUChunk> taskChunks) {
                return planTask(
                        kernels,
                        frames,
                        checksums,
                        taskChunks,
                        dsts_d,
                        taskDecodes[t]);
            });
    std::vector<PlanningTask> alone;
    for (size_t t = 0; t < tasks.size(); ++t) {
        if (!ZL_isError(reports[t])) {
            plan.tasks.push_back(tasks[t]);
            plan.decodes.push_back(std::move(taskDecodes[t]));
            continue;
        }
        if (!isFrameError(reports[t])) {
            pool.giveBack(plan.chunks);
            ZL_ERR_IF_ERR(reports[t]);
        }
        const std::vector<PlanningTask> ofTask = framesAlone(frames, tasks[t]);
        if (ofTask.size() == 1) {
            // The task's only frame with chunks failed alone already.
            rejectFrames(
                    tasks[t],
                    reports[t],
                    frames.frames.size(),
                    plan.frameStatuses_h);
            continue;
        }
        alone.insert(alone.end(), ofTask.begin(), ofTask.end());
    }
    if (!alone.empty()) {
        // A failed task can leave its chunks prepared in part. Each chunk of
        // a frame that plans alone starts again without a context and without
        // staged bytes.
        for (const PlanningTask& task : alone) {
            const poly::span<PreparedGPUChunk> taskChunks =
                    poly::span<PreparedGPUChunk>{ plan.chunks }.subspan(
                            task.firstChunk, task.numChunks);
            pool.giveBack(taskChunks);
            for (PreparedGPUChunk& chunk : taskChunks) {
                chunk = { .chunk = chunk.chunk };
            }
        }
        std::vector<PlannedDecode> aloneDecodes(alone.size());
        const std::vector<ZL_Report> aloneReports = prepareTasks(
                FrameReader{ frames },
                frames,
                alone,
                true,
                plan.chunks,
                pool,
                executor,
                [&](size_t t, poly::span<PreparedGPUChunk> taskChunks) {
                    return planTask(
                            kernels,
                            frames,
                            checksums,
                            taskChunks,
                            dsts_d,
                            aloneDecodes[t]);
                });
        for (size_t t = 0; t < alone.size(); ++t) {
            if (!ZL_isError(aloneReports[t])) {
                plan.tasks.push_back(alone[t]);
                plan.decodes.push_back(std::move(aloneDecodes[t]));
                continue;
            }
            if (!isFrameError(aloneReports[t])) {
                pool.giveBack(plan.chunks);
                ZL_ERR_IF_ERR(aloneReports[t]);
            }
            rejectFrames(
                    alone[t],
                    aloneReports[t],
                    frames.frames.size(),
                    plan.frameStatuses_h);
        }
        sortByFirstFrame(plan.tasks, plan.decodes);
    }
    if (plan.decodes.empty()) {
        return plan;
    }
    std::vector<const PlannedDecode*> decodes;
    decodes.reserve(plan.decodes.size());
    for (const PlannedDecode& decode : plan.decodes) {
        decodes.push_back(&decode);
    }
    Result<MergedBatches> merged = mergeDecodeShards(decodes);
    if (merged.isError()) {
        pool.giveBack(plan.chunks);
        ZL_ERR_IF_ERR(merged.report());
    }
    plan.merged = std::move(merged).value();
    return plan;
}

/**
 * Gives the contexts of @p plan back to @p pool, then frees the host memory of
 * each planning task in its own task of @p executor. Nothing may read the plan
 * after this call.
 */
void releasePlan(DecompressPlan& plan, DCtxPool& pool, const Executor& executor)
{
    // The pool is not thread-safe, so the calling thread gives back every
    // context.
    pool.giveBack(plan.chunks);
    auto release = [&](size_t t) {
        (void)std::exchange(plan.decodes[t], {});
        const PlanningTask& task = plan.tasks[t];
        for (size_t c = task.firstChunk; c < task.firstChunk + task.numChunks;
             ++c) {
            PreparedGPUChunk& chunk = plan.chunks[c];
            (void)std::exchange(chunk.transformHeaders_h, {});
            (void)std::exchange(chunk.planningBytesStorage_h, {});
            (void)std::exchange(chunk.streamPlanningBytes_h, {});
        }
    };
    executor.parallelFor(plan.tasks.size(), release);
}

/**
 * The bytes of device memory that the frames of @p frames without a device
 * copy take back to back, each with its trailer. A frame with a nonzero entry
 * in @p frameStatuses_h takes none.
 *
 * @returns The size, or @c parameter_invalid if such a frame has no host copy
 * of the whole frame, or @c srcSize_tooLarge if the size does not fit in
 * @c size_t.
 */
ZL_Report uploadSizeOf(
        const ParsedFrames& frames,
        poly::span<const uint32_t> frameStatuses_h)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    // An empty array means that every frame planned.
    ZL_ERR_IF(
            !frameStatuses_h.empty()
                    && frameStatuses_h.size() != frames.frames.size(),
            logicError);
    size_t totalSize = 0;
    for (size_t f = 0; f < frames.frames.size(); ++f) {
        const ParsedFrame& frame = frames.frames[f];
        if (frame.src_d != nullptr
            || (!frameStatuses_h.empty() && frameStatuses_h[f] != 0)) {
            continue;
        }
        ZL_ERR_IF(
                frame.ranges_h.size() != 1 || frame.ranges_h[0].offset != 0
                        || frame.ranges_h[0].bytes_h.size() != frame.frameSize,
                parameter_invalid,
                "A frame without a device copy needs a host copy of the whole "
                "frame");
        size_t uploadSize = 0;
        ZL_ERR_IF(
                ZL_overflowAddST(
                        frame.frameSize, frame.trailerSize, &uploadSize)
                        || ZL_overflowAddST(totalSize, uploadSize, &totalSize),
                srcSize_tooLarge);
    }
    return ZL_returnValue(totalSize);
}

/**
 * Gives each frame of @p frames a device address: its device copy, or its
 * upload. The frames without a device copy go back to back to @p upload_d,
 * each with its trailer, which @p upload_d holds in
 * @c uploadSizeOf(frames, frameStatuses_h) bytes, on @p stream. A rejected
 * frame gets no upload, and its address is its device copy or null. It returns
 * without waiting for the copies.
 */
ZL_Report placeFramesOnDevice(
        const Stream& stream,
        const ParsedFrames& frames,
        poly::span<const uint32_t> frameStatuses_h,
        std::byte* upload_d,
        std::vector<const std::byte*>& frames_d)
{
    // The stream and the parsed frames carry no operation context.
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    // An empty array means that every frame planned.
    ZL_ERR_IF(
            !frameStatuses_h.empty()
                    && frameStatuses_h.size() != frames.frames.size(),
            logicError);
    std::vector<HostToDeviceCopy> frameCopies;
    std::vector<HostToDeviceCopy> sharedCopies;
    frames_d.reserve(frames.frames.size());
    for (size_t f = 0; f < frames.frames.size(); ++f) {
        const ParsedFrame& frame = frames.frames[f];
        if (frame.src_d != nullptr
            || (!frameStatuses_h.empty() && frameStatuses_h[f] != 0)) {
            frames_d.push_back(frame.src_d);
            continue;
        }
        // uploadSizeOf checked that the frame's one host range is all of it.
        ZL_ERR_IF_NE(
                frame.ranges_h.size(),
                1,
                logicError,
                "A frame to upload has no single host range");
        // The trailer follows the frame in the caller's host copy.
        const poly::span<const std::byte> frame_h{
            frame.ranges_h[0].bytes_h.data(),
            frame.frameSize + frame.trailerSize
        };
        frameCopies.push_back({ .dst_d = upload_d, .src_h = frame_h });
        frames_d.push_back(upload_d);
        upload_d += frame_h.size();
        // The uploads are back to back on the device, so frames that are back
        // to back in host memory share one copy.
        if (!sharedCopies.empty()) {
            HostToDeviceCopy& last = sharedCopies.back();
            if (last.src_h.data() + last.src_h.size() == frame_h.data()) {
                last.src_h = { last.src_h.data(),
                               last.src_h.size() + frame_h.size() };
                continue;
            }
        }
        sharedCopies.push_back(frameCopies.back());
    }
    // CUDA rejects one copy from a host range that is partly pinned and partly
    // pageable. So after any failure of a shared copy, each frame takes its
    // own copy, and the error of that attempt is the result.
    if (sharedCopies.size() < frameCopies.size()
        && !ZL_isError(stream.copyHostToDevice(sharedCopies))) {
        return ZL_returnSuccess();
    }
    return stream.copyHostToDevice(frameCopies);
}

/**
 * Calls @c DeviceMemoryProvider::release when it goes out of scope, so every
 * return after @c DeviceMemoryProvider::acquire releases the block.
 */
class ReleaseOnExit {
   public:
    ReleaseOnExit(
            DeviceMemoryProvider& provider,
            const Stream& stream,
            std::byte* block_d) noexcept
            : provider_{ provider }, stream_{ stream }, block_d_{ block_d }
    {
    }
    ReleaseOnExit(const ReleaseOnExit&)            = delete;
    ReleaseOnExit& operator=(const ReleaseOnExit&) = delete;
    ReleaseOnExit(ReleaseOnExit&&)                 = delete;
    ReleaseOnExit& operator=(ReleaseOnExit&&)      = delete;
    ~ReleaseOnExit()
    {
        provider_.release(stream_, block_d_);
    }

   private:
    DeviceMemoryProvider& provider_;
    const Stream& stream_;
    std::byte* block_d_;
};

/**
 * Lays out the workspace of each task of @p plan back to back in one block,
 * each at its own alignment.
 *
 * @param workspaces Receives the range of each task's workspace in the block.
 * @param alignment Receives the largest alignment of a workspace.
 * @returns The end of the last workspace, or @c integerOverflow if it does
 * not fit in @c size_t.
 */
ZL_Report layOutWorkspaces(
        const DecompressPlan& plan,
        std::vector<ByteRange>& workspaces,
        size_t& alignment)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    workspaces.clear();
    workspaces.reserve(plan.decodes.size());
    alignment  = 1;
    size_t end = 0;
    for (const PlannedDecode& decode : plan.decodes) {
        const size_t taskAlignment = workspaceAlignmentOf(decode.layout);
        ZL_TRY_LET_CONST(size_t, size, workspaceSizeOf(decode.layout));
        ZL_TRY_LET_CONST(
                size_t, offset, placeAligned(size, taskAlignment, end));
        workspaces.push_back({ .offset = offset, .size = size });
        alignment = std::max(alignment, taskAlignment);
    }
    return ZL_returnValue(end);
}

/// Per-task device chunk addresses and output spans backing a @c DecodeLaunch.
struct TaskBuffers {
    std::vector<const void*> chunks_d;
    std::vector<poly::span<std::byte>> outputs;
};

/**
 * Populates @p buffers with the device chunk addresses and output buffers of
 * task @p t so that frame @c i decodes into @c dsts_d[i].
 *
 * @param frames_d Device address of each frame in the call.
 * @returns Success, or @c logicError if a chunk names a frame index outside
 * @p frames_d.
 */
ZL_Report buffersOfTask(
        const DecompressPlan& plan,
        size_t t,
        poly::span<const std::byte* const> frames_d,
        poly::span<const poly::span<std::byte>> dsts_d,
        TaskBuffers& buffers)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const PlanningTask& task    = plan.tasks.at(t);
    const PlannedDecode& decode = plan.decodes.at(t);
    buffers.chunks_d.reserve(task.numChunks);
    for (size_t c = task.firstChunk; c < task.firstChunk + task.numChunks;
         ++c) {
        const GPUChunk& chunk = plan.chunks.at(c).chunk;
        // Planning rejects a chunk of a frame that does not exist.
        ZL_ERR_IF_GE(chunk.frameIdx, frames_d.size(), logicError);
        buffers.chunks_d.push_back(
                frames_d[chunk.frameIdx] + chunk.chunkOffset);
    }
    outputsOf(decode, dsts_d, buffers.outputs);
    return ZL_returnSuccess();
}

/**
 * Uploads any host-resident frames to device memory, then binds and launches
 * all planning tasks in @p plan as merged kernel batches so frame @c i decodes
 * into @c dsts_d[i].
 *
 * Each task binds and describes its shards in parallel on @p executor. Task
 * workspaces, merged batch scratch, frame uploads, and the report state of
 * the call's kernels share a single block from @p deviceMemory, placed in that
 * order.
 *
 * @param dstSizes Receives each frame's decompressed byte size on success (0
 * for a rejected frame), or is empty if the caller does not need per-frame
 * sizes.
 * @param failure The failure word and the frame status array of the call,
 * which every launch gets.
 * @param enqueued Set before the first operation that the call submits to
 * @p stream. An error before then leaves the device and the caller's buffers
 * untouched. A submission that fails counts, because the runtime can queue
 * the first operations of a step before another one fails.
 */
ZL_Report launchDecompress(
        const Stream& stream,
        const ParsedFrames& frames,
        const DecompressPlan& plan,
        poly::span<const poly::span<std::byte>> dsts_d,
        poly::span<size_t> dstSizes,
        FailureOutputs failure,
        DeviceMemoryProvider& deviceMemory,
        const Executor& executor,
        bool& enqueued)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ASSERT_NULL(failure.reports_d);
    std::vector<ByteRange> workspaces;
    size_t alignment = 1;
    ZL_TRY_LET_CONST(
            size_t,
            workspacesEnd,
            layOutWorkspaces(plan, workspaces, alignment));
    const ScratchSize& scratch = plan.merged.scratch;
    alignment                  = std::max(alignment, scratch.alignment);
    ZL_TRY_LET_CONST(
            size_t, uploadSize, uploadSizeOf(frames, plan.frameStatuses_h));
    size_t blockSize = workspacesEnd;
    ZL_TRY_LET_CONST(
            size_t,
            scratchOffset,
            placeAligned(scratch.bytes, scratch.alignment, blockSize));
    ZL_TRY_LET_CONST(
            size_t, uploadOffset, placeAligned(uploadSize, 1, blockSize));
    // Only a kernel reports, so a call without batches keeps no report state.
    const size_t reportsBytes = plan.merged.batches.empty()
            ? 0
            : reportsWordsOf(frames.frames.size()) * sizeof(uint64_t);
    size_t reportsOffset      = 0;
    if (reportsBytes != 0) {
        alignment = std::max(alignment, alignof(uint64_t));
        ZL_TRY_SET(
                size_t,
                reportsOffset,
                placeAligned(reportsBytes, alignof(uint64_t), blockSize));
    }
    std::byte* block_d = nullptr;
    std::optional<ReleaseOnExit> releaseBlock;
    if (blockSize != 0) {
        ZL_ERR_IF_ERR(
                deviceMemory.acquire(stream, blockSize, alignment, block_d));
        releaseBlock.emplace(deviceMemory, stream, block_d);
    }
    auto blockSlice = [&](size_t offset, size_t size) -> poly::span<std::byte> {
        return block_d == nullptr || size == 0
                ? poly::span<std::byte>{}
                : poly::span<std::byte>{ block_d + offset, size };
    };
    if (reportsBytes != 0) {
        failure.reports_d = reinterpret_cast<uint64_t*>(
                blockSlice(reportsOffset, reportsBytes).data());
    }
    enqueued = true;
    ZL_ERR_IF_ERR(stream.initializeDecodeStatuses(
            failure,
            plan.frameStatuses_h,
            frames.frames.size(),
            planningFailureOf(plan.frameStatuses_h)));
    std::vector<const std::byte*> frames_d;
    ZL_ERR_IF_ERR(placeFramesOnDevice(
            stream,
            frames,
            plan.frameStatuses_h,
            block_d == nullptr ? nullptr : block_d + uploadOffset,
            frames_d));
    std::vector<TaskBuffers> taskBuffers(plan.tasks.size());
    std::vector<DecodeLaunch> launches;
    launches.reserve(plan.tasks.size());
    for (size_t t = 0; t < plan.tasks.size(); ++t) {
        ZL_ERR_IF_ERR(buffersOfTask(plan, t, frames_d, dsts_d, taskBuffers[t]));
        launches.push_back(
                { .decode      = &plan.decodes[t],
                  .chunks_d    = taskBuffers[t].chunks_d,
                  .outputs     = taskBuffers[t].outputs,
                  .workspace_d = blockSlice(
                          workspaces[t].offset, workspaces[t].size) });
    }
    const ZL_Report report = launchDecodes(
            stream,
            plan.merged,
            launches,
            blockSlice(scratchOffset, scratch.bytes),
            failure,
            executor);
    ZL_ERR_IF_ERR(report);
    ZL_ERR_IF_ERR(stream.finishDecodeStatuses(failure, frames.frames.size()));
    if (!dstSizes.empty()) {
        std::fill(dstSizes.begin(), dstSizes.end(), size_t{ 0 });
        for (const PlannedDecode& decode : plan.decodes) {
            for (const PlannedFrame& frame : decode.plan.frames) {
                dstSizes[frame.frameIndex] =
                        decode.outputSizes.at(frame.firstFinalOutput);
            }
        }
    }
    return report;
}

/**
 * Launches @p plan, as @c decompressChunks describes, and fills the host
 * status array of @p status. The caller releases the plan.
 *
 * @param enqueued Set before the first operation that the call submits (see
 * @c launchDecompress).
 * @returns The number of frames that planning accepted, or an error of the
 * whole call.
 */
ZL_Report launchPlan(
        const Stream& stream,
        const ParsedFrames& frames,
        const DecompressPlan& plan,
        poly::span<const poly::span<std::byte>> dsts_d,
        poly::span<size_t> dstSizes,
        const ZL_GPU_DecodeStatus& status,
        DeviceMemoryProvider& deviceMemory,
        const Executor& executor,
        bool& enqueued)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const size_t numFrames       = frames.frames.size();
    const FailureOutputs failure = failureOutputsOf(status);
    ZL_Report launched           = ZL_returnValue(0);
    if (plan.decodes.empty()) {
        std::fill(dstSizes.begin(), dstSizes.end(), size_t{ 0 });
        enqueued = true;
        launched = stream.initializeDecodeStatuses(
                failure,
                plan.frameStatuses_h,
                numFrames,
                planningFailureOf(plan.frameStatuses_h));
    } else {
        launched = launchDecompress(
                stream,
                frames,
                plan,
                dsts_d,
                dstSizes,
                failure,
                deviceMemory,
                executor,
                enqueued);
    }
    ZL_ERR_IF_ERR(launched);
    size_t numPlanned = 0;
    for (const PlannedDecode& decode : plan.decodes) {
        numPlanned += decode.plan.frames.size();
    }
    writeCpuFallback(status, plan.frameStatuses_h, numFrames);
    return ZL_returnValue(numPlanned);
}

} // namespace

ZL_Report decompressChunks(
        const Stream& stream,
        poly::span<const poly::span<std::byte>> dsts_d,
        poly::span<size_t> dstSizes,
        const ZL_GPU_DecodeStatus& status,
        const ParsedFrames& frames,
        DCtxPool& pool,
        DeviceMemoryProvider& deviceMemory,
        const Executor& executor,
        const ChecksumChecks& checksums)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const size_t numFrames = frames.frames.size();
    ZL_ERR_IF_ERR(checkFailureOutputs(failureOutputsOf(status), numFrames));
    ZL_ERR_IF_NE(
            dsts_d.size(),
            numFrames,
            parameter_invalid,
            "decompressChunks: one output buffer per frame");
    ZL_ERR_IF(
            !dstSizes.empty() && dstSizes.size() != numFrames,
            parameter_invalid,
            "decompressChunks: one output size per frame");
    // An upload can still read its host copy after this function returns, so
    // planning must reject a corrupt frame before any upload starts.
    Result<DecompressPlan> plan = planDecompress(
            stream.device().kernelTable(),
            frames,
            dsts_d,
            pool,
            executor,
            checksums);
    ZL_ERR_IF_ERR(plan.report());
    bool enqueued            = false;
    const ZL_Report launched = launchPlan(
            stream,
            frames,
            plan.value(),
            dsts_d,
            dstSizes,
            status,
            deviceMemory,
            executor,
            enqueued);
    // The launched decodes read no host state of the plan.
    releasePlan(plan.value(), pool, executor);
    return launched;
}

namespace {

/**
 * Appends to @p parsedChunks the chunks of a frame whose header ends at
 * @p frameHeaderSize, up to the first error. It parses each chunk with
 * @p dctx, which can have parsed other frames.
 */
ZL_Report parseChunks(
        openzl::DCtx& dctx,
        const ZL_FrameInfo* frameInfo,
        poly::span<const std::byte> src_h,
        size_t frameHeaderSize,
        size_t frameIdx,
        std::vector<GPUChunk>& parsedChunks)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    // The GPU decoder checks no checksum on the host. The check belongs on
    // the device bytes that the kernels read.
    ZL_ERR_IF_ERR(ZL_DCtx_setParameter(
            dctx.get(),
            ZL_DParam_checkCompressedChecksum,
            ZL_TernaryParam_disable));
    ZL_ERR_IF_ERR(DCTX_initFromFrameInfo(dctx.get(), frameInfo));

    // look for first chunk after frame header ends
    size_t chunkOffset = frameHeaderSize;
    while (true) {
        ZL_ERR_IF_GE(chunkOffset, src_h.size(), srcSize_tooSmall);

        // end of frame
        if (src_h[chunkOffset] == std::byte{ 0 }) {
            ++chunkOffset;
            break;
        }

        const ZL_RESULT_OF(DCTX_FrameChunkInfo) prepared =
                DCTX_prepareFrameChunk(
                        dctx.get(), src_h.data(), src_h.size(), chunkOffset);
        if (ZL_RES_isError(prepared)) {
            if (ZL_RES_code(prepared) == ZL_ErrorCode_graph_invalid) {
                ZL_ERR_IF_ERR(graphInvalidError(dctx.get()));
            }
            ZL_ERR_IF_ERR(coreChunkHeaderError(ZL_RES_code(prepared)));
        }
        ZL_TRY_LET_CONST(DCTX_FrameChunkInfo, chunkInfo, prepared);
        ZL_ERR_IF_EQ(chunkInfo.chunkSize, 0, corruption);
        ZL_ERR_IF_GT(
                chunkInfo.chunkSize,
                src_h.size() - chunkOffset,
                srcSize_tooSmall);

        parsedChunks.push_back(
                {
                        .frameIdx        = frameIdx,
                        .chunkOffset     = chunkOffset,
                        .chunkSize       = chunkInfo.chunkSize,
                        .chunkHeaderSize = chunkInfo.chunkHeaderSize,
                });
        chunkOffset += chunkInfo.chunkSize;
    }
    ZL_ERR_IF_NE(chunkOffset, src_h.size(), srcSize_tooLarge);
    return ZL_returnSuccess();
}

/**
 * Returns the chunks of a frame whose header ends at @p frameHeaderSize, as
 * @c parseChunks parses them. Core checks the compressed checksum of a chunk
 * before it parses the next chunk. So if @p checkCompressed and the frame
 * fails after some chunks parsed, a wrong compressed checksum of one of those
 * chunks is the error of the frame.
 */
Result<std::vector<GPUChunk>> parseChunkDirectory(
        openzl::DCtx& dctx,
        const ZL_FrameInfo* frameInfo,
        poly::span<const std::byte> src_h,
        size_t frameHeaderSize,
        size_t frameIdx,
        bool checkCompressed)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    std::vector<GPUChunk> parsedChunks;
    const ZL_Report report = parseChunks(
            dctx, frameInfo, src_h, frameHeaderSize, frameIdx, parsedChunks);
    ZL_ERR_IF(
            ZL_isError(report) && isFrameError(report) && checkCompressed
                    && std::any_of(
                            parsedChunks.begin(),
                            parsedChunks.end(),
                            [&](const GPUChunk& chunk) {
                                return compressedChecksumIsWrong(src_h.subspan(
                                        chunk.chunkOffset, chunk.chunkSize));
                            }),
            compressedChecksumWrong,
            "A chunk of the frame fails its compressed checksum");
    ZL_ERR_IF_ERR(report);
    return parsedChunks;
}

/**
 * The error of a frame without chunks. The compressor writes at least one
 * chunk, even for an empty input, but core decodes such a frame into typed
 * buffers when every output that its header declares is empty. The GPU
 * decoder plans no frame without chunks, so such a frame needs the CPU (@c
 * temporaryLibraryLimitation). Core rejects a frame that declares a nonempty
 * output, so such a frame is corrupt (@c corruption). Core's header parser
 * already rejects an output without a size (see coreFrameHeaderError()).
 */
ZL_Report frameWithoutChunksError(const ZL_FrameInfo* frameInfo)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_TRY_LET_CONST(size_t, numOutputs, ZL_FrameInfo_getNumOutputs(frameInfo));
    for (size_t i = 0; i < numOutputs; ++i) {
        const ZL_Report size =
                ZL_FrameInfo_getDecompressedSize(frameInfo, (int)i);
        ZL_ERR_IF(
                !ZL_isError(size) && ZL_validResult(size) != 0,
                corruption,
                "A frame without chunks declares a nonempty output");
    }
    ZL_ERR(temporaryLibraryLimitation,
           "The GPU decoder plans no frame without chunks");
}

/**
 * Parses one frame from its host bytes @p src_h with @p dctx into @p frame
 * and @p chunks, with its device copy @p src_d, which can be null. The chunks
 * name the frame as frame @p frameIdx.
 */
ZL_Report parseFrame(
        openzl::DCtx& dctx,
        const std::byte* src_d,
        poly::span<const std::byte> src_h,
        size_t frameIdx,
        const ChecksumChecks& checksums,
        ParsedFrame& frame,
        std::vector<GPUChunk>& chunks)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_TRY_LET_CONST(
            size_t,
            frameHeaderSize,
            coreFrameHeaderError(ZL_getHeaderSize(src_h.data(), src_h.size())));

    FrameInfoPtr const frameInfo{
        ZL_FrameInfo_create(src_h.data(), src_h.size()),
        ZL_FrameInfo_free,
    };
    // ZL_getHeaderSize decodes the whole frame header, checksum included, so
    // a null result here is a failed allocation and not a corrupt header.
    ZL_ERR_IF_NULL(frameInfo.get(), allocation);
    ZL_TRY_LET_CONST(
            size_t,
            formatVersion,
            ZL_FrameInfo_getFormatVersion(frameInfo.get()));
    ZL_ERR_IF_LT(
            formatVersion, ZL_CHUNK_VERSION_MIN, formatVersion_unsupported);

    Result<std::vector<GPUChunk>> parsed = parseChunkDirectory(
            dctx,
            frameInfo.get(),
            src_h,
            frameHeaderSize,
            frameIdx,
            checksums.compressed
                    && FrameInfo_hasCompressedChecksum(frameInfo.get()) != 0);
    ZL_ERR_IF_ERR(parsed.report());
    if (parsed.value().empty()) {
        ZL_ERR_IF_ERR(frameWithoutChunksError(frameInfo.get()));
    }

    frame  = { .frameHeaderSize = frameHeaderSize,
               .frameSize       = src_h.size(),
               .src_d           = src_d,
               .ranges_h        = { { .offset = 0, .bytes_h = src_h } },
               .hasCompressedChecksum =
                       FrameInfo_hasCompressedChecksum(frameInfo.get()) != 0,
               .hasContentChecksum =
                       FrameInfo_hasContentChecksum(frameInfo.get()) != 0 };
    chunks = std::move(parsed).value();
    return ZL_returnValue(src_h.size());
}

/// The error of a frame whose source ends with the trailer magic, but whose
/// trailer is not removable. The CPU decoder decides whether the frame is
/// broken.
ZL_Report notRemovableError()
{
    // The source has no context yet.
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR(temporaryLibraryLimitation,
           "The source ends with the trailer magic, but its trailer is not "
           "removable");
}

/// Frames for one parse task, so that a task does enough work to cover the
/// cost of handing it out.
constexpr size_t kFramesPerParseTask = 64;

} // namespace

Result<ParsedFrames> parseHostFrame(poly::span<const std::byte> frame_h)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ParsedFrames parsed;
    openzl::DCtx dctx;
    parsed.frames.emplace_back();
    ZL_ERR_IF_ERR(parseFrame(
            dctx,
            nullptr,
            frame_h,
            0,
            ChecksumChecks{},
            parsed.frames.back(),
            parsed.chunks));
    parsed.headersDecoded = true;
    return parsed;
}

ZL_Report parseFrames(
        const Stream& stream,
        poly::span<const ZL_GPU_Frame> frames,
        ParsedFrames& parsed)
{
    DCtxPool pool;
    return parseFrames(stream, frames, parsed, pool);
}

namespace {

/**
 * The code that sends a frame with only a device copy that does not come from
 * its jump table to the CPU decoder, as @c ZL_GPU_Frame describes.
 */
uint32_t rejectionWithoutTable(FetchOutcome outcome)
{
    return outcome == FetchOutcome::Unsupported
            ? ZL_ErrorCode_formatVersion_unsupported
            : ZL_ErrorCode_temporaryLibraryLimitation;
}

} // namespace

ZL_Report parseFrames(
        const Stream& stream,
        poly::span<const ZL_GPU_Frame> frames,
        ParsedFrames& parsed,
        DCtxPool& pool,
        const Executor& executor,
        const ChecksumChecks& checksums)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF(frames.empty(), parameter_invalid, "No frames to decompress");
    std::vector<size_t> deviceOnly;
    for (size_t f = 0; f < frames.size(); ++f) {
        const ZL_GPU_Frame& frame = frames[f];
        ZL_ERR_IF(
                frame.src_d == nullptr && frame.src_h == nullptr,
                parameter_invalid,
                "A frame has neither a device copy nor a host copy");
        // The decoder finds a jump table from the end of a frame.
        for (const void* const src : { frame.src_d, frame.src_h }) {
            ZL_ERR_IF(
                    reinterpret_cast<uintptr_t>(src)
                            > UINTPTR_MAX - frame.srcSize,
                    parameter_invalid,
                    "A frame runs past the end of the address space");
        }
        if (frame.src_h == nullptr) {
            deviceOnly.push_back(f);
        }
    }
    // A frame with only a device copy plans from its jump table. A device
    // that cannot gather leaves each such frame with no table. Only a batch
    // with such a frame asks the device, and an error of the device fails the
    // call.
    std::vector<FetchedFrame> fetched(frames.size());
    size_t canGather = 0;
    if (!deviceOnly.empty()) {
        ZL_TRY_SET(size_t, canGather, stream.canGatherJumpTables());
    }
    if (canGather != 0) {
        std::vector<poly::span<const std::byte>> srcs_d;
        srcs_d.reserve(deviceOnly.size());
        for (const size_t f : deviceOnly) {
            srcs_d.emplace_back(
                    static_cast<const std::byte*>(frames[f].src_d),
                    frames[f].srcSize);
        }
        FetchCounts counts;
        Result<std::vector<FetchedFrame>> result =
                fetchJumpTables(stream, srcs_d, pool, executor, counts);
        ZL_ERR_IF_ERR(result.report());
        ZL_ERR_IF_NE(result.value().size(), deviceOnly.size(), logicError);
        for (size_t i = 0; i < deviceOnly.size(); ++i) {
            fetched[deviceOnly[i]] = std::move(result.value()[i]);
        }
    }
    // The host bytes of each frame with a host copy, without the trailer that
    // the frame can end with (see jump_table::findJumpTable). A frame whose
    // trailer is not removable goes to the CPU decoder.
    std::vector<poly::span<const std::byte>> frames_h(frames.size());
    std::vector<ZL_Report> reports(frames.size(), ZL_returnSuccess());
    for (size_t f = 0; f < frames.size(); ++f) {
        if (frames[f].src_h == nullptr) {
            continue;
        }
        const auto* const src_h =
                static_cast<const std::byte*>(frames[f].src_h);
        const jump_table::TrailerLocation location = jump_table::findJumpTable(
                reinterpret_cast<const uint8_t*>(src_h), frames[f].srcSize);
        if (location.status == jump_table::TrailerStatus::NotRemovable) {
            reports[f] = notRemovableError();
        }
        frames_h[f] = { src_h, location.frameSize };
    }

    // One core context for each parse task, and none if no frame needs a
    // walk. The pool is not thread-safe, so the calling thread takes every
    // context.
    bool anyToWalk = false;
    for (size_t f = 0; f < frames.size(); ++f) {
        anyToWalk = anyToWalk
                || (frames[f].src_h != nullptr && !ZL_isError(reports[f]));
    }
    const size_t numTasks = !anyToWalk ? 0
            : executor.isParallel()
            ? (frames.size() + kFramesPerParseTask - 1) / kFramesPerParseTask
            : 1;
    std::vector<openzl::DCtx> dctxs;
    dctxs.reserve(numTasks);
    for (size_t t = 0; t < numTasks; ++t) {
        dctxs.push_back(pool.take());
    }
    const size_t firstIdx = parsed.frames.size();
    parsed.headersDecoded = firstIdx == 0 || parsed.headersDecoded;
    std::vector<ParsedFrame> newFrames(frames.size());
    std::vector<std::vector<GPUChunk>> newChunks(frames.size());
    auto parse = [&](size_t begin, size_t end) {
        openzl::DCtx& dctx = dctxs[begin / kFramesPerParseTask];
        for (size_t f = begin; f < end; ++f) {
            if (frames[f].src_h == nullptr || ZL_isError(reports[f])) {
                continue;
            }
            reports[f] = parseFrame(
                    dctx,
                    static_cast<const std::byte*>(frames[f].src_d),
                    frames_h[f],
                    firstIdx + f,
                    checksums,
                    newFrames[f],
                    newChunks[f]);
            if (ZL_isError(reports[f])) {
                // The next frame of the task must not see the errors of a
                // frame that failed.
                ZL_OC_startOperation(
                        ZL_GET_OPERATION_CONTEXT(dctx.get()),
                        ZL_Operation_decompress);
            }
        }
    };
    if (anyToWalk) {
        executor.parallelForBlocks(frames.size(), kFramesPerParseTask, parse);
    }
    pool.giveBack(dctxs);
    for (size_t f = 0; f < frames.size(); ++f) {
        if (!ZL_isError(reports[f])) {
            // A frame with only a device copy gets its entry below.
            if (frames[f].src_h != nullptr) {
                newFrames[f].trailerSize =
                        frames[f].srcSize - frames_h[f].size();
            }
            continue;
        }
        if (!isFrameError(reports[f])) {
            ZL_ERR_IF_ERR(reports[f]);
        }
        newFrames[f] = {
            .frameHeaderSize = 0,
            .frameSize       = frames[f].srcSize,
            .src_d           = static_cast<const std::byte*>(frames[f].src_d),
            .ranges_h        = {},
            .status          = frameStatusOf(reports[f]),
        };
        newChunks[f].clear();
    }
    for (const size_t f : deviceOnly) {
        if (fetched[f].outcome != FetchOutcome::Gathered) {
            newFrames[f] = {
                .frameHeaderSize = 0,
                .frameSize       = frames[f].srcSize,
                .src_d    = static_cast<const std::byte*>(frames[f].src_d),
                .ranges_h = {},
                .status   = rejectionWithoutTable(fetched[f].outcome),
            };
        }
    }
    size_t totalNewChunks = 0;
    for (const std::vector<GPUChunk>& chunks : newChunks) {
        totalNewChunks += chunks.size();
    }
    parsed.frames.reserve(parsed.frames.size() + frames.size());
    parsed.chunks.reserve(parsed.chunks.size() + totalNewChunks);
    // The frames go in in order, so each frame gets the index that its chunks
    // name.
    for (size_t f = 0; f < frames.size(); ++f) {
        if (fetched[f].outcome == FetchOutcome::Gathered) {
            ZL_ERR_IF_ERR(appendFetchedFrame(
                    static_cast<const std::byte*>(frames[f].src_d),
                    std::move(fetched[f]),
                    parsed));
            continue;
        }
        parsed.frames.push_back(std::move(newFrames[f]));
        parsed.chunks.insert(
                parsed.chunks.end(), newChunks[f].begin(), newChunks[f].end());
    }
    return ZL_returnSuccess();
}

DeviceMemoryProvider& DCtx::deviceMemory()
{
    if (memory_ == nullptr) {
        return perCallMemory_;
    }
    return *memory_;
}

namespace {

/// Sets @p applied to @p params with core's defaults for the parameters that
/// the caller left at 0, as core's @c ZL_DCtx applies them to a decompression.
ZL_Report applyParams(const GDParams& params, GDParams& applied)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    GDParams_copy(&applied, &params);
    GDParams_applyDefaults(&applied, &GDParams_default);
    ZL_ERR_IF_ERR(GDParams_finalize(&applied));
    return ZL_returnSuccess();
}

/// The checksums that a decompression with @p applied verifies.
ChecksumChecks checksumChecksOf(const GDParams& applied)
{
    return {
        .compressed = GDParams_getParameter(
                              &applied, ZL_DParam_checkCompressedChecksum)
                == ZL_TernaryParam_enable,
        .content =
                GDParams_getParameter(&applied, ZL_DParam_checkContentChecksum)
                == ZL_TernaryParam_enable,
    };
}

/// Marks a prepare or decode call active on a @c DCtx so synchronous callbacks
/// cannot reentrantly switch the device or start a nested call.
class ActiveCallGuard {
   public:
    explicit ActiveCallGuard(bool& active) noexcept : active_{ active }
    {
        ZL_ASSERT(!active_);
        active_ = true;
    }
    ActiveCallGuard(const ActiveCallGuard&)            = delete;
    ActiveCallGuard& operator=(const ActiveCallGuard&) = delete;
    ActiveCallGuard(ActiveCallGuard&&)                 = delete;
    ActiveCallGuard& operator=(ActiveCallGuard&&)      = delete;
    ~ActiveCallGuard()
    {
        active_ = false;
    }

   private:
    bool& active_;
};

} // namespace

ZL_Report DCtx::decompress(
        poly::span<const poly::span<std::byte>> dsts_d,
        poly::span<size_t> dstSizes,
        const ZL_GPU_DecodeStatus& status,
        poly::span<const ZL_GPU_Frame> frames,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF(
            activeCall_,
            parameter_invalid,
            "Cannot start a decode while another call is active on this "
            "context");
    const ActiveCallGuard activeCall{ activeCall_ };
    ZL_ERR_IF_NULL(device_, parameter_invalid, "The GPU DCtx has no device");
    ZL_ERR_IF(frames.empty(), parameter_invalid, "A call needs a frame");
    ZL_ERR_IF_ERR(checkFailureOutputs(failureOutputsOf(status), frames.size()));
    ZL_ERR_IF_NE(
            dsts_d.size(),
            frames.size(),
            parameter_invalid,
            "One output buffer per frame");
    ZL_ERR_IF(
            !dstSizes.empty() && dstSizes.size() != frames.size(),
            parameter_invalid,
            "One output size per frame");
    const Result<Stream> bound = device_->bindStream(stream);
    ZL_ERR_IF_ERR(bound.report());
    const Stream& gpuStream = bound.value();
    GDParams applied{};
    ZL_ERR_IF_ERR(applyParams(params_, applied));
    const ChecksumChecks checks = checksumChecksOf(applied);
    ParsedFrames parsed;
    ZL_ERR_IF_ERR(parseFrames(
            gpuStream, frames, parsed, dctxPool_, executor_, checks));
    const ZL_Report result = decompressChunks(
            gpuStream,
            dsts_d,
            dstSizes,
            status,
            parsed,
            dctxPool_,
            deviceMemory(),
            executor_,
            checks);
    if (!ZL_isError(result)
        && GDParams_getParameter(&applied, ZL_DParam_stickyParameters) == 0) {
        resetParameters();
    }
    return result;
}

namespace {

std::optional<ZL_DParam> toCoreDParam(DParam param) noexcept
{
    switch (static_cast<int>(param)) {
        case ZL_DParam_stickyParameters:
            return ZL_DParam_stickyParameters;
        case ZL_DParam_checkCompressedChecksum:
            return ZL_DParam_checkCompressedChecksum;
        case ZL_DParam_checkContentChecksum:
            return ZL_DParam_checkContentChecksum;
        case ZL_DParam_enableCodecFusion:
            return ZL_DParam_enableCodecFusion;
        default:
            return std::nullopt;
    }
}

} // namespace

ZL_Report DCtx::setParameter(DParam param, int value)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const std::optional<ZL_DParam> coreParam = toCoreDParam(param);
    ZL_ERR_IF(!coreParam.has_value(), compressionParameter_invalid);
    return GDParams_setParameter(&params_, *coreParam, value);
}

int DCtx::getParameter(DParam param) const
{
    const std::optional<ZL_DParam> coreParam = toCoreDParam(param);
    if (!coreParam.has_value()) {
        return 0;
    }
    return GDParams_getParameter(&params_, *coreParam);
}

void DCtx::resetParameters() noexcept
{
    params_ = GDParams{};
}

/// A batch of frames that @c DCtx::prepareFrames parsed and planned.
struct PreparedFrames {
    const Device* device = nullptr;
    /// Collision-free execution context active when @c prepareFrames ran, if
    /// reported by the device's platform.
    std::optional<ExecutionContextId> executionContext;
    /// Points into the caller's frames, which must stay valid until the decode
    /// completes.
    ParsedFrames parsed;
    /// Planned without buffers: @c DCtx::decompressPrepared checks them.
    DecompressPlan plan;
    /// The checksums that the decode verifies, from the parameters when
    /// @c DCtx::prepareFrames ran.
    ChecksumChecks checks;
};

namespace {

/**
 * Takes the prepared plan of a context for one call of
 * @c DCtx::decompressPrepared, and puts it back when it goes out of scope,
 * unless the call submitted work with it. A call that submitted work uses up
 * the plan, also if a later step fails or throws.
 */
class PlanKeeper {
   public:
    PlanKeeper(std::unique_ptr<PreparedFrames>& slot, const bool& enqueued)
            : slot_{ slot }, plan_{ std::move(slot) }, enqueued_{ enqueued }
    {
    }
    PlanKeeper(const PlanKeeper&)            = delete;
    PlanKeeper& operator=(const PlanKeeper&) = delete;
    PlanKeeper(PlanKeeper&&)                 = delete;
    PlanKeeper& operator=(PlanKeeper&&)      = delete;
    ~PlanKeeper()
    {
        if (!enqueued_) {
            slot_ = std::move(plan_);
        }
    }

    PreparedFrames* operator->() const noexcept
    {
        return plan_.get();
    }

   private:
    std::unique_ptr<PreparedFrames>& slot_;
    std::unique_ptr<PreparedFrames> plan_;
    const bool& enqueued_;
};

} // namespace

DCtx::DCtx()                           = default;
DCtx::DCtx(DCtx&&) noexcept            = default;
DCtx& DCtx::operator=(DCtx&&) noexcept = default;
DCtx::~DCtx()                          = default;

ZL_Report DCtx::refDevice(Device* device)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if ((prepared_ != nullptr || activeCall_) && device != device_) {
        ZL_ERR(parameter_invalid,
               "Cannot change the device while frames are prepared or a decode "
               "call is active");
    }
    device_ = device;
    return ZL_returnSuccess();
}

void DCtx::dropPrepared()
{
    // The context forgets the plan first, so a throw from releasePlan leaves
    // no half-released plan behind.
    const std::unique_ptr<PreparedFrames> prepared = std::move(prepared_);
    if (prepared != nullptr) {
        releasePlan(prepared->plan, dctxPool_, executor_);
    }
}

ZL_Report DCtx::prepareFrames(
        poly::span<size_t> decompressedSizes,
        poly::span<uint32_t> frameStatuses_h,
        poly::span<const ZL_GPU_Frame> frames,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF(
            activeCall_,
            parameter_invalid,
            "Cannot prepare frames while another call is active on this "
            "context");
    const ActiveCallGuard activeCall{ activeCall_ };
    dropPrepared();
    ZL_ERR_IF_NULL(device_, parameter_invalid, "The GPU DCtx has no device");
    ZL_ERR_IF(frames.empty(), parameter_invalid, "A call needs a frame");
    ZL_ERR_IF_GT(frames.size(), UINT32_MAX, parameter_invalid);
    ZL_ERR_IF(
            !decompressedSizes.empty()
                    && decompressedSizes.size() != frames.size(),
            parameter_invalid,
            "One decompressed size per frame");
    ZL_ERR_IF(
            !frameStatuses_h.empty() && frameStatuses_h.size() != frames.size(),
            parameter_invalid,
            "One status per frame");
    const Result<Stream> bound = device_->bindStream(stream);
    ZL_ERR_IF_ERR(bound.report());
    const Stream& gpuStream = bound.value();

    GDParams applied{};
    ZL_ERR_IF_ERR(applyParams(params_, applied));
    auto prepared              = std::make_unique<PreparedFrames>();
    prepared->device           = device_;
    prepared->executionContext = gpuStream.executionContext();
    prepared->checks           = checksumChecksOf(applied);
    ZL_ERR_IF_ERR(parseFrames(
            gpuStream,
            frames,
            prepared->parsed,
            dctxPool_,
            executor_,
            prepared->checks));
    Result<DecompressPlan> plan = planDecompress(
            gpuStream.device().kernelTable(),
            prepared->parsed,
            {},
            dctxPool_,
            executor_,
            prepared->checks);
    ZL_ERR_IF_ERR(plan.report());
    prepared->plan = std::move(plan).value();
    // The launch reads no core context, so the contexts go back to the pool,
    // and a new plan for buffers that are too small takes them again.
    dctxPool_.giveBack(prepared->plan.chunks);
    const DecompressPlan& planned = prepared->plan;
    std::fill(decompressedSizes.begin(), decompressedSizes.end(), size_t{ 0 });
    size_t numPlanned = 0;
    for (const PlannedDecode& decode : planned.decodes) {
        numPlanned += decode.plan.frames.size();
        if (decompressedSizes.empty()) {
            continue;
        }
        // Every frame has one final output, so its first final output is its
        // only one.
        for (const PlannedFrame& frame : decode.plan.frames) {
            decompressedSizes[frame.frameIndex] =
                    decode.outputSizes.at(frame.firstFinalOutput);
        }
    }
    for (size_t f = 0; f < frameStatuses_h.size(); ++f) {
        frameStatuses_h[f] = planned.frameStatuses_h.empty()
                ? 0
                : planned.frameStatuses_h[f];
    }
    prepared_ = std::move(prepared);
    return ZL_returnValue(numPlanned);
}

ZL_Report DCtx::decompressPrepared(
        poly::span<const poly::span<std::byte>> dsts_d,
        poly::span<size_t> dstSizes,
        const ZL_GPU_DecodeStatus& status,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF(
            activeCall_,
            parameter_invalid,
            "Cannot finish prepared frames while another call is active on "
            "this context");
    // Declared before PlanKeeper so activeCall_ stays true until after
    // PlanKeeper restores prepared_ on any pre-submit error or throw.
    const ActiveCallGuard activeCall{ activeCall_ };
    ZL_ERR_IF(
            prepared_ == nullptr, parameter_invalid, "No frames are prepared");
    ZL_ERR_IF(
            prepared_->device != device_,
            parameter_invalid,
            "The frames were prepared for another device");
    const size_t numFrames = prepared_->parsed.frames.size();
    ZL_ERR_IF_NE(
            dsts_d.size(),
            numFrames,
            parameter_invalid,
            "One output buffer per prepared frame");
    ZL_ERR_IF(
            !dstSizes.empty() && dstSizes.size() != numFrames,
            parameter_invalid,
            "One output size per prepared frame");
    ZL_ERR_IF_ERR(checkFailureOutputs(failureOutputsOf(status), numFrames));
    const Result<Stream> bound = device_->bindStream(stream);
    ZL_ERR_IF_ERR(bound.report());
    const Stream& gpuStream = bound.value();
    ZL_ERR_IF(
            prepared_->executionContext != gpuStream.executionContext(),
            parameter_invalid,
            "The stream belongs to another execution context than "
            "prepareFrames");
    // As in DCtx::decompress, the sticky setting of this call decides the
    // reset after a decode.
    GDParams applied{};
    ZL_ERR_IF_ERR(applyParams(params_, applied));
    // An error before the launch keeps the plan, so the caller can retry with
    // other buffers. A buffer that is too small for its frame rejects the
    // frame, which needs a new plan of the frames that shared its planning
    // task.
    bool buffersFit = true;
    for (const PlannedDecode& decode : prepared_->plan.decodes) {
        std::vector<poly::span<std::byte>> outputs;
        outputsOf(decode, dsts_d, outputs);
        const ZL_Report checked = checkOutputBuffers(decode.layout, outputs);
        if (ZL_isError(checked)) {
            if (!isFrameError(checked)) {
                ZL_ERR_IF_ERR(checked);
            }
            buffersFit = false;
        }
    }

    // An error or a throw before the first submission keeps the prepared plan
    // and drops a replacement, so a retry with other buffers starts again
    // from the plan of prepareFrames.
    bool enqueued = false;
    const PlanKeeper prepared{ prepared_, enqueued };
    std::optional<DecompressPlan> replacement;
    if (!buffersFit) {
        Result<DecompressPlan> plan = planDecompress(
                gpuStream.device().kernelTable(),
                prepared->parsed,
                dsts_d,
                dctxPool_,
                executor_,
                prepared->checks);
        ZL_ERR_IF_ERR(plan.report());
        replacement = std::move(plan).value();
    }
    const ZL_Report launched = launchPlan(
            gpuStream,
            prepared->parsed,
            replacement.has_value() ? *replacement : prepared->plan,
            dsts_d,
            dstSizes,
            status,
            deviceMemory(),
            executor_,
            enqueued);
    if (replacement.has_value()) {
        releasePlan(*replacement, dctxPool_, executor_);
    }
    if (ZL_isError(launched) && !enqueued) {
        return launched;
    }
    releasePlan(prepared->plan, dctxPool_, executor_);
    if (!ZL_isError(launched)
        && GDParams_getParameter(&applied, ZL_DParam_stickyParameters) == 0) {
        resetParameters();
    }
    return launched;
}

namespace {

/// A @c DeviceMemoryProvider that calls the functions of a C caller, and owns
/// the opaque pointer of their description.
class CallbackDeviceMemoryProvider final : public DeviceMemoryProvider {
   public:
    explicit CallbackDeviceMemoryProvider(
            const ZL_GPU_MemoryProviderDesc& desc) noexcept
            : desc_{ desc }
    {
    }
    CallbackDeviceMemoryProvider(const CallbackDeviceMemoryProvider&) = delete;
    CallbackDeviceMemoryProvider& operator=(
            const CallbackDeviceMemoryProvider&)                 = delete;
    CallbackDeviceMemoryProvider(CallbackDeviceMemoryProvider&&) = delete;
    CallbackDeviceMemoryProvider& operator=(CallbackDeviceMemoryProvider&&) =
            delete;

    ~CallbackDeviceMemoryProvider() override
    {
        ZL_OpaquePtr_free(desc_.opaque);
    }

    ZL_Report acquire(
            const Stream& stream,
            size_t size,
            size_t alignment,
            std::byte*& block_d) override
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        ZL_ERR_IF(
                alignment == 0 || (alignment & (alignment - 1)) != 0,
                parameter_invalid,
                "The alignment %zu is not a power of two",
                alignment);
        if (size == 0) {
            block_d = nullptr;
            return ZL_returnSuccess();
        }
        void* const allocated_d = desc_.allocate(
                desc_.opaque.ptr,
                ZL_GPU_MemoryKind_device,
                size,
                alignment,
                stream.native());
        ZL_ERR_IF_NULL(
                allocated_d,
                allocation,
                "The caller's memory provider returned no memory");
        if ((reinterpret_cast<uintptr_t>(allocated_d) & (alignment - 1)) != 0) {
            desc_.release(
                    desc_.opaque.ptr,
                    ZL_GPU_MemoryKind_device,
                    allocated_d,
                    stream.native());
            ZL_ERR(allocation,
                   "The caller's memory provider returned an address that is "
                   "not aligned to %zu",
                   alignment);
        }
        block_d = static_cast<std::byte*>(allocated_d);
        return ZL_returnSuccess();
    }

    void release(const Stream& stream, std::byte* block_d) noexcept override
    {
        if (block_d != nullptr) {
            desc_.release(
                    desc_.opaque.ptr,
                    ZL_GPU_MemoryKind_device,
                    block_d,
                    stream.native());
        }
    }

   private:
    ZL_GPU_MemoryProviderDesc desc_;
};

} // namespace

} // namespace openzl::gpu

extern "C" void ZL_GPU_Device_free(ZL_GPU_Device* device)
{
    delete device;
}

extern "C" ZL_GPU_MemoryProvider* ZL_GPU_MemoryProvider_create(
        const ZL_GPU_MemoryProviderDesc* desc)
{
    if (desc == nullptr) {
        return nullptr;
    }
    if (desc->allocate == nullptr || desc->release == nullptr) {
        ZL_OpaquePtr_free(desc->opaque);
        return nullptr;
    }
    std::unique_ptr<openzl::gpu::DeviceMemoryProvider> provider{ new (
            std::nothrow) openzl::gpu::CallbackDeviceMemoryProvider{ *desc } };
    if (provider == nullptr) {
        ZL_OpaquePtr_free(desc->opaque);
        return nullptr;
    }
    return new (std::nothrow) ZL_GPU_MemoryProvider_s{ std::move(provider) };
}

extern "C" ZL_GPU_MemoryProvider* ZL_GPU_MemoryProvider_createPerCall(void)
{
    std::unique_ptr<openzl::gpu::DeviceMemoryProvider> provider{ new (
            std::nothrow) openzl::gpu::PerCallDeviceMemoryProvider{} };
    if (provider == nullptr) {
        return nullptr;
    }
    return new (std::nothrow) ZL_GPU_MemoryProvider_s{ std::move(provider) };
}

extern "C" void ZL_GPU_MemoryProvider_free(ZL_GPU_MemoryProvider* provider)
{
    delete provider;
}

extern "C" ZL_GPU_DCtx* ZL_GPU_DCtx_create(void)
{
    return new (std::nothrow) ZL_GPU_DCtx_s{};
}

extern "C" void ZL_GPU_DCtx_free(ZL_GPU_DCtx* dctx)
{
    delete dctx;
}

extern "C" ZL_Report ZL_GPU_DCtx_refDevice(
        ZL_GPU_DCtx* dctx,
        ZL_GPU_Device* device)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_NULL(dctx, parameter_invalid, "The GPU DCtx is NULL");
    return dctx->dctx.refDevice(
            device == nullptr ? nullptr : device->device.get());
}

extern "C" void ZL_GPU_DCtx_refExecutor(
        ZL_GPU_DCtx* dctx,
        const ZL_GPU_Executor* executor)
{
    dctx->dctx.refExecutor(executor);
}

extern "C" void ZL_GPU_DCtx_refMemoryProvider(
        ZL_GPU_DCtx* dctx,
        ZL_GPU_MemoryProvider* memory)
{
    dctx->dctx.refMemoryProvider(
            memory == nullptr ? nullptr : memory->provider.get());
}

extern "C" ZL_Report
ZL_GPU_DCtx_setParameter(ZL_GPU_DCtx* dctx, ZL_DParam param, int value)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_NULL(dctx, parameter_invalid);
    return dctx->dctx.setParameter(static_cast<openzl::DParam>(param), value);
}

extern "C" int ZL_GPU_DCtx_getParameter(
        const ZL_GPU_DCtx* dctx,
        ZL_DParam param)
{
    return dctx == nullptr
            ? 0
            : dctx->dctx.getParameter(static_cast<openzl::DParam>(param));
}

extern "C" ZL_Report ZL_GPU_DCtx_resetParameters(ZL_GPU_DCtx* dctx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_NULL(dctx, parameter_invalid);
    dctx->dctx.resetParameters();
    return ZL_returnSuccess();
}

extern "C" ZL_Report ZL_GPU_DCtx_decompress(
        ZL_GPU_DCtx* dctx,
        void* const* dsts_d,
        const size_t* dstCapacities,
        size_t* dstSizes,
        const ZL_GPU_Frame* frames,
        size_t numFrames,
        const ZL_GPU_DecodeStatus* status,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (numFrames == 0 || numFrames > UINT32_MAX || dctx == nullptr
        || dsts_d == nullptr || dstCapacities == nullptr || status == nullptr
        || frames == nullptr) {
        ZL_ERR(parameter_invalid);
    }
    try {
        std::vector<openzl::poly::span<std::byte>> dstSpans_d(numFrames);
        for (size_t f = 0; f < numFrames; ++f) {
            dstSpans_d[f] = { static_cast<std::byte*>(dsts_d[f]),
                              dstCapacities[f] };
        }
        return dctx->dctx.decompress(
                dstSpans_d,
                dstSizes == nullptr
                        ? openzl::poly::span<size_t>{}
                        : openzl::poly::span<size_t>{ dstSizes, numFrames },
                *status,
                { frames, numFrames },
                stream);
    } catch (const std::bad_alloc&) {
        ZL_ERR(allocation, "GPU decompression allocation failed");
    } catch (const openzl::Exception&) {
        // The C++ layers throw openzl::Exception only for a failed allocation,
        // such as a context that core cannot create.
        ZL_ERR(allocation, "GPU decompression could not create a context");
    } catch (...) {
        ZL_ERR(logicError, "GPU decompression failed with an exception");
    }
}

extern "C" ZL_Report ZL_GPU_DCtx_prepareFrames(
        ZL_GPU_DCtx* dctx,
        size_t* decompressedSizes,
        uint32_t* frameStatuses_h,
        const ZL_GPU_Frame* frames,
        size_t numFrames,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_NULL(dctx, parameter_invalid);
    try {
        if (numFrames == 0 || numFrames > UINT32_MAX || frames == nullptr) {
            // prepareFrames drops the old plan before it rejects the batch.
            (void)dctx->dctx.prepareFrames({}, {}, {}, stream);
            ZL_ERR(parameter_invalid);
        }
        return dctx->dctx.prepareFrames(
                decompressedSizes == nullptr
                        ? openzl::poly::span<size_t>{}
                        : openzl::poly::span<size_t>{ decompressedSizes,
                                                      numFrames },
                frameStatuses_h == nullptr
                        ? openzl::poly::span<uint32_t>{}
                        : openzl::poly::span<uint32_t>{ frameStatuses_h,
                                                        numFrames },
                { frames, numFrames },
                stream);
    } catch (const std::bad_alloc&) {
        ZL_ERR(allocation, "GPU decompression allocation failed");
    } catch (const openzl::Exception&) {
        // The C++ layers throw openzl::Exception only for a failed allocation,
        // such as a context that core cannot create.
        ZL_ERR(allocation, "GPU decompression could not create a context");
    } catch (...) {
        ZL_ERR(logicError, "GPU decompression failed with an exception");
    }
}

extern "C" ZL_Report ZL_GPU_DCtx_decompressPrepared(
        ZL_GPU_DCtx* dctx,
        void* const* dsts_d,
        const size_t* dstCapacities,
        size_t* dstSizes,
        size_t numFrames,
        const ZL_GPU_DecodeStatus* status,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (numFrames == 0 || numFrames > UINT32_MAX || dctx == nullptr
        || dsts_d == nullptr || dstCapacities == nullptr || status == nullptr) {
        ZL_ERR(parameter_invalid);
    }
    try {
        std::vector<openzl::poly::span<std::byte>> dstSpans_d(numFrames);
        for (size_t f = 0; f < numFrames; ++f) {
            dstSpans_d[f] = { static_cast<std::byte*>(dsts_d[f]),
                              dstCapacities[f] };
        }
        return dctx->dctx.decompressPrepared(
                dstSpans_d,
                dstSizes == nullptr
                        ? openzl::poly::span<size_t>{}
                        : openzl::poly::span<size_t>{ dstSizes, numFrames },
                *status,
                stream);
    } catch (const std::bad_alloc&) {
        ZL_ERR(allocation, "GPU decompression allocation failed");
    } catch (const openzl::Exception&) {
        ZL_ERR(allocation, "GPU decompression could not create a context");
    } catch (...) {
        ZL_ERR(logicError, "GPU decompression failed with an exception");
    }
}
