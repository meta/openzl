// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <vector>

#include "contrib/gpu/src/common/executor.hpp"
#include "contrib/gpu/src/common/result.hpp"
#include "contrib/gpu/src/decompress/gpu_decompress.hpp"
#include "contrib/gpu/src/decompress/jump_table.hpp"
#include "contrib/gpu/src/device/backend.hpp"
#include "contrib/gpu/src/planning/decode_plan.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

/**
 * The bytes that the first gather reserves for a frame of @p srcSize bytes:
 * the fixed bytes of a trailer with a chunk directory, 1 KiB, and 1/64 of the
 * frame, but at most the whole frame. The trailer takes
 * @c jump_table::kDirectoryTrailerBaseSize + 24 x chunkCount bytes, and the
 * frame head and the chunk headers follow it. These grow with the chunk
 * count, so the reserve grows with the frame. A frame that needs more goes to
 * another gather of exact sizes.
 */
constexpr size_t firstGatherCapacity(size_t srcSize)
{
    const size_t estimate = jump_table::kDirectoryTrailerBaseSize
            + (size_t{ 1 } << 10) + srcSize / 64;
    return srcSize < estimate ? srcSize : estimate;
}

/** What the fetch found for one device frame. */
enum class FetchOutcome {
    /// The table was read, and the bytes that planning reads were copied.
    /// Planning can still find that they miss a byte that it reads.
    Gathered,
    /// The frame has no trailer, or its trailer has no chunk directory as its
    /// first record. The host then checks neither the checksum nor the later
    /// records.
    NoTable,
    /// The trailer has an unknown version or nonzero reserved bytes.
    Unsupported,
    /// The trailer is not removable, has a wrong checksum or a malformed
    /// record, or its chunk directory is malformed or does not match the
    /// chunk headers that core decodes.
    Corrupt,
};

/** The jump table of one device frame, and the frame's bytes that planning
 * reads. */
struct FetchedFrame {
    FetchOutcome outcome = FetchOutcome::NoTable;
    /// Set if @c outcome is @c FetchOutcome::Gathered.
    JumpTable table;
    /// The ranges of the frame that the fetch copied: sorted, disjoint, and
    /// each not empty. Empty unless @c outcome is @c FetchOutcome::Gathered.
    std::vector<ByteRange> ranges;
    /// The bytes of @c ranges, back to back in the order of the ranges, in host
    /// memory.
    std::vector<std::byte> bytes_h;
};

/** Counts of one fetch. */
struct FetchCounts {
    /// Frames whose heads did not fit the first gather, so another gather
    /// copied them.
    size_t regathered = 0;
    /// Frames whose stored stream bytes a gather of ranges copied. 0 if the
    /// fetch took no such gather.
    size_t readsGathered = 0;
};

/**
 * Copies to host memory, for each device frame with a jump table, the bytes
 * that planning reads:
 *
 * 1. One gather of heads copies the jump table, the frame head, the formal
 *    header and the transform headers of each chunk, and the end-of-frame
 *    marker (see @c jump_table::GatherMode::Heads). The host then checks the
 *    table. The frames whose heads do not fit the first gather's
 *    @c firstGatherCapacity take one more gather of heads with their exact
 *    sizes.
 * 2. The host decodes each formal header and checks that core decodes the
 *    formal header size and the transform headers size that the chunk
 *    directory gives. A frame that fails gets @c FetchOutcome::Corrupt. A
 *    frame whose frame head does not decode as the table sizes it keeps its
 *    heads, and planning rejects it. Each frame takes one context of
 *    @p pool for all its chunks.
 * 3. One gather of ranges copies the first and last bytes of each stored
 *    stream that a codec planner reads (see @c findStoredPlanningBytes), for
 *    the frames that have such bytes. A batch without such bytes takes no
 *    gather of ranges.
 *
 * Planning decodes each header again from these bytes. If planning needs a
 * byte that the fetch did not copy, it rejects the frame with
 * @c temporaryLibraryLimitation, so the CPU decoder decodes it. A frame
 * without a usable table gets its outcome and no bytes.
 *
 * @param stream Stream of the device whose memory holds @p srcs. It must be
 * able to gather (see @c Stream::canGatherJumpTables). The copies run on it,
 * and they complete before this function returns, unless a gather fails (see
 * @c Stream::gatherJumpTables).
 * @param srcs Frames in device memory, each with its trailer.
 * @param pool Lends one context to each frame that the host checks. The
 * calling thread takes and returns every context.
 * @param executor Runs the checks of the frames.
 * @param counts Receives the counts of the fetch.
 * @returns One result per entry of @p srcs, in the same order, or an error of
 * the call: @c parameter_invalid if a frame has no address, an error of
 * parsing a gathered table other than its outcome (such as @c allocation),
 * @c allocation if core cannot allocate while it decodes a gathered header,
 * the runtime's error if it cannot tell whether it can gather, or the error
 * of a gather. A gather can fail with @c allocation if the frames together
 * need more pinned host memory than the runtime stages (see
 * @c Stream::gatherJumpTables).
 * @throws std::bad_alloc or openzl::Exception if an allocation fails.
 */
Result<std::vector<FetchedFrame>> fetchJumpTables(
        const Stream& stream,
        poly::span<const poly::span<const std::byte>> srcs,
        DCtxPool& pool,
        const Executor& executor,
        FetchCounts& counts);

/**
 * Appends one frame from its fetched jump table, with one host range per
 * fetched range, and marks it as planned from the table. @p frames takes
 * ownership of the bytes.
 *
 * @param fetched A frame with @c FetchOutcome::Gathered, from
 * @c fetchJumpTables, which checks that the table's chunks fill the frame.
 * @returns The frame size without the trailer, @c parameter_invalid if the
 * frame has no device copy, the outcome is not @c FetchOutcome::Gathered, the
 * table has no chunks, or the bytes do not match the ranges, or
 * @c allocation if core cannot allocate while it decodes the gathered frame
 * header. @p frames is unchanged when the function returns an error.
 * @throws std::bad_alloc if an allocation fails. @p frames is then unchanged.
 */
ZL_Report appendFetchedFrame(
        const std::byte* src_d,
        FetchedFrame fetched,
        ParsedFrames& frames);

} // namespace openzl::gpu
