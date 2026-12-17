// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <vector>

#include "contrib/gpu/src/common/result.hpp"
#include "contrib/gpu/src/planning/decode_plan.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

/** Host copies of the first and last bytes of one stored stream. */
struct StreamPlanningBytes {
    poly::span<const std::byte> prefix_h;
    poly::span<const std::byte> suffix_h;
};

/**
 * Host data needed to plan one prepared device chunk.
 *
 * The decode context contains the frame graph, stream producers, and stored
 * streams. It must remain valid until planning and @c buildDecodeInfo return,
 * because @c buildDecodeInfo reads the frame header. @c transformHeaders_h
 * contains the codec headers used during planning. It must remain valid until
 * planning returns, and while a @c DecodeInfo or @c BoundDecode built from the
 * chunk is in use, because their codec headers and planning bytes point into
 * it.
 */
struct PreparedGpuChunkView {
    /// Non-null prepared context with frame, producer, and stream metadata.
    ZL_DCtx* dctx;
    /// Non-null start of the chunk that @c dctx was prepared from, in the
    /// memory that its stored streams point into, host or device. The plan
    /// records each stored stream as an offset from it.
    const void* chunkStart = nullptr;
    /// Host-staged codec headers indexed by each node's offset and size.
    poly::span<const std::byte> transformHeaders_h;
    /// Frame that the chunk belongs to. The frames of one plan come in
    /// increasing frame index, so the chunks of each frame are adjacent.
    size_t frameIndex = 0;
    /**
     * Planning bytes of each stored stream, indexed by stream slot, for the
     * codecs whose planners read them to size their outputs. An entry is empty
     * when no codec asked for that stream, and slots past the end have none.
     */
    poly::span<const StreamPlanningBytes> streamPlanningBytes_h;
};

/**
 * Builds a decode plan without allocating device buffers.
 *
 * The plan holds no address. It records each stored stream as an offset from
 * the start of its chunk, so it can decode any copy of the chunks. It does not
 * point into the staged transform headers or the caller's output buffers.
 *
 * A final @c StreamArena stream becomes a @c Destination so its decoder writes
 * directly to the caller's output. A final @c Stored or @c StreamRef stream
 * keeps its class and must be copied to the caller's output.
 *
 * The chunks can belong to several frames. Each frame has its own final
 * outputs, and the plan numbers them across the batch in frame order. Checks
 * each frame's final outputs against its frame header, as core does when it
 * appends chunk outputs: every chunk must have the frame's number of outputs,
 * every chunk's contribution must have the frame's output type and one element
 * width, a numeric output must have a width that core accepts, and the
 * contributions must add up to the declared size. Also rejects a codec run that
 * reads a final output, as core does.
 *
 * @param chunks Prepared chunks in batch order, with their frames in
 * increasing frame index.
 * @param failedChunk Optional output set to the failing chunk index in
 * @p chunks when planning fails on a specific chunk, or @c chunks.size()
 * otherwise.
 * @returns The plan for every chunk in @p chunks, or the first validation,
 * allocation, or unsupported-codec error encountered while planning the batch.
 * An empty chunk list, a chunk without @c dctx or @c chunkStart, or frames out
 * of order return @c parameter_invalid. A final output that disagrees with its
 * frame header returns @c corruption, or
 * @c integerOverflow if the chunk sizes overflow. A numeric final output with
 * a width that core rejects returns @c streamParameter_invalid, as in core. A
 * codec run that reads a final output returns @c corruption.
 */
Result<DecodePlan> planDecode(
        poly::span<const PreparedGpuChunkView> chunks,
        size_t* failedChunk = nullptr);

/**
 * One stored stream whose first or last bytes a codec planner reads to size
 * its outputs. The ranges are offsets from the start of the stream's chunk, so
 * they read the same bytes in every copy of the chunk.
 */
struct StoredPlanningBytes {
    ZL_IDType slot;
    /// The first bytes of the stream: the smaller of
    /// @c DecodeCodecPlanner::planningPrefixBytes and the stream's size.
    ByteRange prefix;
    /// The last bytes of the stream: the smaller of
    /// @c DecodeCodecPlanner::planningSuffixBytes and the stream's size.
    ByteRange suffix;
};

/**
 * Finds the stored streams of the chunk in @p dctx whose first or last bytes a
 * codec planner reads, as @c DecodeCodecPlanner declares. Skips empty streams.
 * Also skips node inputs that are out of range and streams that start before
 * @p chunkStart, which @c planDecode rejects.
 *
 * @param chunkStart The start of the chunk that @p dctx was prepared from,
 * as @c PreparedGpuChunkView::chunkStart.
 */
std::vector<StoredPlanningBytes> findStoredPlanningBytes(
        const ZL_DCtx& dctx,
        const void* chunkStart);

} // namespace openzl::gpu
