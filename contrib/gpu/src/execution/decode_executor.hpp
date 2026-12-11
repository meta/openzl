// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <vector>

#include "contrib/gpu/src/allocation/allocation_layout.hpp"
#include "contrib/gpu/src/allocation/storage_requirements.hpp"
#include "contrib/gpu/src/common/executor.hpp"
#include "contrib/gpu/src/common/result.hpp"
#include "contrib/gpu/src/device/device.hpp"
#include "contrib/gpu/src/execution/decode_binding.hpp"
#include "contrib/gpu/src/planning/decode_plan.hpp"
#include "contrib/gpu/src/planning/decode_planner.hpp"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/zl_errors.h"

namespace openzl::gpu {

/*
 * Data-object lineage across planning, merging, and launch:
 *
 *   PlannedDecode           Host-only plan for one planning task (no device
 *   |                       addresses yet).
 *   `- PlannedShard         One task's runs for a single (wave, kernel), plus
 *                           its ShardMeasure from DecodeKernel::measure.
 *
 *   MergedBatches           Cross-task execution plan built by
 *   |                       mergeDecodeShards().
 *   +- MergedBatch          One kernel launch for a single (wave, kernel):
 *   |  +- ShardRef          points back to each contributing PlannedShard, and
 *   |  `- BatchChoices      holds the choices from DecodeKernel::choose.
 *   `- ShardPlacement       Maps each [decodeIndex][shardIndex] to its
 *                           MergedBatch and host descriptor byte range.
 *
 *   BoundDecode             Per-task device addresses resolved at launch time.
 *                           Each task binds its own runs and calls
 *                           DecodeKernel::describe in parallel.
 */

/**
 * Host-only decode plan produced before any device memory is allocated.
 *
 * Contains no device addresses, so callers can reuse it across multiple
 * launches with different device copies of the same chunks. Staged transform
 * headers referenced by @c info and the @c Device used during planning must
 * outlive this object.
 */
struct PlannedDecode {
    DecodePlan plan;
    /// Host metadata for each codec run, built by @c buildDecodeInfo.
    DecodeInfo info;
    /// Shards in wave order, each with its kernel, measure, choices, and
    /// scratch size.
    std::vector<PlannedShard> shards;
    /// Slice of @c shards belonging to each wave, in wave order.
    std::vector<IndexRange> waves;
    /// Stream storage requirements followed by shard scratch requirements.
    ExecutionRequirements requirements;
    AllocationLayout layout;
    /// Decompressed byte size of each final output, in final-output order.
    std::vector<size_t> outputSizes;

    /// Total decompressed bytes across all final outputs.
    size_t decompressedSize() const
    {
        size_t total = 0;
        for (const size_t size : outputSizes) {
            total += size;
        }
        return total;
    }
};

/**
 * Plans, schedules, and lays out storage for @p chunks on @p device.
 *
 * Selects a kernel for every codec run, measures each shard, chooses its
 * launch parameters, and sizes its scratch so the layout covers all workspace
 * memory. Allocates no device memory.
 *
 * @param device Target device; must outlive the returned @c PlannedDecode.
 * @param chunks Prepared chunks for one or more frames.
 * @returns The planned decode, @c temporaryLibraryLimitation if no kernel
 * accepts a run, @c allocation on host OOM, or the first planning, scheduling,
 * binding, storage, or layout error.
 */
Result<PlannedDecode> planDecodeExecution(
        const Device& device,
        poly::span<const PreparedGpuChunkView> chunks);

/// Identifies one shard within a list of planned decodes.
struct ShardRef {
    /// Index into the @c decodes span passed to @c mergeDecodeShards.
    size_t decodeIndex = 0;
    /// Index into @c PlannedDecode::shards for that decode.
    size_t shardIndex = 0;
};

/// Placement of one shard inside a @c MergedBatches plan.
struct ShardPlacement {
    /// Index of the shard's batch in @c MergedBatches::batches.
    size_t batchIndex = 0;
    /// Byte range of this shard's descriptors in the shared host descriptor
    /// buffer.
    ByteRange descriptors{};
};

/**
 * One kernel launch: all shards across the planned decodes that share a kernel
 * in the same wave.
 */
struct MergedBatch {
    /// Kernel from the device table; lives as long as the device.
    const DecodeKernel* kernel = nullptr;
    /// Contributing shards in decode order.
    std::vector<ShardRef> shards;
    /// Launch parameters returned by @c DecodeKernel::choose.
    BatchChoices choices;
    /// Byte range of this batch's descriptors (all shards concatenated in
    /// shard order) in the shared host descriptor buffer.
    ByteRange descriptors{};
    /// Device scratch size and alignment for this batch, laid out per
    /// @c BatchChoices.
    ScratchSize scratch;
    /// Byte offset of this batch's scratch in the combined device scratch
    /// buffer.
    size_t scratchOffset = 0;
};

/// Merged kernel batches for a group of planned decodes, one batch per
/// (wave, kernel).
struct MergedBatches {
    /// All batches in wave order.
    std::vector<MergedBatch> batches;
    /// Slice of @c batches belonging to each wave, in wave order.
    std::vector<IndexRange> waves;
    /**
     * Per-decode shard placements, indexed as
     * @c shardPlacements[decodeIndex][shardIndex].
     *
     * Each decode writes only to its own descriptor byte ranges, allowing all
     * decodes to bind and describe in parallel.
     */
    std::vector<std::vector<ShardPlacement>> shardPlacements;
    /// Total size and alignment of the shared host descriptor buffer.
    ScratchSize descriptorBuffer;
    /// Total size and alignment of the combined device scratch buffer.
    ScratchSize scratch;
};

/**
 * Merges shards from @p decodes into shared batches, one per (wave, kernel).
 *
 * Wave @c w combines entry @c w of each decode's @c PlannedDecode::waves.
 * Within a wave, batches preserve the order in which kernels first appear.
 * For each batch, calls @c DecodeKernel::choose on its shards' measures.
 *
 * Allocates no device memory, so unsupported or invalid decodes fail before
 * allocation.
 *
 * @returns The merged batches, @c parameter_invalid if any entry of @p decodes
 * is null, a kernel @c choose error, @c logicError if @c choose returns a zero
 * descriptor size or non-power-of-two alignment, or @c allocation on host OOM
 * or size overflow.
 */
Result<MergedBatches> mergeDecodeShards(
        poly::span<const PlannedDecode* const> decodes);

/// One planned decode paired with its device buffers for launch.
struct DecodeLaunch {
    const PlannedDecode* decode = nullptr;
    /**
     * Device address for each chunk in plan order. Bytes must match those used
     * during planning, though addresses may differ (for example, a fresh copy).
     * Must remain valid until the decode completes.
     */
    poly::span<const void* const> chunks_d;
    /// Device output buffers in final-output order. Must remain valid until
    /// the decode completes.
    poly::span<const poly::span<std::byte>> outputs;
    /// Workspace buffer aligned and sized per @c workspaceAlignmentOf and
    /// @c workspaceSizeOf for @c decode->layout. Must remain valid until the
    /// decode completes.
    poly::span<std::byte> workspace_d;
};

/**
 * Binds and launches all @p launches on @p stream using @p merged, returning
 * without waiting for the device.
 *
 * Execution steps:
 * 1. In parallel on @p executor (one task per decode), binds each decode's
 *    streams to device addresses and calls @c DecodeKernel::describe for each
 *    shard.
 * 2. On the calling thread, launches batches wave by wave. Waves with multiple
 *    batches fork @p stream (@c Stream::fork) to run concurrently and join
 *    (@c Stream::join) before the next wave.
 * 3. On the calling thread, enqueues terminal device-to-device copies for
 *    stored and aliased final outputs, in decode order.
 *
 * @param merged Output of @c mergeDecodeShards for the same decodes in the
 * same order.
 * @param scratch_d Combined device scratch buffer aligned and sized per
 * @c merged.scratch. Must remain valid until all decodes complete.
 * @param executor Runs per-decode binding and descriptor writing; only the
 * calling thread touches @p stream.
 * @returns Total decompressed bytes across all outputs of all decodes.
 * Before any kernel launch, returns @c dstCapacity_tooSmall, @c allocation,
 * @c integerOverflow, a kernel @c describe error, or @c parameter_invalid if:
 * - @p launches.size() does not match the number of decodes in @p merged.
 * - @p scratch_d is smaller than @c merged.scratch or misaligned.
 * - Any launch has the wrong chunk or output count, a misaligned output
 *   buffer, or an undersized/misaligned workspace.
 * After launch begins, returns @c allocation or a device error; earlier work
 * may still be running, so the caller must synchronize @p stream before
 * freeing buffers.
 */
ZL_Report launchDecodes(
        const Stream& stream,
        const MergedBatches& merged,
        poly::span<const DecodeLaunch> launches,
        poly::span<std::byte> scratch_d,
        const Executor& executor = Executor{});

/**
 * Binds and launches @p decode on @p stream, returning without waiting for the
 * device.
 *
 * Resolves device addresses for streams and shard scratch, writes host
 * descriptors for each shard, launches shards wave by wave, and enqueues
 * terminal copies for stored or aliased final outputs. Waves with multiple
 * shards fork @p stream (@c Stream::fork) to run concurrently and join
 * (@c Stream::join) before the next wave.
 *
 * @param stream Stream on the device @p decode was planned for.
 * @param chunks_d Device address of each chunk in plan order. Bytes must match
 * those used during planning, though addresses may differ. Must remain valid
 * until the decode completes.
 * @param outputs Device output buffers in final-output order. Must remain valid
 * until the decode completes.
 * @param workspace_d Workspace buffer aligned and sized per
 * @c workspaceAlignmentOf and @c workspaceSizeOf for @c decode.layout. Must
 * remain valid until the decode completes.
 * @returns Total decompressed bytes across all final outputs. Before any
 * launch, returns @c dstCapacity_tooSmall or @c parameter_invalid on invalid
 * counts, alignment, or workspace size. After launch begins, returns
 * @c allocation, a kernel @c describe error, or a device error; earlier work
 * may still be running, so the caller must synchronize @p stream before
 * freeing buffers.
 */
ZL_Report launchDecode(
        const Stream& stream,
        const PlannedDecode& decode,
        poly::span<const void* const> chunks_d,
        poly::span<const poly::span<std::byte>> outputs,
        poly::span<std::byte> workspace_d);

} // namespace openzl::gpu
