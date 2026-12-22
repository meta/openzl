// Copyright (c) Meta Platforms, Inc. and affiliates.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#pragma once

#include <cstddef>
#include <cstdint>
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
 * headers referenced by @c info and the @c DeviceKernelTable used during
 * planning must outlive this object.
 */
struct PlannedDecode {
    DecodePlan plan;
    /// Host metadata for each codec run, built by @c buildDecodeInfo.
    DecodeInfo info;
    /// Shards in wave order, each holding its kernel and @c ShardMeasure.
    std::vector<PlannedShard> shards;
    /// Slice of @c shards belonging to each wave, in wave order.
    std::vector<IndexRange> waves;
    /// Stream storage requirements (batch scratch is managed separately in
    /// @c MergedBatches).
    ExecutionRequirements requirements;
    AllocationLayout layout;
    /// Decompressed byte size of each final output, in final-output order.
    std::vector<size_t> outputSizes;
    /**
     * The checksum checks, which @c shards names after the plan's codec runs:
     * run @c plan.codecRuns.size() + k is check k. @c checkRuns holds the run
     * info of each check, whose input spans point into @c checkInputs.
     */
    std::vector<PlannedCheck> checks;
    std::vector<CodecRunInfo> checkRuns;
    std::vector<InputStreamInfo> checkInputs;

    PlannedDecode()                                    = default;
    PlannedDecode(const PlannedDecode&)                = delete;
    PlannedDecode& operator=(const PlannedDecode&)     = delete;
    PlannedDecode(PlannedDecode&&) noexcept            = default;
    PlannedDecode& operator=(PlannedDecode&&) noexcept = default;
    ~PlannedDecode()                                   = default;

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

/** The checksums of one chunk that its decode checks, as core checks them. */
struct ChunkChecksums {
    /// Check the chunk's bytes before its last 4 bytes, which hold the
    /// compressed checksum.
    bool compressed = false;
    /// Check the chunk's output against the content checksum, which the chunk
    /// stores before @c afterContent bytes at its end.
    bool content     = false;
    size_t chunkSize = 0;
    /// 4 if the chunk also stores a compressed checksum, else 0.
    size_t afterContent = 0;
};

/**
 * Plans, schedules, and lays out stream storage for @p chunks using @p kernels.
 *
 * Selects a kernel for every codec run and measures each shard without
 * allocating device memory. Batch scratch is sized later by
 * @c mergeDecodeShards.
 *
 * @param kernels Target kernel table; must outlive the returned @c
 * PlannedDecode.
 * @param chunks Prepared chunks for one or more frames.
 * @param checksums Empty, or the checksums of each chunk. Each check reports
 * at its chunk's stage in core's decode order (see @c reportRankOf), so the
 * frame keeps the report that core makes first, regardless of execution timing.
 * Compressed checks launch first in wave 0; each content check runs in the wave
 * after the run that makes its chunk's final output ready so it hashes written
 * bytes.
 * @param failedChunk Optional output set to the failing chunk index in
 * @p chunks when planning fails on a specific chunk, or @c chunks.size()
 * otherwise.
 * @returns The planned decode, @c temporaryLibraryLimitation if no kernel
 * accepts a run, the kernel table has no kernel for a checksum, or a content
 * check has a chunk with more than one output, @c srcSize_tooSmall for a chunk
 * shorter than its checksums, @c logicError if @p checksums is not empty and
 * does not have one entry for each chunk, @c allocation on host OOM, or the
 * first planning, scheduling, binding, storage, or layout error.
 */
Result<PlannedDecode> planDecodeExecution(
        const DeviceKernelTable& kernels,
        poly::span<const PreparedGpuChunkView> chunks,
        poly::span<const ChunkChecksums> checksums = {},
        size_t* failedChunk                        = nullptr);

/// Plans using the device's baseline table when no stream is bound.
inline Result<PlannedDecode> planDecodeExecution(
        const Device& device,
        poly::span<const PreparedGpuChunkView> chunks,
        poly::span<const ChunkChecksums> checksums = {},
        size_t* failedChunk                        = nullptr)
{
    return planDecodeExecution(
            device.kernelTable(), chunks, checksums, failedChunk);
}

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
    /// Kernel from the table used to plan the decode; that table must outlive
    /// this batch.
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
 * Within a wave, the batches of the shards that launch first
 * (@c PlannedShard::launchFirst) come before the other batches. Otherwise,
 * batches preserve the order in which kernels first appear.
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
 * @param failure The failure word, frame status array, and (when @p merged has
 * batches) @c reportsWordsOf(numFrames) report words that every launch gets
 * (see @c DecodeKernel::launch). The caller must enqueue
 * @c Stream::initializeDecodeStatuses before @c launchDecodes and
 * @c Stream::finishDecodeStatuses after a successful launch on @p stream, and
 * keep these buffers valid until finalization completes.
 * @param executor Runs per-decode binding and descriptor writing; only the
 * calling thread touches @p stream.
 * @returns Total decompressed bytes across all outputs of all decodes.
 * Before any kernel launch, returns @c dstCapacity_tooSmall, @c allocation,
 * @c integerOverflow, a kernel @c describe error, or @c parameter_invalid if:
 * - @p launches.size() does not match the number of decodes in @p merged.
 * - @p scratch_d is smaller than @c merged.scratch or misaligned.
 * - @p failure does not meet @c hasValidFailureOutputs, or, when @p merged has
 *   no batches, @c hasValidStatusOutputs.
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
        FailureOutputs failure,
        const Executor& executor = Executor{});

} // namespace openzl::gpu
