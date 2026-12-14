// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <vector>

#include "contrib/gpu/src/allocation/allocation_layout.hpp"
#include "contrib/gpu/src/allocation/storage_requirements.hpp"
#include "contrib/gpu/src/common/result.hpp"
#include "contrib/gpu/src/device/device.hpp"
#include "contrib/gpu/src/execution/decode_binding.hpp"
#include "contrib/gpu/src/planning/decode_plan.hpp"
#include "contrib/gpu/src/planning/decode_planner.hpp"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/zl_errors.h"

namespace openzl::gpu {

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
 * @param outputs Device output buffers in final-output order. Must remain
 * valid until the decode completes.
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
