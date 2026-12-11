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
    /// Shards in wave order, each with its kernel and scratch size.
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
 * Selects a kernel for every codec run and sizes each shard's scratch so the
 * layout covers all workspace memory. Allocates no device memory.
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
 * Launches @p decode on @p stream and returns without waiting for the device.
 *
 * Places the workspace arenas in @p workspace_d and binds every codec run and
 * batch scratch to an address (binding, part 2). It then launches the
 * batches in wave order, and last the copies of final outputs that the frame
 * stores or that refer to another stream. The batches of one wave are
 * independent: when a wave has several, each runs on its own branch of
 * @p stream (@c Stream::fork), and @p stream waits for all of them before the
 * next wave (@c Stream::join).
 *
 * @param stream A stream of the device that @p decode was planned for.
 * @param chunks_d The device address of each chunk that @p decode was planned
 * from, in plan order. The bytes must be the same as when it was planned, but
 * they can be at other addresses, such as second copies of the frames. They
 * must stay valid until the decode completes.
 * @param outputs One device buffer for each final output, in final-output
 * order.
 * @param workspace_d One device buffer for every workspace arena of
 * @c decode.layout, aligned and sized as @c workspaceAlignmentOf and
 * @c workspaceSizeOf give. It must stay valid until the decode completes.
 * @returns The decompressed size of every output together; before anything is
 * launched, @c dstCapacity_tooSmall, or @c parameter_invalid if @p chunks_d
 * has the wrong number of chunks, if @p outputs does not hold one buffer per
 * final output, if a buffer is not aligned as core requires for its output, or
 * if @p workspace_d does not hold the workspace arenas; or a device error,
 * after which earlier work may still be running, so the caller must
 * synchronize @p stream before it frees the buffers.
 */
ZL_Report launchDecode(
        const Stream& stream,
        const PlannedDecode& decode,
        poly::span<const void* const> chunks_d,
        poly::span<const poly::span<std::byte>> outputs,
        poly::span<std::byte> workspace_d);

} // namespace openzl::gpu
