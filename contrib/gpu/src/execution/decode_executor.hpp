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

/**
 * Everything a decode needs before it has device addresses.
 *
 * It holds no device address and reads no device memory, so a caller can keep
 * it and launch it more than once, on any copy of the chunks it was planned
 * from. The codec headers in @c info point into those chunks' staged transform
 * headers, which must stay valid, as must the device it was planned for.
 */
struct PlannedDecode {
    DecodePlan plan;
    /// The info of every codec run, from @c buildDecodeInfo. Binding, part 1,
    /// reads it.
    DecodeInfo info;
    /// The kernel and measure of each batch, in wave order.
    std::vector<PlannedDecodeBatch> batches;
    /// The range of @c batches that each wave holds, in wave order.
    std::vector<IndexRange> waves;
    /// The regions of the streams.
    ExecutionRequirements requirements;
    AllocationLayout layout;
    /// Bytes that the decode writes to each final output, in final-output
    /// order.
    std::vector<size_t> outputSizes;

    /// Bytes that the decode writes to every final output together.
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
 * Plans, schedules, and lays out the decode of @p chunks on @p device.
 *
 * Chooses the kernel of every codec run and measures each batch (binding,
 * part 1). The layout covers the streams. The scratch of the batches comes
 * from @c mergeDecodeBatches. Allocates no device memory.
 *
 * @param device The device that will decode. It must outlive the result.
 * @param chunks Prepared chunks of one or more frames, as @c planDecode takes
 * them.
 * @returns The planned decode; @c temporaryLibraryLimitation if no kernel on
 * @p device accepts a codec run; @c allocation if a host allocation fails; or
 * the first error of planning, scheduling, binding, storage, or layout.
 */
Result<PlannedDecode> planDecodeExecution(
        const Device& device,
        poly::span<const PreparedGpuChunkView> chunks);

/// One batch of one of several planned decodes.
struct BatchRef {
    /// Index of the decode.
    size_t decode = 0;
    /// Index of the batch in the decode's @c PlannedDecode::batches.
    size_t batch = 0;
};

/// Where one batch of one of several planned decodes goes.
struct PartPlace {
    /// Index of the batch's merged batch in @c MergedBatches::batches.
    size_t merged = 0;
    /// The range of the batch's descriptors in the host descriptors of every
    /// merged batch.
    ByteRange descriptors{};
};

/**
 * Batches of several planned decodes that use one kernel in one wave, which
 * run as one batch. A batch of one decode is a part of its merged batch.
 */
struct MergedBatch {
    /// Kernel in the device's table. It lives as long as the device.
    const DecodeKernel* kernel = nullptr;
    /// The parts, in decode order.
    std::vector<BatchRef> parts;
    /// What the kernel's @c DecodeKernel::choose returned.
    BatchChoices choices;
    /// The range of the descriptors of every part, in part order, in the host
    /// descriptors of every merged batch.
    ByteRange descriptors{};
    /// The scratch of every part together, as @c BatchChoices lays it out.
    ScratchSize scratch;
    /// Offset of that scratch in the scratch of every merged batch.
    size_t scratchOffset = 0;
};

/// The batches of several planned decodes, merged by wave and kernel.
struct MergedBatches {
    /// The merged batches, in wave order.
    std::vector<MergedBatch> batches;
    /// The range of @c batches that each wave holds, in wave order.
    std::vector<IndexRange> waves;
    /**
     * For each decode, where each of its batches goes, in batch order. Each
     * decode writes only its own places, so the decodes can bind at the same
     * time.
     */
    std::vector<std::vector<PartPlace>> places;
    /// The host descriptors of every merged batch.
    ScratchSize descriptors;
    /// The scratch of every merged batch together.
    ScratchSize scratch;
};

/**
 * Binding, part 1, for several planned decodes that run together. Merges the
 * batches of wave w of every decode that use one kernel into one batch, where
 * wave w is entry w of each decode's @c PlannedDecode::waves. Within a wave,
 * the merged batches keep the order in which their kernels first appear.
 *
 * Each merged batch gets the choices of its kernel's @c DecodeKernel::choose
 * for the measures of its parts. If a kernel has @c DecodeKernel::count, every
 * decode counts its parts in one round of @p executor, in its own task.
 *
 * Allocates no device memory, so a decode that cannot run fails before any
 * allocation.
 *
 * @returns The merged batches; a kernel's @c choose or @c count error;
 * @c logicError if a kernel chooses a descriptor size of 0 or an alignment
 * that is not a power of two; or @c allocation if an allocation fails or the
 * scratch does not fit in @c size_t.
 */
Result<MergedBatches> mergeDecodeBatches(
        poly::span<const PlannedDecode* const> decodes,
        const Executor& executor = Executor{});

/// One planned decode and its buffers.
struct DecodeLaunch {
    const PlannedDecode* decode = nullptr;
    /**
     * The device address of each chunk that the decode was planned from, in
     * plan order. The bytes must be the same as when it was planned, but they
     * can be at other addresses, such as second copies of the frames. They
     * must stay valid until the decode completes.
     */
    poly::span<const void* const> chunks_d;
    /// One device buffer for each final output, in final-output order.
    poly::span<const poly::span<std::byte>> outputs;
    /// Aligned and sized as @c workspaceAlignmentOf and @c workspaceSizeOf
    /// give for the decode's layout.
    poly::span<std::byte> workspace_d;
};

/**
 * Launches the decode of every entry of @p launches on @p stream, with the
 * batches of @p merged, and returns without waiting for the device.
 *
 * First each decode binds its codec runs to addresses (binding, part 2) and
 * describes its parts, in its own task of @p executor. Then the calling
 * thread launches each merged batch, in wave order. The merged batches of one
 * wave are independent: when a wave has several, each runs on its own branch
 * of @p stream (@c Stream::fork), and @p stream waits for all of them before
 * the next wave (@c Stream::join). Last, it enqueues the copies of the final
 * outputs that the frames store or that refer to another stream, in decode
 * order.
 *
 * @param merged Merged by @c mergeDecodeBatches from the decodes of
 * @p launches, in the same order.
 * @param scratch_d The scratch of the merged batches, aligned and sized as
 * @c merged.scratch gives. It must stay valid until the decodes complete.
 * @param executor Runs the binding of each decode. Only the calling thread
 * uses @p stream.
 * @returns The decompressed size of every output of every decode together.
 * Before anything is launched, it returns @c dstCapacity_tooSmall, a
 * kernel's @c describe error, or @c parameter_invalid if:
 * - @p launches does not hold one entry for each decode of @p merged.
 * - @p scratch_d does not hold the scratch of @p merged.
 * - A launch has the wrong number of chunk addresses, or does not hold one
 *   buffer per final output.
 * - A buffer is not aligned as core requires for its output, or a workspace
 *   does not hold the workspace arenas of its decode.
 * After that, it returns a device error, after which earlier work may still
 * be running, so the caller must synchronize @p stream before it frees the
 * buffers.
 */
ZL_Report launchDecodes(
        const Stream& stream,
        const MergedBatches& merged,
        poly::span<const DecodeLaunch> launches,
        poly::span<std::byte> scratch_d,
        const Executor& executor = Executor{});

} // namespace openzl::gpu
