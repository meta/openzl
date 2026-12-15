// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <vector>

#include "contrib/gpu/src/allocation/allocation_layout.hpp"
#include "contrib/gpu/src/allocation/arena_addresses.hpp"
#include "contrib/gpu/src/common/result.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

/** The device buffers that the caller supplies. */
struct DecodeBuffers {
    /// One buffer for the data of each final output, in final-output order.
    poly::span<const poly::span<std::byte>> outputs;
    /// One buffer for every workspace arena, as @c workspaceSizeOf places
    /// them.
    poly::span<std::byte> workspace_d;
};

/**
 * Bytes that the buffer of each of @p numFinalOutputs final outputs must hold,
 * in final-output order: the size that @p layout gives its data, or 0 if the
 * layout has no arena for it.
 */
std::vector<size_t> outputSizesOf(
        const AllocationLayout& layout,
        size_t numFinalOutputs);

/**
 * Checks @p outputs, one buffer for the data of each final output of
 * @p layout, in final-output order, against the destination arenas of the
 * layout.
 *
 * @returns Success; @c dstCapacity_tooSmall for a buffer smaller than its
 * output, also an empty buffer whatever its address; @c parameter_invalid if
 * @p outputs has no buffer for a final output of the layout, or if a nonempty
 * buffer is null or not aligned as the layout requires; or
 * @c temporaryLibraryLimitation if the layout puts the string lengths of a
 * final output in a caller buffer, which one buffer per output cannot supply.
 */
ZL_Report checkOutputBuffers(
        const AllocationLayout& layout,
        poly::span<const poly::span<std::byte>> outputs);

/**
 * Places @p size bytes at the first multiple of @p alignment, a power of two,
 * at or after @p end, and moves @p end past them.
 *
 * @returns The offset of the bytes; @c logicError if @p alignment is not a
 * power of two, which is a library bug because the alignments come from the
 * decoder's allocation layouts; or @c integerOverflow if their end does not fit
 * in @c size_t. After an error, @p end is unchanged.
 */
ZL_Report placeAligned(size_t size, size_t alignment, size_t& end);

/**
 * Bytes of one buffer that holds every workspace arena of @p layout, in layout
 * order, each at the next offset that is a multiple of its alignment.
 *
 * @returns The size, 0 if the layout has no workspace arena; @c logicError if
 * the alignment of a workspace arena is not a power of two; or
 * @c integerOverflow if the size does not fit in @c size_t.
 */
ZL_Report workspaceSizeOf(const AllocationLayout& layout);

/// The alignment of that buffer: the largest alignment of a workspace arena.
size_t workspaceAlignmentOf(const AllocationLayout& layout);

/**
 * The address of each arena of an allocation layout, in the caller's buffers.
 *
 * - The arena for the data of each final output is the caller's buffer for
 *   that output.
 * - Each workspace arena is in the caller's workspace buffer.
 *
 * This object owns no device memory.
 */
class DecodeResources {
   public:
    /**
     * Checks @p buffers against @p layout, then finds the address of every
     * arena.
     *
     * @param layout It must outlive the result.
     * @returns The resources; an error of @c checkOutputBuffers for the
     * output buffers; @c parameter_invalid if the workspace buffer is null or
     * the workspace arenas do not fit in it; @c logicError if the alignment of
     * a workspace arena is not a power of two; or @c integerOverflow if the
     * workspace size does not fit in @c size_t.
     */
    static Result<DecodeResources> create(
            const AllocationLayout& layout,
            const DecodeBuffers& buffers);

    /**
     * One address for each arena of the layout.
     *
     * The view stays valid while this object lives.
     */
    ArenaAddresses addresses() const noexcept;

   private:
    explicit DecodeResources(const AllocationLayout& layout);

    /**
     * Appends the address of @p arena to @c addresses_d_: the caller's buffer
     * for its final output, or a range of the workspace buffer. @c create
     * calls this once for each arena, in layout order, so index i holds the
     * address of arena i.
     *
     * @param workspaceEnd The end of the workspace arenas so far in the
     * workspace buffer. A workspace arena moves it past itself.
     */
    ZL_Report addArenaAddress(
            const AllocationArena& arena,
            const DecodeBuffers& buffers,
            size_t& workspaceEnd);

    const AllocationLayout* layout_;
    /// One address for each arena of the layout, in the same order.
    std::vector<std::byte*> addresses_d_;
};

} // namespace openzl::gpu
