// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/allocation/decode_resources.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

#include "openzl/common/assertion.h"
#include "openzl/common/errors_internal.h"
#include "openzl/shared/overflow.h"
#include "openzl/shared/utils.h"

namespace openzl::gpu {
namespace {

/// Whether @p arena is a caller buffer: the data of one final output.
bool isOutputArena(const AllocationArena& arena)
{
    return arena.arenaClass == ArenaClass::Destination
            && arena.finalOutput.has_value()
            && arena.region == StreamRegion::Data;
}

/// Bytes from @p offset to the next multiple of @p alignment, a power of two.
size_t paddingTo(size_t offset, size_t alignment)
{
    ZL_ASSERT(alignment != 0 && ZL_isPow2(alignment));
    return (-offset) & (alignment - 1);
}

} // namespace

ZL_Report placeAligned(size_t size, size_t alignment, size_t& end)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF(
            alignment == 0 || !ZL_isPow2(alignment),
            logicError,
            "The alignment %zu is not a power of two",
            alignment);
    size_t offset = 0;
    size_t newEnd = 0;
    ZL_ERR_IF(
            ZL_overflowAddST(end, paddingTo(end, alignment), &offset)
                    || ZL_overflowAddST(offset, size, &newEnd),
            integerOverflow,
            "The end of %zu bytes does not fit in size_t",
            size);
    end = newEnd;
    return ZL_returnValue(offset);
}

ZL_Report workspaceSizeOf(const AllocationLayout& layout)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t size = 0;
    for (const AllocationArena& arena : layout.arenas) {
        if (arena.arenaClass == ArenaClass::StreamArena) {
            ZL_ERR_IF_ERR(placeAligned(arena.size, arena.alignment, size));
        }
    }
    return ZL_returnValue(size);
}

size_t workspaceAlignmentOf(const AllocationLayout& layout)
{
    size_t alignment = 1;
    for (const AllocationArena& arena : layout.arenas) {
        if (arena.arenaClass == ArenaClass::StreamArena) {
            alignment = std::max(alignment, arena.alignment);
        }
    }
    return alignment;
}

std::vector<size_t> outputSizesOf(
        const AllocationLayout& layout,
        size_t numFinalOutputs)
{
    std::vector<size_t> sizes(numFinalOutputs, 0);
    for (const AllocationArena& arena : layout.arenas) {
        if (isOutputArena(arena) && *arena.finalOutput < numFinalOutputs) {
            sizes[*arena.finalOutput] = arena.size;
        }
    }
    return sizes;
}

ZL_Report checkOutputBuffers(
        const AllocationLayout& layout,
        poly::span<const poly::span<std::byte>> outputs)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    for (const AllocationArena& arena : layout.arenas) {
        if (arena.arenaClass != ArenaClass::Destination) {
            continue;
        }
        ZL_ERR_IF(
                !isOutputArena(arena),
                temporaryLibraryLimitation,
                "Only the data of a final output can use a caller buffer");
        const size_t output = *arena.finalOutput;
        ZL_ERR_IF_GE(
                output,
                outputs.size(),
                parameter_invalid,
                "No buffer for final output %zu",
                output);
        const poly::span<std::byte> buffer = outputs[output];
        // An empty buffer holds no output, whatever its address, so the frame
        // is broken (see ZL_GPU_DCtx_decompress) and the call is not wrong.
        ZL_ERR_IF(buffer.empty(), dstCapacity_tooSmall);
        ZL_ERR_IF_NULL(
                buffer.data(),
                parameter_invalid,
                "The buffer of final output %zu must not be null",
                output);
        ZL_ERR_IF_NE(
                reinterpret_cast<uintptr_t>(buffer.data()) % arena.alignment,
                0,
                parameter_invalid,
                "The buffer of final output %zu must be aligned to %zu bytes",
                output,
                arena.alignment);
        ZL_ERR_IF_GT(arena.size, buffer.size(), dstCapacity_tooSmall);
    }
    return ZL_returnSuccess();
}

Result<DecodeResources> DecodeResources::create(
        const AllocationLayout& layout,
        const DecodeBuffers& buffers)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_ERR(checkOutputBuffers(layout, buffers.outputs));
    ZL_ERR_IF(
            !buffers.workspace_d.empty()
                    && buffers.workspace_d.data() == nullptr,
            parameter_invalid,
            "The workspace buffer must not be null");
    ZL_TRY_LET_CONST(size_t, workspaceSize, workspaceSizeOf(layout));
    const uintptr_t workspace_d =
            reinterpret_cast<uintptr_t>(buffers.workspace_d.data());
    ZL_ERR_IF(
            buffers.workspace_d.size() < workspaceSize
                    || paddingTo(workspace_d, workspaceAlignmentOf(layout))
                            != 0,
            parameter_invalid,
            "The workspace buffer does not hold the workspace arenas");
    DecodeResources resources{ layout };
    size_t workspaceEnd = 0;
    for (const AllocationArena& arena : layout.arenas) {
        ZL_ERR_IF_ERR(resources.addArenaAddress(arena, buffers, workspaceEnd));
    }
    return resources;
}

DecodeResources::DecodeResources(const AllocationLayout& layout)
        : layout_{ &layout }
{
    addresses_d_.reserve(layout.arenas.size());
}

ArenaAddresses DecodeResources::addresses() const noexcept
{
    return ArenaAddresses{ *layout_, addresses_d_ };
}

ZL_Report DecodeResources::addArenaAddress(
        const AllocationArena& arena,
        const DecodeBuffers& buffers,
        size_t& workspaceEnd)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (arena.arenaClass == ArenaClass::StreamArena) {
        // create checked that the workspace buffer holds workspaceSizeOf
        // bytes. workspaceSizeOf places the arenas with placeAligned in the
        // same order, so the arena ends inside the buffer.
        ZL_TRY_LET_CONST(
                size_t,
                offset,
                placeAligned(arena.size, arena.alignment, workspaceEnd));
        addresses_d_.push_back(buffers.workspace_d.data() + offset);
    } else {
        // create checked that every destination arena has a caller buffer.
        addresses_d_.push_back(buffers.outputs[*arena.finalOutput].data());
    }
    return ZL_returnSuccess();
}

} // namespace openzl::gpu
