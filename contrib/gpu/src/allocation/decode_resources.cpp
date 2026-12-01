// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/allocation/decode_resources.hpp"

#include <cstdint>
#include <utility>
#include <vector>

#include "openzl/common/errors_internal.h"

namespace openzl::gpu {
namespace {

/// Whether @p arena is a caller buffer: the data of one final output.
bool isOutputArena(const AllocationArena& arena)
{
    return arena.arenaClass == ArenaClass::Destination
            && arena.finalOutput.has_value()
            && arena.region == StreamRegion::Data;
}

} // namespace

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

Result<DecodeResources> DecodeResources::create(
        const Stream& stream,
        const AllocationLayout& layout,
        const DecodeBuffers& buffers)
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
                buffers.outputs.size(),
                parameter_invalid,
                "No buffer for final output %zu",
                output);
        const poly::span<std::byte> buffer = buffers.outputs[output];
        ZL_ERR_IF_GT(arena.size, buffer.size(), dstCapacity_tooSmall);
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
    }
    // On an error below, the destructor frees what was allocated.
    DecodeResources resources{ stream, layout };
    for (const AllocationArena& arena : layout.arenas) {
        ZL_ERR_IF_ERR(resources.addArenaAddress(arena, buffers));
    }
    return std::move(resources);
}

DecodeResources::DecodeResources(
        const Stream& stream,
        const AllocationLayout& layout)
        : stream_{ stream }, layout_{ &layout }
{
    // addArenaAddress pushes after the memory exists, so these must not
    // grow then.
    addresses_d_.reserve(layout.arenas.size());
    owned_d_.reserve(layout.arenas.size());
}

DecodeResources::~DecodeResources()
{
    for (void* const ptr_d : owned_d_) {
        stream_.deallocate(ptr_d);
    }
}

ArenaAddresses DecodeResources::addresses() const noexcept
{
    return ArenaAddresses{ *layout_, addresses_d_ };
}

ZL_Report DecodeResources::addArenaAddress(
        const AllocationArena& arena,
        const DecodeBuffers& buffers)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (arena.arenaClass == ArenaClass::StreamArena) {
        void* allocated_d = nullptr;
        ZL_ERR_IF_ERR(
                stream_.allocate(arena.size, arena.alignment, allocated_d));
        owned_d_.push_back(allocated_d);
        addresses_d_.push_back(static_cast<std::byte*>(allocated_d));
    } else {
        // create checked that every destination arena has a caller buffer.
        addresses_d_.push_back(buffers.outputs[*arena.finalOutput].data());
    }
    return ZL_returnSuccess();
}

} // namespace openzl::gpu
