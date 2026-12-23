// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "contrib/gpu/src/common/jump_table_format.hpp"

namespace openzl::gpu {

/**
 * Enqueues the kernel that gathers each of the @p numFrames frames at
 * @p frames_d in @p mode (see @c jump_table::GatherMode): frame i writes its
 * slot to @p slots_d[i] and its bytes at its base of @p data_d. In
 * @c jump_table::GatherMode::Ranges, the frames' ranges are among the
 * @p numRanges ranges at @p ranges_d. Each pointer can be mapped host memory.
 */
cudaError_t launchGatherJumpTables(
        jump_table::GatherMode mode,
        const jump_table::GatherFrame* frames_d,
        uint32_t numFrames,
        const jump_table::GatherRange* ranges_d,
        uint64_t numRanges,
        jump_table::GatherSlot* slots_d,
        std::byte* data_d,
        cudaStream_t stream);

} // namespace openzl::gpu
