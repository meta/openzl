// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/bitpack/bitpack.hpp"
#include "contrib/gpu/src/common/cuda_launch.cuh"

namespace openzl::gpu {

/**
 * Launches the CUDA bitpack decode kernel over @p slices_h on @p stream
 * without waiting for completion.
 *
 * @p slices_h must point to pageable host memory (which CUDA copies before
 * `cudaMemcpyAsync` returns) or remain valid until work on @p stream
 * completes. @p scratch_d must be aligned to @c alignof(BitpackRange) and hold
 * at least `numSlices * sizeof(BitpackRange)` bytes. Does not throw and does
 * not clear any caller-pending CUDA error.
 */
cudaError_t bitpackDecodeSlices(
        const BitpackRange* slices_h,
        uint32_t numSlices,
        void* scratch_d,
        size_t scratchBytes,
        cudaStream_t stream) noexcept;

/// Occupancy and launch metadata for the bitpack CUDA kernel.
KernelLaunchInfo bitpackDecodeLaunchInfo();

} // namespace openzl::gpu
