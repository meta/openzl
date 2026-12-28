// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cuda_runtime_api.h>

namespace openzl::gpu {
namespace {

/**
 * Captures the calling thread's CUDA runtime error slot on entry.
 *
 * Internal linkage keeps each CUDA-calling translation unit inspecting its own
 * CUDA runtime error slot without consuming a caller's pre-existing error.
 */
inline cudaError_t capturePendingCudaError() noexcept
{
    return cudaPeekAtLastError();
}

/**
 * Clears a local CUDA error only when the calling thread entered with a clean
 * error slot (@p pending == cudaSuccess).
 *
 * When the caller entered with an already-dirty slot, this never consumes the
 * slot during error handling or cleanup.
 */
inline void clearOwnCudaError(cudaError_t pending) noexcept
{
    if (pending == cudaSuccess && cudaPeekAtLastError() != cudaSuccess) {
        (void)cudaGetLastError();
    }
}

} // namespace
} // namespace openzl::gpu
