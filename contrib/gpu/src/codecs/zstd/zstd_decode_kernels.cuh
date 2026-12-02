// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/zstd/zstd_frame.hpp"

// Launchers of the CUDA zstd decode kernels. They return CUDA errors instead
// of throwing, so the host wrapper can report them as ZL_Report.

namespace openzl::gpu::zstd {

/// Decode paths of launchDecodeFrames.
enum class DecodePath {
    /// Two warps per frame for small batches of frames of one block or
    /// less, the block pipeline for the other batches.
    automatic,
    /// The block pipeline for every batch.
    pipeline,
    /// Two warps per frame for every batch: one decodes sequences, the
    /// other executes them.
    twoWarp,
    /// The warp-per-frame kernel for every batch.
    warpPerFrame,
};

/// Testing aid: every launch takes @p path.
void setDecodePathForTesting(DecodePath path);

/// Device scratch bytes for @p numFrames frames of at most @p maxDstSize bytes.
size_t decodeScratchBytes(size_t numFrames, size_t maxDstSize);

/**
 * Enqueues the decode of @p numFrames frames whose descriptors are already in
 * device memory at @p frames_d. Writes one ZstdFrameStatus per frame to
 * @p statuses_d. @p scratch_d holds at least
 * decodeScratchBytes(numFrames, maxDstSize) bytes.
 */
cudaError_t launchDecodeFrames(
        const ZstdFrame* frames_d,
        uint32_t numFrames,
        size_t maxDstSize,
        uint32_t* statuses_d,
        void* scratch_d,
        size_t scratchBytes,
        cudaStream_t stream);

} // namespace openzl::gpu::zstd
