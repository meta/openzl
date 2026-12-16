// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/zstd/zstd_frame.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"

// Launchers of the CUDA zstd decode kernels. They return CUDA errors instead
// of throwing, so the host wrapper can report them as ZL_Report.

namespace openzl::gpu::zstd {

/// Decode paths of launchDecodeFrames.
enum class DecodePath {
    /// The block pipeline for every batch.
    pipeline,
    /// The warp-per-frame kernel for every batch.
    warpPerFrame,
};

/// Testing aid: every launch takes @p path. The default is the pipeline.
void setDecodePathForTesting(DecodePath path);

/// Device scratch bytes for @p numFrames frames whose budgets add up to
/// @p budget.
size_t decodeScratchBytes(size_t numFrames, const ZstdScratchBudget& budget);

/// The pipeline budget of one frame of @p dstSize content bytes.
ZstdScratchBudget frameScratchBudget(size_t dstSize);

/**
 * Enqueues the decode of @p numFrames frames whose descriptors are already in
 * device memory at @p frames_d. Writes one ZstdFrameStatus per frame to
 * @p statuses_d, and reports each frame whose final status is not ok to
 * @p failure. @p budget is the sum of frameScratchBudget of every frame,
 * and @p scratch_d holds at least decodeScratchBytes(numFrames, budget)
 * bytes.
 */
cudaError_t launchDecodeFrames(
        const ZstdFrame* frames_d,
        uint32_t numFrames,
        const ZstdScratchBudget& budget,
        uint32_t* statuses_d,
        FailureOutputs failure,
        void* scratch_d,
        size_t scratchBytes,
        cudaStream_t stream);

} // namespace openzl::gpu::zstd
