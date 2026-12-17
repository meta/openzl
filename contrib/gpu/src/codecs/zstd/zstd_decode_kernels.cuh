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

/// Testing aid: dynamic shared memory bytes that one two-warp CTA requires.
size_t twoWarpSmemBytesForTesting();

/// Testing aid: whether @p path selects the two-warp kernel on a device with
/// @p numSMs, compute capability @p ccMajor, and @p smemOptin opt-in shared
/// memory bytes.
bool shouldUseTwoWarpForTesting(
        DecodePath path,
        uint32_t numFrames,
        size_t maxDstSize,
        int numSMs,
        int ccMajor,
        int smemOptin);

/// Testing aid: the attributes of the two-warp kernel on the current device.
cudaError_t getTwoWarpKernelAttributesForTesting(
        cudaFuncAttributes& attributes);

/// Device scratch bytes for @p numFrames frames whose budgets add up to
/// @p budget.
size_t decodeScratchBytes(size_t numFrames, const ZstdScratchBudget& budget);

/// The pipeline budget of one frame of @p dstSize content bytes, with the
/// positions of the pointer-jump state if @p dstSize is at least
/// @p jumpMinBytes.
ZstdScratchBudget frameScratchBudget(size_t dstSize, uint64_t jumpMinBytes);

/**
 * Enqueues the decode of @p numFrames frames whose descriptors are already in
 * device memory at @p frames_d. Writes one ZstdFrameStatus per frame to
 * @p statuses_d, and reports each frame whose final status is not ok to
 * @p failure. @p maxDstSize bounds every frame's dstSize and
 * chooses the
 * decode path. @p budget is the sum of frameScratchBudget of every frame with
 * @p jumpMinBytes, and @p scratch_d holds at least
 * decodeScratchBytes(numFrames, budget) bytes. If @p budget has jump
 * positions, and they and one tile of 4096 positions fit in 32 bits, the
 * block pipeline resolves the matches of its frames of at least
 * @p jumpMinBytes content bytes by pointer jumping. It executes the other
 * frames serially.
 */
cudaError_t launchDecodeFrames(
        const ZstdFrame* frames_d,
        uint32_t numFrames,
        size_t maxDstSize,
        const ZstdScratchBudget& budget,
        uint32_t* statuses_d,
        FailureOutputs failure,
        void* scratch_d,
        size_t scratchBytes,
        cudaStream_t stream,
        uint64_t jumpMinBytes);

} // namespace openzl::gpu::zstd
