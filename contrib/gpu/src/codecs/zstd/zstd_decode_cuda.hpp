// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>

#include <cuda_runtime_api.h>

#include "contrib/gpu/src/codecs/zstd/zstd_frame.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/zl_errors.h"

namespace openzl::gpu {

/// Alignment that decodeZstdFramesCuda requires of its scratch.
constexpr size_t kZstdScratchAlignment = 256;

/**
 * @returns the device scratch bytes that decodeZstdFramesCuda needs for
 * @p frames_h, whose frames of at least @p jumpMinBytes content bytes
 * resolve their matches by pointer jumping. Reads only the host descriptors,
 * never frame contents.
 */
size_t zstdDecodeScratchBytes(
        poly::span<const ZstdFrame> frames_h,
        uint64_t jumpMinBytes = kZstdNoPointerJump);

/**
 * @returns the pipeline budget of one frame of @p dstSize content bytes, with
 * the positions of the pointer-jump state if @p dstSize is at least
 * @p jumpMinBytes. The budget of a batch is the sum of the budgets of its
 * frames.
 */
ZstdScratchBudget zstdFrameScratchBudget(
        size_t dstSize,
        uint64_t jumpMinBytes = kZstdNoPointerJump);

/**
 * Enqueues the decode of every frame in @p frames_h on @p stream, and returns
 * without waiting for the decode kernels. It stages @p frames_h through
 * pageable host memory so the caller can reuse the descriptors on return.
 *
 * Frames decode independently. Dictionaries, skippable frames, and frames
 * without a content size are not supported: the decoder reports them per frame,
 * and planning rejects them before a decode (see zstdFrameInfoOf). The decoder
 * skips the 4-byte zstd content checksum trailer when present without verifying
 * it.
 *
 * @param frames_h host descriptors with device addresses. The caller can
 *        reuse them when this call returns, also from pinned memory.
 * @param statuses_d receives one ZstdFrameStatus per frame, in frame order,
 *        when @p stream reaches this work. A frame whose status is not
 *        ZstdFrameStatus::ok has unspecified destination content.
 * @param failure the failure outputs of the call, which must meet
 *        hasValidFailureOutputs. The decoder reports each frame whose status
 *        is not ZstdFrameStatus::ok to them as corruption, with
 *        ZstdFrame::frameIndex (see reportDecodeFailure), so the frame status
 *        array needs an entry for the largest ZstdFrame::frameIndex.
 * @param scratch_d device scratch of at least
 *        zstdDecodeScratchBytes(frames_h, jumpMinBytes) bytes, aligned to
 *        kZstdScratchAlignment. It must stay allocated until @p stream
 *        reaches this work.
 * @param jumpMinBytes the smallest frame, in content bytes, whose matches
 *        the block pipeline resolves by pointer jumping, if the jump
 *        positions of the frames (ZstdScratchBudget::jumpPositions) and one
 *        tile of 4096 positions fit in 32 bits. The other frames execute
 *        serially. kZstdNoPointerJump: every frame executes serially.
 *
 * @returns success when the work is enqueued; parameter_invalid or
 * internalBuffer_tooSmall for invalid arguments; transform_executionFailure
 * for a CUDA error.
 */
ZL_Report decodeZstdFramesCuda(
        poly::span<const ZstdFrame> frames_h,
        ZstdFrameStatus* statuses_d,
        FailureOutputs failure,
        void* scratch_d,
        size_t scratchBytes,
        cudaStream_t stream,
        uint64_t jumpMinBytes = kZstdNoPointerJump);

/**
 * @returns the device scratch bytes that decodeZstdFramesDeviceCuda needs
 * for @p numFrames frames whose budgets add up to @p budget.
 */
size_t zstdDecodeDeviceScratchBytes(
        size_t numFrames,
        const ZstdScratchBudget& budget);

/**
 * Like decodeZstdFramesCuda, but the @p numFrames descriptors are already in
 * device memory at @p frames_d, so the call enqueues only kernels.
 * @p maxDstSize must bound every frame's @c dstSize.
 * @p budget must be the sum of zstdFrameScratchBudget of every frame's
 * @c dstSize with @p jumpMinBytes. If it is smaller, the frames past it
 * decode with the slower warp-per-frame kernel. If it has jump positions,
 * and they and one tile of 4096 positions fit in 32 bits, the block pipeline
 * resolves the matches of the frames of at least @p jumpMinBytes content
 * bytes by pointer jumping. It executes the other frames serially.
 */
ZL_Report decodeZstdFramesDeviceCuda(
        const ZstdFrame* frames_d,
        size_t numFrames,
        size_t maxDstSize,
        const ZstdScratchBudget& budget,
        ZstdFrameStatus* statuses_d,
        FailureOutputs failure,
        void* scratch_d,
        size_t scratchBytes,
        cudaStream_t stream,
        uint64_t jumpMinBytes = kZstdNoPointerJump);

} // namespace openzl::gpu
