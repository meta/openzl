// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>

#include <cuda_runtime_api.h>

#include "contrib/gpu/src/codecs/zstd/zstd_frame.hpp"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/zl_errors.h"

namespace openzl::gpu {

/// Alignment that decodeZstdFramesCuda requires of its scratch.
constexpr size_t kZstdScratchAlignment = 256;

/**
 * @returns the device scratch bytes that decodeZstdFramesCuda needs for
 * @p frames. Reads only the host descriptors, never frame contents.
 */
size_t zstdDecodeScratchBytes(poly::span<const ZstdFrame> frames);

/**
 * @returns the device scratch bytes that decodeZstdFramesCuda needs for
 * @p numFrames frames whose largest content is @p maxDstSize bytes, the same
 * as @c zstdDecodeScratchBytes of those frames.
 */
size_t zstdDecodeScratchBytes(size_t numFrames, size_t maxDstSize);

/**
 * Enqueues the decode of every frame in @p frames on @p stream, and returns
 * without waiting for the device.
 *
 * Frames decode independently. Dictionaries, skippable frames, frames without
 * a content size, and content checksums are not supported: the decoder skips
 * the checksum, and reports the others per frame.
 *
 * @param frames host descriptors with device addresses. They may be reused
 *        when this returns, also when they are in pinned memory.
 * @param statuses_d receives one ZstdFrameStatus per frame, in frame order.
 *        Read it after @p stream reaches this work, for example with
 *        cudaMemcpyAsync and a stream synchronization. A frame whose status is
 *        not ZstdFrameStatus::ok has unspecified destination content.
 * @param scratch_d device scratch of at least zstdDecodeScratchBytes(frames)
 *        bytes, aligned to kZstdScratchAlignment. It must stay allocated until
 *        @p stream reaches this work.
 *
 * @returns success when the work is enqueued; parameter_invalid or
 * internalBuffer_tooSmall for invalid arguments; transform_executionFailure
 * for a CUDA error.
 */
ZL_Report decodeZstdFramesCuda(
        poly::span<const ZstdFrame> frames,
        ZstdFrameStatus* statuses_d,
        void* scratch_d,
        size_t scratchBytes,
        cudaStream_t stream);

/**
 * @returns the device scratch bytes that decodeZstdFramesDeviceCuda needs
 * for @p numFrames frames whose largest content is @p maxDstSize bytes.
 */
size_t zstdDecodeDeviceScratchBytes(size_t numFrames, size_t maxDstSize);

/**
 * Like decodeZstdFramesCuda, but the @p numFrames descriptors are already in
 * device memory at @p frames_d, so the call enqueues only kernels.
 * @p maxDstSize must bound every frame's @c dstSize.
 */
ZL_Report decodeZstdFramesDeviceCuda(
        const ZstdFrame* frames_d,
        size_t numFrames,
        size_t maxDstSize,
        ZstdFrameStatus* statuses_d,
        void* scratch_d,
        size_t scratchBytes,
        cudaStream_t stream);

} // namespace openzl::gpu
