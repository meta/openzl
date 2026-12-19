// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/divide_by/divide_by.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/cuda_launch.cuh"

namespace openzl::gpu {

/// Maximum run byte size executed directly as one warp per block without
/// multi-tile splitting.
inline constexpr size_t kDivideBySmallRunMaxBytes = 16384;

/**
 * Copies @p runs_h to @p scratch_d and launches the CUDA divide_by decode
 * kernel on @p stream without allocating device memory or throwing exceptions.
 *
 * Each run's @c src_d and @c dst_d may start at any byte offset. Small-run
 * batches dispatch one warp per block per run; batches containing large runs
 * split runs into 16-byte-aligned tiles across warps. Any quotient exceeding
 * @c maxQuotient reports @c ZL_ErrorCode_corruption to @p failure using the
 * run's @c frameIndex and @c reportRank (translating core's
 * @c node_invalid_input so @c isBrokenFrameCode classifies corrupt frames as
 * broken rather than CPU fallback).
 *
 * @param runs_h Pageable host array of @p numRuns descriptors (or pinned host
 * memory kept live until @p stream completes).
 * @param maxRunBytes Maximum byte length of any run in @p runs_h.
 * @param totalBytes Sum of byte lengths across @p runs_h (may saturate).
 * @param scratch_d Device scratch aligned to @c alignof(DivideByElementRange)
 * with at least @p numRuns * @c sizeof(DivideByElementRange) bytes.
 * @param extraScratchOffsetBytes Byte offset inside @p scratch_d where extra
 * device scratch begins; must be aligned to @c alignof(uint32_t) and leave at
 * least @p numRuns * @c sizeof(uint32_t) bytes when Mode 3 prefix sums run.
 * @returns @c cudaSuccess on success, @c cudaErrorInvalidValue if arguments,
 * scratch bounds or alignment, run byte sizes, or tile counts are invalid, or
 * the CUDA error code from copy, device/occupancy query, or launch.
 */
cudaError_t divideByDecodeRuns(
        const DivideByElementRange* runs_h,
        uint32_t numRuns,
        uint64_t maxRunBytes,
        uint64_t totalBytes,
        void* scratch_d,
        size_t scratchBytes,
        size_t extraScratchOffsetBytes,
        FailureOutputs failure,
        cudaStream_t stream) noexcept;

/// Occupancy and launch metadata for the primary divide_by decode kernel.
KernelLaunchInfo divideByDecodeLaunchInfo();

} // namespace openzl::gpu
