// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/bitunpack/bitunpack.hpp"
#include "contrib/gpu/src/common/cuda_launch.cuh"

namespace openzl::gpu {

/// Default slice size in packed output bytes for direct slice callers.
constexpr size_t kBitunpackDefaultMaxSliceBytes = 16384;

/// Maximum number of descriptors passed inline in kernel launch parameters
/// (avoids host-to-device cudaMemcpyAsync for batches of up to 64 runs).
constexpr uint32_t kBitunpackMaxInlineDescriptors = 64u;

/// Target combined (input + output) bytes per CTA for work-balanced
/// partitioning across SMs.
constexpr size_t kBitunpackTargetSliceWorkBytes = 65536;

/// Target combined (input + output) bytes per pre-sliced descriptor when a
/// shard has more than @c kBitunpackMaxInlineDescriptors runs.
constexpr size_t kBitunpackPreSliceWorkBytes = 131072;

/// Estimates combined input and output bytes for @p dstBytes of packed output
/// at (@p eltWidth, @p nbBits), saturating at `UINT64_MAX` on overflow.
ZL_GPU_BITUNPACK_HOST_DEVICE_INLINE constexpr uint64_t
bitunpackCombinedWorkBytes(size_t dstBytes, uint8_t eltWidth, uint8_t nbBits)
{
    if (dstBytes == 0 || nbBits == 0) {
        return 0;
    }
    const uint64_t n       = static_cast<uint64_t>(dstBytes);
    const uint64_t b       = static_cast<uint64_t>(nbBits);
    const uint64_t q       = n / b;
    const uint64_t r       = n % b;
    const uint64_t remElts = (r * 8u + b - 1u) / b;
    const uint64_t maxU64  = ~uint64_t{ 0 };
    if (q > maxU64 / 8u || q * 8u > maxU64 - remElts) {
        return maxU64;
    }
    const uint64_t inElts = q * 8u + remElts;
    const uint64_t w      = static_cast<uint64_t>(eltWidth);
    if (w > 0u && inElts > maxU64 / w) {
        return maxU64;
    }
    const uint64_t inBytes = inElts * w;
    return inBytes > maxU64 - n ? maxU64 : n + inBytes;
}

/// Computes the output-byte slice limit for a run with @p eltWidth and
/// @p nbBits so each pre-sliced descriptor moves roughly
/// @c kBitunpackPreSliceWorkBytes total bytes regardless of expansion ratio.
constexpr size_t bitunpackSliceBytesForRun(uint8_t eltWidth, uint8_t nbBits)
{
    if (nbBits == 0u || eltWidth == 0u) {
        return kBitunpackDefaultMaxSliceBytes;
    }
    const size_t raw =
            (kBitunpackPreSliceWorkBytes * static_cast<size_t>(nbBits))
            / (static_cast<size_t>(nbBits)
               + 8u * static_cast<size_t>(eltWidth));
    const size_t aligned = (raw + 255u) & ~size_t{ 255u };
    return aligned < 2048u ? 2048u : aligned;
}

/// Compact 32-byte slice descriptor used when `nbElts`, `byteOffset`, and
/// `numBytes` fit in 32 bits (32-byte alignment avoids sector and cache-line
/// splits and cuts descriptor transfer size by 33%).
struct alignas(32) CompactBitunpackRange {
    const uint8_t* src_d = nullptr;
    uint8_t* dst_d       = nullptr;
    uint32_t nbElts      = 0;
    uint32_t byteOffset  = 0;
    uint32_t numBytes    = 0;
    uint8_t eltWidth     = 0;
    uint8_t nbBits       = 0;
    uint8_t tailOrMask   = 0;
    uint8_t reserved     = 0;
};
static_assert(sizeof(CompactBitunpackRange) == 32);

/// Specialized kernel dispatch mode selected from batch run shapes.
enum class BitunpackLaunchMode : uint64_t {
    warpPerSlice = 0,
    mixedCta     = 1,
    fullWidthCta = 2,
    width1Cta    = 3,
    width2Cta    = 4,
    width4Cta    = 5,
    width8Cta    = 6,
    mediumCta128 = 7,
};

/**
 * Launches the CUDA bitunpack decode kernel over @p slices_h on @p stream
 * without waiting for completion. Uses inline kernel parameters when
 * `numSlices <= kBitunpackMaxInlineDescriptors`, and otherwise copies
 * descriptors into caller-provided @p scratch_d.
 *
 * When `numSlices > kBitunpackMaxInlineDescriptors`, @p slices_h must point to
 * pageable host memory (which CUDA copies before `cudaMemcpyAsync` returns) or
 * remain valid until work on @p stream completes. @p scratch_d must be aligned
 * to @c alignof(BitunpackRange) and hold at least
 * `numSlices * sizeof(BitunpackRange)` bytes. Does not throw and does not clear
 * any caller-pending CUDA error.
 */
cudaError_t bitunpackDecodeSlices(
        const BitunpackRange* slices_h,
        uint32_t numSlices,
        void* scratch_d,
        size_t scratchBytes,
        cudaStream_t stream,
        BitunpackLaunchMode mode = BitunpackLaunchMode::mixedCta) noexcept;

/**
 * Compact 32-byte descriptor variant of @c bitunpackDecodeSlices for batches
 * whose runs fit in 32-bit element and byte offsets.
 *
 * When `numSlices > kBitunpackMaxInlineDescriptors`, @p slices_h must point to
 * pageable host memory or remain valid until work on @p stream completes.
 * @p scratch_d must be aligned to @c alignof(CompactBitunpackRange) (32 bytes)
 * and hold at least `numSlices * sizeof(CompactBitunpackRange)` bytes.
 */
cudaError_t bitunpackDecodeCompactSlices(
        const CompactBitunpackRange* slices_h,
        uint32_t numSlices,
        void* scratch_d,
        size_t scratchBytes,
        cudaStream_t stream,
        BitunpackLaunchMode mode = BitunpackLaunchMode::mixedCta) noexcept;

/// Occupancy and launch metadata for the bitunpack CUDA kernel.
KernelLaunchInfo bitunpackDecodeLaunchInfo();

} // namespace openzl::gpu
