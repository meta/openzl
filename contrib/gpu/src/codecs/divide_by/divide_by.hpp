// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

// Kept free of CUDA headers so that host code shares the descriptor and
// element transform with the device kernels.
#ifndef ZL_GPU_HOST_DEVICE_INLINE
#    if defined(__CUDACC__)
#        define ZL_GPU_HOST_DEVICE_INLINE __host__ __device__ __forceinline__
#    else
#        define ZL_GPU_HOST_DEVICE_INLINE inline
#    endif
#endif

namespace openzl::gpu {

/// Oldest OpenZL format version that defines standard transform divide_by (53).
inline constexpr uint32_t kDivideByMinFormatVersion = 16;

/// @returns True when @p eltWidth is a numeric element width that divide_by
/// supports (1, 2, 4, or 8 bytes).
ZL_GPU_HOST_DEVICE_INLINE constexpr bool isDivideByEltWidth(size_t eltWidth)
{
    return eltWidth == 1 || eltWidth == 2 || eltWidth == 4 || eltWidth == 8;
}

/// @returns Maximum unsigned integer value for @p eltWidth bytes, or 0 for an
/// unsupported width.
ZL_GPU_HOST_DEVICE_INLINE constexpr uint64_t divideByMaxValueForWidth(
        size_t eltWidth)
{
    switch (eltWidth) {
        case 1:
            return uint64_t{ 0xFFu };
        case 2:
            return uint64_t{ 0xFFFFu };
        case 4:
            return uint64_t{ 0xFFFFFFFFu };
        case 8:
            return ~uint64_t{ 0 };
        default:
            return 0;
    }
}

/**
 * Describes one divide_by codec run, or one contiguous element slice of it.
 *
 * Both @c src_d and @c dst_d are device pointers that may start at any byte
 * offset. @c multiplier is non-zero and fits in @c eltWidth unsigned bytes;
 * @c maxQuotient equals @c divideByMaxValueForWidth(eltWidth) / multiplier.
 */
struct DivideByElementRange {
    const std::byte* src_d = nullptr;
    std::byte* dst_d       = nullptr;
    size_t nbElts          = 0;
    uint64_t multiplier    = 0;
    uint64_t maxQuotient   = 0;
    uint64_t reportRank    = 0;
    uint32_t eltWidth      = 0;
    uint32_t frameIndex    = 0;
};

/**
 * Canonical single-element divide_by decode transform.
 *
 * Sets @p overflow nonzero when @p quotient * @p multiplier exceeds the
 * unsigned range of @p T, matching core's DI_divide_by_int overflow check.
 * Promotes narrow unsigned types to uint32_t before multiplying so overflowing
 * inputs never trigger signed int overflow UB.
 */
template <typename T>
ZL_GPU_HOST_DEVICE_INLINE T
decodeDivideByElt(T quotient, T multiplier, T maxQuotient, uint32_t& overflow)
{
    overflow |= static_cast<uint32_t>(quotient > maxQuotient);
    using MulT = typename std::
            conditional<sizeof(T) < sizeof(uint32_t), uint32_t, T>::type;
    return static_cast<T>(
            static_cast<MulT>(quotient) * static_cast<MulT>(multiplier));
}

/**
 * Decodes four packed little-endian uint8_t quotients in @p word by
 * @p multiplier (1 <= multiplier <= 255) without global memory coupling.
 *
 * Because 255 * 255 = 65025 < 65536, lanes 0 and 2 in @c a (and lanes 1 and 3
 * in @c b) never carry into each other, and @c (a | b) & 0xFF00FF00u is
 * nonzero if and only if at least one byte overflowed uint8_t.
 */
ZL_GPU_HOST_DEVICE_INLINE uint32_t
decodeDivideByWordU8(uint32_t word, uint32_t multiplier, uint32_t& overflow)
{
    const uint32_t a = (word & 0x00FF00FFu) * multiplier;
    const uint32_t b = ((word >> 8) & 0x00FF00FFu) * multiplier;
    overflow |= (a | b) & 0xFF00FF00u;
    return (a & 0x00FF00FFu) | ((b & 0x00FF00FFu) << 8);
}

/**
 * Decodes two packed little-endian uint16_t quotients in @p word by
 * @p multiplier (1 <= multiplier <= 65535) without global memory coupling.
 *
 * Because 65535 * 65535 = 0xFFFE0001u fits in uint32_t without wrapping,
 * @c (lo | hi) & 0xFFFF0000u is nonzero if and only if at least one lane
 * overflowed uint16_t.
 */
ZL_GPU_HOST_DEVICE_INLINE uint32_t
decodeDivideByWordU16(uint32_t word, uint32_t multiplier, uint32_t& overflow)
{
    const uint32_t lo = (word & 0xFFFFu) * multiplier;
    const uint32_t hi = (word >> 16) * multiplier;
    overflow |= (lo | hi) & 0xFFFF0000u;
    return (lo & 0xFFFFu) | (hi << 16);
}

} // namespace openzl::gpu
