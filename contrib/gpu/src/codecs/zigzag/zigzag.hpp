// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

// Kept free of CUDA headers so that host and device code share the element
// decode, packed SWAR transforms, and range descriptor.
#if !defined(ZL_GPU_HOST_DEVICE_INLINE)
#    if defined(__CUDACC__)
#        define ZL_GPU_HOST_DEVICE_INLINE __host__ __device__ __forceinline__
#    else
#        define ZL_GPU_HOST_DEVICE_INLINE inline
#    endif
#endif

namespace openzl::gpu {

/// Oldest OpenZL format version that supports the standard zigzag transform.
constexpr uint32_t kZigzagMinFormatVersion = 3;

/// Whether @p eltWidth is a numeric integer width that zigzag supports.
constexpr bool isZigzagWidth(size_t eltWidth) noexcept
{
    return eltWidth == 1 || eltWidth == 2 || eltWidth == 4 || eltWidth == 8;
}

/**
 * Decodes one zigzag-encoded unsigned integer into its two's-complement bit
 * pattern. Matches core's @c ZL_zigzagDecode{8,16,32,64} for every bit pattern,
 * including signed minimum and maximum boundaries.
 */
template <typename UInt>
ZL_GPU_HOST_DEVICE_INLINE UInt decodeZigzagElt(UInt z) noexcept
{
    static_assert(
            std::is_unsigned_v<UInt>
                    && (sizeof(UInt) == 1 || sizeof(UInt) == 2
                        || sizeof(UInt) == 4 || sizeof(UInt) == 8),
            "zigzag supports 1-, 2-, 4-, and 8-byte unsigned integers");
    using WideUInt = std::
            conditional_t<(sizeof(UInt) < sizeof(unsigned)), unsigned, UInt>;
    const UInt mask = static_cast<UInt>(
            WideUInt{ 0 } - static_cast<WideUInt>(z & UInt{ 1 }));
    return static_cast<UInt>((z >> 1) ^ mask);
}

/// Decodes four packed 1-byte zigzag values in a 32-bit word without
/// cross-lane bit bleed.
ZL_GPU_HOST_DEVICE_INLINE uint32_t decodeZigzagU8x4(uint32_t word) noexcept
{
    // Masking after the shift clears the LSB shifted in from the upper lane.
    // Multiplying the isolated per-lane LSBs by 0xFF expands each lane's
    // 0/1 bit to 0x00/0xFF without carry across lane boundaries.
    const uint32_t half = (word >> 1) & 0x7F7F7F7Fu;
    const uint32_t mask = (word & 0x01010101u) * 0xFFu;
    return half ^ mask;
}

/// Decodes two packed 2-byte zigzag values in a 32-bit word without
/// cross-lane bit bleed.
ZL_GPU_HOST_DEVICE_INLINE uint32_t decodeZigzagU16x2(uint32_t word) noexcept
{
    const uint32_t half = (word >> 1) & 0x7FFF7FFFu;
    const uint32_t mask = (word & 0x00010001u) * 0xFFFFu;
    return half ^ mask;
}

/**
 * Describes one zigzag codec run.
 *
 * Both pointers point into device memory and may start at any byte offset.
 */
struct ZigzagElementRange {
    const std::byte* src_d = nullptr;
    std::byte* dst_d       = nullptr;
    size_t nbElts          = 0;
};

} // namespace openzl::gpu
