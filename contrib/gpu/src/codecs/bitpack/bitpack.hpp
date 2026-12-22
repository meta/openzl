// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

// Kept free of CUDA and OpenZL engine headers so host code, standalone CUDA
// kernels, and future fused kernels share the bit-extraction primitives and
// slice descriptor.
#ifndef ZL_GPU_BITPACK_HOST_DEVICE_INLINE
#    if defined(__CUDACC__)
#        define ZL_GPU_BITPACK_HOST_DEVICE_INLINE \
            __host__ __device__ __forceinline__
#    else
#        define ZL_GPU_BITPACK_HOST_DEVICE_INLINE inline
#    endif
#endif

namespace openzl::gpu {

/// Oldest OpenZL format version that supports standard bitpack transforms.
constexpr uint32_t kBitpackMinFormatVersion = 3;

/// Default upper bound on elements per slice for bitpack kernels.
constexpr size_t kBitpackDefaultMaxSliceElts = 16384;

/// Bitmask covering the low @p nbBits bits of a 64-bit value (`nbBits` in
/// `[1, 64]`).
ZL_GPU_BITPACK_HOST_DEVICE_INLINE constexpr uint64_t bitpackLowMask64(
        uint32_t nbBits) noexcept
{
    return nbBits >= 64u ? ~uint64_t{ 0 } : (uint64_t{ 1 } << nbBits) - 1u;
}

/**
 * Extracts one @p nbBits-bit (`[1, 64]`) little-endian unsigned value starting
 * at bit @p shift (`[0, 63]`) across consecutive 64-bit words @p loWord and
 * @p hiWord.
 */
ZL_GPU_BITPACK_HOST_DEVICE_INLINE constexpr uint64_t extractBitpackBits(
        uint64_t loWord,
        uint64_t hiWord,
        uint32_t shift,
        uint32_t nbBits) noexcept
{
    uint64_t value = loWord >> shift;
    if (shift + nbBits > 64u) {
        value |= hiWord << (64u - shift);
    }
    return value & bitpackLowMask64(nbBits);
}

/**
 * Decodes element @p eltIdx from the little-endian bitstream in
 * `[@p src, @p srcEnd)` starting at @p bitOffset (`[0, 7]`) with @p nbBits
 * (`[1, 64]`) bits per element.
 *
 * Computes aligned 8-byte word addresses as `uintptr_t` so no pointer is
 * formed outside `[@p src, @p srcEnd)`. Calls
 * @p readWord(`uintptr_t wordAddr`, `const uint8_t* src`,
 * `const uint8_t* srcEnd`) for the one or two 8-byte-aligned words overlapping
 * the element. Bytes outside `[@p src, @p srcEnd)` must read as zero.
 */
template <typename ReadWord>
ZL_GPU_BITPACK_HOST_DEVICE_INLINE uint64_t decodeBitpackEltFrom(
        const uint8_t* src,
        const uint8_t* srcEnd,
        uint32_t bitOffset,
        uint32_t nbBits,
        size_t eltIdx,
        ReadWord&& readWord)
{
    const uint64_t bit = static_cast<uint64_t>(bitOffset)
            + static_cast<uint64_t>(eltIdx) * nbBits;
    const uintptr_t pAddr =
            reinterpret_cast<uintptr_t>(src) + static_cast<uintptr_t>(bit / 8u);
    const uint32_t byteInW    = static_cast<uint32_t>(pAddr & uintptr_t{ 7 });
    const uint32_t shift      = 8u * byteInW + static_cast<uint32_t>(bit % 8u);
    const uintptr_t word0Addr = pAddr & ~uintptr_t{ 7 };
    const uint64_t loWord     = readWord(word0Addr, src, srcEnd);
    const uint64_t hiWord     = (shift + nbBits > 64u)
                ? readWord(word0Addr + uintptr_t{ 8 }, src, srcEnd)
                : uint64_t{ 0 };
    return extractBitpackBits(loWord, hiWord, shift, nbBits);
}

/**
 * Stores the low @p eltWidth bytes (1, 2, 4, or 8) of @p value at @p dst in
 * little-endian byte order. On little-endian targets, uses a single typed
 * store when @p dst is aligned to @p eltWidth, and falls back to byte stores
 * otherwise.
 */
ZL_GPU_BITPACK_HOST_DEVICE_INLINE void
storeBitpackElt(uint8_t* dst, uint32_t eltWidth, uint64_t value) noexcept
{
#if defined(__CUDA_ARCH__)                                              \
        || (defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) \
            && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)               \
        || defined(_WIN32)
    if ((reinterpret_cast<uintptr_t>(dst) & (eltWidth - 1u)) == 0u) {
        switch (eltWidth) {
            case 1:
                *dst = static_cast<uint8_t>(value);
                return;
            case 2:
                *reinterpret_cast<uint16_t*>(static_cast<void*>(dst)) =
                        static_cast<uint16_t>(value);
                return;
            case 4:
                *reinterpret_cast<uint32_t*>(static_cast<void*>(dst)) =
                        static_cast<uint32_t>(value);
                return;
            case 8:
                *reinterpret_cast<uint64_t*>(static_cast<void*>(dst)) = value;
                return;
            default:
                return;
        }
    }
#endif
    for (uint32_t k = 0; k < eltWidth; ++k) {
        dst[k] = static_cast<uint8_t>(value >> (8u * k));
    }
}

/**
 * Describes one bitpack decode run, or one element slice of it.
 *
 * Element `i` reads bits
 * `[bitOffset + i * nbBits, bitOffset + (i + 1) * nbBits)` of the
 * little-endian bitstream at `src_d`. Loads stay within `[src_d, srcEnd_d)`.
 * Both `src_d` and `dst_d` may start at any byte offset.
 */
struct BitpackRange {
    const uint8_t* src_d    = nullptr;
    const uint8_t* srcEnd_d = nullptr;
    uint8_t* dst_d          = nullptr;
    uint32_t bitOffset      = 0; // 0 to 7
    uint32_t nbBits         = 0; // 1 to 64
    uint32_t eltWidth       = 0; // 1, 2, 4, or 8 bytes
    uint32_t reserved       = 0;
    size_t nbElts           = 0;

    /// Peels the first `min(n, nbElts)` elements into a slice and advances
    /// this range past them.
    ZL_GPU_BITPACK_HOST_DEVICE_INLINE BitpackRange peel(size_t n) noexcept
    {
        n                  = n < nbElts ? n : nbElts;
        BitpackRange slice = *this;
        slice.nbElts       = n;
        if (n == 0) {
            return slice;
        }
        const uint64_t bit = static_cast<uint64_t>(bitOffset)
                + static_cast<uint64_t>(n) * nbBits;
        src_d += bit / 8u;
        bitOffset = static_cast<uint32_t>(bit % 8u);
        dst_d += n * eltWidth;
        nbElts -= n;
        return slice;
    }
};
static_assert(
        sizeof(void*) != 8 || sizeof(size_t) != 8
        || sizeof(BitpackRange) == 48);

} // namespace openzl::gpu
