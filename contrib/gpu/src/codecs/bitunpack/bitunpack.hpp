// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

// Kept free of CUDA headers so host code and fused kernels share the element
// transformation and slice descriptor with standalone CUDA kernels.
#ifndef ZL_GPU_BITUNPACK_HOST_DEVICE_INLINE
#    if defined(__CUDACC__)
#        define ZL_GPU_BITUNPACK_HOST_DEVICE_INLINE \
            __host__ __device__ __forceinline__
#    else
#        define ZL_GPU_BITUNPACK_HOST_DEVICE_INLINE inline
#    endif
#endif

namespace openzl::gpu {

/// Whether @p width is a valid OpenZL numeric element width (1, 2, 4, or 8).
ZL_GPU_BITUNPACK_HOST_DEVICE_INLINE constexpr bool isBitunpackNumericWidth(
        size_t width)
{
    return width == 1 || width == 2 || width == 4 || width == 8;
}

/// Bitmask covering the low @p nbBits bits of a 64-bit value (`nbBits` in
/// `[0, 64]`).
ZL_GPU_BITUNPACK_HOST_DEVICE_INLINE constexpr uint64_t bitunpackLowMask64(
        uint8_t nbBits)
{
    if (nbBits == 0) {
        return 0;
    }
    if (nbBits >= 64u) {
        return ~uint64_t{ 0 };
    }
    return (uint64_t{ 1 } << nbBits) - 1u;
}

/**
 * Computes the bitmask ORed into the final output byte when a 2-byte bitunpack
 * header supplies non-zero trailing bits.
 *
 * @p remNbBits must lie in [1, 7]. Matches core's
 * `(uint8_t)(remBits << (8 - remNbBits))` in `DI_bitunpack`.
 */
ZL_GPU_BITUNPACK_HOST_DEVICE_INLINE constexpr uint8_t bitunpackTailMask(
        uint8_t remBits,
        size_t remNbBits)
{
    return static_cast<uint8_t>(
            static_cast<unsigned>(remBits) << (8u - remNbBits));
}

/// Packed output byte size and trailing bit slots for a bitunpack run.
struct BitunpackPackedSize {
    size_t dstSize   = 0;
    size_t remNbBits = 0;
};

/**
 * Computes packed output byte size and trailing unused bit slots `[0, 7]` for
 * @p numElts elements of @p nbBits bits. Returns false if `numElts * nbBits`
 * overflows `size_t`.
 */
ZL_GPU_BITUNPACK_HOST_DEVICE_INLINE constexpr bool computeBitunpackPackedSize(
        size_t numElts,
        uint8_t nbBits,
        BitunpackPackedSize& out)
{
    if (nbBits != 0u && numElts > (~size_t{ 0 }) / nbBits) {
        return false;
    }
    const size_t totalBits = numElts * static_cast<size_t>(nbBits);
    const size_t remMod    = totalBits % 8u;
    out.dstSize            = totalBits / 8u + (remMod != 0u ? 1u : 0u);
    out.remNbBits          = remMod == 0u ? 0u : 8u - remMod;
    return true;
}

/**
 * Describes one bitunpack decode run, or one output-byte slice of it.
 *
 * @c src_d always points at element 0 of the run's numeric input in device
 * memory. @c dst_d points at output byte @c byteOffset of the run in device
 * memory, so a slice covers output bytes `[byteOffset, byteOffset + numBytes)`
 * by writing `dst_d[0, numBytes)`. Both pointers may start at any byte offset.
 * @c tailOrMask is non-zero only on the slice that produces the final byte of a
 * run with a 2-byte codec header.
 */
struct BitunpackRange {
    const uint8_t* src_d = nullptr;
    uint8_t* dst_d       = nullptr;
    size_t nbElts        = 0;
    size_t byteOffset    = 0;
    size_t numBytes      = 0;
    uint8_t eltWidth     = 0;
    uint8_t nbBits       = 0;
    uint8_t tailOrMask   = 0;
    uint8_t reserved     = 0;

    /// Peels the first min(n, numBytes) output bytes into a slice and advances
    /// this range past them. Only the final slice keeps @c tailOrMask, and an
    /// exhausted range clears its @c tailOrMask.
    ZL_GPU_BITUNPACK_HOST_DEVICE_INLINE BitunpackRange peel(size_t n)
    {
        n                    = n < numBytes ? n : numBytes;
        BitunpackRange slice = *this;
        slice.numBytes       = n;
        if (n < numBytes) {
            slice.tailOrMask = 0;
        } else {
            tailOrMask = 0;
        }
        dst_d += n;
        byteOffset += n;
        numBytes -= n;
        return slice;
    }
};

/**
 * Loads numeric element @p idx of width @p eltWidth bytes (1, 2, 4, or 8) in
 * little-endian byte order from @p src at any byte alignment.
 */
ZL_GPU_BITUNPACK_HOST_DEVICE_INLINE uint64_t loadBitunpackNumericEltUnaligned(
        const uint8_t* src,
        size_t idx,
        uint8_t eltWidth)
{
    const uint8_t* const p = src + idx * eltWidth;
    switch (eltWidth) {
        case 1:
            return p[0];
        case 2:
            return static_cast<uint64_t>(p[0])
                    | (static_cast<uint64_t>(p[1]) << 8);
        case 4:
            return static_cast<uint64_t>(p[0])
                    | (static_cast<uint64_t>(p[1]) << 8)
                    | (static_cast<uint64_t>(p[2]) << 16)
                    | (static_cast<uint64_t>(p[3]) << 24);
        case 8:
            return static_cast<uint64_t>(p[0])
                    | (static_cast<uint64_t>(p[1]) << 8)
                    | (static_cast<uint64_t>(p[2]) << 16)
                    | (static_cast<uint64_t>(p[3]) << 24)
                    | (static_cast<uint64_t>(p[4]) << 32)
                    | (static_cast<uint64_t>(p[5]) << 40)
                    | (static_cast<uint64_t>(p[6]) << 48)
                    | (static_cast<uint64_t>(p[7]) << 56);
        default:
            return 0;
    }
}

/**
 * Packs four 1-bit values held in the low bit of each byte of @p fourBytes
 * into bits `[0, 4)` of the returned word.
 */
ZL_GPU_BITUNPACK_HOST_DEVICE_INLINE constexpr uint32_t packBitunpack4x1To4(
        uint32_t fourBytes)
{
    return ((fourBytes & 0x01010101u) * 0x01020408u) >> 24;
}

/**
 * Packs four 2-bit values held in the low two bits of each byte of @p fourBytes
 * into bits `[0, 8)` of the returned word.
 */
ZL_GPU_BITUNPACK_HOST_DEVICE_INLINE constexpr uint32_t packBitunpack4x2To8(
        uint32_t fourBytes)
{
    uint32_t x = fourBytes & 0x03030303u;
    x          = (x | (x >> 6)) & 0x000f000fu;
    return (x | (x >> 12)) & 0xffu;
}

/**
 * Packs four 4-bit values held in the low four bits of each byte of
 * @p fourBytes into bits `[0, 16)` of the returned word.
 */
ZL_GPU_BITUNPACK_HOST_DEVICE_INLINE constexpr uint32_t packBitunpack4x4To16(
        uint32_t fourBytes)
{
    uint32_t x = fourBytes & 0x0f0f0f0fu;
    x          = (x | (x >> 4)) & 0x00ff00ffu;
    return (x | (x >> 8)) & 0xffffu;
}

/**
 * Packs four values of @p nbBits bits (`nbBits` in `[1, 7]`) held in the low
 * bits of each byte of @p fourBytes into bits `[0, 4 * nbBits)` of the returned
 * word. High bits above @p nbBits in each byte are masked.
 */
ZL_GPU_BITUNPACK_HOST_DEVICE_INLINE constexpr uint32_t packBitunpack4Bytes(
        uint32_t fourBytes,
        uint8_t nbBits)
{
    const uint32_t mask = (1u << nbBits) - 1u;
    return (fourBytes & mask) | (((fourBytes >> 8) & mask) << nbBits)
            | (((fourBytes >> 16) & mask) << (2u * nbBits))
            | (((fourBytes >> 24) & mask) << (3u * nbBits));
}

/**
 * Packs four values of @p nbBits bits (`nbBits` in `[1, 15]`) held in the four
 * 16-bit lanes of @p fourU16 into bits `[0, 4 * nbBits)` of the returned word.
 * High bits above @p nbBits in each lane are masked.
 */
ZL_GPU_BITUNPACK_HOST_DEVICE_INLINE constexpr uint64_t packBitunpack4xU16(
        uint64_t fourU16,
        uint8_t nbBits)
{
    const uint64_t mask = (uint64_t{ 1 } << nbBits) - 1u;
    return (fourU16 & mask) | (((fourU16 >> 16) & mask) << nbBits)
            | (((fourU16 >> 32) & mask) << (2u * nbBits))
            | (((fourU16 >> 48) & mask) << (3u * nbBits));
}

/**
 * Packs four values of @p nbBits bits (`nbBits` in `[1, 15]`) into bits
 * `[0, 4 * nbBits)` of the returned word. High bits above @p nbBits are masked.
 */
ZL_GPU_BITUNPACK_HOST_DEVICE_INLINE constexpr uint64_t packBitunpack4xU32(
        uint32_t a,
        uint32_t b,
        uint32_t c,
        uint32_t d,
        uint8_t nbBits)
{
    const uint64_t mask = (uint64_t{ 1 } << nbBits) - 1u;
    return (static_cast<uint64_t>(a) & mask)
            | ((static_cast<uint64_t>(b) & mask) << nbBits)
            | ((static_cast<uint64_t>(c) & mask) << (2u * nbBits))
            | ((static_cast<uint64_t>(d) & mask) << (3u * nbBits));
}

/**
 * Packs four 24-bit values (@p a, @p b, @p c, @p d) into three consecutive
 * little-endian 32-bit words (@p w0, @p w1, @p w2). High bits above bit 23 are
 * masked.
 */
ZL_GPU_BITUNPACK_HOST_DEVICE_INLINE constexpr void packBitunpack4x24To96(
        uint32_t a,
        uint32_t b,
        uint32_t c,
        uint32_t d,
        uint32_t& w0,
        uint32_t& w1,
        uint32_t& w2)
{
    const uint32_t ma = a & 0x00ffffffu;
    const uint32_t mb = b & 0x00ffffffu;
    const uint32_t mc = c & 0x00ffffffu;
    const uint32_t md = d & 0x00ffffffu;
    w0                = ma | (mb << 24);
    w1                = (mb >> 8) | (mc << 16);
    w2                = (mc >> 16) | (md << 8);
}

/**
 * Packs one output byte starting at element cursor `(eltIdx, bitInElt)` using
 * element reader @p readElt (`uint64_t(size_t)`). High bits above @p nbBits are
 * masked, and bits past @p nbElts are zero-filled.
 */
template <typename ReadElt>
ZL_GPU_BITUNPACK_HOST_DEVICE_INLINE uint8_t packBitunpackByteFrom(
        size_t nbElts,
        uint8_t nbBits,
        size_t eltIdx,
        uint32_t bitInElt,
        ReadElt&& readElt)
{
    const uint64_t eltMask = bitunpackLowMask64(nbBits);
    uint32_t outByte       = 0;
    uint32_t outBit        = 0;
    while (outBit < 8u && eltIdx < nbElts) {
        const uint64_t val   = readElt(eltIdx) & eltMask;
        const uint32_t chunk = static_cast<uint32_t>(val >> bitInElt);
        outByte |= chunk << outBit;
        outBit += static_cast<uint32_t>(nbBits) - bitInElt;
        bitInElt = 0;
        ++eltIdx;
    }
    return static_cast<uint8_t>(outByte);
}

/**
 * Packs one full interior 32-bit output word starting at element cursor
 * `(eltIdx, bitInElt)` using element reader @p readElt (`uint64_t(size_t)`).
 *
 * Caller must ensure all 32 output bits lie within `nbElts * nbBits` and
 * `bitInElt < nbBits` with `nbBits` in `[1, 64]`. High bits above @p nbBits are
 * masked.
 */
template <typename ReadElt>
ZL_GPU_BITUNPACK_HOST_DEVICE_INLINE uint32_t packBitunpackWord32From(
        uint8_t nbBits,
        size_t eltIdx,
        uint32_t bitInElt,
        ReadElt&& readElt)
{
    const uint64_t eltMask = bitunpackLowMask64(nbBits);
    uint32_t outWord =
            static_cast<uint32_t>((readElt(eltIdx) & eltMask) >> bitInElt);
    uint32_t outBit = static_cast<uint32_t>(nbBits) - bitInElt;
    ++eltIdx;
    while (outBit < 32u) {
        const uint64_t val = readElt(eltIdx) & eltMask;
        outWord |= static_cast<uint32_t>(val) << outBit;
        outBit += nbBits;
        ++eltIdx;
    }
    return outWord;
}

/**
 * Packs one full interior 64-bit output word starting at element cursor
 * `(eltIdx, bitInElt)` using element reader @p readElt (`uint64_t(size_t)`).
 *
 * Caller must ensure all 64 output bits lie within `nbElts * nbBits` and
 * `bitInElt < nbBits` with `nbBits` in `[1, 64]`. High bits above @p nbBits are
 * masked.
 */
template <typename ReadElt>
ZL_GPU_BITUNPACK_HOST_DEVICE_INLINE uint64_t packBitunpackWord64From(
        uint8_t nbBits,
        size_t eltIdx,
        uint32_t bitInElt,
        ReadElt&& readElt)
{
    const uint64_t eltMask = bitunpackLowMask64(nbBits);
    uint64_t outWord       = (readElt(eltIdx) & eltMask) >> bitInElt;
    uint32_t outBit        = static_cast<uint32_t>(nbBits) - bitInElt;
    ++eltIdx;
    while (outBit < 64u) {
        const uint64_t val = readElt(eltIdx) & eltMask;
        outWord |= val << outBit;
        outBit += nbBits;
        ++eltIdx;
    }
    return outWord;
}

/**
 * Packs one full interior 64-bit output word for `nbBits` in `[32, 64]` with
 * zero loops (at most 3 element reads). High bits above @p nbBits are masked.
 */
template <typename ReadElt>
ZL_GPU_BITUNPACK_HOST_DEVICE_INLINE uint64_t packBitunpackWord64HiBitsFrom(
        uint8_t nbBits,
        size_t eltIdx,
        uint32_t bitInElt,
        ReadElt&& readElt)
{
    const uint64_t eltMask = bitunpackLowMask64(nbBits);
    const uint32_t b1      = static_cast<uint32_t>(nbBits) - bitInElt;
    const uint64_t v0      = readElt(eltIdx) & eltMask;
    uint64_t outWord       = v0 >> bitInElt;
    if (b1 < 64u) {
        const uint64_t v1 = readElt(eltIdx + 1u) & eltMask;
        outWord |= v1 << b1;
        const uint32_t b2 = b1 + nbBits;
        if (b2 < 64u) {
            const uint64_t v2 = readElt(eltIdx + 2u) & eltMask;
            outWord |= v2 << b2;
        }
    }
    return outWord;
}

/**
 * Packs one full interior 64-bit output word for `nbBits` in `[16, 31]` with
 * zero loops (3 unconditional reads and up to 2 conditional reads). High bits
 * above @p nbBits are masked.
 */
template <typename ReadElt>
ZL_GPU_BITUNPACK_HOST_DEVICE_INLINE uint64_t packBitunpackWord64MidBitsFrom(
        uint8_t nbBits,
        size_t eltIdx,
        uint32_t bitInElt,
        ReadElt&& readElt)
{
    const uint64_t eltMask = bitunpackLowMask64(nbBits);
    const uint32_t b1      = static_cast<uint32_t>(nbBits) - bitInElt;
    const uint32_t b2      = b1 + nbBits;
    const uint32_t b3      = b2 + nbBits;
    const uint32_t b4      = b3 + nbBits;
    // For nbBits in [16, 31], b2 <= 62 < 64, so elements 0, 1, 2 always
    // contribute.
    const uint64_t v0 = readElt(eltIdx) & eltMask;
    const uint64_t v1 = readElt(eltIdx + 1u) & eltMask;
    const uint64_t v2 = readElt(eltIdx + 2u) & eltMask;
    uint64_t outWord  = (v0 >> bitInElt) | (v1 << b1) | (v2 << b2);
    if (b3 < 64u) {
        const uint64_t v3 = readElt(eltIdx + 3u) & eltMask;
        outWord |= v3 << b3;
        if (b4 < 64u) {
            const uint64_t v4 = readElt(eltIdx + 4u) & eltMask;
            outWord |= v4 << b4;
        }
    }
    return outWord;
}

/**
 * Packs one full interior 32-bit output word for `nbBits` in `[8, 15]` with
 * zero loops (3 unconditional reads and up to 2 conditional reads). High bits
 * above @p nbBits are masked.
 */
template <typename ReadElt>
ZL_GPU_BITUNPACK_HOST_DEVICE_INLINE uint32_t packBitunpackWord32LowBitsFrom(
        uint8_t nbBits,
        size_t eltIdx,
        uint32_t bitInElt,
        ReadElt&& readElt)
{
    const uint32_t eltMask = (uint32_t{ 1 } << nbBits) - 1u;
    const uint32_t b1      = static_cast<uint32_t>(nbBits) - bitInElt;
    const uint32_t b2      = b1 + nbBits;
    const uint32_t b3      = b2 + nbBits;
    const uint32_t b4      = b3 + nbBits;
    // For nbBits in [8, 15], b2 <= 30 < 32, so elements 0, 1, 2 always
    // contribute.
    const uint32_t v0 = static_cast<uint32_t>(readElt(eltIdx)) & eltMask;
    const uint32_t v1 = static_cast<uint32_t>(readElt(eltIdx + 1u)) & eltMask;
    const uint32_t v2 = static_cast<uint32_t>(readElt(eltIdx + 2u)) & eltMask;
    uint32_t outWord  = (v0 >> bitInElt) | (v1 << b1) | (v2 << b2);
    if (b3 < 32u) {
        const uint32_t v3 =
                static_cast<uint32_t>(readElt(eltIdx + 3u)) & eltMask;
        outWord |= v3 << b3;
        if (b4 < 32u) {
            const uint32_t v4 =
                    static_cast<uint32_t>(readElt(eltIdx + 4u)) & eltMask;
            outWord |= v4 << b4;
        }
    }
    return outWord;
}

/**
 * Packs two consecutive full interior 64-bit output words (@p outLo, @p outHi)
 * starting at element cursor `(eltIdx, bitInElt)` using element reader
 * @p readElt (`uint64_t(size_t)`), carrying any straddling element across the
 * 64-bit word boundary without re-reading it.
 *
 * Caller must ensure all 128 output bits lie within `nbElts * nbBits` and
 * `bitInElt < nbBits` with `nbBits` in `[1, 64]`.
 */
template <typename ReadElt>
ZL_GPU_BITUNPACK_HOST_DEVICE_INLINE void packBitunpackWord128From(
        uint8_t nbBits,
        size_t eltIdx,
        uint32_t bitInElt,
        ReadElt&& readElt,
        uint64_t& outLo,
        uint64_t& outHi)
{
    const uint64_t eltMask = bitunpackLowMask64(nbBits);
    uint64_t w0            = (readElt(eltIdx) & eltMask) >> bitInElt;
    uint32_t outBit        = static_cast<uint32_t>(nbBits) - bitInElt;
    ++eltIdx;
    uint64_t carry     = 0;
    uint32_t carryBits = 0;
    while (outBit < 64u) {
        const uint64_t val = readElt(eltIdx) & eltMask;
        w0 |= val << outBit;
        ++eltIdx;
        const uint32_t nextBit = outBit + nbBits;
        if (nextBit >= 64u) {
            if (nextBit > 64u) {
                carry     = val >> (64u - outBit);
                carryBits = nextBit - 64u;
            }
            break;
        }
        outBit = nextBit;
    }
    uint64_t w1 = carry;
    outBit      = carryBits;
    while (outBit < 64u) {
        const uint64_t val = readElt(eltIdx) & eltMask;
        w1 |= val << outBit;
        outBit += nbBits;
        ++eltIdx;
    }
    outLo = w0;
    outHi = w1;
}

} // namespace openzl::gpu
