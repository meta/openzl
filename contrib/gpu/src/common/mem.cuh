// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

// Device reads of little-endian values through the read-only data cache, the
// GPU counterpart of OpenZL's shared/mem.h.

#include <cstdint>

#include <cuda_runtime.h>

namespace openzl::gpu {

/// Reads the byte at @p p in read-only memory.
__device__ __forceinline__ uint32_t loadByte(const uint8_t* p)
{
    return __ldg(p);
}

/// Reads @p n (at most 8) little-endian bytes at @p p, one at a time.
__device__ __forceinline__ uint64_t loadBytesLE(const uint8_t* p, int n)
{
    uint64_t v = 0;
    for (int i = 0; i < n; ++i) {
        v |= (uint64_t)loadByte(p + i) << (8 * i);
    }
    return v;
}

__device__ __forceinline__ uint32_t loadLE16(const uint8_t* p)
{
    return loadByte(p) | (loadByte(p + 1) << 8);
}

__device__ __forceinline__ uint32_t loadLE24(const uint8_t* p)
{
    return loadByte(p) | (loadByte(p + 1) << 8) | (loadByte(p + 2) << 16);
}

__device__ __forceinline__ uint32_t loadLE32(const uint8_t* p)
{
    return (uint32_t)loadBytesLE(p, 4);
}

/**
 * Reads 8 little-endian bytes at @p p, which may be unaligned, with aligned
 * loads. [@p lo, @p hi) is the readable range; it must contain [p, p + 8).
 * Aligned words that cross the range are assembled byte by byte, so the load
 * never touches memory outside the range.
 */
__device__ __forceinline__ uint64_t
loadLE64(const uint8_t* p, const uint8_t* lo, const uint8_t* hi)
{
    const uintptr_t a          = reinterpret_cast<uintptr_t>(p);
    const uintptr_t alignedLo  = a & ~uintptr_t{ 7 };
    const unsigned shift       = (unsigned)(a & 7) * 8;
    const uintptr_t alignedEnd = alignedLo + (shift ? 16 : 8);
    if (alignedLo < reinterpret_cast<uintptr_t>(lo)
        || alignedEnd > reinterpret_cast<uintptr_t>(hi)) {
        return loadBytesLE(p, 8);
    }
    const uint64_t* const q = reinterpret_cast<const uint64_t*>(alignedLo);
    const uint64_t w0       = __ldg(q);
    if (shift == 0) {
        return w0;
    }
    const uint64_t w1 = __ldg(q + 1);
    return (w0 >> shift) | (w1 << (64 - shift));
}

/// The aligned word at @p w; bytes outside [lo, hi) read as zero.
__device__ __forceinline__ uint64_t
loadWordClamped(const uint64_t* w, const uint8_t* lo, const uint8_t* hi)
{
    const uint8_t* const b = reinterpret_cast<const uint8_t*>(w);
    if (b >= lo && b + 8 <= hi) {
        return __ldg(w);
    }
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        if (b + i >= lo && b + i < hi) {
            v |= (uint64_t)loadByte(b + i) << (8 * i);
        }
    }
    return v;
}

} // namespace openzl::gpu
