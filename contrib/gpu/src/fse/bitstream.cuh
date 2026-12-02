// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

// Readers of FSE and Huffman bitstreams, the GPU counterpart of OpenZL's
// fse/bitstream.h.

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "contrib/gpu/src/common/bits.cuh"
#include "contrib/gpu/src/common/mem.cuh"

namespace openzl::gpu::fse {

// -----------------------------------------------------------------------------
// Backward bit reader, with the semantics of libzstd's BIT_DStream_t.
// -----------------------------------------------------------------------------

/**
 * Reads a backward bitstream at [start, start + size).
 *
 * The container holds the 8 bytes at @c start + @c bytePos (zero beyond the
 * stream when the stream is shorter than 8 bytes). @c consumed counts bits
 * taken from the top of the container. Bits below the stream start read as
 * zero. The stream is exactly consumed when @c bytePos is 0 and @c consumed
 * is 64; it has overflowed when @c consumed exceeds 64 at @c bytePos 0.
 */
struct BackwardBitReader {
    const uint8_t* start;
    const uint8_t* lo; // readable range for the wide loads
    const uint8_t* hi;
    uint64_t container;
    int32_t bytePos;
    int32_t consumed;

    /// @returns false if @p size is 0 or the last byte has no end mark.
    __device__ __forceinline__ bool init(
            const uint8_t* s,
            size_t size,
            const uint8_t* rangeLo,
            const uint8_t* rangeHi)
    {
        start = s;
        lo    = rangeLo;
        hi    = rangeHi;
        if (size < 1) {
            return false;
        }
        const uint32_t lastByte = loadByte(s + size - 1);
        if (lastByte == 0) {
            return false;
        }
        if (size >= 8) {
            bytePos   = (int32_t)(size - 8);
            container = loadLE64(s + bytePos, lo, hi);
            consumed  = 8 - highbit32(lastByte);
        } else {
            bytePos   = 0;
            container = loadBytesLE(s, (int)size);
            consumed  = 8 - highbit32(lastByte) + (int32_t)(8 - size) * 8;
        }
        return true;
    }

    /// The next @p n bits (0 to 57), zero-filled below the stream start.
    __device__ __forceinline__ uint64_t peek(int n) const
    {
        const uint64_t top = consumed < 64 ? container << consumed : 0;
        return (top >> 1) >> (63 - n);
    }

    __device__ __forceinline__ void skip(int n)
    {
        consumed += n;
    }

    __device__ __forceinline__ uint64_t read(int n)
    {
        const uint64_t v = peek(n);
        skip(n);
        return v;
    }

    /// Refills the container. Afterwards at least 57 bits are buffered,
    /// unless the stream start is within reach.
    __device__ __forceinline__ void refill()
    {
        if (consumed > 64) {
            return; // overflowed: stays overflowed
        }
        int32_t nbBytes = consumed >> 3;
        if (nbBytes > bytePos) {
            nbBytes = bytePos;
        }
        if (nbBytes == 0) {
            return;
        }
        bytePos -= nbBytes;
        consumed -= nbBytes * 8;
        container = loadLE64(start + bytePos, lo, hi);
    }

    __device__ __forceinline__ bool exactlyConsumed() const
    {
        return bytePos == 0 && consumed == 64;
    }

    __device__ __forceinline__ bool overflowed() const
    {
        return bytePos == 0 && consumed > 64;
    }

    /// Unread bits; negative after an overflow.
    __device__ __forceinline__ int64_t bitsLeft() const
    {
        return (int64_t)bytePos * 8 + 64 - consumed;
    }
};

// -----------------------------------------------------------------------------
// Sequence bitstream reader: counting container over a register window.
// -----------------------------------------------------------------------------

/**
 * Backward reader for the sequence and Huffman loops. `consumed` counts bits
 * taken from the top of the container: the 8 bytes at `base` + `pOff`
 * (libzstd's BIT_DStream_t semantics). The container comes from a window of
 * two aligned words (`wa` at `base` + `aOff`, `wb` 8 bytes above). The word
 * below the window is loaded into `wn` when the window slides, and the cache
 * line below that word is prefetched into L1 when the window enters it. A
 * warp waits for the latest load into `wn` of any of its lanes at the next
 * refill, so that load must hit L1. Offsets are 32-bit, relative to the
 * aligned word that holds the stream start.
 */
struct SeqBitReader {
    const uint8_t* base;
    uint64_t wa;
    uint64_t wb;
    uint64_t wn;
    uint64_t c0;
    uint32_t pOff;
    uint32_t aOff;
    uint32_t startOff;
    uint32_t consumed;
    uint32_t belowMin; // smallest `aOff` whose word below is readable

    /// @returns false if @p size is 0 or the last byte has no end mark.
    __device__ __forceinline__ bool init(
            const uint8_t* s,
            size_t size,
            const uint8_t* rangeLo,
            const uint8_t* rangeHi)
    {
        (void)rangeHi;
        if (size < 1) {
            return false;
        }
        const uint32_t lastByte = loadByte(s + size - 1);
        if (lastByte == 0) {
            return false;
        }
        base = reinterpret_cast<const uint8_t*>(
                reinterpret_cast<uintptr_t>(s) & ~uintptr_t{ 7 });
        // `base` is at most 7 bytes below `rangeLo`; then the word at `base`
        // is not readable, and neither is any word below `aOff` = 8.
        belowMin              = base >= rangeLo ? 8 : 16;
        startOff              = (uint32_t)(s - base);
        const uint32_t endOff = startOff + (uint32_t)size;
        if (size >= 8) {
            pOff     = endOff - 8;
            consumed = 8 - highbit32(lastByte);
        } else {
            pOff     = startOff;
            consumed = 8 - highbit32(lastByte) + (uint32_t)(8 - size) * 8;
        }
        aOff = pOff & ~7u;
        // Bytes at or above the stream end read as zero (libzstd zero-fills a
        // stream shorter than 8 bytes); a longer stream never reads them.
        const uint8_t* const end = s + size;
        wa                       = loadWordClamped(
                reinterpret_cast<const uint64_t*>(base + aOff), rangeLo, end);
        wb = loadWordClamped(
                reinterpret_cast<const uint64_t*>(base + aOff + 8),
                rangeLo,
                end);
        wn = 0;
        if (aOff >= belowMin) {
            wn = __ldg(reinterpret_cast<const uint64_t*>(base + aOff - 8));
        }
        if (aOff >= belowMin + 128) {
            prefetchL1(base + aOff - 136);
        }
        assemble();
        return true;
    }

    __device__ __forceinline__ static void prefetchL1(const uint8_t* p)
    {
        asm volatile("prefetch.global.L1 [%0];" ::"l"(p));
    }

    __device__ __forceinline__ void assemble()
    {
        const uint32_t sh = (pOff - aOff) * 8; // 0 to 56
        c0                = (wa >> sh) | ((wb << 1) << (63 - sh));
    }

    /// Reads @p n bits (0 to 32).
    __device__ __forceinline__ uint32_t read(uint32_t n)
    {
        const uint32_t top = (uint32_t)((c0 << (consumed & 63)) >> 32);
        consumed += n;
        return __funnelshift_rc(top, 0u, 32 - n);
    }

    /// The next @p n bits (1 to 32) without consuming them.
    __device__ __forceinline__ uint32_t peek(uint32_t n) const
    {
        const uint32_t top = (uint32_t)((c0 << (consumed & 63)) >> 32);
        return top >> (32 - n);
    }

    __device__ __forceinline__ void skip(uint32_t n)
    {
        consumed += n;
    }

    /// Moves down by the consumed whole bytes. Afterwards at least 57 bits
    /// are buffered, unless the stream start is within reach.
    __device__ __forceinline__ void refill()
    {
        // Branch-free: an overflowed stream (more than 64 bits consumed at
        // the start) stays put.
        const uint32_t nb =
                consumed > 64 ? 0 : min(consumed >> 3, pOff - startOff);
        pOff -= nb;
        consumed -= nb * 8;
        const bool slide = pOff < aOff;
        wb               = slide ? wa : wb;
        wa               = slide ? wn : wa;
        aOff -= slide ? 8 : 0;
        // Below the readable range `wn` keeps a stale word; it then holds
        // only bytes below the stream start, which a valid stream never
        // reads.
        if (slide && aOff >= belowMin) {
            wn = __ldg(reinterpret_cast<const uint64_t*>(base + aOff - 8));
            const uint32_t lineOff =
                    ((uint32_t)reinterpret_cast<uintptr_t>(base) + aOff) & 127;
            if (lineOff == 0 && aOff >= belowMin + 128) {
                prefetchL1(base + aOff - 136);
            }
        }
        assemble();
    }

    __device__ __forceinline__ bool exactlyConsumed() const
    {
        return pOff == startOff && consumed == 64;
    }
};

// -----------------------------------------------------------------------------
// Forward bit reader for FSE table descriptions (libzstd FSE_readNCount).
// -----------------------------------------------------------------------------

struct ForwardBitReader {
    const uint8_t* src;
    size_t size;
    size_t bitPos;

    /// The next @p n bits (n <= 25), LSB first, zero beyond the end.
    __device__ __forceinline__ uint32_t peek(int n) const
    {
        const size_t byte = bitPos >> 3;
        uint64_t v        = 0;
        for (int i = 0; i < 5; ++i) {
            if (byte + i < size) {
                v |= (uint64_t)loadByte(src + byte + i) << (8 * i);
            }
        }
        return (uint32_t)((v >> (bitPos & 7)) & ((1u << n) - 1));
    }

    __device__ __forceinline__ uint32_t read(int n)
    {
        const uint32_t v = peek(n);
        bitPos += n;
        return v;
    }
};

} // namespace openzl::gpu::fse
