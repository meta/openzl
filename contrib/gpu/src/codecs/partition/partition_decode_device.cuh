// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "contrib/gpu/src/common/failure_word.cuh"
#include "openzl/codecs/zl_partition.h"
#include "openzl/zl_errors_types.h"

namespace openzl::gpu::partition_detail {

constexpr uint32_t kWarpSize           = 32;
constexpr uint32_t kWarpMask           = 0xFFFFFFFFu;
constexpr uint32_t kSmallThreads       = 128;
constexpr uint32_t kSmallWarpsPerBlock = kSmallThreads / kWarpSize;
constexpr uint32_t kTileThreads        = 256;
constexpr uint32_t kTileWarpsPerBlock  = kTileThreads / kWarpSize;
constexpr uint32_t kEltsPerLane        = 4;
constexpr uint32_t kWarpChunkElts      = kWarpSize * kEltsPerLane; // 128
constexpr uint32_t kChunksPerWarpTile  = 4;
constexpr uint32_t kWarpTileElts       = kWarpChunkElts * kChunksPerWarpTile;
constexpr uint64_t kTileElts           = kTileWarpsPerBlock * kWarpTileElts;
constexpr uint64_t kLargeRunThreshold  = kTileElts;
constexpr uint32_t kMaxGridBlocks      = 65535;
constexpr uint64_t kTileOobFlag        = uint64_t{ 1 } << 63;

static_assert(kTileElts == 4096);

/**
 * Fixed 64-byte descriptor unit stored in @c descriptors_h and uploaded
 * directly to the prefix of @c scratch_d.
 *
 * Each non-empty run occupies one @c PartitionRunHeader followed by
 * @c tableSlots 64-byte slots holding compact custom @c bases (packed at
 * @c eltWidth bytes per entry) and @c bits (@c uint8_t per entry). Built-in
 * presets emit zero trailing table slots.
 */
struct alignas(16) PartitionRunHeader {
    const uint8_t* buckets_d;
    const uint8_t* offsets_d;
    void* dst_d;
    uint64_t numElts;
    uint64_t offsetsSize;
    uint64_t reportRank;
    uint32_t frameIndex;
    uint16_t numPartitions;
    uint8_t eltWidth;
    int8_t preset;
    uint32_t tableSlots;
    uint8_t maxBits;
    uint8_t reserved[3];
};
static_assert(sizeof(PartitionRunHeader) == 64);
static_assert(alignof(PartitionRunHeader) == 16);

/// Per-large-run metadata linking a tile range to its descriptor slot.
struct alignas(4) LargeRunMeta {
    uint32_t slotOffset;
    uint32_t firstTile;
    uint32_t endTile;
    uint32_t reserved;
};
static_assert(sizeof(LargeRunMeta) == 16);
static_assert(alignof(LargeRunMeta) == 4);

// ---------------------------------------------------------------------------
// Device helpers: bitfield masking, preset/custom lookup, bounded aligned bit
// extraction, per-element decode, vectorized stores, and warp/block scans.
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t maskLowBits32(uint32_t val, uint32_t nbBits)
{
    uint32_t out = 0;
    asm("bfe.u32 %0, %1, 0, %2;" : "=r"(out) : "r"(val), "r"(nbBits));
    return out;
}

__device__ __forceinline__ uint64_t maskLowBits64(uint64_t val, uint32_t nbBits)
{
    uint64_t out = 0;
    asm("bfe.u64 %0, %1, 0, %2;" : "=l"(out) : "l"(val), "r"(nbBits));
    return out;
}

static_assert(ZL_PartitionParamsPreset_quantizeOffsets == 0);
static_assert(ZL_PartitionParamsPreset_quantizeLengths == 1);
static_assert(ZL_PartitionParamsPreset_varbyte16 == 2);
static_assert(ZL_PartitionParamsPreset_custom == 3);

template <typename OutT, int kPreset>
__device__ __forceinline__ OutT presetBaseStatic(uint32_t bucket)
{
    if constexpr (kPreset == ZL_PartitionParamsPreset_quantizeOffsets) {
        return static_cast<OutT>(uint32_t{ 1 } << bucket);
    } else if constexpr (kPreset == ZL_PartitionParamsPreset_quantizeLengths) {
        return bucket < 16u
                ? static_cast<OutT>(bucket)
                : static_cast<OutT>(uint32_t{ 1 } << (bucket - 12u));
    } else {
        static_assert(kPreset == ZL_PartitionParamsPreset_varbyte16);
        return bucket == 0u ? OutT{ 0 }
                            : static_cast<OutT>(uint32_t{ 1 } << bucket);
    }
}

template <int kPreset>
__device__ __forceinline__ uint32_t presetBitsStatic(uint32_t bucket)
{
    if constexpr (kPreset == ZL_PartitionParamsPreset_quantizeOffsets) {
        return bucket;
    } else if constexpr (kPreset == ZL_PartitionParamsPreset_quantizeLengths) {
        return bucket < 16u ? 0u : (bucket - 12u);
    } else {
        static_assert(kPreset == ZL_PartitionParamsPreset_varbyte16);
        return bucket <= 1u ? 1u : bucket;
    }
}

__device__ __forceinline__ uint64_t presetBase(int preset, uint32_t bucket)
{
    if (preset == ZL_PartitionParamsPreset_quantizeOffsets) {
        return presetBaseStatic<
                uint64_t,
                ZL_PartitionParamsPreset_quantizeOffsets>(bucket);
    }
    if (preset == ZL_PartitionParamsPreset_quantizeLengths) {
        return presetBaseStatic<
                uint64_t,
                ZL_PartitionParamsPreset_quantizeLengths>(bucket);
    }
    return presetBaseStatic<uint64_t, ZL_PartitionParamsPreset_varbyte16>(
            bucket);
}

__device__ __forceinline__ uint32_t presetBits(int preset, uint32_t bucket)
{
    if (preset == ZL_PartitionParamsPreset_quantizeOffsets) {
        return presetBitsStatic<ZL_PartitionParamsPreset_quantizeOffsets>(
                bucket);
    }
    if (preset == ZL_PartitionParamsPreset_quantizeLengths) {
        return presetBitsStatic<ZL_PartitionParamsPreset_quantizeLengths>(
                bucket);
    }
    return presetBitsStatic<ZL_PartitionParamsPreset_varbyte16>(bucket);
}

template <typename OutT>
__device__ __forceinline__ const OutT* customBasesPtr(
        const PartitionRunHeader* run)
{
    return reinterpret_cast<const OutT*>(run + 1);
}

template <typename OutT>
__device__ __forceinline__ const uint8_t* customBitsPtr(
        const PartitionRunHeader* run)
{
    return reinterpret_cast<const uint8_t*>(
            customBasesPtr<OutT>(run) + run->numPartitions);
}

/**
 * Exact byte-bounded LSB-first bit extraction fallback for the first 0..3 or
 * final 1..11 bytes of @p offsets and truncated bitstreams. Never reads
 * outside [0, offsetsSize).
 */
__device__ __forceinline__ uint64_t extractOffsetBitsTail(
        const uint8_t* __restrict__ offsets,
        uint64_t offsetsSize,
        uint64_t byteOff,
        uint32_t bitInByte,
        uint32_t nbBits)
{
    const uint32_t nBytes = (bitInByte + nbBits + 7u) >> 3;
    if (byteOff >= offsetsSize || nBytes > offsetsSize - byteOff) {
        return 0ull;
    }
    const uint8_t* const p = offsets + byteOff;
    uint64_t lo            = 0;
    const uint32_t loBytes = nBytes < 8u ? nBytes : 8u;
    for (uint32_t k = 0; k < loBytes; ++k) {
        lo |= static_cast<uint64_t>(p[k]) << (k * 8u);
    }
    uint64_t val = lo >> bitInByte;
    if (bitInByte + nbBits > 64u) {
        val |= static_cast<uint64_t>(p[8]) << (64u - bitInByte);
    }
    return maskLowBits64(val, nbBits);
}

/// Extracts @p nbBits (in [0, 32]) LSB-first bits at @p bitOffset from
/// @p offsets[0..offsetsSize-1] using aligned 32-bit loads and __funnelshift_r.
__device__ __forceinline__ uint32_t extractOffsetBits32(
        const uint8_t* __restrict__ offsets,
        uint64_t offsetsSize,
        uint64_t bitOffset,
        uint32_t nbBits)
{
    if (nbBits == 0u || offsetsSize == 0u) {
        return 0u;
    }
    const uint64_t byteOff   = bitOffset >> 3;
    const uint32_t bitInByte = static_cast<uint32_t>(bitOffset & 7u);
    const uintptr_t addr     = reinterpret_cast<uintptr_t>(offsets) + byteOff;
    const uint32_t skew      = static_cast<uint32_t>(addr & 3u);
    if (byteOff >= skew) {
        const uint64_t alignedOff = byteOff - skew;
        if (alignedOff <= offsetsSize && offsetsSize - alignedOff >= 8u) {
            const auto* const words =
                    reinterpret_cast<const uint32_t*>(offsets + alignedOff);
            const uint32_t totalBit = (skew << 3) + bitInByte;
            return maskLowBits32(
                    __funnelshift_r(words[0], words[1], totalBit), nbBits);
        }
    }
    return static_cast<uint32_t>(extractOffsetBitsTail(
            offsets, offsetsSize, byteOff, bitInByte, nbBits));
}

/**
 * Extracts @p nbBits (in [0, 64]) LSB-first bits starting at @p bitOffset from
 * @p offsets[0..offsetsSize-1], matching OpenZL's ZS_BitDStreamFF ordering.
 *
 * Handles arbitrary byte alignment, widths from 0 to 64 bits (including
 * 9-byte spans when bitInByte + nbBits > 64), and exact end-of-buffer bounds
 * without reading past @p offsetsSize.
 */
__device__ __forceinline__ uint64_t extractOffsetBits(
        const uint8_t* __restrict__ offsets,
        uint64_t offsetsSize,
        uint64_t bitOffset,
        uint32_t nbBits)
{
    if (nbBits == 0u || offsetsSize == 0u) {
        return 0ull;
    }
    const uint64_t byteOff   = bitOffset >> 3;
    const uint32_t bitInByte = static_cast<uint32_t>(bitOffset & 7u);
    const uintptr_t addr     = reinterpret_cast<uintptr_t>(offsets) + byteOff;
    const uint32_t skew      = static_cast<uint32_t>(addr & 3u);
    if (byteOff >= skew) {
        const uint64_t alignedOff = byteOff - skew;
        if (alignedOff <= offsetsSize) {
            const uint64_t avail    = offsetsSize - alignedOff;
            const uint32_t totalBit = (skew << 3) + bitInByte;
            if (nbBits <= 32u && avail >= 8u) {
                const auto* const words =
                        reinterpret_cast<const uint32_t*>(offsets + alignedOff);
                return static_cast<uint64_t>(maskLowBits32(
                        __funnelshift_r(words[0], words[1], totalBit), nbBits));
            }
            if (avail >= 12u) {
                const auto* const words =
                        reinterpret_cast<const uint32_t*>(offsets + alignedOff);
                const uint32_t w0   = words[0];
                const uint32_t w1   = words[1];
                const uint32_t w2   = words[2];
                const uint32_t lo32 = __funnelshift_r(w0, w1, totalBit);
                const uint32_t hi32 = __funnelshift_r(w1, w2, totalBit);
                const uint64_t val  = static_cast<uint64_t>(lo32)
                        | (static_cast<uint64_t>(hi32) << 32);
                return maskLowBits64(val, nbBits);
            }
        }
    }
    return extractOffsetBitsTail(
            offsets, offsetsSize, byteOff, bitInByte, nbBits);
}

/// Pure per-element partition decode: reconstructs one unsigned integer from
/// its validated bucket base and offset bitstream position, independent of
/// output storage and kernel launch scheduling.
__device__ __forceinline__ uint64_t decodePartitionElement(
        uint64_t base,
        const uint8_t* __restrict__ offsets,
        uint64_t offsetsSize,
        uint64_t bitOffset,
        uint32_t nbBits)
{
    return base + extractOffsetBits(offsets, offsetsSize, bitOffset, nbBits);
}

/// Fast branchless 32-bit bit extraction from a pre-validated 4-byte-aligned
/// word stream @p chunkWords at 32-bit local bit offset @p bp.
__device__ __forceinline__ uint32_t extractAligned32(
        const uint32_t* __restrict__ chunkWords,
        uint32_t bp,
        uint32_t nbBits)
{
    const uint32_t wi = bp >> 5;
    const uint32_t sh = bp & 31u;
    return maskLowBits32(
            __funnelshift_r(chunkWords[wi], chunkWords[wi + 1u], sh), nbBits);
}

/// Fast branchless 64-bit bit extraction from a pre-validated 4-byte-aligned
/// word stream @p chunkWords at 32-bit local bit offset @p bp (handles 0..64
/// bits including 9-byte unaligned spans).
__device__ __forceinline__ uint64_t extractAligned64(
        const uint32_t* __restrict__ chunkWords,
        uint32_t bp,
        uint32_t nbBits)
{
    const uint32_t wi   = bp >> 5;
    const uint32_t sh   = bp & 31u;
    const uint32_t w0   = chunkWords[wi];
    const uint32_t w1   = chunkWords[wi + 1u];
    const uint32_t w2   = chunkWords[wi + 2u];
    const uint32_t lo32 = __funnelshift_r(w0, w1, sh);
    const uint32_t hi32 = __funnelshift_r(w1, w2, sh);
    const uint64_t val =
            static_cast<uint64_t>(lo32) | (static_cast<uint64_t>(hi32) << 32);
    return maskLowBits64(val, nbBits);
}

/// Warp-uniform 4-element offset extraction. Uses a single warp-level bounds
/// check so interior chunks execute purely in 32-bit local bit coordinates with
/// zero per-lane branch divergence.
template <typename OutT, bool kMaxBitsLe32>
__device__ __forceinline__ void extractWarpOffsets4(
        const uint8_t* __restrict__ offsets,
        uint64_t offsetsSize,
        uint64_t chunkStartBit,
        uint32_t warpSumBits,
        uint32_t laneExclBits,
        uint32_t b0,
        uint32_t b1,
        uint32_t b2,
        uint32_t b3,
        uint32_t laneBits,
        OutT& o0,
        OutT& o1,
        OutT& o2,
        OutT& o3)
{
    if (warpSumBits == 0u || offsetsSize == 0u) {
        o0 = 0;
        o1 = 0;
        o2 = 0;
        o3 = 0;
        return;
    }

    const uint32_t offLead =
            (4u
             - static_cast<uint32_t>(reinterpret_cast<uintptr_t>(offsets) & 3u))
            & 3u;
    const uint64_t startByte       = chunkStartBit >> 3;
    const uint64_t endByte         = (chunkStartBit + warpSumBits) >> 3;
    constexpr uint64_t kGuardBytes = kMaxBitsLe32 ? 8u : 12u;

    if (offsetsSize > offLead && startByte >= offLead && endByte <= offsetsSize
        && (offsetsSize - endByte) >= kGuardBytes) {
        const uint64_t relBase =
                chunkStartBit - (static_cast<uint64_t>(offLead) << 3);
        const auto* const chunkWords =
                reinterpret_cast<const uint32_t*>(offsets + offLead)
                + (relBase >> 5);
        const uint32_t bp0 =
                (static_cast<uint32_t>(relBase) & 31u) + laneExclBits;

        if constexpr (kMaxBitsLe32) {
            if constexpr (sizeof(OutT) == 1) {
                // If every lane in the warp consumes <= 32 bits (typical for
                // u8), extract all 4 offsets from one 2-word funnel shift.
                if (__all_sync(kWarpMask, laneBits <= 32u)) {
                    const uint32_t wi = bp0 >> 5;
                    const uint32_t sh = bp0 & 31u;
                    uint64_t win      = static_cast<uint64_t>(__funnelshift_r(
                            chunkWords[wi], chunkWords[wi + 1u], sh));
                    o0                = static_cast<OutT>(
                            maskLowBits32(static_cast<uint32_t>(win), b0));
                    win >>= b0;
                    o1 = static_cast<OutT>(
                            maskLowBits32(static_cast<uint32_t>(win), b1));
                    win >>= b1;
                    o2 = static_cast<OutT>(
                            maskLowBits32(static_cast<uint32_t>(win), b2));
                    win >>= b2;
                    o3 = static_cast<OutT>(
                            maskLowBits32(static_cast<uint32_t>(win), b3));
                    return;
                }
            }
            if (__all_sync(kWarpMask, laneBits <= 64u)
                && (offsetsSize - endByte) >= 12u) {
                const uint32_t wi = bp0 >> 5;
                const uint32_t sh = bp0 & 31u;
                const uint32_t w0 = chunkWords[wi];
                const uint32_t w1 = chunkWords[wi + 1u];
                const uint32_t w2 = chunkWords[wi + 2u];
                uint64_t win =
                        static_cast<uint64_t>(__funnelshift_r(w0, w1, sh))
                        | (static_cast<uint64_t>(__funnelshift_r(w1, w2, sh))
                           << 32);
                o0 = static_cast<OutT>(
                        maskLowBits32(static_cast<uint32_t>(win), b0));
                win >>= b0;
                o1 = static_cast<OutT>(
                        maskLowBits32(static_cast<uint32_t>(win), b1));
                win >>= b1;
                o2 = static_cast<OutT>(
                        maskLowBits32(static_cast<uint32_t>(win), b2));
                win >>= b2;
                o3 = static_cast<OutT>(
                        maskLowBits32(static_cast<uint32_t>(win), b3));
                return;
            }
            const uint32_t bp1 = bp0 + b0;
            const uint32_t bp2 = bp1 + b1;
            const uint32_t bp3 = bp2 + b2;
            o0 = static_cast<OutT>(extractAligned32(chunkWords, bp0, b0));
            o1 = static_cast<OutT>(extractAligned32(chunkWords, bp1, b1));
            o2 = static_cast<OutT>(extractAligned32(chunkWords, bp2, b2));
            o3 = static_cast<OutT>(extractAligned32(chunkWords, bp3, b3));
            return;
        } else {
            if (__all_sync(kWarpMask, laneBits <= 64u)) {
                const uint32_t wi = bp0 >> 5;
                const uint32_t sh = bp0 & 31u;
                const uint32_t w0 = chunkWords[wi];
                const uint32_t w1 = chunkWords[wi + 1u];
                const uint32_t w2 = chunkWords[wi + 2u];
                uint64_t win =
                        static_cast<uint64_t>(__funnelshift_r(w0, w1, sh))
                        | (static_cast<uint64_t>(__funnelshift_r(w1, w2, sh))
                           << 32);
                o0  = static_cast<OutT>(maskLowBits64(win, b0));
                win = b0 < 64u ? (win >> b0) : 0ull;
                o1  = static_cast<OutT>(maskLowBits64(win, b1));
                win = b1 < 64u ? (win >> b1) : 0ull;
                o2  = static_cast<OutT>(maskLowBits64(win, b2));
                win = b2 < 64u ? (win >> b2) : 0ull;
                o3  = static_cast<OutT>(maskLowBits64(win, b3));
                return;
            }
            const uint32_t bp1 = bp0 + b0;
            const uint32_t bp2 = bp1 + b1;
            const uint32_t bp3 = bp2 + b2;
            o0 = static_cast<OutT>(extractAligned64(chunkWords, bp0, b0));
            o1 = static_cast<OutT>(extractAligned64(chunkWords, bp1, b1));
            o2 = static_cast<OutT>(extractAligned64(chunkWords, bp2, b2));
            o3 = static_cast<OutT>(extractAligned64(chunkWords, bp3, b3));
            return;
        }
    }

    // Exact bounded fallback for start/end boundary chunks and truncated
    // inputs.
    const uint64_t bitPos0 = chunkStartBit + laneExclBits;
    if constexpr (kMaxBitsLe32) {
        o0 = static_cast<OutT>(
                extractOffsetBits32(offsets, offsetsSize, bitPos0, b0));
        o1 = static_cast<OutT>(
                extractOffsetBits32(offsets, offsetsSize, bitPos0 + b0, b1));
        o2 = static_cast<OutT>(extractOffsetBits32(
                offsets, offsetsSize, bitPos0 + b0 + b1, b2));
        o3 = static_cast<OutT>(extractOffsetBits32(
                offsets, offsetsSize, bitPos0 + b0 + b1 + b2, b3));
    } else {
        o0 = static_cast<OutT>(
                extractOffsetBits(offsets, offsetsSize, bitPos0, b0));
        o1 = static_cast<OutT>(
                extractOffsetBits(offsets, offsetsSize, bitPos0 + b0, b1));
        o2 = static_cast<OutT>(
                extractOffsetBits(offsets, offsetsSize, bitPos0 + b0 + b1, b2));
        o3 = static_cast<OutT>(extractOffsetBits(
                offsets, offsetsSize, bitPos0 + b0 + b1 + b2, b3));
    }
}

template <typename OutT>
__device__ __forceinline__ void
storeScalarValue(void* __restrict__ dst, uint64_t idx, OutT value, bool aligned)
{
    if (aligned) {
        static_cast<OutT*>(dst)[idx] = value;
        return;
    }
    uint8_t* const out = static_cast<uint8_t*>(dst) + idx * sizeof(OutT);
#pragma unroll
    for (uint32_t b = 0; b < sizeof(OutT); ++b) {
        out[b] = static_cast<uint8_t>(static_cast<uint64_t>(value) >> (b * 8u));
    }
}

template <uint32_t kWordsPerLane>
__device__ __forceinline__ void storeWarpSkewedWords(
        uint8_t* __restrict__ out,
        const uint32_t (&words)[kWordsPerLane],
        uint32_t lane,
        uint32_t skew)
{
    const uint32_t lead = 4u - skew;
    auto* const aligned = reinterpret_cast<uint32_t*>(out - skew);
    const uint32_t prevLaneLast =
            __shfl_up_sync(kWarpMask, words[kWordsPerLane - 1], 1);

    if (lane == 0u) {
        const uint32_t w0 = words[0];
        for (uint32_t b = 0; b < lead; ++b) {
            out[b] = static_cast<uint8_t>(w0 >> (b * 8u));
        }
    }

    const uint32_t shiftBits = lead * 8u;
    const uint32_t baseWord  = lane * kWordsPerLane;
    if (lane > 0u) {
        aligned[baseWord] = __funnelshift_r(prevLaneLast, words[0], shiftBits);
    }
#pragma unroll
    for (uint32_t j = 1; j < kWordsPerLane; ++j) {
        aligned[baseWord + j] =
                __funnelshift_r(words[j - 1], words[j], shiftBits);
    }

    if (lane == kWarpSize - 1u) {
        const uint32_t wLast = words[kWordsPerLane - 1];
        uint8_t* const tail  = out
                + static_cast<size_t>(kWarpSize) * kWordsPerLane * 4u - skew;
        for (uint32_t b = 0; b < skew; ++b) {
            tail[b] = static_cast<uint8_t>(wLast >> ((lead + b) * 8u));
        }
    }
}

template <typename OutT>
__device__ __forceinline__ void storeWarpGroup4(
        void* __restrict__ dst,
        uint64_t baseIdx,
        OutT v0,
        OutT v1,
        OutT v2,
        OutT v3,
        uint32_t lane)
{
    uint8_t* const out   = static_cast<uint8_t*>(dst) + baseIdx * sizeof(OutT);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(out);

    if constexpr (sizeof(OutT) == 1) {
        const uint32_t pack = static_cast<uint32_t>(v0)
                | (static_cast<uint32_t>(v1) << 8)
                | (static_cast<uint32_t>(v2) << 16)
                | (static_cast<uint32_t>(v3) << 24);
        const uint32_t skew = static_cast<uint32_t>(addr & 3u);
        if (skew == 0u) {
            reinterpret_cast<uint32_t*>(out)[lane] = pack;
        } else {
            const uint32_t words[1] = { pack };
            storeWarpSkewedWords<1>(out, words, lane, skew);
        }
    } else if constexpr (sizeof(OutT) == 2) {
        const uint32_t w0 =
                static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
        const uint32_t w1 =
                static_cast<uint32_t>(v2) | (static_cast<uint32_t>(v3) << 16);
        if ((addr & 7u) == 0u) {
            reinterpret_cast<uint2*>(out)[lane] = make_uint2(w0, w1);
        } else if ((addr & 3u) == 0u) {
            auto* const p = reinterpret_cast<uint32_t*>(out) + lane * 2u;
            p[0]          = w0;
            p[1]          = w1;
        } else {
            const uint32_t words[2] = { w0, w1 };
            storeWarpSkewedWords<2>(
                    out, words, lane, static_cast<uint32_t>(addr & 3u));
        }
    } else if constexpr (sizeof(OutT) == 4) {
        if ((addr & 15u) == 0u) {
            reinterpret_cast<uint4*>(out)[lane] = make_uint4(v0, v1, v2, v3);
        } else if ((addr & 3u) == 0u) {
            auto* const p = reinterpret_cast<uint32_t*>(out) + lane * 4u;
            p[0]          = v0;
            p[1]          = v1;
            p[2]          = v2;
            p[3]          = v3;
        } else {
            const uint32_t words[4] = { v0, v1, v2, v3 };
            storeWarpSkewedWords<4>(
                    out, words, lane, static_cast<uint32_t>(addr & 3u));
        }
    } else {
        if ((addr & 15u) == 0u) {
            auto* const p = reinterpret_cast<uint4*>(out) + lane * 2u;
            p[0]          = make_uint4(
                    static_cast<uint32_t>(v0),
                    static_cast<uint32_t>(v0 >> 32),
                    static_cast<uint32_t>(v1),
                    static_cast<uint32_t>(v1 >> 32));
            p[1] = make_uint4(
                    static_cast<uint32_t>(v2),
                    static_cast<uint32_t>(v2 >> 32),
                    static_cast<uint32_t>(v3),
                    static_cast<uint32_t>(v3 >> 32));
        } else if ((addr & 3u) == 0u) {
            auto* const p = reinterpret_cast<uint32_t*>(out) + lane * 8u;
            p[0]          = static_cast<uint32_t>(v0);
            p[1]          = static_cast<uint32_t>(v0 >> 32);
            p[2]          = static_cast<uint32_t>(v1);
            p[3]          = static_cast<uint32_t>(v1 >> 32);
            p[4]          = static_cast<uint32_t>(v2);
            p[5]          = static_cast<uint32_t>(v2 >> 32);
            p[6]          = static_cast<uint32_t>(v3);
            p[7]          = static_cast<uint32_t>(v3 >> 32);
        } else {
            const uint32_t words[8] = {
                static_cast<uint32_t>(v0), static_cast<uint32_t>(v0 >> 32),
                static_cast<uint32_t>(v1), static_cast<uint32_t>(v1 >> 32),
                static_cast<uint32_t>(v2), static_cast<uint32_t>(v2 >> 32),
                static_cast<uint32_t>(v3), static_cast<uint32_t>(v3 >> 32),
            };
            storeWarpSkewedWords<8>(
                    out, words, lane, static_cast<uint32_t>(addr & 3u));
        }
    }
}

__device__ __forceinline__ uint32_t loadWarpBuckets4(
        const uint8_t* __restrict__ buckets,
        uint64_t baseIdx,
        uint64_t numElts,
        uint32_t lane)
{
    const uint8_t* const p = buckets + baseIdx;
    const uintptr_t addr   = reinterpret_cast<uintptr_t>(p);
    const uint32_t skew    = static_cast<uint32_t>(addr & 3u);
    if (skew == 0u) {
        return reinterpret_cast<const uint32_t*>(p)[lane];
    }
    if (baseIdx >= skew && numElts - (baseIdx - skew) >= kWarpChunkElts + 4u) {
        const auto* const aligned = reinterpret_cast<const uint32_t*>(p - skew);
        const uint32_t w          = aligned[lane];
        const uint32_t next       = __shfl_down_sync(kWarpMask, w, 1);
        const uint32_t hi = lane == kWarpSize - 1u ? aligned[kWarpSize] : next;
        return __funnelshift_r(w, hi, skew * 8u);
    }
    const uint8_t* const q = p + lane * 4u;
    return static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 8)
            | (static_cast<uint32_t>(q[2]) << 16)
            | (static_cast<uint32_t>(q[3]) << 24);
}

__device__ __forceinline__ uint32_t
warpInclusiveScanU32(uint32_t val, uint32_t lane)
{
#pragma unroll
    for (uint32_t delta = 1; delta < kWarpSize; delta <<= 1) {
        const uint32_t n = __shfl_up_sync(kWarpMask, val, delta);
        if (lane >= delta) {
            val += n;
        }
    }
    return val;
}

__device__ __forceinline__ uint64_t
warpInclusiveScanU64(uint64_t val, uint32_t lane)
{
#pragma unroll
    for (uint32_t delta = 1; delta < kWarpSize; delta <<= 1) {
        const uint64_t n = __shfl_up_sync(kWarpMask, val, delta);
        if (lane >= delta) {
            val += n;
        }
    }
    return val;
}

__device__ __forceinline__ uint32_t warpSumU32(uint32_t val)
{
#pragma unroll
    for (uint32_t offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(kWarpMask, val, offset);
    }
    return val;
}

__device__ __forceinline__ uint32_t findLargeRunForTile(
        const LargeRunMeta* __restrict__ largeRuns,
        uint32_t numLarge,
        uint32_t tileIdx)
{
    if (numLarge == 1u) {
        return 0u;
    }
    uint32_t lo = 0u;
    uint32_t hi = numLarge - 1u;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        if (tileIdx < largeRuns[mid].endTile) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    return lo;
}

// kPresetMode: -1 = custom table lookup, 0/1/2 = static preset, 3 = runtime
// preset
template <typename OutT, int kPresetMode, bool kMaxBitsLe32>
__device__ __forceinline__ bool decodeWarpChunk128(
        const PartitionRunHeader& run,
        const OutT* __restrict__ basesTable,
        const uint8_t* __restrict__ bitsTable,
        uint64_t baseIdx,
        uint32_t bkt4,
        uint32_t lane,
        uint64_t& carryBits)
{
    const uint32_t k0       = bkt4 & 0xFFu;
    const uint32_t k1       = (bkt4 >> 8) & 0xFFu;
    const uint32_t k2       = (bkt4 >> 16) & 0xFFu;
    const uint32_t k3       = bkt4 >> 24;
    const uint32_t numParts = run.numPartitions;
    const bool oob          = (numParts < 256u)
            && ((k0 >= numParts) | (k1 >= numParts) | (k2 >= numParts)
                | (k3 >= numParts));
    if (__any_sync(kWarpMask, oob)) {
        return true;
    }

    uint32_t b0, b1, b2, b3;
    OutT base0, base1, base2, base3;
    if constexpr (kPresetMode >= 0 && kPresetMode < 3) {
        b0    = presetBitsStatic<kPresetMode>(k0);
        b1    = presetBitsStatic<kPresetMode>(k1);
        b2    = presetBitsStatic<kPresetMode>(k2);
        b3    = presetBitsStatic<kPresetMode>(k3);
        base0 = presetBaseStatic<OutT, kPresetMode>(k0);
        base1 = presetBaseStatic<OutT, kPresetMode>(k1);
        base2 = presetBaseStatic<OutT, kPresetMode>(k2);
        base3 = presetBaseStatic<OutT, kPresetMode>(k3);
    } else if constexpr (kPresetMode == 3) {
        const int p = run.preset;
        b0          = presetBits(p, k0);
        b1          = presetBits(p, k1);
        b2          = presetBits(p, k2);
        b3          = presetBits(p, k3);
        base0       = static_cast<OutT>(presetBase(p, k0));
        base1       = static_cast<OutT>(presetBase(p, k1));
        base2       = static_cast<OutT>(presetBase(p, k2));
        base3       = static_cast<OutT>(presetBase(p, k3));
    } else {
        b0    = bitsTable[k0];
        b1    = bitsTable[k1];
        b2    = bitsTable[k2];
        b3    = bitsTable[k3];
        base0 = basesTable[k0];
        base1 = basesTable[k1];
        base2 = basesTable[k2];
        base3 = basesTable[k3];
    }

    const uint32_t laneBits      = b0 + b1 + b2 + b3;
    const uint32_t incl          = warpInclusiveScanU32(laneBits, lane);
    const uint32_t excl          = incl - laneBits;
    const uint32_t warpSum       = __shfl_sync(kWarpMask, incl, kWarpSize - 1u);
    const uint64_t chunkStartBit = carryBits;
    carryBits += warpSum;

    OutT o0, o1, o2, o3;
    extractWarpOffsets4<OutT, kMaxBitsLe32>(
            run.offsets_d,
            run.offsetsSize,
            chunkStartBit,
            warpSum,
            excl,
            b0,
            b1,
            b2,
            b3,
            laneBits,
            o0,
            o1,
            o2,
            o3);

    const OutT v0 = static_cast<OutT>(base0 + o0);
    const OutT v1 = static_cast<OutT>(base1 + o1);
    const OutT v2 = static_cast<OutT>(base2 + o2);
    const OutT v3 = static_cast<OutT>(base3 + o3);
    storeWarpGroup4<OutT>(run.dst_d, baseIdx, v0, v1, v2, v3, lane);
    return false;
}

template <typename OutT, int kPresetMode, bool kMaxBitsLe32>
__device__ __forceinline__ bool decodeWarpTail(
        const PartitionRunHeader& run,
        const OutT* __restrict__ basesTable,
        const uint8_t* __restrict__ bitsTable,
        uint64_t startIdx,
        uint64_t endIdx,
        uint32_t lane,
        uint64_t& carryBits)
{
    const bool dstAligned =
            (reinterpret_cast<uintptr_t>(run.dst_d) & (sizeof(OutT) - 1)) == 0;
    const uint32_t numParts = run.numPartitions;

    for (uint64_t baseIdx = startIdx; baseIdx < endIdx; baseIdx += kWarpSize) {
        const uint64_t idx = baseIdx + lane;
        const bool active  = idx < endIdx;
        uint32_t nbBits    = 0;
        OutT baseVal       = 0;
        bool oob           = false;

        if (active) {
            const uint32_t bucket = run.buckets_d[idx];
            if (bucket >= numParts) {
                oob = true;
            } else if constexpr (kPresetMode >= 0 && kPresetMode < 3) {
                nbBits  = presetBitsStatic<kPresetMode>(bucket);
                baseVal = presetBaseStatic<OutT, kPresetMode>(bucket);
            } else if constexpr (kPresetMode == 3) {
                nbBits  = presetBits(run.preset, bucket);
                baseVal = static_cast<OutT>(presetBase(run.preset, bucket));
            } else {
                nbBits  = bitsTable[bucket];
                baseVal = basesTable[bucket];
            }
        }

        if (__any_sync(kWarpMask, oob)) {
            return true;
        }

        const uint32_t incl    = warpInclusiveScanU32(nbBits, lane);
        const uint32_t excl    = incl - nbBits;
        const uint32_t warpSum = __shfl_sync(kWarpMask, incl, kWarpSize - 1u);
        const uint64_t bitPos  = carryBits + excl;
        carryBits += warpSum;

        if (active) {
            OutT val = 0;
            if constexpr (kMaxBitsLe32) {
                val = static_cast<OutT>(
                        baseVal
                        + static_cast<OutT>(extractOffsetBits32(
                                run.offsets_d,
                                run.offsetsSize,
                                bitPos,
                                nbBits)));
            } else {
                val = static_cast<OutT>(decodePartitionElement(
                        static_cast<uint64_t>(baseVal),
                        run.offsets_d,
                        run.offsetsSize,
                        bitPos,
                        nbBits));
            }
            storeScalarValue<OutT>(run.dst_d, idx, val, dstAligned);
        }
    }
    return false;
}

template <typename OutT, int kPresetMode, bool kMaxBitsLe32>
__device__ __forceinline__ bool decodeSmallRunLoop(
        const PartitionRunHeader& run,
        const OutT* __restrict__ basesTable,
        const uint8_t* __restrict__ bitsTable,
        uint32_t lane,
        uint64_t& carryBits)
{
    const uint64_t fullEnd =
            run.numElts & ~static_cast<uint64_t>(kWarpChunkElts - 1u);
#pragma unroll 1
    for (uint64_t baseIdx = 0; baseIdx < fullEnd; baseIdx += kWarpChunkElts) {
        const uint32_t bkt4 =
                loadWarpBuckets4(run.buckets_d, baseIdx, run.numElts, lane);
        if (decodeWarpChunk128<OutT, kPresetMode, kMaxBitsLe32>(
                    run,
                    basesTable,
                    bitsTable,
                    baseIdx,
                    bkt4,
                    lane,
                    carryBits)) {
            return true;
        }
    }
    if (fullEnd < run.numElts) {
        return decodeWarpTail<OutT, kPresetMode, kMaxBitsLe32>(
                run,
                basesTable,
                bitsTable,
                fullEnd,
                run.numElts,
                lane,
                carryBits);
    }
    return false;
}

__device__ __forceinline__ void reportSmallRunOutcome(
        const PartitionRunHeader& run,
        bool runHasOob,
        uint64_t carryBits,
        uint32_t lane,
        FailureOutputs failure)
{
    if (lane == 0u) {
        if (runHasOob) {
            reportDecodeFailure(
                    failure,
                    ZL_ErrorCode_corruption,
                    run.frameIndex,
                    run.reportRank);
        } else {
            const uint64_t totalBytes =
                    (carryBits >> 3) + ((carryBits & 7u) != 0u);
            if (totalBytes > run.offsetsSize) {
                reportDecodeFailure(
                        failure,
                        ZL_ErrorCode_srcSize_tooSmall,
                        run.frameIndex,
                        run.reportRank);
            }
        }
    }
}

} // namespace openzl::gpu::partition_detail
