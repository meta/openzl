// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/bitunpack/decode_bitunpack_kernel.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "contrib/gpu/src/common/cuda_launch.cuh"

namespace openzl::gpu {
namespace {

constexpr uint32_t kWarpSize      = 32u;
constexpr uint32_t kWarpsPerBlock = 4u;
constexpr int kThreads = static_cast<int>(kWarpSize * kWarpsPerBlock);
constexpr uint32_t kMixedCtaWarps = 8u;
constexpr int kMixedCtaThreads   = static_cast<int>(kWarpSize * kMixedCtaWarps);
constexpr uint32_t kFullWarpMask = 0xffffffffu;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr uint32_t kMaxCtasPerRun = 8192u;

// Exact unsigned 32-bit division by d in [2, 64] (Granlund & Montgomery):
//   q = (t1 + ((x - t1) >> 1)) >> shift2, where t1 = __umulhi(mul, x).
struct Div32Magic {
    uint32_t mul;
    uint8_t shift2;
};

constexpr Div32Magic makeDiv32Magic(uint32_t d)
{
    if (d <= 1u) {
        return { 0u, 0u };
    }
    uint32_t l = 0u;
    while ((1u << l) < d) {
        ++l;
    }
    if ((1u << l) == d) {
        return { 0u, static_cast<uint8_t>(l - 1u) };
    }
    const uint64_t num = (uint64_t{ 1 } << 32) * ((1u << l) - d);
    return { static_cast<uint32_t>(num / d + 1u),
             static_cast<uint8_t>(l - 1u) };
}

__device__ __constant__ constexpr Div32Magic kDiv32Table[65] = {
    makeDiv32Magic(0),  makeDiv32Magic(1),  makeDiv32Magic(2),
    makeDiv32Magic(3),  makeDiv32Magic(4),  makeDiv32Magic(5),
    makeDiv32Magic(6),  makeDiv32Magic(7),  makeDiv32Magic(8),
    makeDiv32Magic(9),  makeDiv32Magic(10), makeDiv32Magic(11),
    makeDiv32Magic(12), makeDiv32Magic(13), makeDiv32Magic(14),
    makeDiv32Magic(15), makeDiv32Magic(16), makeDiv32Magic(17),
    makeDiv32Magic(18), makeDiv32Magic(19), makeDiv32Magic(20),
    makeDiv32Magic(21), makeDiv32Magic(22), makeDiv32Magic(23),
    makeDiv32Magic(24), makeDiv32Magic(25), makeDiv32Magic(26),
    makeDiv32Magic(27), makeDiv32Magic(28), makeDiv32Magic(29),
    makeDiv32Magic(30), makeDiv32Magic(31), makeDiv32Magic(32),
    makeDiv32Magic(33), makeDiv32Magic(34), makeDiv32Magic(35),
    makeDiv32Magic(36), makeDiv32Magic(37), makeDiv32Magic(38),
    makeDiv32Magic(39), makeDiv32Magic(40), makeDiv32Magic(41),
    makeDiv32Magic(42), makeDiv32Magic(43), makeDiv32Magic(44),
    makeDiv32Magic(45), makeDiv32Magic(46), makeDiv32Magic(47),
    makeDiv32Magic(48), makeDiv32Magic(49), makeDiv32Magic(50),
    makeDiv32Magic(51), makeDiv32Magic(52), makeDiv32Magic(53),
    makeDiv32Magic(54), makeDiv32Magic(55), makeDiv32Magic(56),
    makeDiv32Magic(57), makeDiv32Magic(58), makeDiv32Magic(59),
    makeDiv32Magic(60), makeDiv32Magic(61), makeDiv32Magic(62),
    makeDiv32Magic(63), makeDiv32Magic(64),
};

__device__ __forceinline__ void
divMod32(uint32_t x, uint8_t d, uint32_t& q, uint32_t& r)
{
    if (d == 1u) {
        q = x;
        r = 0u;
        return;
    }
    const Div32Magic m = kDiv32Table[d];
    const uint32_t t1  = __umulhi(m.mul, x);
    q                  = (t1 + ((x - t1) >> 1)) >> m.shift2;
    r                  = x - q * static_cast<uint32_t>(d);
}

__device__ __forceinline__ void divModBitStart(
        uint64_t bitStart,
        uint8_t nbBits,
        size_t& eltIdx,
        uint32_t& bitInElt)
{
    if (bitStart <= 0xffffffffull) {
        uint32_t q = 0u;
        uint32_t r = 0u;
        divMod32(static_cast<uint32_t>(bitStart), nbBits, q, r);
        eltIdx   = static_cast<size_t>(q);
        bitInElt = r;
    } else {
        eltIdx   = static_cast<size_t>(bitStart / nbBits);
        bitInElt = static_cast<uint32_t>(bitStart % nbBits);
    }
}

__device__ __forceinline__ void advanceCursor(
        size_t& eltIdx,
        uint32_t& bitInElt,
        uint32_t dElt,
        uint32_t dBit,
        uint8_t nbBits)
{
    eltIdx += dElt;
    bitInElt += dBit;
    if (bitInElt >= nbBits) {
        bitInElt -= nbBits;
        ++eltIdx;
    }
}

__device__ __forceinline__ uint4 realignUint4(uint4 lo, uint4 hi, unsigned skew)
{
    const unsigned shift = (skew & 3u) * 8u;
    const auto slide     = [shift](uint32_t w0,
                               uint32_t w1,
                               uint32_t w2,
                               uint32_t w3,
                               uint32_t w4) {
        return make_uint4(
                __funnelshift_r(w0, w1, shift),
                __funnelshift_r(w1, w2, shift),
                __funnelshift_r(w2, w3, shift),
                __funnelshift_r(w3, w4, shift));
    };
    switch (skew >> 2) {
        case 0:
            return slide(lo.x, lo.y, lo.z, lo.w, hi.x);
        case 1:
            return slide(lo.y, lo.z, lo.w, hi.x, hi.y);
        case 2:
            return slide(lo.z, lo.w, hi.x, hi.y, hi.z);
        default:
            return slide(lo.w, hi.x, hi.y, hi.z, hi.w);
    }
}

template <bool Shifted>
__device__ __forceinline__ uint4
loadPacket16(const uint4* __restrict__ alignedSrc, size_t idx, unsigned skew)
{
    if constexpr (!Shifted) {
        return alignedSrc[idx];
    } else {
        return realignUint4(alignedSrc[idx], alignedSrc[idx + 1u], skew);
    }
}

template <uint8_t EltWidth>
__device__ __forceinline__ uint64_t
loadAlignedElt(const uint8_t* __restrict__ src, size_t idx)
{
    if constexpr (EltWidth == 1u) {
        return src[idx];
    } else if constexpr (EltWidth == 2u) {
        return reinterpret_cast<const uint16_t*>(src)[idx];
    } else if constexpr (EltWidth == 4u) {
        return reinterpret_cast<const uint32_t*>(src)[idx];
    } else {
        return reinterpret_cast<const uint64_t*>(src)[idx];
    }
}

template <uint8_t EltWidth>
__device__ __forceinline__ uint64_t loadShiftedInteriorElt(
        const uint8_t* __restrict__ alignedBase,
        unsigned skew,
        size_t idx)
{
    if constexpr (EltWidth == 1u) {
        return alignedBase[idx];
    } else if constexpr (EltWidth == 2u) {
        const auto* const p = reinterpret_cast<const uint16_t*>(alignedBase);
        return static_cast<uint16_t>((p[idx] >> 8) | (p[idx + 1u] << 8));
    } else if constexpr (EltWidth == 4u) {
        const auto* const p = reinterpret_cast<const uint32_t*>(alignedBase);
        return __funnelshift_r(p[idx], p[idx + 1u], skew * 8u);
    } else {
        const auto* const p  = reinterpret_cast<const uint64_t*>(alignedBase);
        const unsigned shift = skew * 8u;
        return (p[idx] >> shift) | (p[idx + 1u] << (64u - shift));
    }
}

// Reads 4 consecutive uint32_t elements (16 bytes) via aligned 128-bit loads.
// Caller guarantees idx >= 4 and idx + 8 <= nbElts.
__device__ __forceinline__ uint4
load4U32AsUint4(const uint8_t* __restrict__ src, size_t idx)
{
    const uintptr_t addr = reinterpret_cast<uintptr_t>(src + idx * 4u);
    const unsigned off   = static_cast<unsigned>(addr & 15u);
    const auto* const p  = reinterpret_cast<const uint4*>(addr - off);
    if (off == 0u) {
        return p[0];
    }
    return realignUint4(p[0], p[1], off);
}

struct BodySpan {
    size_t begin = 0;
    size_t end   = 0;
};

__device__ __forceinline__ void
decodeHeadTailEdges(const BitunpackRange& slice, BodySpan body, uint32_t lane)
{
    const size_t bodyLen   = body.end - body.begin;
    const size_t totalEdge = slice.numBytes - bodyLen;
    if (totalEdge == 0u) {
        return;
    }
    const uint8_t* __restrict__ src = slice.src_d;
    uint8_t* __restrict__ dst       = slice.dst_d;
    const uint8_t eltWidth          = slice.eltWidth;
    const uint8_t nbBits            = slice.nbBits;
    if (nbBits == static_cast<uint8_t>(eltWidth * 8u)) {
        const uint8_t* __restrict__ s = src + slice.byteOffset;
        for (size_t e = lane; e < totalEdge; e += kWarpSize) {
            const size_t i = e < body.begin ? e : e + bodyLen;
            dst[i]         = s[i];
        }
        return;
    }
    for (size_t e = lane; e < totalEdge; e += kWarpSize) {
        const size_t i    = e < body.begin ? e : e + bodyLen;
        size_t eltIdx     = 0;
        uint32_t bitInElt = 0;
        divModBitStart(
                static_cast<uint64_t>(slice.byteOffset + i) * 8u,
                nbBits,
                eltIdx,
                bitInElt);
        uint8_t outByte = packBitunpackByteFrom(
                slice.nbElts,
                nbBits,
                eltIdx,
                bitInElt,
                [src, eltWidth](size_t idx) {
                    return loadBitunpackNumericEltUnaligned(src, idx, eltWidth);
                });
        if (i + 1u == slice.numBytes) {
            outByte |= slice.tailOrMask;
        }
        dst[i] = outByte;
    }
}

__device__ __forceinline__ BodySpan
decodeSliceFullWidthBody(const BitunpackRange& slice, uint32_t lane)
{
    const uint8_t* __restrict__ src = slice.src_d + slice.byteOffset;
    uint8_t* __restrict__ dst       = slice.dst_d;
    const size_t n                  = slice.numBytes;
    if (n < 64u) {
        return { 0u, 0u };
    }
    size_t head = (16u - (reinterpret_cast<uintptr_t>(dst) & 15u)) & 15u;
    const unsigned skew = static_cast<unsigned>(
            reinterpret_cast<uintptr_t>(src + head) & 15u);
    if (skew == 0u) {
        const size_t numVecs = (n - head) / 16u;
        const auto* __restrict__ s4 =
                reinterpret_cast<const uint4*>(src + head);
        auto* __restrict__ d4 = reinterpret_cast<uint4*>(dst + head);
        size_t v              = lane;
        for (; v + kWarpSize < numVecs; v += 2u * kWarpSize) {
            const uint4 a0    = s4[v];
            const uint4 a1    = s4[v + kWarpSize];
            d4[v]             = a0;
            d4[v + kWarpSize] = a1;
        }
        if (v < numVecs) {
            d4[v] = s4[v];
        }
        return { head, head + numVecs * 16u };
    }
    if (slice.byteOffset + head < skew) {
        head += 16u;
    }
    const size_t totalSrcBytes =
            slice.nbElts * static_cast<size_t>(slice.eltWidth);
    const size_t lookahead = 16u - skew;
    const size_t safeRunEnd =
            totalSrcBytes >= lookahead ? totalSrcBytes - lookahead : 0u;
    const size_t sliceLimit = safeRunEnd > slice.byteOffset
            ? min(n, safeRunEnd - slice.byteOffset)
            : 0u;
    if (sliceLimit <= head + 16u) {
        return { 0u, 0u };
    }
    const size_t numVecs = (sliceLimit - head) / 16u;
    const auto* __restrict__ alignedSrc =
            reinterpret_cast<const uint4*>(src + head - skew);
    auto* __restrict__ d4 = reinterpret_cast<uint4*>(dst + head);
    size_t v              = lane;
    for (; v + kWarpSize < numVecs; v += 2u * kWarpSize) {
        const uint4 lo0   = alignedSrc[v];
        const uint4 hi0   = alignedSrc[v + 1u];
        const uint4 lo1   = alignedSrc[v + kWarpSize];
        const uint4 hi1   = alignedSrc[v + kWarpSize + 1u];
        d4[v]             = realignUint4(lo0, hi0, skew);
        d4[v + kWarpSize] = realignUint4(lo1, hi1, skew);
    }
    if (v < numVecs) {
        d4[v] = realignUint4(alignedSrc[v], alignedSrc[v + 1u], skew);
    }
    return { head, head + numVecs * 16u };
}

template <bool Shifted>
__device__ __forceinline__ void decodeU8B1Loop(
        const uint4* __restrict__ alignedSrc,
        unsigned skew,
        uint32_t* __restrict__ dst32,
        size_t numBlocks128,
        uint32_t lane)
{
    const uint32_t srcLane = (lane & 15u) * 2u;
    auto pack16            = [](uint4 p) {
        return packBitunpack4x1To4(p.x) | (packBitunpack4x1To4(p.y) << 4)
                | (packBitunpack4x1To4(p.z) << 8)
                | (packBitunpack4x1To4(p.w) << 12);
    };
    size_t blk = 0;
    for (; blk + 1u < numBlocks128; blk += 2u) {
        const size_t s0 = blk * 64u;
        const size_t s1 = (blk + 1u) * 64u;
        const uint4 p0a = loadPacket16<Shifted>(alignedSrc, s0 + lane, skew);
        const uint4 p1a =
                loadPacket16<Shifted>(alignedSrc, s0 + 32u + lane, skew);
        const uint4 p0b = loadPacket16<Shifted>(alignedSrc, s1 + lane, skew);
        const uint4 p1b =
                loadPacket16<Shifted>(alignedSrc, s1 + 32u + lane, skew);
        const uint32_t b0a = pack16(p0a), b1a = pack16(p1a);
        const uint32_t lo0a = __shfl_sync(kFullWarpMask, b0a, srcLane);
        const uint32_t hi0a = __shfl_sync(kFullWarpMask, b0a, srcLane + 1u);
        const uint32_t lo1a = __shfl_sync(kFullWarpMask, b1a, srcLane);
        const uint32_t hi1a = __shfl_sync(kFullWarpMask, b1a, srcLane + 1u);
        dst32[blk * kWarpSize + lane] =
                (lane < 16u) ? (lo0a | (hi0a << 16)) : (lo1a | (hi1a << 16));
        const uint32_t b0b = pack16(p0b), b1b = pack16(p1b);
        const uint32_t lo0b = __shfl_sync(kFullWarpMask, b0b, srcLane);
        const uint32_t hi0b = __shfl_sync(kFullWarpMask, b0b, srcLane + 1u);
        const uint32_t lo1b = __shfl_sync(kFullWarpMask, b1b, srcLane);
        const uint32_t hi1b = __shfl_sync(kFullWarpMask, b1b, srcLane + 1u);
        dst32[(blk + 1u) * kWarpSize + lane] =
                (lane < 16u) ? (lo0b | (hi0b << 16)) : (lo1b | (hi1b << 16));
    }
    if (blk < numBlocks128) {
        const size_t s0 = blk * 64u;
        const uint32_t b0 =
                pack16(loadPacket16<Shifted>(alignedSrc, s0 + lane, skew));
        const uint32_t b1 = pack16(
                loadPacket16<Shifted>(alignedSrc, s0 + 32u + lane, skew));
        const uint32_t lo0 = __shfl_sync(kFullWarpMask, b0, srcLane);
        const uint32_t hi0 = __shfl_sync(kFullWarpMask, b0, srcLane + 1u);
        const uint32_t lo1 = __shfl_sync(kFullWarpMask, b1, srcLane);
        const uint32_t hi1 = __shfl_sync(kFullWarpMask, b1, srcLane + 1u);
        dst32[blk * kWarpSize + lane] =
                (lane < 16u) ? (lo0 | (hi0 << 16)) : (lo1 | (hi1 << 16));
    }
}

__device__ __forceinline__ BodySpan
decodeSliceU8B1Body(const BitunpackRange& slice, uint32_t lane)
{
    const size_t n = slice.numBytes;
    if (n < 144u) {
        return { 0u, 0u };
    }
    uint8_t* __restrict__ dst = slice.dst_d;
    size_t head = (4u - (reinterpret_cast<uintptr_t>(dst) & 3u)) & 3u;
    const size_t srcByteStart0 = (slice.byteOffset + head) * 8u;
    const unsigned skew        = static_cast<unsigned>(
            reinterpret_cast<uintptr_t>(slice.src_d + srcByteStart0) & 15u);
    if (skew != 0u && srcByteStart0 < skew) {
        head += 4u;
    }
    const size_t srcByteStart = (slice.byteOffset + head) * 8u;
    const size_t lookahead    = skew == 0u ? 0u : (16u - skew);
    const size_t safeSrcEnd =
            slice.nbElts >= lookahead ? slice.nbElts - lookahead : 0u;
    const size_t safeGlobalEnd =
            min(slice.byteOffset + n - 1u, safeSrcEnd / 8u);
    const size_t sliceLimit = safeGlobalEnd > slice.byteOffset
            ? safeGlobalEnd - slice.byteOffset
            : 0u;
    if (sliceLimit <= head + 128u) {
        return { 0u, 0u };
    }
    const size_t numBlocks128 = (sliceLimit - head) / 128u;
    const auto* __restrict__ alignedSrc =
            reinterpret_cast<const uint4*>(slice.src_d + srcByteStart - skew);
    auto* __restrict__ dst32 = reinterpret_cast<uint32_t*>(dst + head);
    if (skew == 0u) {
        decodeU8B1Loop<false>(alignedSrc, 0u, dst32, numBlocks128, lane);
    } else {
        decodeU8B1Loop<true>(alignedSrc, skew, dst32, numBlocks128, lane);
    }
    return { head, head + numBlocks128 * 128u };
}

template <uint8_t NbBits>
__device__ __forceinline__ BodySpan
decodeSliceU8Pow2Body(const BitunpackRange& slice, uint32_t lane)
{
    constexpr size_t kOutBytesPerVec = NbBits == 2u ? 4u : 8u;
    constexpr size_t kEltsPerByte    = 8u / NbBits;
    const size_t n                   = slice.numBytes;
    if (n < 32u) {
        return { 0u, 0u };
    }
    uint8_t* __restrict__ dst = slice.dst_d;
    size_t head =
            (kOutBytesPerVec
             - (reinterpret_cast<uintptr_t>(dst) & (kOutBytesPerVec - 1u)))
            & (kOutBytesPerVec - 1u);
    size_t srcByteStart = (slice.byteOffset + head) * kEltsPerByte;
    const unsigned skew = static_cast<unsigned>(
            reinterpret_cast<uintptr_t>(slice.src_d + srcByteStart) & 15u);
    if (skew != 0u && srcByteStart < skew) {
        head += kOutBytesPerVec;
        srcByteStart = (slice.byteOffset + head) * kEltsPerByte;
    }
    const size_t lookahead = skew == 0u ? 0u : (16u - skew);
    const size_t safeSrcEnd =
            slice.nbElts >= lookahead ? slice.nbElts - lookahead : 0u;
    const size_t safeGlobalEnd =
            min(slice.byteOffset + n - 1u, safeSrcEnd / kEltsPerByte);
    const size_t sliceLimit = safeGlobalEnd > slice.byteOffset
            ? safeGlobalEnd - slice.byteOffset
            : 0u;
    if (sliceLimit <= head + kOutBytesPerVec) {
        return { 0u, 0u };
    }
    const size_t numVecs = (sliceLimit - head) / kOutBytesPerVec;
    const auto* __restrict__ alignedSrc =
            reinterpret_cast<const uint4*>(slice.src_d + srcByteStart - skew);
    auto runLoop = [&](auto shiftedTag) {
        constexpr bool kShifted = decltype(shiftedTag)::value;
        if constexpr (NbBits == 2u) {
            auto* __restrict__ d32 = reinterpret_cast<uint32_t*>(dst + head);
            auto packOne           = [](uint4 p) {
                return packBitunpack4x2To8(p.x)
                        | (packBitunpack4x2To8(p.y) << 8)
                        | (packBitunpack4x2To8(p.z) << 16)
                        | (packBitunpack4x2To8(p.w) << 24);
            };
            size_t v = lane;
            for (; v + kWarpSize < numVecs; v += 2u * kWarpSize) {
                const uint4 p0 = loadPacket16<kShifted>(alignedSrc, v, skew);
                const uint4 p1 =
                        loadPacket16<kShifted>(alignedSrc, v + kWarpSize, skew);
                d32[v]             = packOne(p0);
                d32[v + kWarpSize] = packOne(p1);
            }
            if (v < numVecs) {
                d32[v] = packOne(loadPacket16<kShifted>(alignedSrc, v, skew));
            }
        } else {
            auto* __restrict__ d64 = reinterpret_cast<uint64_t*>(dst + head);
            auto packOne           = [](uint4 p) {
                const uint32_t lo = packBitunpack4x4To16(p.x)
                        | (packBitunpack4x4To16(p.y) << 16);
                const uint32_t hi = packBitunpack4x4To16(p.z)
                        | (packBitunpack4x4To16(p.w) << 16);
                return static_cast<uint64_t>(lo)
                        | (static_cast<uint64_t>(hi) << 32);
            };
            size_t v = lane;
            for (; v + kWarpSize < numVecs; v += 2u * kWarpSize) {
                const uint4 p0 = loadPacket16<kShifted>(alignedSrc, v, skew);
                const uint4 p1 =
                        loadPacket16<kShifted>(alignedSrc, v + kWarpSize, skew);
                d64[v]             = packOne(p0);
                d64[v + kWarpSize] = packOne(p1);
            }
            if (v < numVecs) {
                d64[v] = packOne(loadPacket16<kShifted>(alignedSrc, v, skew));
            }
        }
    };
    if (skew == 0u) {
        runLoop(std::false_type{});
    } else {
        runLoop(std::true_type{});
    }
    return { head, head + numVecs * kOutBytesPerVec };
}

// Zero-stride uint4 packer for eltWidth == 1 and nbBits in {3, 5, 6, 7}.
template <uint8_t NbBits>
__device__ __forceinline__ BodySpan
decodeSliceU8OddBitBody(const BitunpackRange& slice, uint32_t lane)
{
    constexpr size_t kOutWords = (NbBits == 6u) ? 3u : NbBits;
    constexpr size_t kOutBytes = kOutWords * 4u;
    constexpr size_t kUnitOut  = (NbBits == 6u) ? 3u : NbBits;
    constexpr size_t kUnitIn   = (NbBits == 6u) ? 4u : 8u;

    const size_t n = slice.numBytes;
    if (n < 2u * kOutBytes) {
        return { 0u, 0u };
    }
    uint8_t* __restrict__ dst = slice.dst_d;
    size_t head               = 0u;
    while (head < kOutBytes
           && (((reinterpret_cast<uintptr_t>(dst + head) & 3u) != 0u)
               || (((slice.byteOffset + head) % kUnitOut) != 0u))) {
        ++head;
    }
    size_t srcByteStart = ((slice.byteOffset + head) / kUnitOut) * kUnitIn;
    const unsigned skew = static_cast<unsigned>(
            reinterpret_cast<uintptr_t>(slice.src_d + srcByteStart) & 15u);
    if (skew != 0u && srcByteStart < skew) {
        head += kOutBytes;
        srcByteStart = ((slice.byteOffset + head) / kUnitOut) * kUnitIn;
    }
    const size_t lookahead = skew == 0u ? 0u : (16u - skew);
    const size_t safeSrcEnd =
            slice.nbElts >= lookahead ? slice.nbElts - lookahead : 0u;
    const size_t safeGlobalEnd =
            min(slice.byteOffset + n - 1u, (safeSrcEnd / kUnitIn) * kUnitOut);
    const size_t sliceLimit = safeGlobalEnd > slice.byteOffset
            ? safeGlobalEnd - slice.byteOffset
            : 0u;
    if (sliceLimit <= head + kOutBytes) {
        return { 0u, 0u };
    }
    const size_t numGroups = (sliceLimit - head) / kOutBytes;
    const auto* __restrict__ alignedSrc =
            reinterpret_cast<const uint4*>(slice.src_d + srcByteStart - skew);
    auto* __restrict__ dst32 = reinterpret_cast<uint32_t*>(dst + head);

    auto runLoop = [&](auto shiftedTag) {
        constexpr bool kShifted = decltype(shiftedTag)::value;
        for (size_t g = lane; g < numGroups; g += kWarpSize) {
            if constexpr (NbBits == 6u) {
                const uint4 p = loadPacket16<kShifted>(alignedSrc, g, skew);
                uint32_t w0, w1, w2;
                packBitunpack4x24To96(
                        packBitunpack4Bytes(p.x, 6u),
                        packBitunpack4Bytes(p.y, 6u),
                        packBitunpack4Bytes(p.z, 6u),
                        packBitunpack4Bytes(p.w, 6u),
                        w0,
                        w1,
                        w2);
                dst32[3u * g]      = w0;
                dst32[3u * g + 1u] = w1;
                dst32[3u * g + 2u] = w2;
            } else {
                uint4 p0, p1;
                if constexpr (!kShifted) {
                    p0 = alignedSrc[2u * g];
                    p1 = alignedSrc[2u * g + 1u];
                } else {
                    const uint4 q0 = alignedSrc[2u * g];
                    const uint4 q1 = alignedSrc[2u * g + 1u];
                    const uint4 q2 = alignedSrc[2u * g + 2u];
                    p0             = realignUint4(q0, q1, skew);
                    p1             = realignUint4(q1, q2, skew);
                }
                if constexpr (NbBits == 3u) {
                    const uint32_t c0 = packBitunpack4Bytes(p0.x, 3u);
                    const uint32_t c1 = packBitunpack4Bytes(p0.y, 3u);
                    const uint32_t c2 = packBitunpack4Bytes(p0.z, 3u);
                    const uint32_t c3 = packBitunpack4Bytes(p0.w, 3u);
                    const uint32_t c4 = packBitunpack4Bytes(p1.x, 3u);
                    const uint32_t c5 = packBitunpack4Bytes(p1.y, 3u);
                    const uint32_t c6 = packBitunpack4Bytes(p1.z, 3u);
                    const uint32_t c7 = packBitunpack4Bytes(p1.w, 3u);
                    dst32[3u * g]     = c0 | (c1 << 12) | (c2 << 24);
                    dst32[3u * g + 1u] =
                            (c2 >> 8) | (c3 << 4) | (c4 << 16) | (c5 << 28);
                    dst32[3u * g + 2u] = (c5 >> 4) | (c6 << 8) | (c7 << 20);
                } else if constexpr (NbBits == 5u) {
                    const uint32_t c0  = packBitunpack4Bytes(p0.x, 5u);
                    const uint32_t c1  = packBitunpack4Bytes(p0.y, 5u);
                    const uint32_t c2  = packBitunpack4Bytes(p0.z, 5u);
                    const uint32_t c3  = packBitunpack4Bytes(p0.w, 5u);
                    const uint32_t c4  = packBitunpack4Bytes(p1.x, 5u);
                    const uint32_t c5  = packBitunpack4Bytes(p1.y, 5u);
                    const uint32_t c6  = packBitunpack4Bytes(p1.z, 5u);
                    const uint32_t c7  = packBitunpack4Bytes(p1.w, 5u);
                    dst32[5u * g]      = c0 | (c1 << 20);
                    dst32[5u * g + 1u] = (c1 >> 12) | (c2 << 8) | (c3 << 28);
                    dst32[5u * g + 2u] = (c3 >> 4) | (c4 << 16);
                    dst32[5u * g + 3u] = (c4 >> 16) | (c5 << 4) | (c6 << 24);
                    dst32[5u * g + 4u] = (c6 >> 8) | (c7 << 12);
                } else {
                    const uint32_t c0  = packBitunpack4Bytes(p0.x, 7u);
                    const uint32_t c1  = packBitunpack4Bytes(p0.y, 7u);
                    dst32[7u * g]      = c0 | (c1 << 28);
                    const uint32_t c2  = packBitunpack4Bytes(p0.z, 7u);
                    dst32[7u * g + 1u] = (c1 >> 4) | (c2 << 24);
                    const uint32_t c3  = packBitunpack4Bytes(p0.w, 7u);
                    dst32[7u * g + 2u] = (c2 >> 8) | (c3 << 20);
                    const uint32_t c4  = packBitunpack4Bytes(p1.x, 7u);
                    dst32[7u * g + 3u] = (c3 >> 12) | (c4 << 16);
                    const uint32_t c5  = packBitunpack4Bytes(p1.y, 7u);
                    dst32[7u * g + 4u] = (c4 >> 16) | (c5 << 12);
                    const uint32_t c6  = packBitunpack4Bytes(p1.z, 7u);
                    dst32[7u * g + 5u] = (c5 >> 20) | (c6 << 8);
                    const uint32_t c7  = packBitunpack4Bytes(p1.w, 7u);
                    dst32[7u * g + 6u] = (c6 >> 24) | (c7 << 4);
                }
            }
        }
    };
    if (skew == 0u) {
        runLoop(std::false_type{});
    } else {
        runLoop(std::true_type{});
    }
    return { head, head + numGroups * kOutBytes };
}

template <uint8_t EltWidth, uint8_t NbBits>
__device__ __forceinline__ bool decodeSliceByteTruncBody(
        const BitunpackRange& slice,
        uint32_t lane,
        BodySpan& outBody)
{
    constexpr size_t kOutBytesPerElt = NbBits / 8u;
    constexpr size_t kEltsPerVec     = 16u / EltWidth;
    constexpr size_t kOutBytesPerVec = kEltsPerVec * kOutBytesPerElt;
    const size_t n                   = slice.numBytes;
    if (n < 32u) {
        return false;
    }
    uint8_t* __restrict__ dst = slice.dst_d;
    size_t head               = 0u;
    while (head < kOutBytesPerVec
           && (((reinterpret_cast<uintptr_t>(dst + head)
                 & (kOutBytesPerVec - 1u))
                != 0u)
               || (((slice.byteOffset + head) & (kOutBytesPerElt - 1u))
                   != 0u))) {
        ++head;
    }
    if (head >= kOutBytesPerVec) {
        return false;
    }
    size_t srcByteStart =
            ((slice.byteOffset + head) / kOutBytesPerElt) * EltWidth;
    const unsigned skew = static_cast<unsigned>(
            reinterpret_cast<uintptr_t>(slice.src_d + srcByteStart) & 15u);
    if (skew != 0u && srcByteStart < skew) {
        head += kOutBytesPerVec;
        srcByteStart = ((slice.byteOffset + head) / kOutBytesPerElt) * EltWidth;
    }
    const size_t totalSrcBytes = slice.nbElts * static_cast<size_t>(EltWidth);
    const size_t lookahead     = skew == 0u ? 0u : (16u - skew);
    const size_t safeSrcEnd =
            totalSrcBytes >= lookahead ? totalSrcBytes - lookahead : 0u;
    const size_t safeGlobalEnd = min(
            slice.byteOffset + n, (safeSrcEnd / EltWidth) * kOutBytesPerElt);
    const size_t sliceLimit = safeGlobalEnd > slice.byteOffset
            ? safeGlobalEnd - slice.byteOffset
            : 0u;
    if (sliceLimit <= head + kOutBytesPerVec) {
        return false;
    }
    const size_t numVecs = (sliceLimit - head) / kOutBytesPerVec;
    const auto* __restrict__ alignedSrc =
            reinterpret_cast<const uint4*>(slice.src_d + srcByteStart - skew);
    auto runLoop = [&](auto shiftedTag) {
        constexpr bool kShifted = decltype(shiftedTag)::value;
        if constexpr (EltWidth == 4u && NbBits == 8u) {
            auto* __restrict__ d32 = reinterpret_cast<uint32_t*>(dst + head);
            auto packOne           = [](uint4 p) {
                return __byte_perm(
                        __byte_perm(p.x, p.y, 0x0040u),
                        __byte_perm(p.z, p.w, 0x0040u),
                        0x5410u);
            };
            size_t v = lane;
            for (; v + kWarpSize < numVecs; v += 2u * kWarpSize) {
                const uint4 p0 = loadPacket16<kShifted>(alignedSrc, v, skew);
                const uint4 p1 =
                        loadPacket16<kShifted>(alignedSrc, v + kWarpSize, skew);
                d32[v]             = packOne(p0);
                d32[v + kWarpSize] = packOne(p1);
            }
            if (v < numVecs) {
                d32[v] = packOne(loadPacket16<kShifted>(alignedSrc, v, skew));
            }
        } else {
            auto* __restrict__ d2 = reinterpret_cast<uint2*>(dst + head);
            auto packOne          = [](uint4 p) {
                if constexpr (EltWidth == 2u && NbBits == 8u) {
                    return make_uint2(
                            __byte_perm(p.x, p.y, 0x6420u),
                            __byte_perm(p.z, p.w, 0x6420u));
                } else if constexpr (EltWidth == 4u && NbBits == 16u) {
                    return make_uint2(
                            __byte_perm(p.x, p.y, 0x5410u),
                            __byte_perm(p.z, p.w, 0x5410u));
                } else {
                    return make_uint2(p.x, p.z);
                }
            };
            size_t v = lane;
            for (; v + kWarpSize < numVecs; v += 2u * kWarpSize) {
                const uint4 p0 = loadPacket16<kShifted>(alignedSrc, v, skew);
                const uint4 p1 =
                        loadPacket16<kShifted>(alignedSrc, v + kWarpSize, skew);
                d2[v]             = packOne(p0);
                d2[v + kWarpSize] = packOne(p1);
            }
            if (v < numVecs) {
                d2[v] = packOne(loadPacket16<kShifted>(alignedSrc, v, skew));
            }
        }
    };
    if (skew == 0u) {
        runLoop(std::false_type{});
    } else {
        runLoop(std::true_type{});
    }
    outBody = { head, head + numVecs * kOutBytesPerVec };
    return true;
}

__device__ __forceinline__ BodySpan
decodeSliceU32B24Body(const BitunpackRange& slice, uint32_t lane)
{
    const size_t n = slice.numBytes;
    if (n < 48u) {
        return { 0u, 0u };
    }
    uint8_t* __restrict__ dst = slice.dst_d;
    size_t head               = 0u;
    while (head < 12u
           && (((reinterpret_cast<uintptr_t>(dst + head) & 3u) != 0u)
               || (((slice.byteOffset + head) % 3u) != 0u))) {
        ++head;
    }
    size_t srcByteStart = ((slice.byteOffset + head) / 3u) * 4u;
    const unsigned skew = static_cast<unsigned>(
            reinterpret_cast<uintptr_t>(slice.src_d + srcByteStart) & 15u);
    if (skew != 0u && srcByteStart < skew) {
        head += 12u;
        srcByteStart = ((slice.byteOffset + head) / 3u) * 4u;
    }
    const size_t totalSrcBytes = slice.nbElts * 4u;
    const size_t lookahead     = skew == 0u ? 0u : (16u - skew);
    const size_t safeSrcEnd =
            totalSrcBytes >= lookahead ? totalSrcBytes - lookahead : 0u;
    const size_t safeGlobalEnd =
            min(slice.byteOffset + n, (safeSrcEnd / 4u) * 3u);
    const size_t sliceLimit = safeGlobalEnd > slice.byteOffset
            ? safeGlobalEnd - slice.byteOffset
            : 0u;
    if (sliceLimit <= head + 12u) {
        return { 0u, 0u };
    }
    const size_t numGroups = (sliceLimit - head) / 12u;
    const auto* __restrict__ alignedSrc =
            reinterpret_cast<const uint4*>(slice.src_d + srcByteStart - skew);
    auto* __restrict__ dst32 = reinterpret_cast<uint32_t*>(dst + head);
    auto runLoop             = [&](auto shiftedTag) {
        constexpr bool kShifted = decltype(shiftedTag)::value;
        size_t g                = lane;
        for (; g + kWarpSize < numGroups; g += 2u * kWarpSize) {
            const uint4 p0 = loadPacket16<kShifted>(alignedSrc, g, skew);
            const uint4 p1 =
                    loadPacket16<kShifted>(alignedSrc, g + kWarpSize, skew);
            uint32_t a0, a1, a2, b0, b1, b2;
            packBitunpack4x24To96(p0.x, p0.y, p0.z, p0.w, a0, a1, a2);
            packBitunpack4x24To96(p1.x, p1.y, p1.z, p1.w, b0, b1, b2);
            dst32[3u * g]                    = a0;
            dst32[3u * g + 1u]               = a1;
            dst32[3u * g + 2u]               = a2;
            dst32[3u * (g + kWarpSize)]      = b0;
            dst32[3u * (g + kWarpSize) + 1u] = b1;
            dst32[3u * (g + kWarpSize) + 2u] = b2;
        }
        if (g < numGroups) {
            const uint4 p = loadPacket16<kShifted>(alignedSrc, g, skew);
            uint32_t w0, w1, w2;
            packBitunpack4x24To96(p.x, p.y, p.z, p.w, w0, w1, w2);
            dst32[3u * g]      = w0;
            dst32[3u * g + 1u] = w1;
            dst32[3u * g + 2u] = w2;
        }
    };
    if (skew == 0u) {
        runLoop(std::false_type{});
    } else {
        runLoop(std::true_type{});
    }
    return { head, head + numGroups * 12u };
}

// Reads 8 consecutive uint16_t elements (16 bytes) starting at src + idx * 2
// via 3 branchless aligned 64-bit loads (reusing the middle word).
// Caller guarantees idx >= 4 and idx + 12 <= nbElts.
__device__ __forceinline__ void load8U16AsTwoU64(
        const uint8_t* __restrict__ src,
        size_t idx,
        uint64_t& q0,
        uint64_t& q1)
{
    const uintptr_t addr = reinterpret_cast<uintptr_t>(src + idx * 2u);
    const unsigned off   = static_cast<unsigned>(addr & 7u);
    const auto* const p  = reinterpret_cast<const uint64_t*>(addr - off);
    const uint64_t a0    = p[0];
    const uint64_t a1    = p[1];
    const uint64_t a2    = p[2];
    const unsigned sh    = off * 8u;
    const unsigned rs    = (64u - sh) & 63u;
    const uint64_t mask  = (sh == 0u) ? 0ull : ~0ull;
    q0                   = (a0 >> sh) | ((a1 << rs) & mask);
    q1                   = (a1 >> sh) | ((a2 << rs) & mask);
}

__device__ __forceinline__ BodySpan
decodeSliceU16HiBody(const BitunpackRange& slice, uint32_t lane)
{
    const size_t n       = slice.numBytes;
    const uint8_t nbBits = slice.nbBits;
    if (n < 32u || slice.nbElts < 16u) {
        return { 0u, 0u };
    }
    uint8_t* __restrict__ dst       = slice.dst_d;
    const uint8_t* __restrict__ src = slice.src_d;
    size_t head = (8u - (reinterpret_cast<uintptr_t>(dst) & 7u)) & 7u;
    const size_t minGlobalStart = (4u * static_cast<size_t>(nbBits) + 7u) / 8u;
    if (slice.byteOffset + head < minGlobalStart) {
        const size_t need = minGlobalStart - (slice.byteOffset + head);
        head += ((need + 7u) / 8u) * 8u;
    }
    const size_t maxSafeGlobalStart =
            ((slice.nbElts - 12u) * static_cast<size_t>(nbBits)) / 8u;
    const size_t safeGlobalEnd =
            min(slice.byteOffset + n - 1u, maxSafeGlobalStart + 8u);
    const size_t sliceLimit = safeGlobalEnd > slice.byteOffset
            ? safeGlobalEnd - slice.byteOffset
            : 0u;
    if (sliceLimit <= head + 8u) {
        return { 0u, 0u };
    }
    const size_t numWords = (sliceLimit - head) / 8u;
    const uint32_t b4     = 4u * static_cast<uint32_t>(nbBits);
    uint32_t dElt = 0u, dBit = 0u;
    divMod32(kWarpSize * 64u, nbBits, dElt, dBit);

    size_t eltIdx     = 0;
    uint32_t bitInElt = 0;
    if (lane < numWords) {
        divModBitStart(
                static_cast<uint64_t>(slice.byteOffset + head + lane * 8u) * 8u,
                nbBits,
                eltIdx,
                bitInElt);
    }

    auto* __restrict__ dst64 = reinterpret_cast<uint64_t*>(dst + head);
    size_t w                 = lane;
    for (; w + kWarpSize < numWords; w += 2u * kWarpSize) {
        size_t eltIdx1     = eltIdx;
        uint32_t bitInElt1 = bitInElt;
        advanceCursor(eltIdx1, bitInElt1, dElt, dBit, nbBits);

        uint64_t q0a, q1a, q0b, q1b;
        load8U16AsTwoU64(src, eltIdx, q0a, q1a);
        load8U16AsTwoU64(src, eltIdx1, q0b, q1b);

        const uint64_t p0a = packBitunpack4xU16(q0a, nbBits);
        const uint64_t p1a = packBitunpack4xU16(q1a, nbBits);
        const uint64_t p0b = packBitunpack4xU16(q0b, nbBits);
        const uint64_t p1b = packBitunpack4xU16(q1b, nbBits);

        dst64[w]             = (p0a >> bitInElt) | (p1a << (b4 - bitInElt));
        dst64[w + kWarpSize] = (p0b >> bitInElt1) | (p1b << (b4 - bitInElt1));

        eltIdx   = eltIdx1;
        bitInElt = bitInElt1;
        advanceCursor(eltIdx, bitInElt, dElt, dBit, nbBits);
    }
    if (w < numWords) {
        uint64_t q0, q1;
        load8U16AsTwoU64(src, eltIdx, q0, q1);
        const uint64_t p0 = packBitunpack4xU16(q0, nbBits);
        const uint64_t p1 = packBitunpack4xU16(q1, nbBits);
        dst64[w]          = (p0 >> bitInElt) | (p1 << (b4 - bitInElt));
    }
    return { head, head + numWords * 8u };
}

__device__ __forceinline__ uint64_t packU32SmallWord64(
        const uint8_t* __restrict__ src,
        uint8_t nbBits,
        size_t eltIdx,
        uint32_t bitInElt)
{
    const uint32_t b4 = 4u * static_cast<uint32_t>(nbBits);
    const uint4 q0    = load4U32AsUint4(src, eltIdx);
    uint64_t outWord =
            packBitunpack4xU32(q0.x, q0.y, q0.z, q0.w, nbBits) >> bitInElt;
    uint32_t outBit = b4 - bitInElt;
    eltIdx += 4u;
    while (outBit < 64u) {
        const uint4 q = load4U32AsUint4(src, eltIdx);
        outWord |= packBitunpack4xU32(q.x, q.y, q.z, q.w, nbBits) << outBit;
        outBit += b4;
        eltIdx += 4u;
    }
    return outWord;
}

__device__ __forceinline__ BodySpan
decodeSliceU32SmallBody(const BitunpackRange& slice, uint32_t lane)
{
    const size_t n       = slice.numBytes;
    const uint8_t nbBits = slice.nbBits;
    const size_t guard   = (64u / static_cast<size_t>(nbBits)) + 12u;
    if (n < 32u || slice.nbElts <= guard + 4u) {
        return { 0u, 0u };
    }
    uint8_t* __restrict__ dst       = slice.dst_d;
    const uint8_t* __restrict__ src = slice.src_d;
    size_t head = (8u - (reinterpret_cast<uintptr_t>(dst) & 7u)) & 7u;
    const size_t minGlobalStart = (4u * static_cast<size_t>(nbBits) + 7u) / 8u;
    if (slice.byteOffset + head < minGlobalStart) {
        const size_t need = minGlobalStart - (slice.byteOffset + head);
        head += ((need + 7u) / 8u) * 8u;
    }
    const size_t maxSafeGlobalStart =
            ((slice.nbElts - guard) * static_cast<size_t>(nbBits)) / 8u;
    const size_t safeGlobalEnd =
            min(slice.byteOffset + n - 1u, maxSafeGlobalStart + 8u);
    const size_t sliceLimit = safeGlobalEnd > slice.byteOffset
            ? safeGlobalEnd - slice.byteOffset
            : 0u;
    if (sliceLimit <= head + 8u) {
        return { 0u, 0u };
    }
    const size_t numWords = (sliceLimit - head) / 8u;
    uint32_t dElt = 0u, dBit = 0u;
    divMod32(kWarpSize * 64u, nbBits, dElt, dBit);

    size_t eltIdx     = 0;
    uint32_t bitInElt = 0;
    if (lane < numWords) {
        divModBitStart(
                static_cast<uint64_t>(slice.byteOffset + head + lane * 8u) * 8u,
                nbBits,
                eltIdx,
                bitInElt);
    }

    auto* __restrict__ dst64 = reinterpret_cast<uint64_t*>(dst + head);
    for (size_t w = lane; w < numWords; w += kWarpSize) {
        dst64[w] = packU32SmallWord64(src, nbBits, eltIdx, bitInElt);
        advanceCursor(eltIdx, bitInElt, dElt, dBit, nbBits);
    }
    return { head, head + numWords * 8u };
}

template <uint8_t EltWidth, bool HiBits, bool SrcAligned>
__device__ __forceinline__ BodySpan
decodeSliceUnrolledWord64Body(const BitunpackRange& slice, uint32_t lane)
{
    const size_t n       = slice.numBytes;
    const uint8_t nbBits = slice.nbBits;
    if (n < 16u) {
        return { 0u, 0u };
    }
    uint8_t* __restrict__ dst               = slice.dst_d;
    const uint8_t* __restrict__ src         = slice.src_d;
    const unsigned skew                     = SrcAligned
                                ? 0u
                                : static_cast<unsigned>(
                      reinterpret_cast<uintptr_t>(src)
                      & static_cast<uintptr_t>(EltWidth - 1u));
    const uint8_t* __restrict__ alignedBase = src - skew;

    size_t head = (8u - (reinterpret_cast<uintptr_t>(dst) & 7u)) & 7u;
    if constexpr (!SrcAligned && EltWidth > 1u) {
        const size_t minGlobalStart = (static_cast<size_t>(nbBits) + 7u) / 8u;
        if (slice.byteOffset + head < minGlobalStart) {
            const size_t need = minGlobalStart - (slice.byteOffset + head);
            head += ((need + 7u) / 8u) * 8u;
        }
    }
    size_t safeGlobalEnd = slice.byteOffset + n - 1u;
    if constexpr (!SrcAligned && EltWidth > 1u) {
        if (slice.nbElts < 2u) {
            return { 0u, 0u };
        }
        const size_t maxSafeBySrc =
                ((slice.nbElts - 1u) * static_cast<size_t>(nbBits)) / 8u;
        safeGlobalEnd = min(safeGlobalEnd, maxSafeBySrc);
    }
    const size_t sliceLimit = safeGlobalEnd > slice.byteOffset
            ? safeGlobalEnd - slice.byteOffset
            : 0u;
    if (sliceLimit <= head + 8u) {
        return { 0u, 0u };
    }
    const size_t numWords = (sliceLimit - head) / 8u;
    uint32_t dElt = 0u, dBit = 0u;
    divMod32(kWarpSize * 64u, nbBits, dElt, dBit);

    size_t eltIdx     = 0;
    uint32_t bitInElt = 0;
    if (lane < numWords) {
        divModBitStart(
                static_cast<uint64_t>(slice.byteOffset + head + lane * 8u) * 8u,
                nbBits,
                eltIdx,
                bitInElt);
    }

    auto loadElt = [src, alignedBase, skew](size_t idx) -> uint64_t {
        if constexpr (SrcAligned) {
            return loadAlignedElt<EltWidth>(src, idx);
        } else {
            return loadShiftedInteriorElt<EltWidth>(alignedBase, skew, idx);
        }
    };
    auto packOne = [&](size_t idx, uint32_t bit) -> uint64_t {
        if constexpr (HiBits) {
            return packBitunpackWord64HiBitsFrom(nbBits, idx, bit, loadElt);
        } else {
            return packBitunpackWord64MidBitsFrom(nbBits, idx, bit, loadElt);
        }
    };

    auto* __restrict__ dst64 = reinterpret_cast<uint64_t*>(dst + head);
    size_t w                 = lane;
    if constexpr (HiBits && SrcAligned && EltWidth == 8u) {
        // Explicitly hoist all 4..6 LDG.64 loads across the two unrolled words
        // before any shifts so ptxas overlaps DRAM latency cleanly.
        const auto* __restrict__ s64 = reinterpret_cast<const uint64_t*>(src);
        const uint64_t eltMask       = bitunpackLowMask64(nbBits);
        for (; w + kWarpSize < numWords; w += 2u * kWarpSize) {
            size_t eltIdx1     = eltIdx;
            uint32_t bitInElt1 = bitInElt;
            advanceCursor(eltIdx1, bitInElt1, dElt, dBit, nbBits);

            const uint32_t ab1 = static_cast<uint32_t>(nbBits) - bitInElt;
            const uint32_t bb1 = static_cast<uint32_t>(nbBits) - bitInElt1;
            const uint32_t ab2 = ab1 + nbBits;
            const uint32_t bb2 = bb1 + nbBits;

            const uint64_t a0 = s64[eltIdx];
            const uint64_t a1 = s64[eltIdx + 1u];
            const uint64_t b0 = s64[eltIdx1];
            const uint64_t b1 = s64[eltIdx1 + 1u];
            const uint64_t a2 = ab2 < 64u ? s64[eltIdx + 2u] : 0ull;
            const uint64_t b2 = bb2 < 64u ? s64[eltIdx1 + 2u] : 0ull;

            uint64_t o0 =
                    ((a0 & eltMask) >> bitInElt) | ((a1 & eltMask) << ab1);
            if (ab2 < 64u) {
                o0 |= (a2 & eltMask) << ab2;
            }
            uint64_t o1 =
                    ((b0 & eltMask) >> bitInElt1) | ((b1 & eltMask) << bb1);
            if (bb2 < 64u) {
                o1 |= (b2 & eltMask) << bb2;
            }
            dst64[w]             = o0;
            dst64[w + kWarpSize] = o1;

            eltIdx   = eltIdx1;
            bitInElt = bitInElt1;
            advanceCursor(eltIdx, bitInElt, dElt, dBit, nbBits);
        }
    } else {
        for (; w + kWarpSize < numWords; w += 2u * kWarpSize) {
            size_t eltIdx1     = eltIdx;
            uint32_t bitInElt1 = bitInElt;
            advanceCursor(eltIdx1, bitInElt1, dElt, dBit, nbBits);

            const uint64_t o0    = packOne(eltIdx, bitInElt);
            const uint64_t o1    = packOne(eltIdx1, bitInElt1);
            dst64[w]             = o0;
            dst64[w + kWarpSize] = o1;

            eltIdx   = eltIdx1;
            bitInElt = bitInElt1;
            advanceCursor(eltIdx, bitInElt, dElt, dBit, nbBits);
        }
    }
    if (w < numWords) {
        dst64[w] = packOne(eltIdx, bitInElt);
    }
    return { head, head + numWords * 8u };
}

template <uint8_t EltWidth, bool SrcAligned>
__device__ __forceinline__ BodySpan
decodeSliceGeneral128Body(const BitunpackRange& slice, uint32_t lane)
{
    const size_t n       = slice.numBytes;
    const uint8_t nbBits = slice.nbBits;
    if (n < 32u) {
        return { 0u, 0u };
    }
    uint8_t* __restrict__ dst               = slice.dst_d;
    const uint8_t* __restrict__ src         = slice.src_d;
    const unsigned skew                     = SrcAligned
                                ? 0u
                                : static_cast<unsigned>(
                      reinterpret_cast<uintptr_t>(src)
                      & static_cast<uintptr_t>(EltWidth - 1u));
    const uint8_t* __restrict__ alignedBase = src - skew;

    size_t head = (16u - (reinterpret_cast<uintptr_t>(dst) & 15u)) & 15u;
    if constexpr (!SrcAligned && EltWidth > 1u) {
        const size_t minGlobalStart = (static_cast<size_t>(nbBits) + 7u) / 8u;
        if (slice.byteOffset + head < minGlobalStart) {
            const size_t need = minGlobalStart - (slice.byteOffset + head);
            head += ((need + 15u) / 16u) * 16u;
        }
    }
    size_t safeGlobalEnd = slice.byteOffset + n - 1u;
    if constexpr (!SrcAligned && EltWidth > 1u) {
        if (slice.nbElts < 2u) {
            return { 0u, 0u };
        }
        const size_t maxSafeBySrc =
                ((slice.nbElts - 1u) * static_cast<size_t>(nbBits)) / 8u;
        safeGlobalEnd = min(safeGlobalEnd, maxSafeBySrc);
    }
    const size_t sliceLimit = safeGlobalEnd > slice.byteOffset
            ? safeGlobalEnd - slice.byteOffset
            : 0u;
    if (sliceLimit <= head + 16u) {
        return { 0u, 0u };
    }
    const size_t numVecs = (sliceLimit - head) / 16u;
    uint32_t dElt = 0u, dBit = 0u;
    divMod32(kWarpSize * 128u, nbBits, dElt, dBit);

    size_t eltIdx     = 0;
    uint32_t bitInElt = 0;
    if (lane < numVecs) {
        divModBitStart(
                static_cast<uint64_t>(slice.byteOffset + head + lane * 16u)
                        * 8u,
                nbBits,
                eltIdx,
                bitInElt);
    }

    auto loadElt = [src, alignedBase, skew](size_t idx) -> uint64_t {
        if constexpr (SrcAligned) {
            return loadAlignedElt<EltWidth>(src, idx);
        } else {
            return loadShiftedInteriorElt<EltWidth>(alignedBase, skew, idx);
        }
    };

    auto* __restrict__ dst128 = reinterpret_cast<ulonglong2*>(dst + head);
    for (size_t v = lane; v < numVecs; v += kWarpSize) {
        uint64_t lo = 0, hi = 0;
        packBitunpackWord128From(nbBits, eltIdx, bitInElt, loadElt, lo, hi);
        dst128[v] = make_ulonglong2(lo, hi);
        advanceCursor(eltIdx, bitInElt, dElt, dBit, nbBits);
    }
    return { head, head + numVecs * 16u };
}

template <uint8_t EltWidth>
__device__ __forceinline__ BodySpan
decodeSliceSmallWord64Body(const BitunpackRange& slice, uint32_t lane)
{
    const size_t n       = slice.numBytes;
    const uint8_t nbBits = slice.nbBits;
    if (n < 16u) {
        return { 0u, 0u };
    }
    uint8_t* __restrict__ dst       = slice.dst_d;
    const uint8_t* __restrict__ src = slice.src_d;
    const unsigned skew             = static_cast<unsigned>(
            reinterpret_cast<uintptr_t>(src)
            & static_cast<uintptr_t>(EltWidth - 1u));
    const bool srcAligned                   = (skew == 0u);
    const uint8_t* __restrict__ alignedBase = src - skew;

    size_t head = (8u - (reinterpret_cast<uintptr_t>(dst) & 7u)) & 7u;
    if (!srcAligned && EltWidth > 1u) {
        const size_t minGlobalStart = (static_cast<size_t>(nbBits) + 7u) / 8u;
        if (slice.byteOffset + head < minGlobalStart) {
            const size_t need = minGlobalStart - (slice.byteOffset + head);
            head += ((need + 7u) / 8u) * 8u;
        }
    }
    size_t safeGlobalEnd = slice.byteOffset + n - 1u;
    if (!srcAligned && EltWidth > 1u) {
        if (slice.nbElts < 2u) {
            return { 0u, 0u };
        }
        const size_t maxSafeBySrc =
                ((slice.nbElts - 1u) * static_cast<size_t>(nbBits)) / 8u;
        safeGlobalEnd = min(safeGlobalEnd, maxSafeBySrc);
    }
    const size_t sliceLimit = safeGlobalEnd > slice.byteOffset
            ? safeGlobalEnd - slice.byteOffset
            : 0u;
    if (sliceLimit <= head + 8u) {
        return { 0u, 0u };
    }
    const size_t numWords = (sliceLimit - head) / 8u;
    uint32_t dElt = 0u, dBit = 0u;
    divMod32(kWarpSize * 64u, nbBits, dElt, dBit);

    size_t eltIdx     = 0;
    uint32_t bitInElt = 0;
    if (lane < numWords) {
        divModBitStart(
                static_cast<uint64_t>(slice.byteOffset + head + lane * 8u) * 8u,
                nbBits,
                eltIdx,
                bitInElt);
    }

    auto* __restrict__ dst64 = reinterpret_cast<uint64_t*>(dst + head);
    for (size_t w = lane; w < numWords; w += kWarpSize) {
        uint64_t outWord = 0;
        if (srcAligned) {
            outWord = packBitunpackWord64From(
                    nbBits, eltIdx, bitInElt, [src](size_t idx) {
                        return loadAlignedElt<EltWidth>(src, idx);
                    });
        } else {
            outWord = packBitunpackWord64From(
                    nbBits, eltIdx, bitInElt, [alignedBase, skew](size_t idx) {
                        return loadShiftedInteriorElt<EltWidth>(
                                alignedBase, skew, idx);
                    });
        }
        dst64[w] = outWord;
        advanceCursor(eltIdx, bitInElt, dElt, dBit, nbBits);
    }
    return { head, head + numWords * 8u };
}

__device__ __forceinline__ void decodeW1Warp(
        const BitunpackRange& slice,
        uint32_t lane)
{
    BodySpan body{ 0u, 0u };
    switch (slice.nbBits) {
        case 1u:
            body = decodeSliceU8B1Body(slice, lane);
            break;
        case 2u:
            body = decodeSliceU8Pow2Body<2u>(slice, lane);
            break;
        case 3u:
            body = decodeSliceU8OddBitBody<3u>(slice, lane);
            break;
        case 4u:
            body = decodeSliceU8Pow2Body<4u>(slice, lane);
            break;
        case 5u:
            body = decodeSliceU8OddBitBody<5u>(slice, lane);
            break;
        case 6u:
            body = decodeSliceU8OddBitBody<6u>(slice, lane);
            break;
        case 7u:
            body = decodeSliceU8OddBitBody<7u>(slice, lane);
            break;
        case 8u:
            body = decodeSliceFullWidthBody(slice, lane);
            break;
        default:
            return;
    }
    decodeHeadTailEdges(slice, body, lane);
}

__device__ __forceinline__ void decodeW2Warp(
        const BitunpackRange& slice,
        uint32_t lane)
{
    const uint8_t nbBits = slice.nbBits;
    BodySpan body{ 0u, 0u };
    if (nbBits == 16u) {
        body = decodeSliceFullWidthBody(slice, lane);
    } else if (
            nbBits == 8u
            && decodeSliceByteTruncBody<2u, 8u>(slice, lane, body)) {
    } else if (nbBits >= 9u) {
        body = decodeSliceU16HiBody(slice, lane);
    } else {
        const bool aligned =
                (reinterpret_cast<uintptr_t>(slice.src_d) & 1u) == 0u;
        body = aligned ? decodeSliceGeneral128Body<2u, true>(slice, lane)
                       : decodeSliceGeneral128Body<2u, false>(slice, lane);
    }
    decodeHeadTailEdges(slice, body, lane);
}

__device__ __forceinline__ void decodeW4Warp(
        const BitunpackRange& slice,
        uint32_t lane)
{
    const uint8_t nbBits = slice.nbBits;
    BodySpan body{ 0u, 0u };
    if (nbBits == 32u) {
        body = decodeSliceFullWidthBody(slice, lane);
    } else if (nbBits == 24u) {
        body = decodeSliceU32B24Body(slice, lane);
    } else if (
            nbBits == 16u
            && decodeSliceByteTruncBody<4u, 16u>(slice, lane, body)) {
    } else if (
            nbBits == 8u
            && decodeSliceByteTruncBody<4u, 8u>(slice, lane, body)) {
    } else if (nbBits >= 16u) {
        const bool aligned =
                (reinterpret_cast<uintptr_t>(slice.src_d) & 3u) == 0u;
        body = aligned
                ? decodeSliceUnrolledWord64Body<4u, false, true>(slice, lane)
                : decodeSliceUnrolledWord64Body<4u, false, false>(slice, lane);
    } else {
        body = decodeSliceU32SmallBody(slice, lane);
    }
    decodeHeadTailEdges(slice, body, lane);
}

__device__ __forceinline__ void decodeW8Warp(
        const BitunpackRange& slice,
        uint32_t lane)
{
    const uint8_t nbBits = slice.nbBits;
    BodySpan body{ 0u, 0u };
    if (nbBits == 64u) {
        body = decodeSliceFullWidthBody(slice, lane);
    } else if (
            nbBits == 32u
            && decodeSliceByteTruncBody<8u, 32u>(slice, lane, body)) {
    } else {
        const bool aligned =
                (reinterpret_cast<uintptr_t>(slice.src_d) & 7u) == 0u;
        if (!aligned) {
            body = decodeSliceGeneral128Body<8u, false>(slice, lane);
        } else if (nbBits >= 32u) {
            body = decodeSliceUnrolledWord64Body<8u, true, true>(slice, lane);
        } else if (nbBits >= 16u) {
            body = decodeSliceUnrolledWord64Body<8u, false, true>(slice, lane);
        } else {
            body = decodeSliceGeneral128Body<8u, true>(slice, lane);
        }
    }
    decodeHeadTailEdges(slice, body, lane);
}

__device__ __forceinline__ void decodeMixedWarp(
        const BitunpackRange& slice,
        uint32_t lane)
{
    switch (slice.eltWidth) {
        case 1u:
            decodeW1Warp(slice, lane);
            return;
        case 2u:
            decodeW2Warp(slice, lane);
            return;
        case 4u:
            decodeW4Warp(slice, lane);
            return;
        case 8u:
            decodeW8Warp(slice, lane);
            return;
        default:
            return;
    }
}

__device__ __forceinline__ void decodeSliceLeanSmallWarp(
        const BitunpackRange& slice,
        uint32_t lane)
{
    const uint8_t eltWidth = slice.eltWidth;
    const uint8_t nbBits   = slice.nbBits;
    BodySpan body{ 0u, 0u };
    if (nbBits == static_cast<uint8_t>(eltWidth * 8u)) {
        body = decodeSliceFullWidthBody(slice, lane);
    } else {
        switch (eltWidth) {
            case 1u:
                body = decodeSliceSmallWord64Body<1u>(slice, lane);
                break;
            case 2u:
                body = decodeSliceSmallWord64Body<2u>(slice, lane);
                break;
            case 4u:
                body = decodeSliceSmallWord64Body<4u>(slice, lane);
                break;
            case 8u:
                body = decodeSliceSmallWord64Body<8u>(slice, lane);
                break;
            default:
                return;
        }
    }
    decodeHeadTailEdges(slice, body, lane);
}

__device__ __forceinline__ BitunpackRange unpackDesc(const BitunpackRange& d)
{
    return d;
}

__device__ __forceinline__ BitunpackRange
unpackDesc(const CompactBitunpackRange& d)
{
    return BitunpackRange{
        d.src_d,  d.dst_d,      d.nbElts, d.byteOffset, d.numBytes, d.eltWidth,
        d.nbBits, d.tailOrMask, 0,
    };
}

__device__ __forceinline__ BitunpackRange subsliceForWarp(
        const BitunpackRange& slice,
        uint32_t warpIdx,
        uint32_t numWarps)
{
    if (numWarps <= 1u || slice.numBytes <= 256u) {
        if (warpIdx == 0u) {
            return slice;
        }
        BitunpackRange empty{};
        return empty;
    }
    const size_t totalBlocks64 = (slice.numBytes + 63u) >> 6;
    const size_t blocksPerWarp = (totalBlocks64 + numWarps - 1u) / numWarps;
    const size_t startByte = min(slice.numBytes, blocksPerWarp * warpIdx * 64u);
    const size_t endByte = min(slice.numBytes, startByte + blocksPerWarp * 64u);
    BitunpackRange rest  = slice;
    (void)rest.peel(startByte);
    return rest.peel(endByte - startByte);
}

template <typename SliceDesc>
struct InlineBatch {
    SliceDesc runs[kBitunpackMaxInlineDescriptors];
    uint32_t ctaPrefix[kBitunpackMaxInlineDescriptors];
    uint32_t numRuns;
    uint32_t totalCtas;
};
static_assert(sizeof(InlineBatch<BitunpackRange>) <= 4096);
static_assert(sizeof(InlineBatch<CompactBitunpackRange>) <= 4096);

template <typename SliceDesc, uint32_t WarpsPerCta>
__device__ __forceinline__ BitunpackRange resolveInlineSubslice(
        const InlineBatch<SliceDesc>& batch,
        uint32_t ctaIdx,
        uint32_t warpInBlk)
{
    uint32_t lo = 0u;
    uint32_t hi = batch.numRuns - 1u;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (ctaIdx < batch.ctaPrefix[mid]) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    const uint32_t ctaStart   = lo == 0u ? 0u : batch.ctaPrefix[lo - 1u];
    const uint32_t ctasForRun = batch.ctaPrefix[lo] - ctaStart;
    const uint32_t ctaInRun   = ctaIdx - ctaStart;
    return subsliceForWarp(
            unpackDesc(batch.runs[lo]),
            ctaInRun * WarpsPerCta + warpInBlk,
            ctasForRun * WarpsPerCta);
}

enum class KernelKind : int {
    fullWidth = 0,
    width1    = 1,
    width2    = 2,
    width4    = 3,
    width8    = 4,
    mixed     = 5,
};

template <KernelKind Kind>
__device__ __forceinline__ void dispatchKernelKind(
        const BitunpackRange& sub,
        uint32_t lane)
{
    if constexpr (Kind == KernelKind::fullWidth) {
        const BodySpan body = decodeSliceFullWidthBody(sub, lane);
        decodeHeadTailEdges(sub, body, lane);
    } else if constexpr (Kind == KernelKind::width1) {
        decodeW1Warp(sub, lane);
    } else if constexpr (Kind == KernelKind::width2) {
        decodeW2Warp(sub, lane);
    } else if constexpr (Kind == KernelKind::width4) {
        decodeW4Warp(sub, lane);
    } else if constexpr (Kind == KernelKind::width8) {
        decodeW8Warp(sub, lane);
    } else {
        decodeMixedWarp(sub, lane);
    }
}

template <typename SliceDesc, KernelKind Kind>
__global__ __launch_bounds__(kThreads) void decodeBitunpackInlineKernel(
        const InlineBatch<SliceDesc> batch)
{
    const uint32_t lane      = threadIdx.x & (kWarpSize - 1u);
    const uint32_t warpInBlk = threadIdx.x >> 5;
    for (uint32_t b = blockIdx.x; b < batch.totalCtas; b += gridDim.x) {
        const BitunpackRange sub =
                resolveInlineSubslice<SliceDesc, kWarpsPerBlock>(
                        batch, b, warpInBlk);
        if (sub.numBytes > 0u) {
            dispatchKernelKind<Kind>(sub, lane);
        }
    }
}

template <typename SliceDesc, KernelKind Kind, int BlockThreads>
__global__ __launch_bounds__(BlockThreads) void decodeBitunpackCtaKernel(
        const SliceDesc* __restrict__ slices,
        uint32_t numSlices,
        uint32_t ctasPerSlice,
        uint64_t skipWorkAbove)
{
    constexpr uint32_t kWarps       = static_cast<uint32_t>(BlockThreads) / 32u;
    const uint32_t lane             = threadIdx.x & (kWarpSize - 1u);
    const uint32_t warpInBlk        = threadIdx.x >> 5;
    const uint32_t totalWarpsPerSlc = ctasPerSlice * kWarps;
    const uint64_t totalBlocks      = static_cast<uint64_t>(numSlices)
            * static_cast<uint64_t>(ctasPerSlice);
    for (uint64_t b = blockIdx.x; b < totalBlocks; b += gridDim.x) {
        const uint32_t s          = static_cast<uint32_t>(b / ctasPerSlice);
        const uint32_t ctaInSlice = static_cast<uint32_t>(
                b
                - static_cast<uint64_t>(s)
                        * static_cast<uint64_t>(ctasPerSlice));
        const BitunpackRange desc = unpackDesc(slices[s]);
        if (skipWorkAbove != 0u
            && bitunpackCombinedWorkBytes(
                       desc.numBytes, desc.eltWidth, desc.nbBits)
                    > skipWorkAbove) {
            continue;
        }
        const BitunpackRange sub = subsliceForWarp(
                desc, ctaInSlice * kWarps + warpInBlk, totalWarpsPerSlc);
        if (sub.numBytes > 0u) {
            dispatchKernelKind<Kind>(sub, lane);
        }
    }
}

template <typename SliceDesc>
__global__ __launch_bounds__(kThreads) void decodeBitunpackSmallWarpKernel(
        const SliceDesc* __restrict__ slices,
        uint32_t numSlices,
        uint64_t skipWorkAbove)
{
    const uint32_t lane       = threadIdx.x & (kWarpSize - 1u);
    const uint32_t warpInBlk  = threadIdx.x >> 5;
    const uint64_t warpStride = static_cast<uint64_t>(gridDim.x)
            * static_cast<uint64_t>(kWarpsPerBlock);
    for (uint64_t s =
                 static_cast<uint64_t>(blockIdx.x) * kWarpsPerBlock + warpInBlk;
         s < numSlices;
         s += warpStride) {
        const BitunpackRange slice = unpackDesc(slices[s]);
        if (slice.numBytes == 0u) {
            continue;
        }
        if (skipWorkAbove != 0u
            && bitunpackCombinedWorkBytes(
                       slice.numBytes, slice.eltWidth, slice.nbBits)
                    > skipWorkAbove) {
            continue;
        }
        decodeSliceLeanSmallWarp(slice, lane);
    }
}

template <typename SliceDesc>
uint64_t estimateDescWorkBytes(const SliceDesc& d)
{
    return bitunpackCombinedWorkBytes(d.numBytes, d.eltWidth, d.nbBits);
}

KernelKind kindForMode(BitunpackLaunchMode mode)
{
    switch (mode) {
        case BitunpackLaunchMode::fullWidthCta:
            return KernelKind::fullWidth;
        case BitunpackLaunchMode::width1Cta:
            return KernelKind::width1;
        case BitunpackLaunchMode::width2Cta:
            return KernelKind::width2;
        case BitunpackLaunchMode::width4Cta:
            return KernelKind::width4;
        case BitunpackLaunchMode::width8Cta:
            return KernelKind::width8;
        default:
            return KernelKind::mixed;
    }
}

template <typename SliceDesc>
cudaError_t launchInlineKind(
        KernelKind kind,
        uint32_t grid,
        cudaStream_t stream,
        const InlineBatch<SliceDesc>& batch) noexcept
{
#define ZL_BITUNPACK_LAUNCH_INLINE(K)                  \
    return launchKernel(                               \
            decodeBitunpackInlineKernel<SliceDesc, K>, \
            grid,                                      \
            kThreads,                                  \
            0,                                         \
            stream,                                    \
            batch)
    switch (kind) {
        case KernelKind::fullWidth:
            ZL_BITUNPACK_LAUNCH_INLINE(KernelKind::fullWidth);
        case KernelKind::width1:
            ZL_BITUNPACK_LAUNCH_INLINE(KernelKind::width1);
        case KernelKind::width2:
            ZL_BITUNPACK_LAUNCH_INLINE(KernelKind::width2);
        case KernelKind::width4:
            ZL_BITUNPACK_LAUNCH_INLINE(KernelKind::width4);
        case KernelKind::width8:
            ZL_BITUNPACK_LAUNCH_INLINE(KernelKind::width8);
        default:
            ZL_BITUNPACK_LAUNCH_INLINE(KernelKind::mixed);
    }
#undef ZL_BITUNPACK_LAUNCH_INLINE
}

template <typename SliceDesc>
cudaError_t launchCtaKind(
        KernelKind kind,
        uint32_t grid,
        cudaStream_t stream,
        const SliceDesc* slices_d,
        uint32_t numSlices,
        uint32_t ctasPerSlice,
        uint64_t skipWorkAbove) noexcept
{
#define ZL_BITUNPACK_LAUNCH_CTA(K)                                    \
    return launchKernel(                                              \
            decodeBitunpackCtaKernel<SliceDesc, K, kMixedCtaThreads>, \
            grid,                                                     \
            kMixedCtaThreads,                                         \
            0,                                                        \
            stream,                                                   \
            slices_d,                                                 \
            numSlices,                                                \
            ctasPerSlice,                                             \
            skipWorkAbove)
    switch (kind) {
        case KernelKind::fullWidth:
            ZL_BITUNPACK_LAUNCH_CTA(KernelKind::fullWidth);
        case KernelKind::width1:
            ZL_BITUNPACK_LAUNCH_CTA(KernelKind::width1);
        case KernelKind::width2:
            ZL_BITUNPACK_LAUNCH_CTA(KernelKind::width2);
        case KernelKind::width4:
            ZL_BITUNPACK_LAUNCH_CTA(KernelKind::width4);
        case KernelKind::width8:
            ZL_BITUNPACK_LAUNCH_CTA(KernelKind::width8);
        default:
            ZL_BITUNPACK_LAUNCH_CTA(KernelKind::mixed);
    }
#undef ZL_BITUNPACK_LAUNCH_CTA
}

template <typename SliceDesc>
cudaError_t launchInlineBatch(
        const SliceDesc* slices_h,
        uint32_t numSlices,
        BitunpackLaunchMode mode,
        cudaStream_t stream) noexcept
{
    InlineBatch<SliceDesc> batch{};
    batch.numRuns     = numSlices;
    uint32_t running  = 0u;
    bool allFullWidth = true;
    uint8_t widthMask = 0u;
    for (uint32_t i = 0u; i < numSlices; ++i) {
        batch.runs[i] = slices_h[i];
        if (slices_h[i].nbBits
            != static_cast<uint8_t>(slices_h[i].eltWidth * 8u)) {
            allFullWidth = false;
        }
        widthMask |= slices_h[i].eltWidth;
        const uint64_t work = estimateDescWorkBytes(slices_h[i]);
        uint64_t ctas       = work / kBitunpackTargetSliceWorkBytes
                + (work % kBitunpackTargetSliceWorkBytes != 0u ? 1u : 0u);
        if (ctas < 1u) {
            ctas = 1u;
        }
        if (ctas > kMaxCtasPerRun) {
            ctas = kMaxCtasPerRun;
        }
        running += static_cast<uint32_t>(ctas);
        batch.ctaPrefix[i] = running;
    }
    batch.totalCtas     = running;
    const uint32_t grid = std::min<uint32_t>(running, kMaxGridBlocks);
    KernelKind kind     = kindForMode(mode);
    if (allFullWidth) {
        kind = KernelKind::fullWidth;
    } else if (kind == KernelKind::mixed) {
        if (widthMask == 1u) {
            kind = KernelKind::width1;
        } else if (widthMask == 2u) {
            kind = KernelKind::width2;
        } else if (widthMask == 4u) {
            kind = KernelKind::width4;
        } else if (widthMask == 8u) {
            kind = KernelKind::width8;
        }
    }
    return launchInlineKind(kind, grid, stream, batch);
}

template <typename SliceDesc>
cudaError_t launchDecodedSlices(
        const SliceDesc* slices_h,
        uint32_t numSlices,
        void* scratch_d,
        size_t scratchBytes,
        cudaStream_t stream,
        BitunpackLaunchMode mode) noexcept
{
    if (numSlices == 0) {
        return cudaSuccess;
    }
    if (slices_h == nullptr || scratch_d == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (scratchBytes / sizeof(SliceDesc) < numSlices
        || reinterpret_cast<uintptr_t>(scratch_d) % alignof(SliceDesc) != 0) {
        return cudaErrorInvalidValue;
    }

    if (numSlices <= kBitunpackMaxInlineDescriptors) {
        return launchInlineBatch(slices_h, numSlices, mode, stream);
    }

    if (mode == BitunpackLaunchMode::warpPerSlice
        || mode == BitunpackLaunchMode::mediumCta128) {
        const size_t segBytes =
                static_cast<size_t>(numSlices) * sizeof(SliceDesc);
        auto* const slices_d = static_cast<SliceDesc*>(scratch_d);
        // CUDA copies pageable host memory before this call returns.
        const cudaError_t err = cudaMemcpyAsync(
                slices_d, slices_h, segBytes, cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) {
            return err;
        }
        if (mode == BitunpackLaunchMode::warpPerSlice) {
            const uint32_t blocksNeeded =
                    (numSlices - 1u) / kWarpsPerBlock + 1u;
            const uint32_t grid =
                    std::min<uint32_t>(blocksNeeded, kMaxGridBlocks);
            return launchKernel(
                    decodeBitunpackSmallWarpKernel<SliceDesc>,
                    grid,
                    kThreads,
                    0,
                    stream,
                    slices_d,
                    numSlices,
                    uint64_t{ 0 });
        }
        const uint32_t grid = std::min<uint32_t>(numSlices, kMaxGridBlocks);
        return launchKernel(
                decodeBitunpackCtaKernel<
                        SliceDesc,
                        KernelKind::mixed,
                        kThreads>,
                grid,
                kThreads,
                0,
                stream,
                slices_d,
                numSlices,
                1u,
                uint64_t{ 0 });
    }

    // Multi-shard batches can merge unsliced large runs with small runs.
    // Launch large outliers inline with full per-run CTA allocation so they
    // neither under-partition nor multiply blocks across small runs.
    constexpr uint64_t kOutlierWorkThreshold = 2u * kBitunpackPreSliceWorkBytes;
    constexpr uint64_t kSmallWorkThreshold   = 8192u;
    SliceDesc outliers[kBitunpackMaxInlineDescriptors];
    uint32_t outlierCount   = 0u;
    bool hasOutliers        = false;
    uint32_t regularCount   = 0u;
    uint64_t maxRegularWork = 0u;
    for (uint32_t i = 0u; i < numSlices; ++i) {
        const uint64_t work = estimateDescWorkBytes(slices_h[i]);
        if (work > kOutlierWorkThreshold) {
            hasOutliers              = true;
            outliers[outlierCount++] = slices_h[i];
            if (outlierCount == kBitunpackMaxInlineDescriptors) {
                const cudaError_t err =
                        launchInlineBatch(outliers, outlierCount, mode, stream);
                if (err != cudaSuccess) {
                    return err;
                }
                outlierCount = 0u;
            }
        } else {
            ++regularCount;
            maxRegularWork = std::max(maxRegularWork, work);
        }
    }
    if (outlierCount > 0u) {
        const cudaError_t err =
                launchInlineBatch(outliers, outlierCount, mode, stream);
        if (err != cudaSuccess) {
            return err;
        }
    }
    if (regularCount == 0u) {
        return cudaSuccess;
    }

    const size_t segBytes = static_cast<size_t>(numSlices) * sizeof(SliceDesc);
    auto* const slices_d  = static_cast<SliceDesc*>(scratch_d);
    // CUDA copies pageable host memory before this call returns.
    const cudaError_t err = cudaMemcpyAsync(
            slices_d, slices_h, segBytes, cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) {
        return err;
    }
    const uint64_t skipWorkAbove = hasOutliers ? kOutlierWorkThreshold : 0u;
    if (hasOutliers && maxRegularWork <= kSmallWorkThreshold) {
        const uint32_t blocksNeeded = (numSlices - 1u) / kWarpsPerBlock + 1u;
        const uint32_t grid = std::min<uint32_t>(blocksNeeded, kMaxGridBlocks);
        return launchKernel(
                decodeBitunpackSmallWarpKernel<SliceDesc>,
                grid,
                kThreads,
                0,
                stream,
                slices_d,
                numSlices,
                skipWorkAbove);
    }
    uint32_t ctasPerSlice = 1u;
    if (regularCount < 160u) {
        ctasPerSlice = 4u;
    } else if (regularCount < 320u) {
        ctasPerSlice = 2u;
    }
    const uint64_t blocksNeeded = static_cast<uint64_t>(numSlices)
            * static_cast<uint64_t>(ctasPerSlice);
    const uint32_t grid = static_cast<uint32_t>(
            std::min<uint64_t>(blocksNeeded, kMaxGridBlocks));
    return launchCtaKind(
            kindForMode(mode),
            grid,
            stream,
            slices_d,
            numSlices,
            ctasPerSlice,
            skipWorkAbove);
}

} // namespace

cudaError_t bitunpackDecodeSlices(
        const BitunpackRange* slices_h,
        uint32_t numSlices,
        void* scratch_d,
        size_t scratchBytes,
        cudaStream_t stream,
        BitunpackLaunchMode mode) noexcept
{
    return launchDecodedSlices(
            slices_h, numSlices, scratch_d, scratchBytes, stream, mode);
}

cudaError_t bitunpackDecodeCompactSlices(
        const CompactBitunpackRange* slices_h,
        uint32_t numSlices,
        void* scratch_d,
        size_t scratchBytes,
        cudaStream_t stream,
        BitunpackLaunchMode mode) noexcept
{
    return launchDecodedSlices(
            slices_h, numSlices, scratch_d, scratchBytes, stream, mode);
}

KernelLaunchInfo bitunpackDecodeLaunchInfo()
{
    return launchInfoFor(
            reinterpret_cast<const void*>(decodeBitunpackCtaKernel<
                                          CompactBitunpackRange,
                                          KernelKind::mixed,
                                          kMixedCtaThreads>),
            kMixedCtaThreads);
}

} // namespace openzl::gpu
