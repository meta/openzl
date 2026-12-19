// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/divide_by/decode_divide_by_kernel.cuh"

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "contrib/gpu/src/common/cuda_launch.cuh"
#include "contrib/gpu/src/common/failure_word.cuh"
#include "openzl/zl_errors.h"

namespace openzl::gpu {
namespace {

constexpr int kWarpSize         = 32;
constexpr int kWarpsPerBlock    = 4;
constexpr int kThreads          = kWarpSize * kWarpsPerBlock; // 128
constexpr uint32_t kFullWarp    = 0xFFFFFFFFu;
constexpr int kAlignedUnroll    = 4;
constexpr uint32_t kFewRunsMax  = 32;
constexpr size_t kPacketBytes   = sizeof(uint4); // 16
constexpr size_t kWarpStepBytes = static_cast<size_t>(kWarpSize) * kPacketBytes;
constexpr size_t kMinShiftedDstBytes = 256;
// Mode 2 uses 32-bit packet counts on device; runs above 32 GiB fall through
// to Mode 3, which builds 32-bit inclusive tile prefix sums (staged from
// pageable host memory on uncaptured streams, or computed on-device during
// stream capture) after the host verifies that the 64-bit total fits in
// uint32_t.
constexpr uint64_t kFewRunsMaxBytes = uint64_t{ 1 } << 35;
constexpr int kScanWarps            = 32;
constexpr int kScanThreads          = kWarpSize * kScanWarps; // 1024

enum class AlignPolicy : int {
    kAligned16      = 0,
    kElemAlignedDst = 1,
    kAny            = 2,
};

template <typename T>
__device__ __forceinline__ uint4
decodeVec16(uint4 packet, T multiplier, T maxQuotient, uint32_t& overflow)
{
    if constexpr (sizeof(T) == 1) {
        const uint32_t m = multiplier;
        return make_uint4(
                decodeDivideByWordU8(packet.x, m, overflow),
                decodeDivideByWordU8(packet.y, m, overflow),
                decodeDivideByWordU8(packet.z, m, overflow),
                decodeDivideByWordU8(packet.w, m, overflow));
    } else if constexpr (sizeof(T) == 2) {
        const uint32_t m = multiplier;
        return make_uint4(
                decodeDivideByWordU16(packet.x, m, overflow),
                decodeDivideByWordU16(packet.y, m, overflow),
                decodeDivideByWordU16(packet.z, m, overflow),
                decodeDivideByWordU16(packet.w, m, overflow));
    } else if constexpr (sizeof(T) == 4) {
        return make_uint4(
                decodeDivideByElt<uint32_t>(
                        packet.x, multiplier, maxQuotient, overflow),
                decodeDivideByElt<uint32_t>(
                        packet.y, multiplier, maxQuotient, overflow),
                decodeDivideByElt<uint32_t>(
                        packet.z, multiplier, maxQuotient, overflow),
                decodeDivideByElt<uint32_t>(
                        packet.w, multiplier, maxQuotient, overflow));
    } else {
        const uint64_t q0 = static_cast<uint64_t>(packet.x)
                | (static_cast<uint64_t>(packet.y) << 32);
        const uint64_t q1 = static_cast<uint64_t>(packet.z)
                | (static_cast<uint64_t>(packet.w) << 32);
        const uint64_t r0 = decodeDivideByElt<uint64_t>(
                q0, multiplier, maxQuotient, overflow);
        const uint64_t r1 = decodeDivideByElt<uint64_t>(
                q1, multiplier, maxQuotient, overflow);
        return make_uint4(
                static_cast<uint32_t>(r0),
                static_cast<uint32_t>(r0 >> 32),
                static_cast<uint32_t>(r1),
                static_cast<uint32_t>(r1 >> 32));
    }
}

template <typename T>
__device__ __forceinline__ T loadUnalignedLE(const std::byte* p)
{
    if constexpr (sizeof(T) == 1) {
        return static_cast<T>(static_cast<unsigned char>(p[0]));
    } else {
        T val = 0;
#pragma unroll
        for (size_t b = 0; b < sizeof(T); ++b) {
            val |= static_cast<T>(static_cast<unsigned char>(p[b])) << (8 * b);
        }
        return val;
    }
}

template <typename T>
__device__ __forceinline__ void storeUnalignedLE(std::byte* p, T val)
{
    if constexpr (sizeof(T) == 1) {
        p[0] = static_cast<std::byte>(static_cast<unsigned char>(val));
    } else {
#pragma unroll
        for (size_t b = 0; b < sizeof(T); ++b) {
            p[b] = static_cast<std::byte>(
                    static_cast<unsigned char>(val >> (8 * b)));
        }
    }
}

template <typename T>
__device__ __forceinline__ void decodeScalarRange(
        const std::byte* src,
        std::byte* dst,
        size_t beginElt,
        size_t endElt,
        T multiplier,
        T maxQuotient,
        unsigned lane,
        uint32_t& overflow)
{
    for (size_t i = beginElt + lane; i < endElt; i += kWarpSize) {
        const size_t off = i * sizeof(T);
        const T q        = loadUnalignedLE<T>(src + off);
        storeUnalignedLE<T>(
                dst + off,
                decodeDivideByElt<T>(q, multiplier, maxQuotient, overflow));
    }
}

/// Extracts 16 contiguous bytes starting at byte offset @p skew (1..15) across
/// the 32-byte little-endian pair (@p lo, @p hi).
__device__ __forceinline__ uint4 realignPair(uint4 lo, uint4 hi, unsigned skew)
{
    const unsigned bitShift = (skew & 3u) * 8u;
    switch (skew >> 2) {
        case 0:
            return make_uint4(
                    __funnelshift_r(lo.x, lo.y, bitShift),
                    __funnelshift_r(lo.y, lo.z, bitShift),
                    __funnelshift_r(lo.z, lo.w, bitShift),
                    __funnelshift_r(lo.w, hi.x, bitShift));
        case 1:
            return make_uint4(
                    __funnelshift_r(lo.y, lo.z, bitShift),
                    __funnelshift_r(lo.z, lo.w, bitShift),
                    __funnelshift_r(lo.w, hi.x, bitShift),
                    __funnelshift_r(hi.x, hi.y, bitShift));
        case 2:
            return make_uint4(
                    __funnelshift_r(lo.z, lo.w, bitShift),
                    __funnelshift_r(lo.w, hi.x, bitShift),
                    __funnelshift_r(hi.x, hi.y, bitShift),
                    __funnelshift_r(hi.y, hi.z, bitShift));
        default:
            return make_uint4(
                    __funnelshift_r(lo.w, hi.x, bitShift),
                    __funnelshift_r(hi.x, hi.y, bitShift),
                    __funnelshift_r(hi.y, hi.z, bitShift),
                    __funnelshift_r(hi.z, hi.w, bitShift));
    }
}

/// Shifts a uint4 packet down by one warp lane; lane @p lastActive takes
/// @p extra instead of the next lane's value.
__device__ __forceinline__ uint4
shuffleNextPacket(uint4 cur, uint4 extra, unsigned lane, unsigned lastActive)
{
    const uint32_t nx = __shfl_down_sync(kFullWarp, cur.x, 1);
    const uint32_t ny = __shfl_down_sync(kFullWarp, cur.y, 1);
    const uint32_t nz = __shfl_down_sync(kFullWarp, cur.z, 1);
    const uint32_t nw = __shfl_down_sync(kFullWarp, cur.w, 1);
    return lane == lastActive ? extra : make_uint4(nx, ny, nz, nw);
}

/// Writes bytes [beginByte, endByte) of @p pkt to @p dst using register-only
/// extraction (no local stack array).
__device__ __forceinline__ void storePartialPacket(
        std::byte* dst,
        uint4 pkt,
        unsigned beginByte,
        unsigned endByte)
{
    auto storeWord = [&](unsigned base, uint32_t word) {
#pragma unroll
        for (unsigned k = 0; k < 4u; ++k) {
            const unsigned b = base + k;
            if (b >= beginByte && b < endByte) {
                dst[b] = static_cast<std::byte>(
                        static_cast<unsigned char>(word >> (k * 8u)));
            }
        }
    };
    storeWord(0u, pkt.x);
    storeWord(4u, pkt.y);
    storeWord(8u, pkt.z);
    storeWord(12u, pkt.w);
}

template <typename T>
__device__ __forceinline__ void decodeAlignedPackets(
        const uint4* __restrict__ src,
        uint4* __restrict__ dst,
        size_t pktBegin,
        size_t pktEnd,
        T multiplier,
        T maxQuotient,
        unsigned lane,
        uint32_t& overflow)
{
    size_t p                     = pktBegin + lane;
    constexpr size_t kStep       = static_cast<size_t>(kWarpSize);
    constexpr size_t kUnrollStep = static_cast<size_t>(kAlignedUnroll) * kStep;
    const size_t tailMargin = static_cast<size_t>(kAlignedUnroll - 1) * kStep;
    if (pktEnd > tailMargin) {
        const size_t limit = pktEnd - tailMargin;
        for (; p < limit; p += kUnrollStep) {
            uint4 in[kAlignedUnroll];
#pragma unroll
            for (int u = 0; u < kAlignedUnroll; ++u) {
                in[u] = src[p + static_cast<size_t>(u) * kStep];
            }
#pragma unroll
            for (int u = 0; u < kAlignedUnroll; ++u) {
                dst[p + static_cast<size_t>(u) * kStep] = decodeVec16<T>(
                        in[u], multiplier, maxQuotient, overflow);
            }
        }
    }
    for (; p < pktEnd; p += kStep) {
        dst[p] = decodeVec16<T>(src[p], multiplier, maxQuotient, overflow);
    }
}

/// Decodes packets [pktBegin, pktEnd) when dst is 16-byte aligned and src is
/// shifted by @p srcSkew (1..15). Uses direct L1-cached pair loads with 2x
/// unrolling. Caller guarantees alignedSrc[pktBegin..pktEnd] are in bounds.
template <typename T>
__device__ __forceinline__ void decodeShiftedSrcPackets(
        const uint4* __restrict__ alignedSrc,
        uint4* __restrict__ dst,
        size_t pktBegin,
        size_t pktEnd,
        unsigned srcSkew,
        T multiplier,
        T maxQuotient,
        unsigned lane,
        uint32_t& overflow)
{
    constexpr size_t kStep = static_cast<size_t>(kWarpSize);
    size_t p               = pktBegin + lane;
    if (pktEnd > kStep) {
        const size_t limit = pktEnd - kStep;
        for (; p < limit; p += 2 * kStep) {
            const uint4 lo0 = alignedSrc[p];
            const uint4 hi0 = alignedSrc[p + 1];
            const uint4 lo1 = alignedSrc[p + kStep];
            const uint4 hi1 = alignedSrc[p + kStep + 1];
            const uint4 p0  = realignPair(lo0, hi0, srcSkew);
            const uint4 p1  = realignPair(lo1, hi1, srcSkew);
            dst[p] = decodeVec16<T>(p0, multiplier, maxQuotient, overflow);
            dst[p + kStep] =
                    decodeVec16<T>(p1, multiplier, maxQuotient, overflow);
        }
    }
    for (; p < pktEnd; p += kStep) {
        const uint4 pkt =
                realignPair(alignedSrc[p], alignedSrc[p + 1], srcSkew);
        dst[p] = decodeVec16<T>(pkt, multiplier, maxQuotient, overflow);
    }
}

/// Software-pipelined shifted-destination loop: each full warp step preloads
/// the next 32 decoded packets and broadcasts lane 0 of @c nxt to lane 31 of
/// @c cur, eliminating per-iteration last-lane divergence and duplicate loads
/// while keeping only two uint4 packets live per lane.
template <typename T, bool kShiftedSrc>
__device__ __forceinline__ void decodeShiftedDstLoop(
        const uint4* __restrict__ alignedSrc,
        uint4* __restrict__ alignedDst,
        size_t pktBegin,
        size_t pktEnd,
        unsigned srcSkew,
        unsigned dstLead,
        T multiplier,
        T maxQuotient,
        unsigned lane,
        uint32_t& overflow)
{
    auto loadDecoded = [&](size_t idx) -> uint4 {
        uint4 inPkt;
        if constexpr (kShiftedSrc) {
            inPkt = realignPair(alignedSrc[idx], alignedSrc[idx + 1], srcSkew);
        } else {
            inPkt = alignedSrc[idx];
        }
        return decodeVec16<T>(inPkt, multiplier, maxQuotient, overflow);
    };

    constexpr size_t kStep = static_cast<size_t>(kWarpSize);
    size_t base            = pktBegin;
    if (base + kStep <= pktEnd) {
        uint4 cur = loadDecoded(base + lane);
        while (base + 2 * kStep <= pktEnd) {
            const uint4 nxt      = loadDecoded(base + kStep + lane);
            const uint4 nxtLane0 = make_uint4(
                    __shfl_sync(kFullWarp, nxt.x, 0),
                    __shfl_sync(kFullWarp, nxt.y, 0),
                    __shfl_sync(kFullWarp, nxt.z, 0),
                    __shfl_sync(kFullWarp, nxt.w, 0));
            const uint4 hi =
                    shuffleNextPacket(cur, nxtLane0, lane, kWarpSize - 1);
            alignedDst[base + lane] = realignPair(cur, hi, dstLead);
            cur                     = nxt;
            base += kStep;
        }
        const uint4 extra = lane == (kWarpSize - 1) ? loadDecoded(base + kStep)
                                                    : make_uint4(0, 0, 0, 0);
        const uint4 hi    = shuffleNextPacket(cur, extra, lane, kWarpSize - 1);
        alignedDst[base + lane] = realignPair(cur, hi, dstLead);
        base += kStep;
    }
    if (base < pktEnd) {
        const unsigned count      = static_cast<unsigned>(pktEnd - base);
        const unsigned lastActive = count - 1u;
        const uint4 decLo         = lane < count ? loadDecoded(base + lane)
                                                 : make_uint4(0, 0, 0, 0);
        const uint4 decExtra = lane == lastActive ? loadDecoded(base + count)
                                                  : make_uint4(0, 0, 0, 0);
        const uint4 decHi =
                shuffleNextPacket(decLo, decExtra, lane, lastActive);
        if (lane < count) {
            alignedDst[base + lane] = realignPair(decLo, decHi, dstLead);
        }
    }
}

template <typename T, AlignPolicy kAlign>
__device__ __forceinline__ void decodeRunTileTyped(
        const DivideByElementRange& run,
        uint32_t localTile,
        uint32_t runTiles,
        uint32_t tilePackets,
        unsigned lane,
        uint32_t& overflow)
{
    constexpr size_t kVec          = kPacketBytes / sizeof(T);
    const T multiplier             = static_cast<T>(run.multiplier);
    const T maxQuotient            = static_cast<T>(run.maxQuotient);
    const std::byte* const origSrc = run.src_d;
    std::byte* const origDst       = run.dst_d;
    const size_t totalElts         = run.nbElts;

    if constexpr (kAlign == AlignPolicy::kAligned16) {
        const size_t numPackets = totalElts / kVec;
        const size_t rawBegin   = static_cast<size_t>(localTile) * tilePackets;
        const size_t pktBegin   = rawBegin < numPackets ? rawBegin : numPackets;
        const size_t rawEnd     = rawBegin + tilePackets;
        const size_t pktEnd     = rawEnd < numPackets ? rawEnd : numPackets;
        if (pktBegin < pktEnd) {
            decodeAlignedPackets<T>(
                    reinterpret_cast<const uint4*>(origSrc),
                    reinterpret_cast<uint4*>(origDst),
                    pktBegin,
                    pktEnd,
                    multiplier,
                    maxQuotient,
                    lane,
                    overflow);
        }
        if (localTile + 1u == runTiles) {
            const size_t tailStart = numPackets * kVec;
            const auto* const s    = reinterpret_cast<const T*>(origSrc);
            auto* const d          = reinterpret_cast<T*>(origDst);
            for (size_t i = tailStart + lane; i < totalElts; i += kWarpSize) {
                d[i] = decodeDivideByElt<T>(
                        s[i], multiplier, maxQuotient, overflow);
            }
        }
        return;
    }

    const size_t totalBytes = totalElts * sizeof(T);
    const unsigned dstRem =
            static_cast<unsigned>(reinterpret_cast<uintptr_t>(origDst) & 15u);

    if constexpr (kAlign == AlignPolicy::kAny && sizeof(T) > 1) {
        if ((dstRem & (sizeof(T) - 1u)) != 0u) {
            const unsigned dstLead = 16u - dstRem;
            const unsigned srcSkew = static_cast<unsigned>(
                    reinterpret_cast<uintptr_t>(origSrc) & 15u);
            const size_t headBytes      = srcSkew != 0u ? kPacketBytes : 0u;
            const size_t headElts       = headBytes / sizeof(T);
            const size_t lookaheadBytes = srcSkew != 0u ? (16u - srcSkew) : 0u;
            if (totalBytes < kMinShiftedDstBytes
                || totalBytes < headBytes + 2 * kPacketBytes + lookaheadBytes) {
                if (localTile == 0) {
                    decodeScalarRange<T>(
                            origSrc,
                            origDst,
                            0,
                            totalElts,
                            multiplier,
                            maxQuotient,
                            lane,
                            overflow);
                }
                return;
            }
            const size_t numOutPackets =
                    (totalBytes - headBytes - lookaheadBytes) / kPacketBytes
                    - 1u;
            const auto* const alignedSrc = reinterpret_cast<const uint4*>(
                    origSrc + headBytes - srcSkew);
            auto* const alignedDst =
                    reinterpret_cast<uint4*>(origDst + headBytes + dstLead);

            if (localTile == 0) {
                if (headElts > 0) {
                    decodeScalarRange<T>(
                            origSrc,
                            origDst,
                            0,
                            headElts,
                            multiplier,
                            maxQuotient,
                            lane,
                            overflow);
                }
                if (lane == 0) {
                    const uint4 in0  = srcSkew == 0u
                             ? alignedSrc[0]
                             : realignPair(
                                      alignedSrc[0], alignedSrc[1], srcSkew);
                    const uint4 dec0 = decodeVec16<T>(
                            in0, multiplier, maxQuotient, overflow);
                    storePartialPacket(origDst + headBytes, dec0, 0u, dstLead);
                }
            }

            const size_t rawBegin =
                    static_cast<size_t>(localTile) * tilePackets;
            const size_t pktBegin =
                    rawBegin < numOutPackets ? rawBegin : numOutPackets;
            const size_t rawEnd = rawBegin + tilePackets;
            const size_t pktEnd =
                    rawEnd < numOutPackets ? rawEnd : numOutPackets;
            if (pktBegin < pktEnd) {
                if (srcSkew == 0u) {
                    decodeShiftedDstLoop<T, false>(
                            alignedSrc,
                            alignedDst,
                            pktBegin,
                            pktEnd,
                            0u,
                            dstLead,
                            multiplier,
                            maxQuotient,
                            lane,
                            overflow);
                } else {
                    decodeShiftedDstLoop<T, true>(
                            alignedSrc,
                            alignedDst,
                            pktBegin,
                            pktEnd,
                            srcSkew,
                            dstLead,
                            multiplier,
                            maxQuotient,
                            lane,
                            overflow);
                }
            }

            if (localTile + 1u == runTiles) {
                if (lane == 0) {
                    const uint4 inLast  = srcSkew == 0u
                             ? alignedSrc[numOutPackets]
                             : realignPair(
                                      alignedSrc[numOutPackets],
                                      alignedSrc[numOutPackets + 1],
                                      srcSkew);
                    const uint4 decLast = decodeVec16<T>(
                            inLast, multiplier, maxQuotient, overflow);
                    storePartialPacket(
                            origDst + headBytes + numOutPackets * kPacketBytes,
                            decLast,
                            dstLead,
                            kPacketBytes);
                }
                const size_t tailStartElt =
                        headElts + (numOutPackets + 1u) * kVec;
                decodeScalarRange<T>(
                        origSrc,
                        origDst,
                        tailStartElt,
                        totalElts,
                        multiplier,
                        maxQuotient,
                        lane,
                        overflow);
            }
            return;
        }
    }

    // Element-aligned destination: peel head elements to 16-byte aligned dst,
    // then stream aligned or realigned 16-byte packets.
    size_t headBytes       = (16u - dstRem) & 15u;
    const unsigned srcSkew = static_cast<unsigned>(
            (reinterpret_cast<uintptr_t>(origSrc) + headBytes) & 15u);
    if (srcSkew != 0u && headBytes < srcSkew) {
        headBytes += kPacketBytes;
    }
    const size_t lookaheadBytes = srcSkew != 0u ? (16u - srcSkew) : 0u;
    if (totalBytes < headBytes + lookaheadBytes + kPacketBytes) {
        if (localTile == 0) {
            decodeScalarRange<T>(
                    origSrc,
                    origDst,
                    0,
                    totalElts,
                    multiplier,
                    maxQuotient,
                    lane,
                    overflow);
        }
        return;
    }

    const size_t headElts = headBytes / sizeof(T);
    const size_t numPackets =
            (totalBytes - headBytes - lookaheadBytes) / kPacketBytes;
    if (localTile == 0 && headElts > 0) {
        decodeScalarRange<T>(
                origSrc,
                origDst,
                0,
                headElts,
                multiplier,
                maxQuotient,
                lane,
                overflow);
    }

    const size_t rawBegin = static_cast<size_t>(localTile) * tilePackets;
    const size_t pktBegin = rawBegin < numPackets ? rawBegin : numPackets;
    const size_t rawEnd   = rawBegin + tilePackets;
    const size_t pktEnd   = rawEnd < numPackets ? rawEnd : numPackets;
    if (pktBegin < pktEnd) {
        auto* const alignedDst = reinterpret_cast<uint4*>(origDst + headBytes);
        if (srcSkew == 0u) {
            const auto* const alignedSrc =
                    reinterpret_cast<const uint4*>(origSrc + headBytes);
            decodeAlignedPackets<T>(
                    alignedSrc,
                    alignedDst,
                    pktBegin,
                    pktEnd,
                    multiplier,
                    maxQuotient,
                    lane,
                    overflow);
        } else {
            const auto* const alignedSrc = reinterpret_cast<const uint4*>(
                    origSrc + headBytes - srcSkew);
            decodeShiftedSrcPackets<T>(
                    alignedSrc,
                    alignedDst,
                    pktBegin,
                    pktEnd,
                    srcSkew,
                    multiplier,
                    maxQuotient,
                    lane,
                    overflow);
        }
    }

    if (localTile + 1u == runTiles) {
        const size_t tailStartElt = headElts + numPackets * kVec;
        if (tailStartElt < totalElts) {
            decodeScalarRange<T>(
                    origSrc,
                    origDst,
                    tailStartElt,
                    totalElts,
                    multiplier,
                    maxQuotient,
                    lane,
                    overflow);
        }
    }
}

template <AlignPolicy kAlign>
__device__ __forceinline__ void decodeRunTile(
        const DivideByElementRange& run,
        uint32_t localTile,
        uint32_t runTiles,
        uint32_t tilePackets,
        unsigned lane,
        FailureOutputs failure)
{
    uint32_t overflow = 0;
    switch (run.eltWidth) {
        case 1:
            decodeRunTileTyped<uint8_t, kAlign>(
                    run, localTile, runTiles, tilePackets, lane, overflow);
            break;
        case 2:
            decodeRunTileTyped<uint16_t, kAlign>(
                    run, localTile, runTiles, tilePackets, lane, overflow);
            break;
        case 4:
            decodeRunTileTyped<uint32_t, kAlign>(
                    run, localTile, runTiles, tilePackets, lane, overflow);
            break;
        case 8:
            decodeRunTileTyped<uint64_t, kAlign>(
                    run, localTile, runTiles, tilePackets, lane, overflow);
            break;
        default:
            break;
    }
    if (__any_sync(kFullWarp, overflow != 0u) && lane == 0u) {
        reportDecodeFailure(
                failure,
                ZL_ErrorCode_corruption,
                run.frameIndex,
                run.reportRank);
    }
}

__host__ __device__ __forceinline__ size_t ceilDiv(size_t n, size_t d)
{
    return n == 0 ? 0 : 1u + (n - 1u) / d;
}

/// Mode 1: Direct one-warp-per-run kernel for small-run batches. Uses one warp
/// per block so short runs retire immediately without waiting on larger sibling
/// runs in the same block, and relies on hardware block scheduling up to 65535
/// blocks for dynamic load balancing across heterogeneous run sizes.
__global__ __launch_bounds__(kWarpSize, 32) void decodeDivideByWarpRunsKernel(
        const DivideByElementRange* __restrict__ runs,
        uint32_t numRuns,
        FailureOutputs failure)
{
    const unsigned lane = threadIdx.x;
    for (uint32_t r = blockIdx.x; r < numRuns;) {
        const DivideByElementRange run = runs[r];
        if (run.nbElts != 0) {
            const uint32_t runPackets = static_cast<uint32_t>(
                    ceilDiv(run.nbElts * run.eltWidth, kPacketBytes));
            decodeRunTile<AlignPolicy::kAny>(
                    run, 0u, 1u, runPackets + 1u, lane, failure);
        }
        if (numRuns - r <= gridDim.x) {
            break;
        }
        r += gridDim.x;
    }
}

/// Mode 2: Device-tiled kernel for batches of at most 32 runs (each <= 32 GiB).
/// Uses 32-bit packet counts and warp scan so no extra H2D copy or stack frame
/// is needed.
template <AlignPolicy kAlign>
__global__ __launch_bounds__(kThreads, 8) void decodeDivideByFewRunsTiledKernel(
        const DivideByElementRange* __restrict__ runs,
        uint32_t numRuns,
        uint32_t tilePackets,
        FailureOutputs failure)
{
    const unsigned warpInBlock = threadIdx.x / kWarpSize;
    const unsigned lane        = threadIdx.x & (kWarpSize - 1u);

    uint32_t tileEnd = 0;
    if (lane < numRuns) {
        const size_t bytes = runs[lane].nbElts * runs[lane].eltWidth;
        if (bytes > 0) {
            const uint32_t pkts =
                    static_cast<uint32_t>(ceilDiv(bytes, kPacketBytes));
            tileEnd = 1u + (pkts - 1u) / tilePackets;
        }
    }
#pragma unroll
    for (unsigned offset = 1; offset < kWarpSize; offset <<= 1) {
        const uint32_t prior = __shfl_up_sync(kFullWarp, tileEnd, offset);
        if (lane >= offset) {
            tileEnd += prior;
        }
    }
    const uint32_t totalTiles = __shfl_sync(kFullWarp, tileEnd, numRuns - 1u);
    const uint32_t warpStride = gridDim.x * kWarpsPerBlock;

    for (uint32_t t = blockIdx.x * kWarpsPerBlock + warpInBlock;
         t < totalTiles;) {
        const uint32_t mask =
                __ballot_sync(kFullWarp, lane < numRuns && tileEnd > t);
        const unsigned runIdx  = static_cast<unsigned>(__ffs(mask) - 1);
        const uint32_t prevEnd = runIdx == 0u
                ? 0u
                : __shfl_sync(kFullWarp, tileEnd, runIdx - 1u);
        const uint32_t curEnd  = __shfl_sync(kFullWarp, tileEnd, runIdx);
        decodeRunTile<kAlign>(
                runs[runIdx],
                t - prevEnd,
                curEnd - prevEnd,
                tilePackets,
                lane,
                failure);
        if (totalTiles - t <= warpStride) {
            break;
        }
        t += warpStride;
    }
}

/// Computes inclusive per-run tile prefix sums in @p tileEnds directly on the
/// device from @p runs using a single 1024-thread block scan so Mode 3 needs
/// no temporary host staging buffer or extra host-to-device copy.
__global__ void buildDivideByTileEndsKernel(
        const DivideByElementRange* __restrict__ runs,
        uint32_t* __restrict__ tileEnds,
        uint32_t numRuns,
        uint32_t tilePackets)
{
    __shared__ uint32_t warpTotals[kScanWarps];
    const unsigned tid     = threadIdx.x;
    const unsigned warp    = tid / kWarpSize;
    const unsigned lane    = tid & (kWarpSize - 1u);
    const size_t tileBytes = static_cast<size_t>(tilePackets) * kPacketBytes;

    uint32_t blockPrefix = 0;
    uint32_t base        = 0;
    while (true) {
        const uint32_t rem = numRuns - base;
        uint32_t val       = 0;
        if (tid < rem) {
            const DivideByElementRange& r = runs[base + tid];
            const size_t bytes            = r.nbElts * r.eltWidth;
            if (bytes > 0) {
                if (bytes <= kFewRunsMaxBytes) {
                    const uint32_t pkts =
                            static_cast<uint32_t>(1u + ((bytes - 1u) >> 4));
                    val = 1u + (pkts - 1u) / tilePackets;
                } else {
                    val = static_cast<uint32_t>(ceilDiv(bytes, tileBytes));
                }
            }
        }
#pragma unroll
        for (unsigned offset = 1; offset < kWarpSize; offset <<= 1) {
            const uint32_t prior = __shfl_up_sync(kFullWarp, val, offset);
            if (lane >= offset) {
                val += prior;
            }
        }
        if (lane == kWarpSize - 1u) {
            warpTotals[warp] = val;
        }
        __syncthreads();

        if (warp == 0u) {
            uint32_t wt = warpTotals[lane];
#pragma unroll
            for (unsigned offset = 1; offset < kScanWarps; offset <<= 1) {
                const uint32_t prior = __shfl_up_sync(kFullWarp, wt, offset);
                if (lane >= offset) {
                    wt += prior;
                }
            }
            warpTotals[lane] = wt;
        }
        __syncthreads();

        const uint32_t warpOffset =
                blockPrefix + (warp == 0u ? 0u : warpTotals[warp - 1u]);
        if (tid < rem) {
            tileEnds[base + tid] = warpOffset + val;
        }
        if (rem <= kScanThreads) {
            break;
        }
        blockPrefix += warpTotals[kScanWarps - 1u];
        base += kScanThreads;
        __syncthreads();
    }
}

/// Mode 3: Device-tiled kernel for mixed/large batches with > 32 runs. Uses
/// inclusive tile prefix sums in @p tileEnds, or indexes @p runs directly when
/// @p tileEnds is null (every run occupies one tile).
template <AlignPolicy kAlign>
__global__
__launch_bounds__(kThreads, 8) void decodeDivideByManyRunsTiledKernel(
        const DivideByElementRange* __restrict__ runs,
        const uint32_t* __restrict__ tileEnds,
        uint32_t numRuns,
        uint32_t totalTiles,
        uint32_t tilePackets,
        FailureOutputs failure)
{
    const unsigned warpInBlock = threadIdx.x / kWarpSize;
    const unsigned lane        = threadIdx.x & (kWarpSize - 1u);
    const uint32_t warpStride  = gridDim.x * kWarpsPerBlock;

    for (uint32_t t = blockIdx.x * kWarpsPerBlock + warpInBlock;
         t < totalTiles;) {
        if (tileEnds == nullptr) {
            decodeRunTile<kAlign>(runs[t], 0u, 1u, tilePackets, lane, failure);
        } else {
            uint32_t lo = 0;
            uint32_t hi = numRuns - 1u;
            while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1);
                if (tileEnds[mid] > t) {
                    hi = mid;
                } else {
                    lo = mid + 1u;
                }
            }
            const uint32_t prevEnd  = lo == 0u ? 0u : tileEnds[lo - 1u];
            const uint32_t runTiles = tileEnds[lo] - prevEnd;
            decodeRunTile<kAlign>(
                    runs[lo],
                    t - prevEnd,
                    runTiles,
                    tilePackets,
                    lane,
                    failure);
        }
        if (totalTiles - t <= warpStride) {
            break;
        }
        t += warpStride;
    }
}

constexpr size_t kMaxCachedDevices = 64;
constexpr int kNumKernelVariants   = 7;

struct DeviceGridCache {
    std::atomic<uint32_t> targetBlocks[kMaxCachedDevices]{};
};

DeviceGridCache& gridCacheFor(int variant)
{
    static DeviceGridCache caches[kNumKernelVariants]{};
    return caches[variant];
}

cudaError_t cachedTargetBlocks(
        const void* kernelPtr,
        int variant,
        uint32_t& targetOut) noexcept
{
    int dev         = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) {
        return err;
    }
    DeviceGridCache& cache = gridCacheFor(variant);
    if (dev >= 0 && static_cast<size_t>(dev) < kMaxCachedDevices) {
        const uint32_t cached =
                cache.targetBlocks[dev].load(std::memory_order_relaxed);
        if (cached != 0u) {
            targetOut = cached;
            return cudaSuccess;
        }
    }
    int maxBlocksPerSM = 0;
    err                = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &maxBlocksPerSM, kernelPtr, kThreads, 0);
    if (err != cudaSuccess) {
        return err;
    }
    int numSMs = 0;
    err = cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev);
    if (err != cudaSuccess) {
        return err;
    }
    const uint32_t target = maxBlocksPerSM > 0 && numSMs > 0
            ? static_cast<uint32_t>(maxBlocksPerSM)
                    * static_cast<uint32_t>(numSMs)
            : 1u;
    if (dev >= 0 && static_cast<size_t>(dev) < kMaxCachedDevices) {
        cache.targetBlocks[dev].store(target, std::memory_order_relaxed);
    }
    targetOut = target;
    return cudaSuccess;
}

uint32_t chooseTilePackets(
        uint64_t totalBytes,
        uint32_t targetBlocks,
        uint32_t numRuns) noexcept
{
    const uint64_t targetWarps =
            static_cast<uint64_t>(targetBlocks) * kWarpsPerBlock;
    uint64_t desiredBytes = targetWarps > 0 ? (totalBytes / targetWarps) : 0;
    constexpr uint64_t kMinTileBytes = 4096;
    constexpr uint64_t kMaxTileBytes = 65536;
    if (desiredBytes < kMinTileBytes) {
        desiredBytes = kMinTileBytes;
    } else if (desiredBytes > kMaxTileBytes) {
        desiredBytes = kMaxTileBytes;
    }
    desiredBytes = ((desiredBytes + kWarpStepBytes - 1u) / kWarpStepBytes)
            * kWarpStepBytes;

    const uint64_t maxSafeTiles = std::numeric_limits<uint32_t>::max()
            - static_cast<uint64_t>(numRuns);
    while (maxSafeTiles > 0 && (totalBytes / desiredBytes) >= maxSafeTiles
           && desiredBytes <= (uint64_t{ 1 } << 34)) {
        desiredBytes <<= 1;
    }
    return static_cast<uint32_t>(desiredBytes / kPacketBytes);
}

template <AlignPolicy kAlign>
cudaError_t launchFewRuns(
        const DivideByElementRange* runs_h,
        void* scratch_d,
        size_t runsBytes,
        uint32_t numRuns,
        uint64_t totalBytes,
        FailureOutputs failure,
        cudaStream_t stream) noexcept
{
    constexpr int kVariant = 1 + static_cast<int>(kAlign);
    uint32_t target        = 0;
    cudaError_t err        = cachedTargetBlocks(
            reinterpret_cast<const void*>(
                    decodeDivideByFewRunsTiledKernel<kAlign>),
            kVariant,
            target);
    if (err != cudaSuccess) {
        return err;
    }
    uint32_t tilePackets       = chooseTilePackets(totalBytes, target, numRuns);
    const uint64_t targetWarps = static_cast<uint64_t>(target) * kWarpsPerBlock;
    uint64_t totalTiles        = 0;
    for (int attempt = 0; attempt < 4; ++attempt) {
        const size_t tileBytes =
                static_cast<size_t>(tilePackets) * kPacketBytes;
        totalTiles = 0;
        for (uint32_t i = 0; i < numRuns; ++i) {
            if (runs_h[i].eltWidth == 0
                || runs_h[i].nbElts > std::numeric_limits<size_t>::max()
                                / runs_h[i].eltWidth) {
                return cudaErrorInvalidValue;
            }
            const size_t bytes = runs_h[i].nbElts * runs_h[i].eltWidth;
            totalTiles += ceilDiv(bytes, tileBytes);
        }
        if (totalTiles <= targetWarps || tileBytes >= 65536u
            || totalTiles > targetWarps + targetWarps / 4u) {
            break;
        }
        tilePackets += static_cast<uint32_t>(kWarpStepBytes / kPacketBytes);
    }
    if (totalTiles == 0) {
        return cudaSuccess;
    }
    if (totalTiles > std::numeric_limits<uint32_t>::max()) {
        return cudaErrorInvalidValue;
    }
    err = cudaMemcpyAsync(
            scratch_d, runs_h, runsBytes, cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) {
        return err;
    }
    const auto* const runs_d =
            static_cast<const DivideByElementRange*>(scratch_d);
    const uint64_t blocksNeeded =
            1u + (totalTiles - 1u) / static_cast<uint64_t>(kWarpsPerBlock);
    const uint32_t grid = blocksNeeded < target
            ? static_cast<uint32_t>(blocksNeeded)
            : target;
    return launchKernel(
            decodeDivideByFewRunsTiledKernel<kAlign>,
            dim3(grid),
            dim3(kThreads),
            0,
            stream,
            runs_d,
            numRuns,
            tilePackets,
            failure);
}

cudaError_t chooseAlignPolicy(
        const DivideByElementRange* runs_h,
        uint32_t numRuns,
        AlignPolicy& policyOut) noexcept
{
    uintptr_t misalign16  = 0;
    uintptr_t misalignDst = 0;
    for (uint32_t i = 0; i < numRuns; ++i) {
        const DivideByElementRange& r = runs_h[i];
        if (r.eltWidth == 0
            || r.nbElts > std::numeric_limits<size_t>::max() / r.eltWidth) {
            return cudaErrorInvalidValue;
        }
        const uintptr_t s = reinterpret_cast<uintptr_t>(r.src_d);
        const uintptr_t d = reinterpret_cast<uintptr_t>(r.dst_d);
        misalign16 |= (s | d) & 15u;
        misalignDst |= d & (static_cast<uintptr_t>(r.eltWidth) - 1u);
    }
    policyOut = misalign16 == 0u ? AlignPolicy::kAligned16
            : misalignDst == 0u  ? AlignPolicy::kElemAlignedDst
                                 : AlignPolicy::kAny;
    return cudaSuccess;
}

template <AlignPolicy kAlign>
cudaError_t launchManyRuns(
        const DivideByElementRange* runs_h,
        void* scratch_d,
        size_t runsBytes,
        uint32_t* tileEnds_d,
        uint32_t numRuns,
        uint32_t totalTiles,
        uint32_t tilePackets,
        uint32_t target,
        bool isCapturing,
        FailureOutputs failure,
        cudaStream_t stream) noexcept
{
    cudaError_t err = cudaMemcpyAsync(
            scratch_d, runs_h, runsBytes, cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) {
        return err;
    }
    const auto* const runs_d =
            static_cast<const DivideByElementRange*>(scratch_d);
    if (tileEnds_d != nullptr) {
        if (isCapturing) {
            err = launchKernel(
                    buildDivideByTileEndsKernel,
                    dim3(1),
                    dim3(kScanThreads),
                    0,
                    stream,
                    runs_d,
                    tileEnds_d,
                    numRuns,
                    tilePackets);
            if (err != cudaSuccess) {
                return err;
            }
        } else {
            const size_t tileBytes =
                    static_cast<size_t>(tilePackets) * kPacketBytes;
            constexpr size_t kChunk = 4096;
            uint32_t chunk_h[kChunk];
            uint32_t running = 0;
            for (size_t base = 0; base < numRuns;) {
                const size_t count =
                        (static_cast<size_t>(numRuns) - base) < kChunk
                        ? (static_cast<size_t>(numRuns) - base)
                        : kChunk;
                for (size_t j = 0; j < count; ++j) {
                    const DivideByElementRange& r = runs_h[base + j];
                    running += static_cast<uint32_t>(
                            ceilDiv(r.nbElts * r.eltWidth, tileBytes));
                    chunk_h[j] = running;
                }
                // Uncaptured stream: CUDA copies pageable host chunk_h before
                // cudaMemcpyAsync returns, so chunk_h is safe to reuse.
                err = cudaMemcpyAsync(
                        tileEnds_d + base,
                        chunk_h,
                        count * sizeof(uint32_t),
                        cudaMemcpyHostToDevice,
                        stream);
                if (err != cudaSuccess) {
                    return err;
                }
                base += count;
            }
        }
    }
    const uint32_t blocksNeeded =
            1u + (totalTiles - 1u) / static_cast<uint32_t>(kWarpsPerBlock);
    const uint32_t grid = blocksNeeded < target ? blocksNeeded : target;
    return launchKernel(
            decodeDivideByManyRunsTiledKernel<kAlign>,
            dim3(grid),
            dim3(kThreads),
            0,
            stream,
            runs_d,
            tileEnds_d,
            numRuns,
            totalTiles,
            tilePackets,
            failure);
}

template <typename Fn>
cudaError_t dispatchByAlignPolicy(AlignPolicy policy, Fn&& fn) noexcept
{
    switch (policy) {
        case AlignPolicy::kAligned16:
            return fn(
                    std::integral_constant<
                            AlignPolicy,
                            AlignPolicy::kAligned16>{});
        case AlignPolicy::kElemAlignedDst:
            return fn(
                    std::integral_constant<
                            AlignPolicy,
                            AlignPolicy::kElemAlignedDst>{});
        case AlignPolicy::kAny:
        default:
            return fn(std::integral_constant<AlignPolicy, AlignPolicy::kAny>{});
    }
}

} // namespace

cudaError_t divideByDecodeRuns(
        const DivideByElementRange* runs_h,
        uint32_t numRuns,
        uint64_t maxRunBytes,
        uint64_t totalBytes,
        void* scratch_d,
        size_t scratchBytes,
        size_t extraScratchOffsetBytes,
        FailureOutputs failure,
        cudaStream_t stream) noexcept
{
    if (numRuns == 0) {
        return cudaSuccess;
    }
    const size_t runsBytes =
            static_cast<size_t>(numRuns) * sizeof(DivideByElementRange);
    if (runs_h == nullptr || scratch_d == nullptr || scratchBytes < runsBytes
        || reinterpret_cast<uintptr_t>(scratch_d)
                        % alignof(DivideByElementRange)
                != 0
        || !hasValidFailureOutputs(failure)) {
        return cudaErrorInvalidValue;
    }

    // Mode 1: All runs fit in one warp each -> direct one-warp-per-block
    // dispatch with hardware load balancing across heterogeneous run sizes.
    if (maxRunBytes <= kDivideBySmallRunMaxBytes) {
        cudaError_t err = cudaMemcpyAsync(
                scratch_d, runs_h, runsBytes, cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) {
            return err;
        }
        const auto* const runs_d =
                static_cast<const DivideByElementRange*>(scratch_d);
        constexpr uint32_t kMaxSmallGrid = 65535u;
        const uint32_t grid = numRuns < kMaxSmallGrid ? numRuns : kMaxSmallGrid;
        return launchKernel(
                decodeDivideByWarpRunsKernel,
                dim3(grid),
                dim3(kWarpSize),
                0,
                stream,
                runs_d,
                numRuns,
                failure);
    }

    AlignPolicy policy = AlignPolicy::kAny;
    cudaError_t err    = chooseAlignPolicy(runs_h, numRuns, policy);
    if (err != cudaSuccess) {
        return err;
    }

    // Mode 2: At most 32 runs (each <= 32 GiB) -> device warp-scan tile
    // mapping specialized by alignment policy, no extra scratch needed.
    if (numRuns <= kFewRunsMax && maxRunBytes <= kFewRunsMaxBytes) {
        return dispatchByAlignPolicy(policy, [&](auto alignTag) {
            constexpr AlignPolicy kAlign = decltype(alignTag)::value;
            return launchFewRuns<kAlign>(
                    runs_h,
                    scratch_d,
                    runsBytes,
                    numRuns,
                    totalBytes,
                    failure,
                    stream);
        });
    }

    // Mode 3: > 32 runs with large runs (or any > 32 GiB run) -> validate
    // extra scratch and tile bounds before enqueuing any stream work, then
    // build inclusive prefix sums on the device (skipped when every run fits
    // in one tile) and dispatch per tile.
    const size_t tileEndsBytes =
            static_cast<size_t>(numRuns) * sizeof(uint32_t);
    if (extraScratchOffsetBytes < runsBytes
        || extraScratchOffsetBytes > scratchBytes
        || extraScratchOffsetBytes % alignof(uint32_t) != 0
        || scratchBytes - extraScratchOffsetBytes < tileEndsBytes) {
        return cudaErrorInvalidValue;
    }

    const void* kernelPtr = policy == AlignPolicy::kAligned16
            ? reinterpret_cast<const void*>(decodeDivideByManyRunsTiledKernel<
                                            AlignPolicy::kAligned16>)
            : policy == AlignPolicy::kElemAlignedDst
            ? reinterpret_cast<const void*>(decodeDivideByManyRunsTiledKernel<
                                            AlignPolicy::kElemAlignedDst>)
            : reinterpret_cast<const void*>(
                      decodeDivideByManyRunsTiledKernel<AlignPolicy::kAny>);
    const int variant     = 4 + static_cast<int>(policy);

    uint32_t target = 0;
    err             = cachedTargetBlocks(kernelPtr, variant, target);
    if (err != cudaSuccess) {
        return err;
    }
    const uint32_t tilePackets = chooseTilePackets(totalBytes, target, numRuns);
    const size_t tileBytes = static_cast<size_t>(tilePackets) * kPacketBytes;

    uint64_t runningTiles = 0;
    bool oneTilePerRun    = true;
    for (uint32_t i = 0; i < numRuns; ++i) {
        const size_t bytes = runs_h[i].nbElts * runs_h[i].eltWidth;
        const size_t tiles = ceilDiv(bytes, tileBytes);
        if (tiles != 1u) {
            oneTilePerRun = false;
        }
        runningTiles += tiles;
        if (runningTiles > std::numeric_limits<uint32_t>::max()) {
            return cudaErrorInvalidValue;
        }
    }
    if (runningTiles == 0) {
        return cudaSuccess;
    }
    cudaStreamCaptureStatus captureStatus = cudaStreamCaptureStatusNone;
    err = cudaStreamIsCapturing(stream, &captureStatus);
    if (err != cudaSuccess) {
        return err;
    }
    const bool isCapturing = captureStatus != cudaStreamCaptureStatusNone;

    uint32_t* const tileEnds_d = oneTilePerRun
            ? nullptr
            : reinterpret_cast<uint32_t*>(
                      static_cast<std::byte*>(scratch_d)
                      + extraScratchOffsetBytes);
    const uint32_t totalTiles  = static_cast<uint32_t>(runningTiles);
    return dispatchByAlignPolicy(policy, [&](auto alignTag) {
        constexpr AlignPolicy kAlign = decltype(alignTag)::value;
        return launchManyRuns<kAlign>(
                runs_h,
                scratch_d,
                runsBytes,
                tileEnds_d,
                numRuns,
                totalTiles,
                tilePackets,
                target,
                isCapturing,
                failure,
                stream);
    });
}

KernelLaunchInfo divideByDecodeLaunchInfo()
{
    return launchInfoFor(
            reinterpret_cast<const void*>(
                    decodeDivideByFewRunsTiledKernel<AlignPolicy::kAligned16>),
            kThreads);
}

} // namespace openzl::gpu
