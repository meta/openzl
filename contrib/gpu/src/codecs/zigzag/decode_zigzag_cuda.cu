// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/zigzag/decode_zigzag_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>

#include "contrib/gpu/src/codecs/zigzag/decode_zigzag_binding.hpp"
#include "contrib/gpu/src/codecs/zigzag/zigzag.hpp"
#include "contrib/gpu/src/common/cuda_launch.cuh"
#include "contrib/gpu/src/common/cuda_target.hpp"
#include "openzl/common/errors_internal.h"

namespace openzl::gpu {
namespace {

constexpr unsigned kWarpSize     = 32;
constexpr unsigned kFullWarpMask = 0xFFFFFFFFu;
constexpr int kWarpsPerBlock     = 4;
constexpr int kThreads           = kWarpsPerBlock * static_cast<int>(kWarpSize);
constexpr int kAlignedMinBlocks  = 16; // targets <= 32 registers per thread
constexpr int kShiftedMinBlocks  = 12; // targets <= 40 registers per thread
constexpr int kGeneralMinBlocks  = 8;  // targets <= 64 registers per thread
template <typename T>
constexpr int kAlignedUnrollFor      = sizeof(T) == 8 ? 1 : 2;
constexpr size_t kLargeRunBytes      = 32768;
constexpr size_t kMinTileBytes       = 2048;
constexpr size_t kTileAlignBytes     = 128;
constexpr uint32_t kSmallInlineMax   = 8;
constexpr uint32_t kLargeInlineMax   = 64;
constexpr uint32_t kTargetLargeWarps = 9216;
constexpr uint32_t kTargetMixedWarps = 4096;
constexpr uint32_t kMaxGridBlocks    = 65535;
constexpr int kScanBlockThreads      = 256;

enum class BatchAlign : uint8_t {
    Aligned16     = 0, // Every run has src and dst 16-byte aligned.
    DstEltAligned = 1, // Every run has dst aligned to sizeof(T).
    General       = 2, // Arbitrary byte offsets on src and dst.
};

template <typename T>
constexpr const char* kernelNameOf();

template <>
constexpr const char* kernelNameOf<uint8_t>()
{
    return "zigzag.u8.cuda";
}

template <>
constexpr const char* kernelNameOf<uint16_t>()
{
    return "zigzag.u16.cuda";
}

template <>
constexpr const char* kernelNameOf<uint32_t>()
{
    return "zigzag.u32.cuda";
}

template <>
constexpr const char* kernelNameOf<uint64_t>()
{
    return "zigzag.u64.cuda";
}

constexpr size_t ceilDivSize(size_t num, size_t den) noexcept
{
    return num / den + (num % den != 0 ? 1 : 0);
}

struct LargeRunTile {
    uint32_t runIdx;
    uint32_t tileEnd;
};

template <uint32_t MaxRuns>
struct InlineRunBatch {
    ZigzagElementRange runs[MaxRuns];
    uint32_t tileEnd[MaxRuns];
    uint32_t count;
    uint32_t totalTiles;
};

template <typename T>
__device__ __forceinline__ uint4 decodePacket16(uint4 packet);

template <>
__device__ __forceinline__ uint4 decodePacket16<uint8_t>(uint4 packet)
{
    return make_uint4(
            decodeZigzagU8x4(packet.x),
            decodeZigzagU8x4(packet.y),
            decodeZigzagU8x4(packet.z),
            decodeZigzagU8x4(packet.w));
}

template <>
__device__ __forceinline__ uint4 decodePacket16<uint16_t>(uint4 packet)
{
    return make_uint4(
            decodeZigzagU16x2(packet.x),
            decodeZigzagU16x2(packet.y),
            decodeZigzagU16x2(packet.z),
            decodeZigzagU16x2(packet.w));
}

template <>
__device__ __forceinline__ uint4 decodePacket16<uint32_t>(uint4 packet)
{
    return make_uint4(
            decodeZigzagElt<uint32_t>(packet.x),
            decodeZigzagElt<uint32_t>(packet.y),
            decodeZigzagElt<uint32_t>(packet.z),
            decodeZigzagElt<uint32_t>(packet.w));
}

template <>
__device__ __forceinline__ uint4 decodePacket16<uint64_t>(uint4 packet)
{
    const uint32_t maskLo = uint32_t{ 0 } - (packet.x & 1u);
    const uint32_t maskHi = uint32_t{ 0 } - (packet.z & 1u);
    return make_uint4(
            __funnelshift_r(packet.x, packet.y, 1u) ^ maskLo,
            (packet.y >> 1) ^ maskLo,
            __funnelshift_r(packet.z, packet.w, 1u) ^ maskHi,
            (packet.w >> 1) ^ maskHi);
}

template <typename T>
__device__ __forceinline__ T loadUnalignedLE(const std::byte* p)
{
    T value = 0;
#pragma unroll
    for (size_t b = 0; b < sizeof(T); ++b) {
        value |= static_cast<T>(static_cast<uint8_t>(p[b])) << (8 * b);
    }
    return value;
}

template <typename T>
__device__ __forceinline__ void storeUnalignedLE(std::byte* p, T value)
{
#pragma unroll
    for (size_t b = 0; b < sizeof(T); ++b) {
        p[b] = static_cast<std::byte>((value >> (8 * b)) & 0xFFu);
    }
}

template <typename T>
__device__ __forceinline__ void decodeScalarsWarp(
        const std::byte* src,
        std::byte* dst,
        size_t nbElts,
        unsigned lane,
        bool srcAligned,
        bool dstAligned)
{
    if (srcAligned && dstAligned) {
        const auto* const s = reinterpret_cast<const T*>(src);
        auto* const d       = reinterpret_cast<T*>(dst);
        for (size_t i = lane; i < nbElts; i += kWarpSize) {
            d[i] = decodeZigzagElt<T>(s[i]);
        }
        return;
    }
    if (dstAligned) {
        auto* const d = reinterpret_cast<T*>(dst);
        for (size_t i = lane; i < nbElts; i += kWarpSize) {
            d[i] = decodeZigzagElt<T>(loadUnalignedLE<T>(src + i * sizeof(T)));
        }
        return;
    }
    if (srcAligned) {
        const auto* const s = reinterpret_cast<const T*>(src);
        for (size_t i = lane; i < nbElts; i += kWarpSize) {
            storeUnalignedLE<T>(dst + i * sizeof(T), decodeZigzagElt<T>(s[i]));
        }
        return;
    }
    for (size_t i = lane; i < nbElts; i += kWarpSize) {
        const size_t off = i * sizeof(T);
        storeUnalignedLE<T>(
                dst + off, decodeZigzagElt<T>(loadUnalignedLE<T>(src + off)));
    }
}

template <typename T>
__device__ __forceinline__ void decodeWarpAlignedFast(
        const std::byte* __restrict__ origSrc,
        std::byte* __restrict__ origDst,
        size_t nbElts,
        unsigned lane)
{
    constexpr size_t kEltBytes = sizeof(T);
    constexpr size_t kPktElts  = sizeof(uint4) / kEltBytes;
    constexpr int kUnroll      = kAlignedUnrollFor<T>;
    const size_t numPackets    = nbElts / kPktElts;
    const auto* const srcVec   = reinterpret_cast<const uint4*>(origSrc);
    auto* const dstVec         = reinterpret_cast<uint4*>(origDst);

    if (numPackets <= static_cast<size_t>(~uint32_t{ 0 } - kWarpSize * 4u)) {
        const uint32_t nPkts = static_cast<uint32_t>(numPackets);
        uint32_t p           = lane;
        if constexpr (kUnroll > 1) {
            constexpr uint32_t kStride =
                    static_cast<uint32_t>(kUnroll) * kWarpSize;
            for (; p + static_cast<uint32_t>(kUnroll - 1) * kWarpSize < nPkts;
                 p += kStride) {
                uint4 in[kUnroll];
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    in[u] = __ldg(
                            srcVec + p + static_cast<uint32_t>(u) * kWarpSize);
                }
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    dstVec[p + static_cast<uint32_t>(u) * kWarpSize] =
                            decodePacket16<T>(in[u]);
                }
            }
        }
        for (; p < nPkts; p += kWarpSize) {
            dstVec[p] = decodePacket16<T>(__ldg(srcVec + p));
        }
    } else {
        for (size_t p = lane; p < numPackets; p += kWarpSize) {
            dstVec[p] = decodePacket16<T>(__ldg(srcVec + p));
        }
    }

    const size_t doneElts = numPackets * kPktElts;
    if (doneElts < nbElts) {
        const auto* const s = reinterpret_cast<const T*>(origSrc);
        auto* const d       = reinterpret_cast<T*>(origDst);
        for (size_t i = doneElts + lane; i < nbElts; i += kWarpSize) {
            d[i] = decodeZigzagElt<T>(s[i]);
        }
    }
}

template <unsigned WordSkew>
__device__ __forceinline__ uint4
realignWords(uint4 lo, uint4 hi, unsigned shiftBits)
{
    if constexpr (WordSkew == 0u) {
        return make_uint4(
                __funnelshift_r(lo.x, lo.y, shiftBits),
                __funnelshift_r(lo.y, lo.z, shiftBits),
                __funnelshift_r(lo.z, lo.w, shiftBits),
                __funnelshift_r(lo.w, hi.x, shiftBits));
    } else if constexpr (WordSkew == 1u) {
        return make_uint4(
                __funnelshift_r(lo.y, lo.z, shiftBits),
                __funnelshift_r(lo.z, lo.w, shiftBits),
                __funnelshift_r(lo.w, hi.x, shiftBits),
                __funnelshift_r(hi.x, hi.y, shiftBits));
    } else if constexpr (WordSkew == 2u) {
        return make_uint4(
                __funnelshift_r(lo.z, lo.w, shiftBits),
                __funnelshift_r(lo.w, hi.x, shiftBits),
                __funnelshift_r(hi.x, hi.y, shiftBits),
                __funnelshift_r(hi.y, hi.z, shiftBits));
    } else {
        return make_uint4(
                __funnelshift_r(lo.w, hi.x, shiftBits),
                __funnelshift_r(hi.x, hi.y, shiftBits),
                __funnelshift_r(hi.y, hi.z, shiftBits),
                __funnelshift_r(hi.z, hi.w, shiftBits));
    }
}

// Loads one bounded realigned 16-byte packet at index `idx` from 16-byte
// aligned `alignedBase` with byte skew in [1, 15]. Adjacent lanes share L1
// cache lines without warp shuffles.
template <unsigned WordSkew>
__device__ __forceinline__ uint4
loadDirectRealigned(const uint4* alignedBase, size_t idx, unsigned shiftBits)
{
    const uint4 lo = __ldg(alignedBase + idx);
    if constexpr (WordSkew == 0u) {
        const uint32_t hiX =
                __ldg(reinterpret_cast<const uint32_t*>(alignedBase + idx + 1));
        return realignWords<0u>(lo, make_uint4(hiX, 0, 0, 0), shiftBits);
    } else {
        const uint4 hi = __ldg(alignedBase + idx + 1);
        return realignWords<WordSkew>(lo, hi, shiftBits);
    }
}

template <typename T, unsigned WordSkew>
__device__ __forceinline__ void decodeDirectShiftedLoop(
        const uint4* alignedBase,
        uint4* dstVec,
        size_t numPackets,
        unsigned shiftBits,
        unsigned lane)
{
    size_t p = lane;
    for (; p + kWarpSize < numPackets; p += 2u * kWarpSize) {
        const uint4 pkt0 =
                loadDirectRealigned<WordSkew>(alignedBase, p, shiftBits);
        const uint4 pkt1 = loadDirectRealigned<WordSkew>(
                alignedBase, p + kWarpSize, shiftBits);
        dstVec[p]             = decodePacket16<T>(pkt0);
        dstVec[p + kWarpSize] = decodePacket16<T>(pkt1);
    }
    for (; p < numPackets; p += kWarpSize) {
        dstVec[p] = decodePacket16<T>(
                loadDirectRealigned<WordSkew>(alignedBase, p, shiftBits));
    }
}

template <typename Fn>
__device__ __forceinline__ void dispatchWordSkew(unsigned wordSkew, Fn&& fn)
{
    switch (wordSkew) {
        case 0u:
            fn(std::integral_constant<unsigned, 0u>{});
            break;
        case 1u:
            fn(std::integral_constant<unsigned, 1u>{});
            break;
        case 2u:
            fn(std::integral_constant<unsigned, 2u>{});
            break;
        default:
            fn(std::integral_constant<unsigned, 3u>{});
            break;
    }
}

template <typename T>
__device__ __forceinline__ void decodeWarpAlignedPeel(
        const std::byte* origSrc,
        std::byte* origDst,
        size_t nbElts,
        unsigned dstMod32,
        unsigned lane)
{
    constexpr size_t kEltBytes = sizeof(T);
    const size_t totalBytes    = nbElts * kEltBytes;
    const unsigned headBytes   = totalBytes >= kMinTileBytes
              ? ((32u - dstMod32) & 31u)
              : ((16u - (dstMod32 & 15u)) & 15u);
    if (totalBytes < static_cast<size_t>(headBytes) + sizeof(uint4)) {
        decodeScalarsWarp<T>(origSrc, origDst, nbElts, lane, true, true);
        return;
    }
    if (headBytes != 0u) {
        decodeScalarsWarp<T>(
                origSrc, origDst, headBytes / kEltBytes, lane, true, true);
    }
    decodeWarpAlignedFast<T>(
            origSrc + headBytes,
            origDst + headBytes,
            nbElts - headBytes / kEltBytes,
            lane);
}

template <typename T>
__device__ __forceinline__ void decodeWarpShiftedSrc(
        const std::byte* origSrc,
        std::byte* origDst,
        size_t nbElts,
        unsigned dstMod32,
        unsigned lane)
{
    constexpr size_t kEltBytes = sizeof(T);
    const size_t totalBytes    = nbElts * kEltBytes;
    const bool align32         = totalBytes >= kMinTileBytes;
    unsigned headBytes         = align32 ? ((32u - dstMod32) & 31u)
                                         : ((16u - (dstMod32 & 15u)) & 15u);
    const unsigned srcSkew     = static_cast<unsigned>(
            (reinterpret_cast<uintptr_t>(origSrc) + headBytes) & 15u);
    const bool srcEltAligned = (srcSkew & (kEltBytes - 1u)) == 0u;

    if (headBytes < srcSkew) {
        headBytes += (align32 ? 32u : 16u);
    }
    const unsigned lookaheadBytes =
            srcSkew < 4u ? (4u - srcSkew) : (sizeof(uint4) - srcSkew);
    if (totalBytes
        < static_cast<size_t>(headBytes) + sizeof(uint4) + lookaheadBytes) {
        decodeScalarsWarp<T>(
                origSrc, origDst, nbElts, lane, srcEltAligned, true);
        return;
    }

    decodeScalarsWarp<T>(
            origSrc, origDst, headBytes / kEltBytes, lane, srcEltAligned, true);

    const size_t numPackets =
            (totalBytes - headBytes - lookaheadBytes) / sizeof(uint4);
    const auto* const alignedBase =
            reinterpret_cast<const uint4*>(origSrc + headBytes - srcSkew);
    auto* const dstVec       = reinterpret_cast<uint4*>(origDst + headBytes);
    const unsigned shiftBits = (srcSkew & 3u) * 8u;

    dispatchWordSkew(srcSkew >> 2, [&](auto wordSkewTag) {
        constexpr unsigned kWordSkew = decltype(wordSkewTag)::value;
        decodeDirectShiftedLoop<T, kWordSkew>(
                alignedBase, dstVec, numPackets, shiftBits, lane);
    });

    const size_t doneBytes = headBytes + numPackets * sizeof(uint4);
    if (doneBytes < totalBytes) {
        decodeScalarsWarp<T>(
                origSrc + doneBytes,
                origDst + doneBytes,
                (totalBytes - doneBytes) / kEltBytes,
                lane,
                srcEltAligned,
                true);
    }
}

template <typename T>
__device__ __forceinline__ uint4
realignDecodedOut(uint4 dec, T nextDecoded, unsigned r)
{
    const unsigned rShift = (r & 3u) * 8u;
    const uint32_t nx     = static_cast<uint32_t>(nextDecoded);
    if constexpr (sizeof(T) <= 4) {
        return realignWords<0u>(dec, make_uint4(nx, 0, 0, 0), rShift);
    } else {
        if (r < 4u) {
            return realignWords<0u>(dec, make_uint4(nx, 0, 0, 0), rShift);
        }
        const uint32_t ny =
                static_cast<uint32_t>(static_cast<uint64_t>(nextDecoded) >> 32);
        return realignWords<1u>(dec, make_uint4(nx, ny, 0, 0), rShift);
    }
}

// Extracts the single element of type T starting at byte `srcSkew` (in 1..15)
// within `hi` (bytes 0..15) followed by `ext` (bytes 16..23 when needed).
template <typename T, unsigned WordSkew>
__device__ __forceinline__ T
extractNextElt(uint4 hi, uint2 ext, unsigned shiftBits)
{
    uint32_t w0 = 0;
    uint32_t w1 = 0;
    uint32_t w2 = 0;
    if constexpr (WordSkew == 0u) {
        w0 = hi.x;
        w1 = hi.y;
        w2 = hi.z;
    } else if constexpr (WordSkew == 1u) {
        w0 = hi.y;
        w1 = hi.z;
        w2 = hi.w;
    } else if constexpr (WordSkew == 2u) {
        w0 = hi.z;
        w1 = hi.w;
        w2 = ext.x;
    } else {
        w0 = hi.w;
        w1 = ext.x;
        w2 = ext.y;
    }
    const uint32_t lo32 = __funnelshift_r(w0, w1, shiftBits);
    if constexpr (sizeof(T) <= 4) {
        return static_cast<T>(lo32);
    } else {
        const uint32_t hi32 = __funnelshift_r(w1, w2, shiftBits);
        return static_cast<uint64_t>(lo32)
                | (static_cast<uint64_t>(hi32) << 32);
    }
}

template <typename T, unsigned WordSkew>
__device__ __forceinline__ uint4 decodeOneShiftedOut(
        const uint4* alignedBase,
        size_t idx,
        unsigned srcSkew,
        unsigned shiftBits,
        unsigned r)
{
    const uint4 lo = __ldg(alignedBase + idx);
    const uint4 hi = __ldg(alignedBase + idx + 1);
    uint2 ext      = make_uint2(0, 0);
    if constexpr (WordSkew >= 2u) {
        const unsigned spillBytes = srcSkew + static_cast<unsigned>(sizeof(T));
        if (spillBytes > 20u) {
            ext = __ldg(reinterpret_cast<const uint2*>(alignedBase + idx + 2));
        } else if (spillBytes > 16u) {
            ext.x = __ldg(
                    reinterpret_cast<const uint32_t*>(alignedBase + idx + 2));
        }
    }
    const uint4 dec =
            decodePacket16<T>(realignWords<WordSkew>(lo, hi, shiftBits));
    const T nextDec =
            decodeZigzagElt<T>(extractNextElt<T, WordSkew>(hi, ext, shiftBits));
    return realignDecodedOut<T>(dec, nextDec, r);
}

template <typename T, unsigned WordSkew>
__device__ __forceinline__ void decodeUnalignedDstShiftedLoop(
        const uint4* alignedBase,
        uint4* dstVec,
        size_t numOutPkts,
        unsigned srcSkew,
        unsigned shiftBits,
        unsigned r,
        unsigned lane)
{
    size_t p = lane;
    for (; p + kWarpSize < numOutPkts; p += 2u * kWarpSize) {
        const uint4 out0 = decodeOneShiftedOut<T, WordSkew>(
                alignedBase, p, srcSkew, shiftBits, r);
        const uint4 out1 = decodeOneShiftedOut<T, WordSkew>(
                alignedBase, p + kWarpSize, srcSkew, shiftBits, r);
        dstVec[p]             = out0;
        dstVec[p + kWarpSize] = out1;
    }
    for (; p < numOutPkts; p += kWarpSize) {
        dstVec[p] = decodeOneShiftedOut<T, WordSkew>(
                alignedBase, p, srcSkew, shiftBits, r);
    }
}

// Handles multi-byte outputs not aligned to sizeof(T): each lane loads its
// bounded aligned source packets, decodes its 16-byte packet plus the single
// trailing boundary element, and stores one aligned 16-byte output packet.
template <typename T>
__device__ __noinline__ void decodeWarpUnalignedDst(
        const std::byte* origSrc,
        std::byte* origDst,
        size_t nbElts,
        unsigned dstMod32,
        unsigned lane)
{
    constexpr unsigned kEltBytes = static_cast<unsigned>(sizeof(T));
    const size_t totalBytes      = nbElts * kEltBytes;
    const bool srcEltAligned =
            (reinterpret_cast<uintptr_t>(origSrc) & (kEltBytes - 1u)) == 0u;

    if (origSrc == origDst) {
        decodeScalarsWarp<T>(
                origSrc, origDst, nbElts, lane, srcEltAligned, false);
        return;
    }

    const unsigned alignMask = totalBytes >= kMinTileBytes ? 31u : 15u;
    const unsigned alignStep = alignMask + 1u;
    const unsigned dstAlign  = (alignStep - (dstMod32 & alignMask)) & alignMask;
    const unsigned r         = dstAlign & (kEltBytes - 1u);
    const unsigned dstOff0 =
            dstAlign >= 16u ? dstAlign : (dstAlign + alignStep);
    // Because kEltBytes divides 16 and dstOff0 >= 16, elemOff0 >= 16 > srcSkew.
    const unsigned elemOff0 = dstOff0 - r;
    const unsigned srcSkew  = static_cast<unsigned>(
            (reinterpret_cast<uintptr_t>(origSrc) + elemOff0) & 15u);

    // Reserve exact lookahead past [elemOff0, elemOff0 + 16 * numOutPkts) so
    // every bounded aligned source load stays inside [origSrc, origSrc +
    // totalBytes).
    unsigned tailReserve = kEltBytes;
    if (srcSkew != 0u) {
        const unsigned spillEnd = srcSkew + kEltBytes;
        if (spillEnd > 20u) {
            tailReserve = 24u - srcSkew;
        } else if (spillEnd > 16u) {
            tailReserve = 20u - srcSkew;
        } else {
            tailReserve = static_cast<unsigned>(sizeof(uint4)) - srcSkew;
        }
        if (tailReserve < kEltBytes) {
            tailReserve = kEltBytes;
        }
    }

    if (totalBytes
        < static_cast<size_t>(elemOff0) + sizeof(uint4) + tailReserve) {
        decodeScalarsWarp<T>(
                origSrc, origDst, nbElts, lane, srcEltAligned, false);
        return;
    }

    const size_t numOutPkts =
            (totalBytes - elemOff0 - tailReserve) / sizeof(uint4);

    decodeScalarsWarp<T>(
            origSrc, origDst, elemOff0 / kEltBytes, lane, srcEltAligned, false);
    if (lane == 0u) {
        const T headVal =
                decodeZigzagElt<T>(loadUnalignedLE<T>(origSrc + elemOff0));
        for (unsigned b = 0; b < r; ++b) {
            origDst[elemOff0 + b] =
                    static_cast<std::byte>((headVal >> (8u * b)) & 0xFFu);
        }
    }
    __syncwarp(kFullWarpMask);

    auto* const dstVec = reinterpret_cast<uint4*>(origDst + dstOff0);
    const auto* const alignedBase =
            reinterpret_cast<const uint4*>(origSrc + elemOff0 - srcSkew);

    if (srcSkew == 0u) {
        size_t p = lane;
        for (; p + kWarpSize < numOutPkts; p += 2u * kWarpSize) {
            const uint4 raw0 = __ldg(alignedBase + p);
            const T next0 =
                    __ldg(reinterpret_cast<const T*>(alignedBase + p + 1));
            const uint4 raw1 = __ldg(alignedBase + p + kWarpSize);
            const T next1 =
                    __ldg(reinterpret_cast<const T*>(
                            alignedBase + p + kWarpSize + 1));
            dstVec[p] = realignDecodedOut<T>(
                    decodePacket16<T>(raw0), decodeZigzagElt<T>(next0), r);
            dstVec[p + kWarpSize] = realignDecodedOut<T>(
                    decodePacket16<T>(raw1), decodeZigzagElt<T>(next1), r);
        }
        for (; p < numOutPkts; p += kWarpSize) {
            const uint4 raw = __ldg(alignedBase + p);
            const T next =
                    __ldg(reinterpret_cast<const T*>(alignedBase + p + 1));
            dstVec[p] = realignDecodedOut<T>(
                    decodePacket16<T>(raw), decodeZigzagElt<T>(next), r);
        }
    } else {
        const unsigned shiftBits = (srcSkew & 3u) * 8u;
        dispatchWordSkew(srcSkew >> 2, [&](auto wordSkewTag) {
            constexpr unsigned kWordSkew = decltype(wordSkewTag)::value;
            decodeUnalignedDstShiftedLoop<T, kWordSkew>(
                    alignedBase,
                    dstVec,
                    numOutPkts,
                    srcSkew,
                    shiftBits,
                    r,
                    lane);
        });
    }

    __syncwarp(kFullWarpMask);
    const size_t tailElemOff = elemOff0 + numOutPkts * sizeof(uint4);
    if (lane == 0u) {
        const T tailVal =
                decodeZigzagElt<T>(loadUnalignedLE<T>(origSrc + tailElemOff));
        for (unsigned b = r; b < kEltBytes; ++b) {
            origDst[tailElemOff + b] =
                    static_cast<std::byte>((tailVal >> (8u * b)) & 0xFFu);
        }
    }
    const size_t remElemStart = tailElemOff + kEltBytes;
    if (remElemStart < totalBytes) {
        decodeScalarsWarp<T>(
                origSrc + remElemStart,
                origDst + remElemStart,
                (totalBytes - remElemStart) / kEltBytes,
                lane,
                srcEltAligned,
                false);
    }
}

template <typename T, BatchAlign kAlign>
__device__ __forceinline__ void decodeWarpRange(
        const std::byte* origSrc,
        std::byte* origDst,
        size_t nbElts,
        unsigned lane)
{
    if (nbElts == 0) {
        return;
    }
    if constexpr (kAlign == BatchAlign::Aligned16) {
        decodeWarpAlignedFast<T>(origSrc, origDst, nbElts, lane);
    } else {
        const unsigned dstMod32 = static_cast<unsigned>(
                reinterpret_cast<uintptr_t>(origDst) & 31u);
        if constexpr (kAlign == BatchAlign::General && sizeof(T) > 1) {
            if ((dstMod32 & (sizeof(T) - 1u)) != 0u) {
                decodeWarpUnalignedDst<T>(
                        origSrc, origDst, nbElts, dstMod32, lane);
                return;
            }
        }
        const unsigned dstMod16 = dstMod32 & 15u;
        const unsigned srcMod16 = static_cast<unsigned>(
                reinterpret_cast<uintptr_t>(origSrc) & 15u);
        if (srcMod16 == dstMod16) {
            decodeWarpAlignedPeel<T>(origSrc, origDst, nbElts, dstMod32, lane);
        } else {
            decodeWarpShiftedSrc<T>(origSrc, origDst, nbElts, dstMod32, lane);
        }
    }
}

template <typename T, BatchAlign kAlign>
__device__ __forceinline__ void decodeRunTile(
        const ZigzagElementRange& run,
        size_t tileIdx,
        size_t tileElts,
        unsigned lane)
{
    const size_t startElt = tileIdx * tileElts;
    if (startElt >= run.nbElts) {
        return;
    }
    const size_t count   = run.nbElts - startElt < tileElts
              ? (run.nbElts - startElt)
              : tileElts;
    const size_t byteOff = startElt * sizeof(T);
    decodeWarpRange<T, kAlign>(
            run.src_d + byteOff, run.dst_d + byteOff, count, lane);
}

template <typename GetTileEnd>
__device__ __forceinline__ uint32_t
findTileOwner(uint32_t count, uint32_t tileId, GetTileEnd&& tileEndAt)
{
    uint32_t lo = 0;
    uint32_t hi = count - 1u;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        if (tileId < tileEndAt(mid)) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    return lo;
}

constexpr int minBlocksFor(BatchAlign align) noexcept
{
    switch (align) {
        case BatchAlign::Aligned16:
            return kAlignedMinBlocks;
        case BatchAlign::DstEltAligned:
            return kShiftedMinBlocks;
        default:
            return kGeneralMinBlocks;
    }
}

template <typename T, uint32_t MaxRuns, BatchAlign kAlign>
__global__
__launch_bounds__(kThreads, minBlocksFor(kAlign)) void decodeZigzagInlineKernel(
        InlineRunBatch<MaxRuns> batch,
        size_t tileElts)
{
    const unsigned lane      = threadIdx.x & (kWarpSize - 1u);
    const unsigned warpInBlk = threadIdx.x >> 5;
    const uint64_t warpStep  = static_cast<uint64_t>(gridDim.x)
            * static_cast<uint64_t>(kWarpsPerBlock);
    for (uint64_t tileId = static_cast<uint64_t>(blockIdx.x)
                         * static_cast<uint64_t>(kWarpsPerBlock)
                 + warpInBlk;
         tileId < batch.totalTiles;
         tileId += warpStep) {
        const uint32_t tid32    = static_cast<uint32_t>(tileId);
        const uint32_t idx      = batch.count == 1u
                     ? 0u
                     : findTileOwner(batch.count, tid32, [&](uint32_t i) {
                      return batch.tileEnd[i];
                  });
        const uint32_t baseTile = idx == 0u ? 0u : batch.tileEnd[idx - 1u];
        decodeRunTile<T, kAlign>(
                batch.runs[idx], tid32 - baseTile, tileElts, lane);
    }
}

template <typename T, BatchAlign kAlign>
__global__
__launch_bounds__(kThreads, minBlocksFor(kAlign)) void decodeZigzagWarpsKernel(
        const ZigzagElementRange* __restrict__ runs,
        uint32_t numRuns)
{
    const unsigned lane      = threadIdx.x & (kWarpSize - 1u);
    const unsigned warpInBlk = threadIdx.x >> 5;
    const uint64_t warpStep  = static_cast<uint64_t>(gridDim.x)
            * static_cast<uint64_t>(kWarpsPerBlock);
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x)
                         * static_cast<uint64_t>(kWarpsPerBlock)
                 + warpInBlk;
         r < numRuns;
         r += warpStep) {
        const ZigzagElementRange run = runs[r];
        decodeWarpRange<T, kAlign>(run.src_d, run.dst_d, run.nbElts, lane);
    }
}

template <typename T, BatchAlign kAlign>
__global__
__launch_bounds__(kThreads, minBlocksFor(kAlign)) void decodeZigzagUniformTiledKernel(
        const ZigzagElementRange* __restrict__ runs,
        uint32_t numRuns,
        uint32_t tilesPerRunShift,
        size_t tileElts)
{
    const unsigned lane      = threadIdx.x & (kWarpSize - 1u);
    const unsigned warpInBlk = threadIdx.x >> 5;
    const uint64_t warpStep  = static_cast<uint64_t>(gridDim.x)
            * static_cast<uint64_t>(kWarpsPerBlock);
    const uint32_t tileMask   = (uint32_t{ 1 } << tilesPerRunShift) - 1u;
    const uint64_t totalTiles = static_cast<uint64_t>(numRuns)
            << tilesPerRunShift;
    for (uint64_t t = static_cast<uint64_t>(blockIdx.x)
                         * static_cast<uint64_t>(kWarpsPerBlock)
                 + warpInBlk;
         t < totalTiles;
         t += warpStep) {
        const uint32_t runIdx  = static_cast<uint32_t>(t >> tilesPerRunShift);
        const uint32_t tileIdx = static_cast<uint32_t>(t) & tileMask;
        decodeRunTile<T, kAlign>(runs[runIdx], tileIdx, tileElts, lane);
    }
}

template <typename T, uint32_t MaxRuns, BatchAlign kAlign>
__global__
__launch_bounds__(kThreads, minBlocksFor(kAlign)) void decodeZigzagMixedInlineKernel(
        const ZigzagElementRange* __restrict__ runs,
        uint32_t numRuns,
        size_t largeRunElts,
        InlineRunBatch<MaxRuns> largeBatch,
        size_t tileElts)
{
    const unsigned lane      = threadIdx.x & (kWarpSize - 1u);
    const unsigned warpInBlk = threadIdx.x >> 5;
    const uint64_t warpStep  = static_cast<uint64_t>(gridDim.x)
            * static_cast<uint64_t>(kWarpsPerBlock);
    const uint64_t totalWork =
            static_cast<uint64_t>(largeBatch.totalTiles) + numRuns;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x)
                         * static_cast<uint64_t>(kWarpsPerBlock)
                 + warpInBlk;
         w < totalWork;
         w += warpStep) {
        if (w < largeBatch.totalTiles) {
            const uint32_t tileId = static_cast<uint32_t>(w);
            const uint32_t idx =
                    findTileOwner(largeBatch.count, tileId, [&](uint32_t i) {
                        return largeBatch.tileEnd[i];
                    });
            const uint32_t baseTile =
                    idx == 0u ? 0u : largeBatch.tileEnd[idx - 1u];
            decodeRunTile<T, kAlign>(
                    largeBatch.runs[idx], tileId - baseTile, tileElts, lane);
        } else {
            const uint32_t r = static_cast<uint32_t>(w - largeBatch.totalTiles);
            const ZigzagElementRange run = runs[r];
            if (run.nbElts <= largeRunElts) {
                decodeWarpRange<T, kAlign>(
                        run.src_d, run.dst_d, run.nbElts, lane);
            }
        }
    }
}

__device__ __forceinline__ uint32_t warpInclusiveScan(uint32_t v, unsigned lane)
{
#pragma unroll
    for (unsigned offset = 1u; offset < kWarpSize; offset <<= 1u) {
        const uint32_t prior = __shfl_up_sync(kFullWarpMask, v, offset);
        if (lane >= offset) {
            v += prior;
        }
    }
    return v;
}

__global__ __launch_bounds__(kScanBlockThreads) void buildLargeRunTableKernel(
        const ZigzagElementRange* __restrict__ runs,
        uint32_t numRuns,
        size_t largeRunElts,
        size_t tileElts,
        LargeRunTile* __restrict__ table)
{
    constexpr unsigned kScanWarps = kScanBlockThreads / kWarpSize;
    __shared__ uint32_t sCountTotals[kScanWarps];
    __shared__ uint32_t sTileTotals[kScanWarps];

    const unsigned tid  = threadIdx.x;
    const unsigned lane = tid & (kWarpSize - 1u);
    const unsigned warp = tid >> 5;

    uint32_t baseCount = 0;
    uint32_t baseTiles = 0;

    for (uint64_t chunk = 0; chunk < numRuns; chunk += kScanBlockThreads) {
        const uint64_t r  = chunk + tid;
        uint32_t isLarge  = 0;
        uint32_t runTiles = 0;
        if (r < numRuns) {
            const size_t n = runs[r].nbElts;
            if (n > largeRunElts) {
                isLarge  = 1u;
                runTiles = static_cast<uint32_t>(
                        n / tileElts + (n % tileElts != 0 ? 1 : 0));
            }
        }

        const uint32_t wCount = warpInclusiveScan(isLarge, lane);
        const uint32_t wTiles = warpInclusiveScan(runTiles, lane);
        if (lane == kWarpSize - 1u) {
            sCountTotals[warp] = wCount;
            sTileTotals[warp]  = wTiles;
        }
        __syncthreads();

        if (warp == 0u) {
            const uint32_t c     = lane < kScanWarps ? sCountTotals[lane] : 0u;
            const uint32_t t     = lane < kScanWarps ? sTileTotals[lane] : 0u;
            const uint32_t cScan = warpInclusiveScan(c, lane);
            const uint32_t tScan = warpInclusiveScan(t, lane);
            if (lane < kScanWarps) {
                sCountTotals[lane] = cScan;
                sTileTotals[lane]  = tScan;
            }
        }
        __syncthreads();

        const uint32_t warpCountBase =
                warp == 0u ? 0u : sCountTotals[warp - 1u];
        const uint32_t warpTileBase = warp == 0u ? 0u : sTileTotals[warp - 1u];
        if (isLarge != 0u) {
            const uint32_t outIdx  = baseCount + warpCountBase + wCount - 1u;
            const uint32_t endTile = baseTiles + warpTileBase + wTiles;
            table[outIdx]          = { static_cast<uint32_t>(r), endTile };
        }
        baseCount += sCountTotals[kScanWarps - 1u];
        baseTiles += sTileTotals[kScanWarps - 1u];
        __syncthreads();
    }
}

template <typename T, BatchAlign kAlign>
__global__
__launch_bounds__(kThreads, minBlocksFor(kAlign)) void decodeZigzagMixedTableKernel(
        const ZigzagElementRange* __restrict__ runs,
        uint32_t numRuns,
        size_t largeRunElts,
        const LargeRunTile* __restrict__ table,
        uint32_t numLargeRuns,
        uint32_t totalLargeTiles,
        size_t tileElts)
{
    const unsigned lane      = threadIdx.x & (kWarpSize - 1u);
    const unsigned warpInBlk = threadIdx.x >> 5;
    const uint64_t warpStep  = static_cast<uint64_t>(gridDim.x)
            * static_cast<uint64_t>(kWarpsPerBlock);
    const uint64_t totalWork = static_cast<uint64_t>(totalLargeTiles) + numRuns;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x)
                         * static_cast<uint64_t>(kWarpsPerBlock)
                 + warpInBlk;
         w < totalWork;
         w += warpStep) {
        if (w < totalLargeTiles) {
            const uint32_t tileId = static_cast<uint32_t>(w);
            const uint32_t idx =
                    findTileOwner(numLargeRuns, tileId, [&](uint32_t i) {
                        return table[i].tileEnd;
                    });
            const uint32_t baseTile = idx == 0u ? 0u : table[idx - 1u].tileEnd;
            decodeRunTile<T, kAlign>(
                    runs[table[idx].runIdx], tileId - baseTile, tileElts, lane);
        } else {
            const uint32_t r = static_cast<uint32_t>(w - totalLargeTiles);
            const ZigzagElementRange run = runs[r];
            if (run.nbElts <= largeRunElts) {
                decodeWarpRange<T, kAlign>(
                        run.src_d, run.dst_d, run.nbElts, lane);
            }
        }
    }
}

ZL_Report reportCudaError(const char* name, cudaError_t err) noexcept
{
    // DecodeKernel hooks receive no ZL_OperationContext.
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (err != cudaSuccess) {
        ZL_ERR(transform_executionFailure,
               "%s: CUDA error: %s",
               name,
               cudaGetErrorString(err));
    }
    return ZL_returnSuccess();
}

template <typename LaunchFn>
ZL_Report dispatchByAlign(
        const char* name,
        BatchAlign align,
        LaunchFn&& launchFn) noexcept
{
    switch (align) {
        case BatchAlign::Aligned16:
            return reportCudaError(
                    name,
                    launchFn(
                            std::integral_constant<
                                    BatchAlign,
                                    BatchAlign::Aligned16>{}));
        case BatchAlign::DstEltAligned:
            return reportCudaError(
                    name,
                    launchFn(
                            std::integral_constant<
                                    BatchAlign,
                                    BatchAlign::DstEltAligned>{}));
        default:
            return reportCudaError(
                    name,
                    launchFn(
                            std::integral_constant<
                                    BatchAlign,
                                    BatchAlign::General>{}));
    }
}

uint32_t blocksForWarps(uint64_t totalWarps) noexcept
{
    const uint64_t blocks =
            (totalWarps + static_cast<uint64_t>(kWarpsPerBlock) - 1u)
            / static_cast<uint64_t>(kWarpsPerBlock);
    const uint64_t clamped =
            std::min<uint64_t>(blocks, static_cast<uint64_t>(kMaxGridBlocks));
    return static_cast<uint32_t>(std::max<uint64_t>(1, clamped));
}

template <typename T>
size_t chooseTileElts(size_t totalLargeElts, uint32_t targetWarps) noexcept
{
    constexpr size_t kMinElts   = kMinTileBytes / sizeof(T);
    constexpr size_t kAlignElts = kTileAlignBytes / sizeof(T);
    const size_t raw            = totalLargeElts / targetWarps;
    const size_t rounded        = (raw / kAlignElts) * kAlignElts;
    return rounded > kMinElts ? rounded : kMinElts;
}

template <typename T>
constexpr BatchAlign classifyAlignMasks(
        uintptr_t bothMask,
        uintptr_t dstMask) noexcept
{
    if ((bothMask & 15u) == 0u) {
        return BatchAlign::Aligned16;
    }
    if ((dstMask & (sizeof(T) - 1u)) == 0u) {
        return BatchAlign::DstEltAligned;
    }
    return BatchAlign::General;
}

template <typename T>
BatchAlign classifyRunsAlign(
        const ZigzagElementRange* runs_h,
        uint32_t numRuns) noexcept
{
    uintptr_t bothMask = 0;
    uintptr_t dstMask  = 0;
    for (uint32_t i = 0; i < numRuns; ++i) {
        const auto s = reinterpret_cast<uintptr_t>(runs_h[i].src_d);
        const auto d = reinterpret_cast<uintptr_t>(runs_h[i].dst_d);
        bothMask |= s | d;
        dstMask |= d;
    }
    return classifyAlignMasks<T>(bothMask, dstMask);
}

template <typename TileCounter>
size_t fitTileElts(
        size_t tileElts,
        TileCounter&& countTiles,
        uint32_t& totalTiles) noexcept
{
    uint64_t sum = 0;
    while (true) {
        sum = countTiles(tileElts);
        if (sum <= std::numeric_limits<uint32_t>::max()
            || tileElts > std::numeric_limits<size_t>::max() / 2) {
            break;
        }
        tileElts *= 2;
    }
    totalTiles = static_cast<uint32_t>(sum);
    return tileElts;
}

template <typename T, uint32_t MaxRuns>
ZL_Report launchInlineBatch(
        const char* name,
        const ZigzagElementRange* runs_h,
        uint32_t numRuns,
        BatchAlign align,
        cudaStream_t stream) noexcept
{
    size_t totalElts = 0;
    for (uint32_t i = 0; i < numRuns; ++i) {
        const size_t n = runs_h[i].nbElts;
        totalElts      = n > std::numeric_limits<size_t>::max() - totalElts
                     ? std::numeric_limits<size_t>::max()
                     : totalElts + n;
    }
    uint32_t totalTiles   = 0;
    const size_t tileElts = fitTileElts(
            chooseTileElts<T>(totalElts, kTargetLargeWarps),
            [&](size_t candidateTileElts) {
                uint64_t sum = 0;
                for (uint32_t i = 0; i < numRuns; ++i) {
                    sum += ceilDivSize(runs_h[i].nbElts, candidateTileElts);
                }
                return sum;
            },
            totalTiles);
    InlineRunBatch<MaxRuns> batch{};
    batch.count  = numRuns;
    uint32_t acc = 0;
    for (uint32_t i = 0; i < numRuns; ++i) {
        batch.runs[i] = runs_h[i];
        acc += static_cast<uint32_t>(ceilDivSize(runs_h[i].nbElts, tileElts));
        batch.tileEnd[i] = acc;
    }
    batch.totalTiles    = totalTiles;
    const uint32_t grid = blocksForWarps(batch.totalTiles);
    return dispatchByAlign(name, align, [&](auto alignTag) {
        constexpr BatchAlign kAlign = decltype(alignTag)::value;
        return launchKernel(
                decodeZigzagInlineKernel<T, MaxRuns, kAlign>,
                grid,
                kThreads,
                0,
                stream,
                batch,
                tileElts);
    });
}

template <typename T>
ZL_Report launchWarpsBatch(
        const char* name,
        const ZigzagElementRange* runs_d,
        uint32_t numRuns,
        BatchAlign align,
        cudaStream_t stream) noexcept
{
    const uint32_t grid = blocksForWarps(numRuns);
    return dispatchByAlign(name, align, [&](auto alignTag) {
        constexpr BatchAlign kAlign = decltype(alignTag)::value;
        return launchKernel(
                decodeZigzagWarpsKernel<T, kAlign>,
                grid,
                kThreads,
                0,
                stream,
                runs_d,
                numRuns);
    });
}

template <typename T, uint32_t MaxRuns>
ZL_Report launchMixedInlineBatch(
        const char* name,
        const ZigzagElementRange* runs_h,
        const ZigzagElementRange* runs_d,
        uint32_t numRuns,
        const uint32_t* largeIdx,
        uint32_t numLarge,
        size_t largeRunElts,
        size_t initialTileElts,
        BatchAlign align,
        cudaStream_t stream) noexcept
{
    uint32_t totalTiles   = 0;
    const size_t tileElts = fitTileElts(
            initialTileElts,
            [&](size_t candidateTileElts) {
                uint64_t sum = 0;
                for (uint32_t j = 0; j < numLarge; ++j) {
                    sum += ceilDivSize(
                            runs_h[largeIdx[j]].nbElts, candidateTileElts);
                }
                return sum;
            },
            totalTiles);
    InlineRunBatch<MaxRuns> largeBatch{};
    uint32_t acc = 0;
    for (uint32_t j = 0; j < numLarge; ++j) {
        const ZigzagElementRange& run = runs_h[largeIdx[j]];
        largeBatch.runs[j]            = run;
        acc += static_cast<uint32_t>(ceilDivSize(run.nbElts, tileElts));
        largeBatch.tileEnd[j] = acc;
    }
    largeBatch.count      = numLarge;
    largeBatch.totalTiles = totalTiles;
    const uint32_t grid   = blocksForWarps(
            static_cast<uint64_t>(numRuns) + largeBatch.totalTiles);
    return dispatchByAlign(name, align, [&](auto alignTag) {
        constexpr BatchAlign kAlign = decltype(alignTag)::value;
        return launchKernel(
                decodeZigzagMixedInlineKernel<T, MaxRuns, kAlign>,
                grid,
                kThreads,
                0,
                stream,
                runs_d,
                numRuns,
                largeRunElts,
                largeBatch,
                tileElts);
    });
}

template <typename T>
struct ZigzagCudaKernel {
    static constexpr const char* kName     = kernelNameOf<T>();
    static constexpr size_t kLargeRunElts  = kLargeRunBytes / sizeof(T);
    static constexpr size_t kValMaxRunElts = 0;
    static constexpr size_t kValLargeRuns  = 1;
    static constexpr size_t kValMaxTiles   = 2;
    static_assert(kLargeRunElts > 0);
    static_assert((kLargeRunElts * sizeof(T)) % kTileAlignBytes == 0);
    static_assert((kMinTileBytes % kTileAlignBytes) == 0);

    static bool accepts(const CodecRunInfo& run)
    {
        return isZigzagCodecRun(run, sizeof(T));
    }

    static ZL_Report measure(
            poly::span<const CodecRunInfo> runs,
            ShardMeasure& measure)
    {
        // DecodeKernel hooks receive no ZL_OperationContext.
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        size_t nonEmptyRuns = 0;
        size_t largeRuns    = 0;
        uint64_t maxRunElts = 0;
        size_t maxTilesSum  = 0;
        for (const CodecRunInfo& run : runs) {
            ZL_ERR_IF_NE(
                    run.inputs.size(),
                    1,
                    logicError,
                    "%s: expected one input stream",
                    kName);
            const size_t nbElts = run.inputs[0].shape.numElts;
            if (nbElts == 0) {
                continue;
            }
            ZL_ERR_IF(
                    nonEmptyRuns == std::numeric_limits<uint32_t>::max(),
                    temporaryLibraryLimitation,
                    "%s: run count exceeds uint32_t limit",
                    kName);
            ++nonEmptyRuns;

            const size_t minTiles = ceilDivSize(nbElts, kLargeRunElts);
            ZL_ERR_IF(
                    minTiles > std::numeric_limits<uint32_t>::max()
                                    - maxTilesSum,
                    temporaryLibraryLimitation,
                    "%s: tile count exceeds uint32_t limit",
                    kName);
            maxTilesSum += minTiles;

            if (nbElts > kLargeRunElts) {
                ++largeRuns;
            }
            if (nbElts > maxRunElts) {
                maxRunElts = nbElts;
            }
        }
        measure                        = {};
        measure.values[kValMaxRunElts] = maxRunElts;
        measure.values[kValLargeRuns]  = static_cast<uint64_t>(largeRuns);
        measure.values[kValMaxTiles]   = static_cast<uint64_t>(maxTilesSum);
        measure.scratch.numDescriptors = nonEmptyRuns;
        measure.scratch.extraBytes     = largeRuns * sizeof(LargeRunTile);
        return ZL_returnSuccess();
    }

    static ZL_Report choose(
            poly::span<const ShardMeasure> shards,
            BatchChoices& choices)
    {
        // DecodeKernel hooks receive no ZL_OperationContext.
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        size_t totalRuns     = 0;
        uint64_t maxRunElts  = 0;
        uint64_t totalLarge  = 0;
        size_t totalMinTiles = 0;
        for (const ShardMeasure& shard : shards) {
            ZL_ERR_IF(
                    shard.scratch.numDescriptors
                            > std::numeric_limits<uint32_t>::max() - totalRuns,
                    temporaryLibraryLimitation,
                    "%s: merged run count exceeds uint32_t limit",
                    kName);
            totalRuns += shard.scratch.numDescriptors;

            const size_t shardTiles =
                    static_cast<size_t>(shard.values[kValMaxTiles]);
            ZL_ERR_IF(
                    shardTiles > std::numeric_limits<uint32_t>::max()
                                    - totalMinTiles,
                    temporaryLibraryLimitation,
                    "%s: merged tile count exceeds uint32_t limit",
                    kName);
            totalMinTiles += shardTiles;

            ZL_ERR_IF(
                    shard.values[kValLargeRuns]
                            > std::numeric_limits<uint32_t>::max() - totalLarge,
                    temporaryLibraryLimitation,
                    "%s: merged large-run count exceeds uint32_t limit",
                    kName);
            totalLarge += shard.values[kValLargeRuns];

            if (shard.values[kValMaxRunElts] > maxRunElts) {
                maxRunElts = shard.values[kValMaxRunElts];
            }
        }
        choices                        = {};
        choices.values[kValMaxRunElts] = maxRunElts;
        choices.values[kValLargeRuns]  = totalLarge;
        choices.descriptorSize         = sizeof(ZigzagElementRange);
        choices.alignment              = alignof(ZigzagElementRange);
        return ZL_returnSuccess();
    }

    static ZL_Report describe(
            const BatchChoices&,
            poly::span<const BoundCodecRun> runs,
            poly::span<std::byte> descriptors_h)
    {
        // DecodeKernel hooks receive no ZL_OperationContext.
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        ZL_ERR_IF_NE(
                descriptors_h.size() % sizeof(ZigzagElementRange),
                0,
                logicError,
                "%s: descriptor buffer size is not a multiple of descriptor size",
                kName);
        size_t offset = 0;
        for (const BoundCodecRun& run : runs) {
            const std::optional<ZigzagElementRange> range =
                    asZigzagCodecRun(run, sizeof(T));
            ZL_ERR_IF(
                    !range.has_value(),
                    parameter_invalid,
                    "%s: invalid bound run or null address",
                    kName);
            if (range->nbElts == 0) {
                continue;
            }
            ZL_ERR_IF_LT(
                    descriptors_h.size() - offset,
                    sizeof(ZigzagElementRange),
                    logicError,
                    "%s: runs produced more descriptors than measured",
                    kName);
            const ZigzagElementRange desc = *range;
            std::copy_n(
                    reinterpret_cast<const std::byte*>(&desc),
                    sizeof(desc),
                    descriptors_h.data() + offset);
            offset += sizeof(desc);
        }
        ZL_ERR_IF_NE(
                offset,
                descriptors_h.size(),
                logicError,
                "%s: runs produced fewer descriptors than measured",
                kName);
        return ZL_returnSuccess();
    }

    /**
     * Dispatches zigzag decode across warp-granular runs and tiles. Zigzag
     * decoding is defined on every unsigned bit pattern, so this kernel finds
     * no corrupt input and never writes @p failure.
     */
    static ZL_Report launch(
            const BatchChoices& choices,
            poly::span<const std::byte> descriptors_h,
            void* scratch_d,
            size_t scratchBytes,
            FailureOutputs /* failure */,
            void* nativeStream)
    {
        // DecodeKernel hooks receive no ZL_OperationContext.
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        if (descriptors_h.empty()) {
            return ZL_returnSuccess();
        }
        ZL_ERR_IF_NE(
                descriptors_h.size() % sizeof(ZigzagElementRange),
                0,
                logicError,
                "%s: descriptor buffer size is not a multiple of descriptor size",
                kName);
        const size_t numRunsSize =
                descriptors_h.size() / sizeof(ZigzagElementRange);
        ZL_ERR_IF_GT(
                numRunsSize,
                std::numeric_limits<uint32_t>::max(),
                logicError,
                "%s: run count exceeds uint32_t limit",
                kName);
        ZL_ERR_IF(
                scratch_d == nullptr || scratchBytes < descriptors_h.size()
                        || reinterpret_cast<uintptr_t>(scratch_d)
                                        % alignof(ZigzagElementRange)
                                != 0,
                logicError,
                "%s: scratch buffer is null, short, or misaligned",
                kName);

        const uint32_t numRuns   = static_cast<uint32_t>(numRunsSize);
        const auto* const runs_h = reinterpret_cast<const ZigzagElementRange*>(
                descriptors_h.data());
        const auto stream = static_cast<cudaStream_t>(nativeStream);

        if (numRuns <= kSmallInlineMax) {
            return launchInlineBatch<T, kSmallInlineMax>(
                    kName,
                    runs_h,
                    numRuns,
                    classifyRunsAlign<T>(runs_h, numRuns),
                    stream);
        }
        if (numRuns <= kLargeInlineMax) {
            return launchInlineBatch<T, kLargeInlineMax>(
                    kName,
                    runs_h,
                    numRuns,
                    classifyRunsAlign<T>(runs_h, numRuns),
                    stream);
        }

        // Caller provides pageable host descriptors (copied before return).
        ZL_ERR_IF_ERR(reportCudaError(
                kName,
                cudaMemcpyAsync(
                        scratch_d,
                        descriptors_h.data(),
                        descriptors_h.size(),
                        cudaMemcpyHostToDevice,
                        stream)));
        const auto* const runs_d =
                static_cast<const ZigzagElementRange*>(scratch_d);

        const uint64_t maxRunElts = choices.values[kValMaxRunElts];
        const uint64_t largeCount = choices.values[kValLargeRuns];

        if (largeCount == 0 && maxRunElts <= kLargeRunElts) {
            const BatchAlign align = numRuns <= 4096u
                    ? classifyRunsAlign<T>(runs_h, numRuns)
                    : BatchAlign::General;
            if (numRuns < kTargetLargeWarps
                && maxRunElts > (kMinTileBytes / sizeof(T))) {
                uint32_t shift = 0;
                while ((uint64_t{ numRuns } << shift) < kTargetLargeWarps
                       && (maxRunElts >> (shift + 1u))
                               >= (kMinTileBytes / sizeof(T))) {
                    ++shift;
                }
                if (shift > 0u) {
                    const size_t tilesPerRun    = size_t{ 1 } << shift;
                    constexpr size_t kAlignElts = kTileAlignBytes / sizeof(T);
                    const size_t rawTile        = ceilDivSize(
                            static_cast<size_t>(maxRunElts), tilesPerRun);
                    const size_t tileElts =
                            ceilDivSize(rawTile, kAlignElts) * kAlignElts;
                    const uint64_t totalWarps = static_cast<uint64_t>(numRuns)
                            << shift;
                    const uint32_t grid = blocksForWarps(totalWarps);
                    return dispatchByAlign(kName, align, [&](auto alignTag) {
                        constexpr BatchAlign kAlign = decltype(alignTag)::value;
                        return launchKernel(
                                decodeZigzagUniformTiledKernel<T, kAlign>,
                                grid,
                                kThreads,
                                0,
                                stream,
                                runs_d,
                                numRuns,
                                shift,
                                tileElts);
                    });
                }
            }
            return launchWarpsBatch<T>(kName, runs_d, numRuns, align, stream);
        }

        size_t totalLargeElts     = 0;
        size_t actualMaxLargeElts = 0;
        uint32_t actualLarge      = 0;
        uintptr_t bothMask        = 0;
        uintptr_t dstMask         = 0;
        std::array<uint32_t, kLargeInlineMax> largeIdx{};
        for (uint32_t i = 0; i < numRuns; ++i) {
            const auto s = reinterpret_cast<uintptr_t>(runs_h[i].src_d);
            const auto d = reinterpret_cast<uintptr_t>(runs_h[i].dst_d);
            bothMask |= s | d;
            dstMask |= d;
            const size_t n = runs_h[i].nbElts;
            if (n > kLargeRunElts) {
                totalLargeElts =
                        n > std::numeric_limits<size_t>::max() - totalLargeElts
                        ? std::numeric_limits<size_t>::max()
                        : totalLargeElts + n;
                if (n > actualMaxLargeElts) {
                    actualMaxLargeElts = n;
                }
                if (actualLarge < kLargeInlineMax) {
                    largeIdx[actualLarge] = i;
                }
                ++actualLarge;
            }
        }
        const BatchAlign align = classifyAlignMasks<T>(bothMask, dstMask);

        if (actualLarge == 0u) {
            return launchWarpsBatch<T>(kName, runs_d, numRuns, align, stream);
        }

        const size_t initialTileElts =
                chooseTileElts<T>(totalLargeElts, kTargetMixedWarps);
        if (initialTileElts >= actualMaxLargeElts) {
            return launchWarpsBatch<T>(kName, runs_d, numRuns, align, stream);
        }

        if (actualLarge <= kSmallInlineMax) {
            return launchMixedInlineBatch<T, kSmallInlineMax>(
                    kName,
                    runs_h,
                    runs_d,
                    numRuns,
                    largeIdx.data(),
                    actualLarge,
                    kLargeRunElts,
                    initialTileElts,
                    align,
                    stream);
        }
        if (actualLarge <= kLargeInlineMax) {
            return launchMixedInlineBatch<T, kLargeInlineMax>(
                    kName,
                    runs_h,
                    runs_d,
                    numRuns,
                    largeIdx.data(),
                    actualLarge,
                    kLargeRunElts,
                    initialTileElts,
                    align,
                    stream);
        }

        uint32_t totalLargeTiles = 0;
        const size_t tileElts    = fitTileElts(
                initialTileElts,
                [&](size_t candidateTileElts) {
                    uint64_t sum = 0;
                    for (uint32_t i = 0; i < numRuns; ++i) {
                        if (runs_h[i].nbElts > kLargeRunElts) {
                            sum += ceilDivSize(
                                    runs_h[i].nbElts, candidateTileElts);
                        }
                    }
                    return sum;
                },
                totalLargeTiles);

        const size_t extraOffset =
                extraScratchOffset(choices, descriptors_h.size());
        const size_t tableBytes =
                static_cast<size_t>(actualLarge) * sizeof(LargeRunTile);
        ZL_ERR_IF(
                extraOffset < descriptors_h.size() || extraOffset > scratchBytes
                        || scratchBytes - extraOffset < tableBytes,
                logicError,
                "%s: extra scratch buffer too small for large-run tile table",
                kName);
        auto* const table_d = reinterpret_cast<LargeRunTile*>(
                static_cast<std::byte*>(scratch_d) + extraOffset);
        ZL_ERR_IF_ERR(reportCudaError(
                kName,
                launchKernel(
                        buildLargeRunTableKernel,
                        1,
                        kScanBlockThreads,
                        0,
                        stream,
                        runs_d,
                        numRuns,
                        kLargeRunElts,
                        tileElts,
                        table_d)));
        const uint32_t grid = blocksForWarps(
                static_cast<uint64_t>(numRuns) + totalLargeTiles);
        return dispatchByAlign(kName, align, [&](auto alignTag) {
            constexpr BatchAlign kAlign = decltype(alignTag)::value;
            return launchKernel(
                    decodeZigzagMixedTableKernel<T, kAlign>,
                    grid,
                    kThreads,
                    0,
                    stream,
                    runs_d,
                    numRuns,
                    kLargeRunElts,
                    table_d,
                    actualLarge,
                    totalLargeTiles,
                    tileElts);
        });
    }

    static constexpr DecodeKernel makeKernel()
    {
        return {
            .name     = kName,
            .accepts  = accepts,
            .measure  = measure,
            .choose   = choose,
            .describe = describe,
            .launch   = launch,
        };
    }
};

} // namespace

poly::span<const DecodeKernel> zigzagCudaKernels(const CudaTarget& target)
{
    (void)target;
    static constexpr std::array<DecodeKernel, 4> kKernels = {
        ZigzagCudaKernel<uint8_t>::makeKernel(),
        ZigzagCudaKernel<uint16_t>::makeKernel(),
        ZigzagCudaKernel<uint32_t>::makeKernel(),
        ZigzagCudaKernel<uint64_t>::makeKernel(),
    };
    return kKernels;
}

} // namespace openzl::gpu
