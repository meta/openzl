// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/bitpack/decode_bitpack.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "contrib/gpu/src/codecs/bitpack/decode_bitpack_device.cuh"
#include "contrib/gpu/src/codecs/bitpack/decode_bitpack_optimized.cuh"
#include "contrib/gpu/src/common/cuda_launch.cuh"

namespace openzl::gpu {
namespace {

constexpr unsigned kWarpThreads   = 32;
constexpr unsigned kWarpsPerBlock = 4;
constexpr unsigned kBlockThreads  = kWarpThreads * kWarpsPerBlock;
constexpr uint32_t kMaxBlocks     = 65535;
constexpr uint32_t kBulkInt33Grid = 8192;
constexpr uint32_t kBulkInt64Grid = 16384;

__device__ uint64_t loadPackedValue(
        const uint8_t* src,
        size_t bitOffset,
        unsigned nbBits,
        uint64_t mask)
{
    src += bitOffset / 8;
    const unsigned shift = bitOffset % 8;
    const unsigned bytes = (shift + nbBits + 7) / 8;
    // Read only bytes intersecting this element. A value can use nine bytes;
    // shifting the first byte separately keeps every shift below 64.
    uint64_t value = src[0] >> shift;
    for (unsigned b = 1; b < bytes; ++b) {
        value |= uint64_t{ src[b] } << (8 * b - shift);
    }
    return value & mask;
}

template <typename Value>
__device__ __forceinline__ void
storeValue(uint8_t* dst, uint64_t value, bool aligned)
{
    if (aligned) {
        *reinterpret_cast<Value*>(dst) = static_cast<Value>(value);
    } else {
#pragma unroll
        for (unsigned b = 0; b < sizeof(Value); ++b) {
            dst[b] = static_cast<uint8_t>(value >> (8 * b));
        }
    }
}

// A wide field usually needs two or three aligned words. At either edge
// where that window would extend outside the payload, read exact bytes.
__device__ __forceinline__ uint64_t
loadWideValue(const BitpackRange& run, size_t bitOffset, uint64_t mask)
{
    const size_t byte   = bitOffset / 8;
    const auto* src_d   = run.src_d + byte;
    const unsigned skew = reinterpret_cast<uintptr_t>(src_d) % sizeof(uint32_t);
    const unsigned shift = skew * 8 + bitOffset % 8;
    // A partial wide field (or a skewed 32-bit field) always uses at
    // least two words.
    const bool threeWords = shift + run.nbBits > 64;
    const unsigned words  = 2 + threeWords;
    if (byte < skew || run.srcBytes - byte < words * sizeof(uint32_t) - skew) {
        return loadPackedValue(run.src_d, bitOffset, run.nbBits, mask);
    }
    const auto* packed_d = reinterpret_cast<const uint32_t*>(src_d - skew);
    const uint32_t a     = packed_d[0];
    const uint32_t b     = packed_d[1];
    const uint32_t c     = threeWords ? packed_d[2] : 0;
    return (uint64_t{ __funnelshift_r(a, b, shift) }
            | (uint64_t{ __funnelshift_r(b, c, shift) } << 32))
            & mask;
}

template <unsigned Threads>
__device__ void decodeWide(const BitpackRange& run, unsigned thread)
{
    const bool aligned =
            reinterpret_cast<uintptr_t>(run.dst_d) % alignof(uint64_t) == 0;
    const uint64_t mask = UINT64_MAX >> (64 - run.nbBits);
    for (size_t i = thread; i < run.nbElts; i += Threads) {
        storeValue<uint64_t>(
                run.dst_d + i * sizeof(uint64_t),
                loadWideValue(run, i * run.nbBits, mask),
                aligned);
    }
}

template <typename Value>
__device__ void decodeWordTiles(
        const BitpackRange& run,
        unsigned lane,
        unsigned skew,
        size_t firstTile,
        size_t endTile,
        bool alignedDst)
{
    const unsigned nbBits       = run.nbBits;
    const size_t tileBytes      = nbBits * sizeof(uint32_t);
    const unsigned wordsPerTile = nbBits + (skew != 0);
    const unsigned startBit     = lane * nbBits + skew * 8;
    const unsigned firstWord    = startBit / 32;
    const unsigned shift        = startBit % 32;
    const uint32_t mask         = UINT32_MAX >> (32 - nbBits);
    // Aligned power-of-two fields never straddle words.
    const bool mayCross =
            (nbBits & (nbBits - 1)) != 0 || ((skew * 8) & (nbBits - 1)) != 0;
    for (size_t tile = firstTile; tile < endTile; ++tile) {
        const auto* words = reinterpret_cast<const uint32_t*>(
                run.src_d + tile * tileBytes - skew);
        const uint32_t word = lane < wordsPerTile ? words[lane] : 0;
        const uint32_t value =
                detail::unpackWarpField(word, firstWord, shift, mask, mayCross);
        const size_t i = tile * kWarpThreads + lane;
        storeValue<Value>(run.dst_d + i * sizeof(Value), value, alignedDst);
    }
}

// Full-width fields already have CUDA's little-endian numeric layout.
template <unsigned Lanes>
__device__ void copyFullWidth(const BitpackRange& run, unsigned lane)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && CUDART_VERSION >= 13000
    if constexpr (Lanes == kBlockThreads) {
        // A CTA lane can copy a whole 32-byte sector when both planes align.
        using Packet                  = ulonglong4_32a;
        constexpr unsigned kWideBytes = sizeof(Packet);
        const auto addresses          = reinterpret_cast<uintptr_t>(run.src_d)
                | reinterpret_cast<uintptr_t>(run.dst_d);
        if ((addresses & (kWideBytes - 1)) == 0 && run.srcBytes >= kWideBytes) {
            const auto* src_d    = reinterpret_cast<const Packet*>(run.src_d);
            auto* dst_d          = reinterpret_cast<Packet*>(run.dst_d);
            const size_t packets = run.srcBytes / kWideBytes;
            for (size_t i = lane; i < packets; i += Lanes) {
                dst_d[i] = src_d[i];
            }
            const size_t tail = packets * kWideBytes + lane;
            if (tail < run.srcBytes) {
                run.dst_d[tail] = run.src_d[tail];
            }
            return;
        }
    }
#endif
    constexpr unsigned kPacketBytes = sizeof(uint4);
    constexpr unsigned kAlignMask   = alignof(uint4) - 1;
    const unsigned head = -reinterpret_cast<uintptr_t>(run.dst_d) & kAlignMask;
    if (run.srcBytes >= head + kPacketBytes) {
        const auto* src_d    = run.src_d + head;
        auto* dst_d          = reinterpret_cast<uint4*>(run.dst_d + head);
        const size_t packets = (run.srcBytes - head) / kPacketBytes;
        const auto srcAddr   = reinterpret_cast<uintptr_t>(src_d);
        const unsigned skew  = srcAddr % sizeof(uint32_t);
        if ((srcAddr & kAlignMask) == 0) {
            const auto* vectors_d = reinterpret_cast<const uint4*>(src_d);
            for (size_t i = lane; i < packets; i += Lanes) {
                dst_d[i] = vectors_d[i];
            }
        } else if (skew == 0) {
            const auto* words_d = reinterpret_cast<const uint32_t*>(src_d);
            for (size_t i = lane; i < packets; i += Lanes) {
                const auto* w_d = words_d + 4 * i;
                dst_d[i]        = uint4{ w_d[0], w_d[1], w_d[2], w_d[3] };
            }
        } else {
            const unsigned shift = skew * 8;
            for (size_t i = lane; i < packets; i += Lanes) {
                const size_t byte = head + i * kPacketBytes;
                if (byte < skew
                    || run.srcBytes - byte < kPacketBytes + 4 - skew) {
                    for (unsigned b = 0; b < kPacketBytes; ++b) {
                        run.dst_d[byte + b] = run.src_d[byte + b];
                    }
                    continue;
                }
                const auto* w_d = reinterpret_cast<const uint32_t*>(
                        run.src_d + byte - skew);
                dst_d[i] = uint4{
                    __funnelshift_r(w_d[0], w_d[1], shift),
                    __funnelshift_r(w_d[1], w_d[2], shift),
                    __funnelshift_r(w_d[2], w_d[3], shift),
                    __funnelshift_r(w_d[3], w_d[4], shift),
                };
            }
        }
        const size_t tail = (run.srcBytes - head) % kPacketBytes;
        if constexpr (Lanes >= 2 * (kPacketBytes - 1)) {
            if (lane < head + tail) {
                const size_t i =
                        lane < head ? lane : packets * kPacketBytes + lane;
                run.dst_d[i] = run.src_d[i];
            }
        } else {
            for (unsigned edge = lane; edge < head + tail; edge += Lanes) {
                const size_t i =
                        edge < head ? edge : packets * kPacketBytes + edge;
                run.dst_d[i] = run.src_d[i];
            }
        }
        return;
    }
    for (size_t i = lane; i < run.srcBytes; i += Lanes) {
        run.dst_d[i] = run.src_d[i];
    }
}

template <typename Value>
__device__ void decodePackedWarp(const BitpackRange& run, unsigned lane)
{
    const bool aligned =
            reinterpret_cast<uintptr_t>(run.dst_d) % alignof(Value) == 0;
    size_t head = 0;
    size_t tail = 0;
    const unsigned skew =
            reinterpret_cast<uintptr_t>(run.src_d) % sizeof(uint32_t);
    // A tile of 32 elements needs exactly nbBits words when aligned. At
    // 32 bits there is no lane left for the extra word when skewed.
    if (run.nbBits < 32 || (run.nbBits == 32 && skew == 0)) {
        size_t firstTile = 0;
        size_t endTile   = run.nbElts / kWarpThreads;
        if (skew != 0 && endTile != 0) {
            // Aligned loads span [tileStart - skew, tileEnd + 4 - skew).
            firstTile            = 1;
            const size_t endByte = endTile * run.nbBits * sizeof(uint32_t);
            if (run.srcBytes - endByte < sizeof(uint32_t) - skew) {
                --endTile;
            }
        }
        if (firstTile < endTile) {
            decodeWordTiles<Value>(
                    run, lane, skew, firstTile, endTile, aligned);
            head = firstTile * kWarpThreads;
            tail = endTile * kWarpThreads;
        }
    }

    // Use the exact-byte path at both edges and for skewed 32-bit fields.
    const size_t edges  = head + (run.nbElts - tail);
    const uint64_t mask = UINT64_MAX >> (64 - run.nbBits);
    const size_t rounds = edges / kWarpThreads + (lane < edges % kWarpThreads);
    for (size_t round = 0; round < rounds; ++round) {
        const size_t edge = round * kWarpThreads + lane;
        const size_t i    = edge < head ? edge : tail + (edge - head);
        const uint64_t value =
                loadPackedValue(run.src_d, i * run.nbBits, run.nbBits, mask);
        storeValue<Value>(run.dst_d + i * sizeof(Value), value, aligned);
    }
}

__device__ void decodePackedRange(const BitpackRange& run, unsigned lane)
{
    if (run.nbBits == run.eltWidth * 8) {
        copyFullWidth<kWarpThreads>(run, lane);
        return;
    }
    if (run.nbBits > 32
        || (run.nbBits == 32
            && reinterpret_cast<uintptr_t>(run.src_d) % 4 != 0)) {
        decodeWide<kWarpThreads>(run, lane);
        return;
    }
    switch (run.eltWidth) {
        case 1:
            decodePackedWarp<uint8_t>(run, lane);
            break;
        case 2:
            decodePackedWarp<uint16_t>(run, lane);
            break;
        case 4:
            decodePackedWarp<uint32_t>(run, lane);
            break;
        case 8:
            decodePackedWarp<uint64_t>(run, lane);
            break;
    }
}

__global__ void decodePackedBitpackRuns(
        const BitpackRange* runs,
        uint32_t count)
{
    const unsigned warp = threadIdx.x / kWarpThreads;
    const unsigned lane = threadIdx.x % kWarpThreads;
    for (size_t i = size_t{ blockIdx.x } * kWarpsPerBlock + warp; i < count;
         i += size_t{ gridDim.x } * kWarpsPerBlock) {
        const BitpackRange run = runs[i];
        if (run.nbElts == 0) {
            continue;
        }
        decodePackedRange(run, lane);
    }
}

// The paired-tile warp route loads compressed fields from two neighboring
// tiles of the same run ahead of unpacking. It uses two warps per CTA.
constexpr unsigned kInterleavedWarps   = 2;
constexpr unsigned kInterleavedThreads = kInterleavedWarps * kWarpThreads;

bool canUseInterleavedBitpack(const BitpackRange& run)
{
    if (run.nbElts == 0) {
        return true;
    }
    const uint32_t width = run.eltWidth;
    return (width == 1 || width == 2 || width == 4 || width == 8)
            && run.nbBits >= 1 && run.nbBits <= 31 && run.nbBits < width * 8;
}

// Read only the bytes intersecting a 1..31-bit field. A fifth byte is
// needed only when shift >= 2, so even its left shift is less than 32.
__device__ __forceinline__ uint32_t
loadEdge(const uint8_t* src, size_t bitOffset, unsigned nbBits)
{
    src += bitOffset / 8;
    const unsigned shift = bitOffset % 8;
    const unsigned bytes = (shift + nbBits + 7) / 8;
    uint32_t value       = __ldca(src) >> shift;
    for (unsigned b = 1; b < bytes; ++b) {
        value |= uint32_t{ __ldca(src + b) } << (8 * b - shift);
    }
    return value;
}

template <typename Value>
__device__ __forceinline__ void
storeInterleavedValue(uint8_t* dst, uint32_t value, bool aligned)
{
    const Value elt = static_cast<Value>(value);
    if (aligned) {
        __stwb(reinterpret_cast<Value*>(dst), elt); // CUDA is little-endian.
    } else {
#pragma unroll
        for (unsigned b = 0; b < sizeof(Value); ++b) {
            __stwb(dst + b, static_cast<uint8_t>(elt >> (8 * b)));
        }
    }
}

struct TileLayout {
    unsigned lane;
    unsigned skew;
    unsigned firstWord;
    unsigned shift;
    uint32_t mask;
    bool mayCross;
    bool alignedDst;
};

template <typename Value, unsigned Tiles, bool Joined = false>
__device__ __forceinline__ void decodeTileGroups(
        const BitpackRange& run,
        const TileLayout& layout,
        size_t firstTile,
        size_t groups)
{
    const unsigned tileWords = run.nbBits;
    const unsigned loadLanes =
            (Joined ? Tiles * tileWords : tileWords) + (layout.skew != 0);
    const auto* src = reinterpret_cast<const uint32_t*>(
            run.src_d + firstTile * tileWords * sizeof(uint32_t) - layout.skew);
    constexpr unsigned kTileDstBytes = kWarpThreads * sizeof(Value);
    auto* dst                        = run.dst_d + firstTile * kTileDstBytes;

    for (size_t group = 0; group < groups; ++group) {
        constexpr unsigned kLoads = Joined ? 1 : Tiles;
        uint32_t packed[kLoads]{};
        // Issue both independent loads before unpacking either tile. For
        // narrow pairs, one coalesced load covers both, including the
        // shared word at the tile boundary when the input is skewed.
        if (layout.lane < loadLanes) {
#pragma unroll
            for (unsigned load = 0; load < kLoads; ++load) {
                packed[load] = __ldca(src + load * tileWords + layout.lane);
            }
        }
#pragma unroll
        for (unsigned tile = 0; tile < Tiles; ++tile) {
            const uint32_t word = packed[Joined ? 0 : tile];
            const unsigned firstWord =
                    layout.firstWord + (Joined ? tile * tileWords : 0);
            const uint32_t value = detail::unpackWarpField(
                    word,
                    firstWord,
                    layout.shift,
                    layout.mask,
                    layout.mayCross);
            storeInterleavedValue<Value>(
                    dst + tile * kTileDstBytes + layout.lane * sizeof(Value),
                    value,
                    layout.alignedDst);
        }
        src += Tiles * tileWords;
        dst += Tiles * kTileDstBytes;
    }
}

template <typename Value>
__device__ __forceinline__ void decodeInterleavedWarp(
        const BitpackRange& run,
        unsigned lane)
{
    const unsigned skew =
            reinterpret_cast<uintptr_t>(run.src_d) % sizeof(uint32_t);
    const bool alignedDst =
            reinterpret_cast<uintptr_t>(run.dst_d) % alignof(Value) == 0;
    const unsigned nbBits = run.nbBits;
    const uint32_t mask   = UINT32_MAX >> (32 - nbBits);
    size_t firstTile      = 0;
    size_t endTile        = run.nbElts / kWarpThreads;
    if (skew != 0 && endTile != 0) {
        // Loads for a skewed tile span [tileStart - skew, tileEnd + 4 - skew).
        // Peel the first tile and any last tile that would read past srcBytes.
        firstTile            = 1;
        const size_t endByte = endTile * nbBits * sizeof(uint32_t);
        if (run.srcBytes - endByte < sizeof(uint32_t) - skew) {
            --endTile;
        }
    }

    size_t head = 0;
    size_t body = 0;
    if (firstTile < endTile) {
        const unsigned startBit = lane * nbBits + skew * 8;
        const TileLayout layout{
            lane,
            skew,
            startBit / 32,
            startBit % 32,
            mask,
            (nbBits & (nbBits - 1)) != 0 || ((skew * 8) & (nbBits - 1)) != 0,
            alignedDst,
        };
        const size_t tiles = endTile - firstTile;
        const size_t pairs = tiles / 2;
        if (pairs != 0) {
            // Byte fields always fit, even with the extra skew word.
            if (sizeof(Value) == 1
                || 2 * nbBits + (skew != 0) <= kWarpThreads) {
                decodeTileGroups<Value, 2, true>(run, layout, firstTile, pairs);
            } else {
                decodeTileGroups<Value, 2>(run, layout, firstTile, pairs);
            }
        }
        if (tiles % 2 != 0) {
            decodeTileGroups<Value, 1>(run, layout, endTile - 1, 1);
        }
        head = firstTile * kWarpThreads;
        body = tiles * kWarpThreads;
    }

    for (size_t edge = lane; edge < run.nbElts - body; edge += kWarpThreads) {
        const size_t i = edge < head ? edge : edge + body;
        storeInterleavedValue<Value>(
                run.dst_d + i * sizeof(Value),
                loadEdge(run.src_d, i * nbBits, nbBits) & mask,
                alignedDst);
    }
}

__global__ void decodeInterleavedBitpackRuns(
        const BitpackRange* runs,
        uint32_t count)
{
    const unsigned warp = threadIdx.x / kWarpThreads;
    const unsigned lane = threadIdx.x % kWarpThreads;
    for (size_t i = size_t{ blockIdx.x } * kInterleavedWarps + warp; i < count;
         i += size_t{ gridDim.x } * kInterleavedWarps) {
        const BitpackRange run = runs[i];
        if (run.nbElts == 0) {
            continue;
        }
        switch (run.eltWidth) {
            case 1:
                decodeInterleavedWarp<uint8_t>(run, lane);
                break;
            case 2:
                decodeInterleavedWarp<uint16_t>(run, lane);
                break;
            case 4:
                decodeInterleavedWarp<uint32_t>(run, lane);
                break;
            case 8:
                decodeInterleavedWarp<uint64_t>(run, lane);
                break;
        }
    }
}

// A thread decodes one contiguous, naturally aligned output packet.
// Word windows use only complete words inside the exact input chunk.
template <unsigned Bits>
__device__ __forceinline__ uint4
decodeBytePacket(const BitpackRange& run, size_t first)
{
    const size_t bit     = first * Bits;
    const size_t byte    = bit / 8;
    const unsigned skew  = reinterpret_cast<uintptr_t>(run.src_d + byte) & 3;
    const unsigned shift = skew * 8 + bit % 8;
    const unsigned words = Bits / 2 + (shift != 0);
    if (byte >= skew
        && run.srcBytes - byte >= words * sizeof(uint32_t) - skew) {
        const auto* words_d =
                reinterpret_cast<const uint32_t*>(run.src_d + byte - skew);
        const uint32_t lo  = words_d[0];
        const uint32_t mid = words_d[1];
        const uint32_t hi  = words > 2 ? words_d[2] : 0;
        const uint32_t a   = __funnelshift_r(lo, mid, shift);
        const uint32_t b   = __funnelshift_r(mid, hi, shift);
        if constexpr (Bits == 4) {
            const uint32_t packed[]{ a, b };
            return detail::unpackBytePacket<Bits>(packed);
        } else {
            const uint32_t next = words > 3 ? words_d[3] : 0;
            const uint32_t c    = __funnelshift_r(hi, next, shift);
            const uint32_t packed[]{ a, b, c };
            return detail::unpackBytePacket<Bits>(packed);
        }
    }
    // Only an edge packet can need this bounded byte path.
    uint32_t packet[4]{};
#pragma unroll
    for (unsigned word = 0; word < 4; ++word) {
#pragma unroll
        for (unsigned elt = 0; elt < 4; ++elt) {
            const auto value = loadPackedValue(
                    run.src_d,
                    bit + (word * 4 + elt) * Bits,
                    Bits,
                    (1u << Bits) - 1);
            packet[word] |= static_cast<uint32_t>(value) << (elt * 8);
        }
    }
    return make_uint4(packet[0], packet[1], packet[2], packet[3]);
}

template <unsigned Bits>
__device__ void decodeByteBlock(const BitpackRange& run)
{
    constexpr unsigned kPacket = sizeof(uint4);
    const size_t peel = -reinterpret_cast<uintptr_t>(run.dst_d) & (kPacket - 1);
    const size_t head = peel < run.nbElts ? peel : run.nbElts;
    const size_t packets = (run.nbElts - head) / kPacket;
    auto* output_d       = reinterpret_cast<uint4*>(run.dst_d + head);
    for (size_t packet = threadIdx.x; packet < packets;
         packet += kBlockThreads) {
        output_d[packet] = decodeBytePacket<Bits>(run, head + packet * kPacket);
    }
    const size_t body = packets * kPacket;
    for (size_t edge = threadIdx.x; edge < run.nbElts - body;
         edge += kBlockThreads) {
        const size_t i = edge < head ? edge : edge + body;
        run.dst_d[i]   = static_cast<uint8_t>(
                loadPackedValue(run.src_d, i * Bits, Bits, (1u << Bits) - 1));
    }
}

__global__ __launch_bounds__(kBlockThreads) void decodeBlockBitpackChunks(
        const BitpackRange* chunks_d,
        uint32_t count)
{
    const unsigned warp = threadIdx.x / kWarpThreads;
    const unsigned lane = threadIdx.x % kWarpThreads;
    for (size_t i = blockIdx.x; i < count; i += gridDim.x) {
        const BitpackRange chunk = chunks_d[i];
        if (chunk.nbBits == chunk.eltWidth * 8) {
            copyFullWidth<kBlockThreads>(chunk, threadIdx.x);
        } else if (chunk.nbBits > 32) {
            decodeWide<kBlockThreads>(chunk, threadIdx.x);
        } else if (chunk.eltWidth == 1 && chunk.nbBits == 4) {
            decodeByteBlock<4>(chunk);
        } else if (chunk.eltWidth == 1 && chunk.nbBits == 6) {
            decodeByteBlock<6>(chunk);
        } else {
            // These warps decode slices of the same CTA chunk, not separate
            // run descriptors. Each slice starts at a whole packed word.
            const auto first =
                    bitpackChunkStart(chunk.nbElts, 32, kWarpsPerBlock, warp);
            const auto end = bitpackChunkStart(
                    chunk.nbElts, 32, kWarpsPerBlock, warp + 1);
            if (first < end) {
                decodePackedRange(bitpackSubrange(chunk, first, end), lane);
            }
        }
    }
}

__device__ __forceinline__ uint64_t
unpack33(uint32_t a, uint32_t b, unsigned shift)
{
    return uint64_t{ __funnelshift_r(a, b, shift) }
    | (uint64_t{ (b >> shift) & 1 } << 32);
}

template <unsigned Elts, unsigned Lanes>
__device__ __forceinline__ void decodeUniformShifted33(
        BitpackPlanes planes,
        unsigned lane)
{
    constexpr unsigned kBytes = Elts * 33 / 8;
    const auto src            = reinterpret_cast<uintptr_t>(planes.src_d);
    const auto dst            = reinterpret_cast<uintptr_t>(planes.dst_d);
    const unsigned inSkew     = src & 3;
    const unsigned outSkew    = dst & 7;
    if (outSkew > 3) {
        decodeWide<Lanes>(
                { planes.src_d, planes.dst_d, kBytes, Elts, 8, 33 }, lane);
        return;
    }
    const auto* input = reinterpret_cast<const uint32_t*>(src - inSkew);
    auto* output      = reinterpret_cast<uint64_t*>(dst - outSkew);
    for (unsigned i = lane; i < Elts; i += Lanes) {
        const unsigned phase = i % 32 + inSkew * 8;
        const unsigned word  = i + i / 32 + phase / 32;
        uint64_t value;
        // After aligning down, the first or last word can extend outside
        // the exact range. Only those edge fields use byte loads.
        if (word >= (inSkew != 0) && word + 2 <= (kBytes + inSkew) / 4) {
            value = unpack33(input[word], input[word + 1], phase % 32);
        } else {
            value = loadPackedValue(
                    planes.src_d, i * 33, 33, (uint64_t{ 1 } << 33) - 1);
        }
        if (i != 0 || outSkew == 0) {
            // At most three bytes belong to the previous 33-bit value.
            // Those high-order bytes are zero; the shifted store supplies
            // them without touching the previous range or reading a neighbor.
            output[i] = value << (outSkew * 8);
        } else {
            for (unsigned b = 0; b < 8 - outSkew; ++b) {
                planes.dst_d[b] = static_cast<uint8_t>(value >> (8 * b));
            }
        }
        if (i == Elts - 1 && outSkew != 0) {
            for (unsigned b = 0; b < outSkew; ++b) {
                planes.dst_d[Elts * 8 - outSkew + b] = 0;
            }
        }
    }
}

template <unsigned Elts, unsigned Lanes>
__device__ __forceinline__ void decodeUniform33(
        BitpackPlanes planes,
        unsigned lane)
{
    static_assert(Elts % kWarpThreads == 0);
    const auto src = reinterpret_cast<uintptr_t>(planes.src_d);
    const auto dst = reinterpret_cast<uintptr_t>(planes.dst_d);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && CUDART_VERSION >= 13000
    if (src % alignof(uint32_t) == 0 && dst % 32 == 0) {
        // A four-value packet uses five input words and fills one output
        // sector. The explicit 256-bit store avoids two 128-bit stores.
        const auto* input = reinterpret_cast<const uint32_t*>(planes.src_d);
#    pragma unroll 2
        for (unsigned i = lane * 4; i < Elts; i += Lanes * 4) {
            const auto* w        = input + i + i / kWarpThreads;
            const unsigned shift = i % kWarpThreads;
            const auto a         = unpack33(w[0], w[1], shift);
            const auto b         = unpack33(w[1], w[2], shift + 1);
            const auto c         = unpack33(w[2], w[3], shift + 2);
            const auto d         = unpack33(w[3], w[4], shift + 3);
            asm volatile(
                    "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                    :
                    : "l"(__cvta_generic_to_global(planes.dst_d + i * 8)),
                      "r"(static_cast<uint32_t>(a)),
                      "r"(static_cast<uint32_t>(a >> 32)),
                      "r"(static_cast<uint32_t>(b)),
                      "r"(static_cast<uint32_t>(b >> 32)),
                      "r"(static_cast<uint32_t>(c)),
                      "r"(static_cast<uint32_t>(c >> 32)),
                      "r"(static_cast<uint32_t>(d)),
                      "r"(static_cast<uint32_t>(d >> 32))
                    : "memory");
        }
        return;
    }
#endif
    if (src % alignof(uint32_t) != 0 || dst % alignof(ulonglong2) != 0) {
        decodeUniformShifted33<Elts, Lanes>(planes, lane);
        return;
    }
    const auto* input = reinterpret_cast<const uint32_t*>(planes.src_d);
    auto* output      = reinterpret_cast<ulonglong2*>(planes.dst_d);
    // Each 32 fields occupy 33 words. Two adjacent fields need only
    // three words, including the last pair in an exactly sized tile.
    // Map each pair to one naturally aligned 16-byte store.
#pragma unroll 2
    for (unsigned i = lane * 2; i < Elts; i += Lanes * 2) {
        const auto* words    = input + i + i / kWarpThreads;
        const unsigned shift = i % kWarpThreads;
        const uint32_t a = words[0], b = words[1], c = words[2];
        output[i / 2] = make_ulonglong2(
                unpack33(a, b, shift), unpack33(b, c, shift + 1));
    }
}

template <unsigned Elts, unsigned Lanes>
__device__ __forceinline__ void copyUniform64(
        BitpackPlanes planes,
        unsigned lane)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && CUDART_VERSION >= 13000
    using Packet = ulonglong4_32a;
#else
    using Packet = uint4;
#endif
    if ((reinterpret_cast<uintptr_t>(planes.src_d)
         | reinterpret_cast<uintptr_t>(planes.dst_d))
        % alignof(Packet)) {
        copyFullWidth<Lanes>(
                { planes.src_d, planes.dst_d, Elts * 8, Elts, 8, 64 }, lane);
        return;
    }
    const auto* input = reinterpret_cast<const Packet*>(planes.src_d);
    auto* output      = reinterpret_cast<Packet*>(planes.dst_d);
#pragma unroll 2
    for (unsigned i = lane; i < Elts * 8 / sizeof(Packet); i += Lanes) {
        output[i] = input[i];
    }
}

template <
        unsigned Bits,
        unsigned Elts,
        unsigned Lanes,
        unsigned Group,
        unsigned Threads>
__global__ __launch_bounds__(Threads) void decodeBitpackDenseU64(
        const BitpackPlanes* planes_d,
        uint32_t count)
{
    constexpr unsigned kRuns = Threads / Lanes;
    const unsigned lane      = threadIdx.x % Lanes;
    for (size_t i = size_t{ blockIdx.x } * kRuns + threadIdx.x / Lanes;
         i < count;
         i += size_t{ gridDim.x } * kRuns) {
        // The planner emits the original tile slots. For a grouped CTA,
        // the first slot addresses the complete, contiguous group.
        const auto planes = planes_d[i * Group];
        if constexpr (Bits == 33) {
            decodeUniform33<Elts, Lanes>(planes, lane);
        } else {
            copyUniform64<Elts, Lanes>(planes, lane);
        }
    }
}

template <
        unsigned Bits,
        unsigned Elts,
        unsigned Lanes,
        unsigned Group,
        unsigned Threads>
void launchUniform(
        const BitpackPlanes* planes_d,
        uint32_t count,
        cudaStream_t stream,
        uint32_t cap)
{
    constexpr unsigned kRuns = Threads / Lanes;
    const uint32_t groups    = count / Group;
    ZL_CUDA_CHECK(launchKernel(
            decodeBitpackDenseU64<Bits, Elts * Group, Lanes, Group, Threads>,
            std::min((groups - 1) / kRuns + 1, cap),
            Threads,
            0,
            stream,
            planes_d,
            groups));
}

__global__
__launch_bounds__(kBlockThreads) void decodeBitpackDenseU64UnpackEdges(
        const BitpackInt33Tile* tiles_d,
        uint32_t count)
{
    constexpr unsigned kElts  = uniformBlockElements(33);
    constexpr unsigned kGroup = kBitpackInt33BulkTiles;
    static_assert(kGroup == kWarpsPerBlock);
    const unsigned warp = threadIdx.x / kWarpThreads;
    const unsigned lane = threadIdx.x % kWarpThreads;
    for (size_t i = size_t{ blockIdx.x } * kGroup; i < count;
         i += size_t{ gridDim.x } * kGroup) {
        const auto first = tiles_d[i];
        if (first.wholeGroup) {
            decodeUniform33<kElts * kGroup, kBlockThreads>(
                    { first.src_d, first.dst_d }, threadIdx.x);
        } else if (i + warp < count) {
            // Crossing an original run boundary requires independent
            // warps, each with its own exact input bounds.
            const auto tile = tiles_d[i + warp];
            if (tile.elts == kElts) {
                decodeUniform33<kElts, kWarpThreads>(
                        { tile.src_d, tile.dst_d }, lane);
            } else {
                decodeWide<kWarpThreads>(
                        { tile.src_d,
                          tile.dst_d,
                          (tile.elts * size_t{ 33 } + 7) / 8,
                          tile.elts,
                          8,
                          33 },
                        lane);
            }
        }
    }
}

__global__ __launch_bounds__(kBlockThreads) void decodeBitpackDenseU64CopyEdges(
        const BitpackRange* tiles_d,
        uint32_t count)
{
    constexpr unsigned kElts = uniformBlockElements(64);
    for (size_t i = blockIdx.x; i < count; i += gridDim.x) {
        const auto tile = tiles_d[i];
        if (tile.nbElts == kElts) {
            copyUniform64<kElts, kBlockThreads>(
                    { tile.src_d, tile.dst_d }, threadIdx.x);
        } else {
            copyFullWidth<kBlockThreads>(tile, threadIdx.x);
        }
    }
}

template <unsigned Bits>
void launchUniformShape(
        BitpackUniform::Shape shape,
        const BitpackPlanes* planes_d,
        uint32_t count,
        cudaStream_t stream)
{
    constexpr unsigned kDenseThreads = 256;
    constexpr uint32_t kDenseGridCap = 32768;
#if CUDART_VERSION >= 13000
    constexpr unsigned kTinyLanes = 8;
#else
    constexpr unsigned kTinyLanes = 16;
#endif
    switch (shape) {
        case BitpackUniform::Shape::Short32:
            return launchUniform<Bits, 32, kTinyLanes, 1, kDenseThreads>(
                    planes_d, count, stream, kDenseGridCap);
        case BitpackUniform::Shape::Short128:
            return launchUniform<Bits, 128, kWarpThreads, 1, kDenseThreads>(
                    planes_d, count, stream, kDenseGridCap);
        case BitpackUniform::Shape::Long:
            return launchUniform<
                    Bits,
                    uniformBlockElements(Bits),
                    kBlockThreads,
                    uniformBlockGroup(Bits),
                    kBlockThreads>(
                    planes_d,
                    count,
                    stream,
                    Bits == 33 ? kBulkInt33Grid : kBulkInt64Grid);
        case BitpackUniform::Shape::LongWithEdges:
        case BitpackUniform::Shape::None:
            return;
    }
}

} // namespace

void launchDenseU64Bitpack(
        BitpackUniform layout,
        const BitpackPlanes* planes_d,
        uint32_t count,
        cudaStream_t stream)
{
    if (layout.bits == 33) {
        launchUniformShape<33>(layout.shape, planes_d, count, stream);
    } else {
        launchUniformShape<64>(layout.shape, planes_d, count, stream);
    }
}

void launchDenseU64BitpackWithEdges(
        BitpackUniform layout,
        const void* tiles_d,
        uint32_t count,
        cudaStream_t stream)
{
    if (layout.bits == 33) {
        ZL_CUDA_CHECK(launchKernel(
                decodeBitpackDenseU64UnpackEdges,
                std::min(
                        (count - 1) / kBitpackInt33BulkTiles + 1,
                        kBulkInt33Grid),
                kBlockThreads,
                0,
                stream,
                static_cast<const BitpackInt33Tile*>(tiles_d),
                count));
        return;
    }
    ZL_CUDA_CHECK(launchKernel(
            decodeBitpackDenseU64CopyEdges,
            std::min(count, kBulkInt64Grid),
            kBlockThreads,
            0,
            stream,
            static_cast<const BitpackRange*>(tiles_d),
            count));
}

void BitpackLaunch::addRun(const BitpackRange& run)
{
    if (route_ == BitpackRoute::Warp) {
        interleaved_ = interleaved_ && canUseInterleavedBitpack(run);
    }
    if (route_ != BitpackRoute::StagedU32Warp) {
        return;
    }
    const auto src = reinterpret_cast<uintptr_t>(run.src_d);
    const auto dst = reinterpret_cast<uintptr_t>(run.dst_d);
    alignedInput_  = alignedInput_ && (src & 15) == 0;
    alignedOutput_ = alignedOutput_ && (dst & 31) == 0;
    shiftedOutput_ = shiftedOutput_ || (dst & 3) != 0;
}

void BitpackLaunch::launch(
        const BitpackRange* runs_d,
        uint32_t count,
        cudaStream_t stream) const
{
    if (count == 0) {
        return;
    }
    if (route_ == BitpackRoute::DirectU8Warp
        || route_ == BitpackRoute::DirectU8Block) {
        return launchDirectBytePackets(
                runs_d, count, stream, route_ == BitpackRoute::DirectU8Block);
    }
    if (route_ == BitpackRoute::StagedU32Warp
        || route_ == BitpackRoute::StagedU32Block) {
        const auto mode = shiftedOutput_ ? StagedU32BitpackMode::ShiftedStore
                : !alignedOutput_        ? StagedU32BitpackMode::SplitStore
                : alignedInput_          ? StagedU32BitpackMode::Aligned
                                         : StagedU32BitpackMode::Realigned;
        return launchStagedU32BitpackRuns(
                runs_d,
                count,
                stream,
                mode,
                route_ == BitpackRoute::StagedU32Block);
    }
    if (route_ == BitpackRoute::Block) {
        if (stagedFormat_ != 0) {
            return launchStagedBitpackPackets(
                    runs_d,
                    count,
                    stagedPacketWidth(stagedFormat_),
                    stagedPacketBits(stagedFormat_),
                    stream);
        }
        ZL_CUDA_CHECK(launchKernel(
                decodeBlockBitpackChunks,
                std::min(count, kMaxBlocks),
                kBlockThreads,
                0,
                stream,
                runs_d,
                count));
        return;
    }
    if (interleaved_) {
        const uint32_t blocks = (count - 1) / kInterleavedWarps + 1;
        ZL_CUDA_CHECK(launchKernel(
                decodeInterleavedBitpackRuns,
                std::min(blocks, kMaxBlocks),
                kInterleavedThreads,
                0,
                stream,
                runs_d,
                count));
        return;
    }
    const uint32_t blocks = (count - 1) / kWarpsPerBlock + 1;
    ZL_CUDA_CHECK(launchKernel(
            decodePackedBitpackRuns,
            std::min(blocks, kMaxBlocks),
            kBlockThreads,
            0,
            stream,
            runs_d,
            count));
}

} // namespace openzl::gpu
