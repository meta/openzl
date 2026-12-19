// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_staged.cuh"

#include <algorithm>
#include <type_traits>

#include <cuda_pipeline.h>

#include "contrib/gpu/src/common/cuda_launch.cuh"

namespace openzl::gpu {
namespace {

using Packet                           = uint4;
constexpr unsigned kWarpSize           = 32;
constexpr unsigned kFullWarp           = 0xffffffffu;
constexpr unsigned kSliceBytes         = kWarpSize * sizeof(Packet);
constexpr unsigned kTilePackets        = kTransposeStageBytes / sizeof(Packet);
constexpr unsigned kShiftedTilePackets = kTilePackets + 8;
static_assert(kTransposeStageBytes == 2 * kSliceBytes);
static_assert(detail::kTransposeStageAlignment == alignof(Packet));

__device__ __forceinline__ uint32_t sharedAddress(const void* ptr)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void queueCopy(
        Packet* sharedDst,
        const uint8_t* src_d)
{
    __pipeline_memcpy_async(sharedDst, src_d, sizeof(Packet));
}

template <unsigned Width>
__device__ __forceinline__ void
stageTile(Packet* tile, const uint8_t* src_d, unsigned lane)
{
    // Every lane copies a 16-byte packet from its plane in both slices.
    queueCopy(tile + lane, src_d);
    queueCopy(tile + lane + kWarpSize, src_d + kSliceBytes / Width);
    __pipeline_commit();
}

template <unsigned Pending>
__device__ __forceinline__ void finishStage()
{
    __pipeline_wait_prior(Pending);
    // Lanes wait for their own copies, then exchange the staged data.
    __syncwarp(kFullWarp);
}

template <unsigned Bytes>
__device__ __forceinline__ uint32_t readShared(uint32_t addr)
{
    uint32_t value;
    if constexpr (Bytes == 4) {
        asm volatile("ld.shared.u32 %0, [%1];"
                     : "=r"(value)
                     : "r"(addr)
                     : "memory");
    } else {
        asm volatile("ld.shared.u16 %0, [%1];"
                     : "=r"(value)
                     : "r"(addr)
                     : "memory");
    }
    return value;
}

template <unsigned Selector>
__device__ __forceinline__ uint2
packTwo(uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
    const uint32_t ab = __byte_perm(a, b, Selector);
    const uint32_t cd = __byte_perm(c, d, Selector);
    return make_uint2(__byte_perm(ab, cd, 0x5410), __byte_perm(ab, cd, 0x7632));
}

template <unsigned Width>
__device__ __forceinline__ Packet readSlice(const Packet* slice, unsigned lane)
{
    constexpr unsigned kPlaneBytes   = kSliceBytes / Width;
    constexpr unsigned kBytesPerLane = sizeof(Packet) / Width;
    // Each shared load visits one plane, with lane-contiguous words or halves.
    const uint32_t addr = sharedAddress(slice) + lane * kBytesPerLane;
    const uint32_t a    = readShared<kBytesPerLane>(addr);
    const uint32_t b    = readShared<kBytesPerLane>(addr + kPlaneBytes);
    const uint32_t c    = readShared<kBytesPerLane>(addr + 2 * kPlaneBytes);
    const uint32_t d    = readShared<kBytesPerLane>(addr + 3 * kPlaneBytes);
    const uint2 lo      = packTwo<0x5140>(a, b, c, d);
    if constexpr (Width == 4) {
        const uint2 hi = packTwo<0x7362>(a, b, c, d);
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
    } else {
        const uint32_t e = readShared<kBytesPerLane>(addr + 4 * kPlaneBytes);
        const uint32_t f = readShared<kBytesPerLane>(addr + 5 * kPlaneBytes);
        const uint32_t g = readShared<kBytesPerLane>(addr + 6 * kPlaneBytes);
        const uint32_t h = readShared<kBytesPerLane>(addr + 7 * kPlaneBytes);
        const uint2 hi   = packTwo<0x5140>(e, f, g, h);
        return make_uint4(lo.x, hi.x, lo.y, hi.y);
    }
}

template <unsigned Width>
__device__ __noinline__ void decodeBoundedStaged(
        const TransposeSplitRange& run,
        size_t planeOffset,
        Packet* tile,
        unsigned lane)
{
    constexpr unsigned kLanesPerPlane = kWarpSize / Width;
    constexpr unsigned kSliceElts     = kSliceBytes / Width;
    constexpr unsigned kLaneElts      = sizeof(Packet) / Width;
    const auto* plane_d = run.planes_d[lane / kLanesPerPlane] + planeOffset;
    const unsigned firstByte = (lane % kLanesPerPlane) * sizeof(Packet);
    const unsigned firstElt  = lane * kLaneElts;
    const bool alignedDst =
            reinterpret_cast<uintptr_t>(run.dst_d) % alignof(Packet) == 0;

    for (size_t first = 0; first < run.numElts;) {
        const unsigned elts = static_cast<unsigned>(
                min(run.numElts - first, size_t{ kSliceElts }));
        if (firstByte < elts) {
            const auto* src_d = plane_d + first + firstByte;
            const unsigned bytes =
                    min(elts - firstByte, unsigned(sizeof(Packet)));
            if (bytes == sizeof(Packet)
                && reinterpret_cast<uintptr_t>(src_d) % alignof(Packet) == 0) {
                queueCopy(tile + lane, src_d);
            } else {
                // Fill the last shared packet, but only load bytes in the
                // plane. readSlice may use a full word for its last field.
                uint32_t words[4]{};
#pragma unroll
                for (unsigned b = 0; b < sizeof(Packet); ++b) {
                    if (b < bytes) {
                        words[b / 4] |= uint32_t{ src_d[b] } << (8 * (b % 4));
                    }
                }
                tile[lane] = make_uint4(words[0], words[1], words[2], words[3]);
            }
        }
        __pipeline_commit();
        finishStage<0>();
        if (firstElt < elts) {
            const Packet packet  = readSlice<Width>(tile, lane);
            auto* dst_d          = run.dst_d + (first + firstElt) * Width;
            const unsigned bytes = min(elts - firstElt, kLaneElts) * Width;
            if (alignedDst && bytes == sizeof(Packet)) {
                *reinterpret_cast<Packet*>(dst_d) = packet;
            } else {
                const auto* packetBytes =
                        reinterpret_cast<const uint8_t*>(&packet);
#pragma unroll
                for (unsigned b = 0; b < sizeof(Packet); ++b) {
                    if (b < bytes) {
                        dst_d[b] = packetBytes[b];
                    }
                }
            }
        }
        __syncwarp(kFullWarp);
        first += elts;
    }
}

template <unsigned Width, bool BulkOnly>
__device__ __forceinline__ void decodeStaged(
        const TransposeSplitRange& run,
        size_t planeOffset,
        Packet* tile,
        unsigned lane)
{
    constexpr unsigned kTileElts      = kTransposeStageBytes / Width;
    constexpr unsigned kLanesPerPlane = kWarpSize / Width;
    const size_t end                  = run.numElts / kTileElts * kTileElts;
    if constexpr (!BulkOnly) {
        if (end == 0
            || reinterpret_cast<uintptr_t>(run.dst_d) % alignof(Packet) != 0) {
            decodeBoundedStaged<Width>(run, planeOffset, tile, lane);
            return;
        }
    }
    const uint8_t* const src_d = run.planes_d[lane / kLanesPerPlane]
            + planeOffset + (lane % kLanesPerPlane) * sizeof(Packet);
    auto* const dst_d = reinterpret_cast<Packet*>(run.dst_d) + lane;
    auto* next        = tile + kTilePackets;
    stageTile<Width>(tile, src_d, lane);
    for (size_t elt = 0; elt < end; elt += kTileElts) {
        if (elt + kTileElts < end) {
            stageTile<Width>(next, src_d + elt + kTileElts, lane);
            // The next tile can still be in flight while storing this one.
            finishStage<1>();
        } else {
            finishStage<0>();
        }
        Packet* const out_d = dst_d + elt / (sizeof(Packet) / Width);
        out_d[0]            = readSlice<Width>(tile, lane);
        out_d[kWarpSize]    = readSlice<Width>(tile + kWarpSize, lane);
        __syncwarp(kFullWarp);
        auto* const old = tile;
        tile            = next;
        next            = old;
    }

    using Word = std::conditional_t<Width == 4, uint32_t, uint64_t>;
    for (size_t elt = end + lane; elt < run.numElts; elt += kWarpSize) {
        Word word = 0;
#pragma unroll
        for (unsigned b = 0; b < Width; ++b) {
            word |= static_cast<Word>(run.planes_d[b][planeOffset + elt])
                    << (b * 8);
        }
        reinterpret_cast<Word*>(run.dst_d)[elt] = word;
    }
}

template <unsigned Width>
constexpr unsigned kPlanePackets =
        kTransposeStageBytes / Width / sizeof(Packet);

struct WarpPlane {
    const uint8_t* src_d;
    unsigned plane;
    unsigned packet;
    unsigned skew;
};

__device__ __forceinline__ uint32_t collectSkews(const WarpPlane& plane)
{
    uint32_t skews = plane.skew << (4 * plane.plane);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_or_sync(kFullWarp, skews);
#else
    for (unsigned delta = kWarpSize / 2; delta != 0; delta /= 2) {
        skews |= __shfl_xor_sync(kFullWarp, skews, delta);
    }
    return skews;
#endif
}

__device__ __forceinline__ void queueCopyIf(
        Packet* sharedDst,
        const uint8_t* src_d,
        unsigned packet,
        bool valid)
{
    if (valid) {
        queueCopy(sharedDst, src_d + packet * sizeof(Packet));
    }
}

template <unsigned Width>
__device__ __forceinline__ void stageShiftedTile(
        Packet* slot,
        const WarpPlane& plane,
        size_t elt,
        unsigned packets)
{
    // The row has room for the extra packet when the logical tile is skewed.
    auto* const row = slot + plane.plane * (kPlanePackets<Width> + 1);
    const uint8_t* const src_d = plane.src_d + (elt - plane.skew);
    const unsigned low         = plane.packet;
    const unsigned high        = low + kWarpSize / Width;
    queueCopyIf(row + low, src_d, low, low < packets);
    queueCopyIf(row + high, src_d, high, high < packets);
    queueCopyIf(row + packets, src_d, packets, low == 0 && plane.skew != 0);
    __pipeline_commit();
}

template <unsigned Width, unsigned Plane>
__device__ __forceinline__ uint32_t
readShiftedPlane(uint32_t addr, uint32_t skews)
{
    constexpr unsigned kLaneBytes = sizeof(Packet) / Width;
    constexpr unsigned kRowBytes  = sizeof(Packet) * (kPlanePackets<Width> + 1);
    const unsigned skew           = (skews >> (4 * Plane)) & 15;
    const uint32_t segment        = addr + Plane * kRowBytes + skew;
    const unsigned offset         = segment & 3;
    const uint32_t aligned        = segment - offset;
    const uint32_t lo             = readShared<4>(aligned);
    const uint32_t hi =
            offset + kLaneBytes > 4 ? readShared<4>(aligned + 4) : 0;
    return __funnelshift_r(lo, hi, offset * 8);
}

template <unsigned Width>
__device__ __forceinline__ Packet
readShiftedVector(uint32_t addr, uint32_t skews)
{
    const uint32_t a = readShiftedPlane<Width, 0>(addr, skews);
    const uint32_t b = readShiftedPlane<Width, 1>(addr, skews);
    const uint32_t c = readShiftedPlane<Width, 2>(addr, skews);
    const uint32_t d = readShiftedPlane<Width, 3>(addr, skews);
    const uint2 lo   = packTwo<0x5140>(a, b, c, d);
    if constexpr (Width == 4) {
        const auto hi = packTwo<0x7362>(a, b, c, d);
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
    } else {
        const auto hi = packTwo<0x5140>(
                readShiftedPlane<Width, 4>(addr, skews),
                readShiftedPlane<Width, 5>(addr, skews),
                readShiftedPlane<Width, 6>(addr, skews),
                readShiftedPlane<Width, 7>(addr, skews));
        return make_uint4(lo.x, hi.x, lo.y, hi.y);
    }
}

template <unsigned Width>
__device__ __forceinline__ unsigned packetsFor(size_t remaining)
{
    constexpr unsigned kTileElts = kTransposeStageBytes / Width;
    return remaining >= kTileElts ? kPlanePackets<Width>
                                  : unsigned(remaining / sizeof(Packet));
}

template <unsigned Width, bool BulkOnly>
__device__ __forceinline__ void decodeShiftedStaged(
        const TransposeSplitRange& run,
        size_t planeOffset,
        Packet* slot,
        unsigned lane)
{
    constexpr unsigned kTileElts      = kTransposeStageBytes / Width;
    constexpr unsigned kLanesPerPlane = kWarpSize / Width;
    constexpr unsigned kMask          = sizeof(Packet) - 1;
    constexpr unsigned kLaneBytes     = sizeof(Packet) / Width;
    const unsigned planeIdx           = lane / kLanesPerPlane;
    const uint8_t* const src_d        = run.planes_d[planeIdx] + planeOffset;
    const WarpPlane plane{
        src_d,
        planeIdx,
        lane % kLanesPerPlane,
        unsigned(reinterpret_cast<uintptr_t>(src_d) & kMask)
    };
    const uint32_t skews = collectSkews(plane);
    // The scalar head and tail keep aligned-down packet reads in bounds,
    // even when the planes have different pointer skews and no padding.
    const unsigned begin = skews == 0 ? 0 : sizeof(Packet);
    const unsigned guard = begin + (skews == 0 ? 0 : kMask);
    if constexpr (!BulkOnly) {
        if (run.numElts < guard + sizeof(Packet)
            || reinterpret_cast<uintptr_t>(run.dst_d) % alignof(Packet) != 0) {
            decodeBoundedStaged<Width>(run, planeOffset, slot, lane);
            return;
        }
    }
    const size_t end = begin + ((run.numElts - guard) & ~size_t{ kMask });
    auto* const vectorDst_d = reinterpret_cast<Packet*>(run.dst_d);
    auto* next              = slot + kShiftedTilePackets;
    stageShiftedTile<Width>(slot, plane, begin, packetsFor<Width>(end - begin));
    for (size_t elt = begin; elt < end; elt += kTileElts) {
        const size_t remaining = end - elt;
        if (remaining > kTileElts) {
            stageShiftedTile<Width>(
                    next,
                    plane,
                    elt + kTileElts,
                    packetsFor<Width>(remaining - kTileElts));
            finishStage<1>();
        } else {
            finishStage<0>();
        }
        auto* out_d            = vectorDst_d + elt / kLaneBytes;
        const uint32_t addr    = sharedAddress(slot);
        const unsigned vectors = packetsFor<Width>(remaining) * Width;
#pragma unroll 1
        for (unsigned vec = lane; vec < vectors; vec += kWarpSize) {
            out_d[vec] =
                    readShiftedVector<Width>(addr + vec * kLaneBytes, skews);
        }
        __syncwarp(kFullWarp);
        auto* const old = slot;
        slot            = next;
        next            = old;
    }

    using Word = std::conditional_t<Width == 4, uint32_t, uint64_t>;
    const uint8_t* planes_d[Width];
#pragma unroll
    for (unsigned b = 0; b < Width; ++b) {
        planes_d[b] = run.planes_d[b] + planeOffset;
    }
    const size_t body = end - begin;
    auto* const dst_d = reinterpret_cast<Word*>(run.dst_d);
    for (size_t edge = lane; edge < run.numElts - body; edge += kWarpSize) {
        const size_t elt = edge < begin ? edge : edge + body;
        Word word        = 0;
#pragma unroll
        for (unsigned b = 0; b < Width; ++b) {
            word |= static_cast<Word>(planes_d[b][elt]) << (b * 8);
        }
        dst_d[elt] = word;
    }
}

template <unsigned Width, bool Block, bool Shifted, bool BulkOnly>
__device__ __forceinline__ void decodeStagedRange(
        TransposeSplitRange run,
        Packet* tile,
        unsigned lane,
        unsigned warp)
{
    size_t planeOffset = 0;
    if constexpr (Block) {
        // The CTA owns one tile, but each warp keeps its private pipeline
        // and a contiguous, alignment-preserving slice of that tile.
        constexpr unsigned kSliceElts = kTransposeBlockBytes
                / (kTransposeBlockThreads / kWarpSize) / Width;
        static_assert(kSliceElts % alignof(Packet) == 0);
        planeOffset = warp * kSliceElts;
        if (planeOffset >= run.numElts) {
            return;
        }
        run.numElts = min(run.numElts - planeOffset, size_t{ kSliceElts });
        run.dst_d += planeOffset * Width;
    }
    if constexpr (Shifted) {
        decodeShiftedStaged<Width, BulkOnly>(run, planeOffset, tile, lane);
    } else {
        decodeStaged<Width, BulkOnly>(run, planeOffset, tile, lane);
    }
}

template <bool Block, bool Shifted, bool BulkOnly>
__global__ void transposeSplitStagedKernel(
        TransposeSplitDescriptors descriptors)
{
    extern __shared__ Packet tiles[];
    constexpr unsigned packets = Shifted ? kShiftedTilePackets : kTilePackets;
    const unsigned lane        = threadIdx.x % kWarpSize;
    const unsigned warp        = threadIdx.x / kWarpSize;
    const unsigned ranges      = Block ? 1 : blockDim.x / kWarpSize;
    Packet* const tile         = tiles + warp * 2 * packets;
    for (size_t i = size_t{ blockIdx.x } * ranges + (Block ? 0 : warp);
         i < descriptors.count;
         i += size_t{ gridDim.x } * ranges) {
        const auto run = transposeSplitRange(transposeSplitAt(descriptors, i));
        if (run.eltWidth == 4) {
            decodeStagedRange<4, Block, Shifted, BulkOnly>(
                    run, tile, lane, warp);
        } else {
            decodeStagedRange<8, Block, Shifted, BulkOnly>(
                    run, tile, lane, warp);
        }
    }
}

} // namespace

void detail::launchStagedTransposeSplit(
        const TransposeSplitLaunch& launch,
        TransposeSplitDescriptors descriptors,
        cudaStream_t stream)
{
    const bool block       = launch.schedule == TransposeSplitSchedule::Block;
    const bool shifted     = launch.path == TransposeSplitPath::Shifted;
    const auto kernel      = block
                 ? (shifted ? transposeSplitStagedKernel<true, true, false>
                            : transposeSplitStagedKernel<true, false, false>)
                 : (shifted ? (launch.bulkOnly ? transposeSplitStagedKernel<
                                                         false,
                                                         true,
                                                         true>
                                               : transposeSplitStagedKernel<
                                                         false,
                                                         true,
                                                         false>)
                            : (launch.bulkOnly ? transposeSplitStagedKernel<
                                                         false,
                                                         false,
                                                         true>
                                               : transposeSplitStagedKernel<
                                                         false,
                                                         false,
                                                         false>));
    const unsigned warps   = launch.threads / kWarpSize;
    const unsigned packets = shifted ? kShiftedTilePackets : kTilePackets;
    ZL_CUDA_CHECK(launchKernel(
            kernel,
            launch.blocks,
            launch.threads,
            2 * packets * sizeof(Packet) * warps,
            stream,
            descriptors));
}

} // namespace openzl::gpu
