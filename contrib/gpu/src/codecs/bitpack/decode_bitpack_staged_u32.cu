// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/bitpack/decode_bitpack_optimized.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <cuda_pipeline.h>

#include "contrib/gpu/src/common/cuda_launch.cuh"

namespace openzl::gpu {
namespace {

constexpr unsigned kWarp          = 32;
constexpr unsigned kBits          = 17;
constexpr uint32_t kMask          = (1u << kBits) - 1;
constexpr unsigned kDirectValues  = 4;
constexpr unsigned kStagedValues  = 8;
constexpr unsigned kDirectTile    = kWarp * kDirectValues;
constexpr unsigned kStagedTile    = kWarp * kStagedValues;
constexpr unsigned kLaneBytes     = kStagedValues * kBits / 8;
constexpr unsigned kStageBytes    = kWarp * kLaneBytes;
constexpr unsigned kStageVectors  = kStageBytes / sizeof(uint4);
constexpr uint32_t kMaxBlocks     = 65535;
constexpr unsigned kSlots         = 3;
constexpr unsigned kWarpsPerBlock = 4;
constexpr unsigned kBlockThreads  = kWarpsPerBlock * kWarp;
static_assert(kStageVectors == 34);

constexpr unsigned kWordBits = 32;

template <unsigned Bits, unsigned Index, size_t Words>
__device__ __forceinline__ uint32_t
unpackPacketField(const uint32_t (&words)[Words], unsigned shift)
{
    static_assert(Bits > 0 && Bits < kWordBits);
    constexpr unsigned kBit       = Index * Bits;
    constexpr unsigned kWord      = kBit / kWordBits;
    constexpr unsigned kShift     = kBit % kWordBits;
    constexpr uint32_t kFieldMask = (1u << Bits) - 1;
    static_assert(kBit + Bits <= Words * kWordBits);
    const uint32_t lo =
            kWord + 1 == Words ? words[kWord] >> shift : words[kWord];
    if constexpr (kShift + Bits > kWordBits) {
        const uint32_t hi = kWord + 2 == Words ? words[kWord + 1] >> shift
                                               : words[kWord + 1];
        return __funnelshift_r(lo, hi, kShift) & kFieldMask;
    } else {
        return (lo >> kShift) & kFieldMask;
    }
}

template <unsigned Bits, unsigned First, size_t Words>
__device__ __forceinline__ uint4
unpackPacket4(const uint32_t (&words)[Words], unsigned shift)
{
    return make_uint4(
            unpackPacketField<Bits, First>(words, shift),
            unpackPacketField<Bits, First + 1>(words, shift),
            unpackPacketField<Bits, First + 2>(words, shift),
            unpackPacketField<Bits, First + 3>(words, shift));
}

struct Packet8 {
    uint4 lo, hi;
};

// Normalize complete words to bit zero. Extracting from the final word only
// needs a right shift: the caller's packet phase ensures all fields fit.
template <unsigned Bits, unsigned Values, size_t Words>
__device__ __forceinline__ auto unpackPacket(
        const uint32_t (&packed)[Words],
        unsigned shift)
{
    static_assert(Values == 4 || Values == 8);
    static_assert(Words == (Bits * Values + kWordBits - 1) / kWordBits);
    uint32_t words[Words];
#pragma unroll
    for (size_t i = 0; i + 1 < Words; ++i) {
        words[i] = __funnelshift_r(packed[i], packed[i + 1], shift);
    }
    words[Words - 1] = packed[Words - 1];
    const uint4 lo   = unpackPacket4<Bits, 0>(words, shift);
    if constexpr (Values == 4) {
        return lo;
    } else {
        return Packet8{ lo, unpackPacket4<Bits, 4>(words, shift) };
    }
}

template <unsigned Lanes = kWarp>
__device__ __forceinline__ void
decodeScalar(const BitpackRange& run, size_t first, size_t end, unsigned lane)
{
    const bool aligned = (reinterpret_cast<uintptr_t>(run.dst_d) & 3u) == 0;
    for (size_t i = first + lane; i < end; i += Lanes) {
        const size_t bit = i * kBits;
        const auto* src  = run.src_d + bit / 8;
        // A 17-bit field always intersects exactly three bytes.
        const uint32_t low  = __ldca(src);
        const uint32_t mid  = __ldca(src + 1);
        const uint32_t high = __ldca(src + 2);
        const uint32_t value =
                ((low | (mid << 8) | (high << 16)) >> (bit % 8)) & kMask;
        auto* dst = run.dst_d + sizeof(uint32_t) * i;
        if (aligned) {
            __stwb(reinterpret_cast<uint32_t*>(dst), value);
        } else {
#pragma unroll
            for (unsigned b = 0; b < sizeof(uint32_t); ++b) {
                __stwb(dst + b, static_cast<uint8_t>(value >> (8 * b)));
            }
        }
    }
}

// Each lane loads exactly three aligned words for a four-value packet.
// Pick the naturally aligned 64-bit pair from those words to cut the
// number of global load instructions without touching a fourth word.
__device__ __forceinline__ void
decodeDirect(const BitpackRange& run, size_t first, unsigned lane)
{
    if ((reinterpret_cast<uintptr_t>(run.dst_d) & (alignof(uint4) - 1)) != 0) {
        decodeScalar(run, first, run.nbElts, lane);
        return;
    }
    const unsigned skew =
            reinterpret_cast<uintptr_t>(run.src_d) & (alignof(uint2) - 1);
    if (first == 0 && (skew & 3u) != 0) {
        // The first packet's containing word starts before src. After
        // four values we are at least eight bytes into the stream.
        first = run.nbElts < kDirectValues ? run.nbElts : kDirectValues;
        decodeScalar(run, 0, first, lane);
    }
    // No word may run beyond the last complete aligned word. Packet
    // starts have a bit phase of 0,4,...,28, so covering their 68 used
    // bits with complete words is exactly the bound for the three loads.
    const size_t alignedEnd = (run.srcBytes + (skew & 3u)) & ~size_t{ 3 };
    const size_t safeBytes  = alignedEnd == 0 ? 0 : alignedEnd - (skew & 3u);
    const size_t safeValues = (safeBytes * 8) / kBits;
    const size_t endValues  = safeValues < run.nbElts ? safeValues : run.nbElts;
    const size_t end        = endValues & ~size_t{ kDirectValues - 1 };
    constexpr unsigned kTileBytes = kDirectTile * kBits / 8;
    if (size_t i = first + lane * kDirectValues; i < end) {
        const size_t bit     = i * kBits + skew * 8;
        const unsigned shift = bit % 32;
        const unsigned odd   = (bit / 32) & 1;
        // The tile stride is divisible by eight; the load layout and bit
        // shift for a lane stay fixed as it advances through the run.
        const size_t word = (bit / 32) * sizeof(uint32_t) - skew;
        const auto* pair  = run.src_d + word + sizeof(uint32_t) * odd;
        const auto* single =
                run.src_d + word + 2 * sizeof(uint32_t) * (1 - odd);
        auto* dst = reinterpret_cast<uint4*>(run.dst_d) + i / kDirectValues;
#pragma unroll 1
        for (size_t byte = 0;; byte += kTileBytes) {
            const uint2 p = __ldca(reinterpret_cast<const uint2*>(pair + byte));
            const uint32_t s =
                    __ldca(reinterpret_cast<const uint32_t*>(single + byte));
            const uint4 values = unpackPacket<kBits, kDirectValues>(
                    { odd ? s : p.x, odd ? p.x : p.y, odd ? p.y : s }, shift);
            __stwb(dst, values);
            i += kDirectTile;
            if (i >= end) {
                break;
            }
            dst += kWarp;
        }
    }
    decodeScalar(run, first > end ? first : end, run.nbElts, lane);
}

__device__ __forceinline__ void
issueStage(uint4* stage, const uint4* src, unsigned lane, bool overlap = false)
{
    __pipeline_memcpy_async(stage + lane, src + lane, sizeof(uint4));
    if (lane < kStageVectors - kWarp + overlap) {
        __pipeline_memcpy_async(
                stage + lane + kWarp, src + lane + kWarp, sizeof(uint4));
    }
    __pipeline_commit();
}

__device__ __forceinline__ void store8(uint4* dst, uint4 lo, uint4 hi)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 \
        && (__CUDACC_VER_MAJOR__ >= 13              \
            || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9))
    // A packet occupies one complete output sector per lane.
    asm volatile("st.global.wb.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :
                 : "l"(dst),
                   "r"(lo.x),
                   "r"(lo.y),
                   "r"(lo.z),
                   "r"(lo.w),
                   "r"(hi.x),
                   "r"(hi.y),
                   "r"(hi.z),
                   "r"(hi.w)
                 : "memory");
#else
    __stwb(dst, lo);
    __stwb(dst + 1, hi);
#endif
}

__device__ __forceinline__ void
store8Shifted(uint8_t* dst_d, uint4 lo, uint4 hi, unsigned lane, unsigned skew)
{
    const unsigned shift = (sizeof(uint32_t) - skew) * 8;
    uint4 a;
    uint4 b;
    if (skew == 1) {
        // Every unpacked value uses at most 17 bits, so its high byte
        // contributes zero to the following word in this placement.
        a = make_uint4(lo.x << 8, lo.y << 8, lo.z << 8, lo.w << 8);
        b = make_uint4(hi.x << 8, hi.y << 8, hi.z << 8, hi.w << 8);
    } else {
        const uint32_t previous = __shfl_up_sync(0xffffffffu, hi.w, 1);
        a                       = make_uint4(
                __funnelshift_r(previous, lo.x, shift),
                __funnelshift_r(lo.x, lo.y, shift),
                __funnelshift_r(lo.y, lo.z, shift),
                __funnelshift_r(lo.z, lo.w, shift));
        b = make_uint4(
                __funnelshift_r(lo.w, hi.x, shift),
                __funnelshift_r(hi.x, hi.y, shift),
                __funnelshift_r(hi.y, hi.z, shift),
                __funnelshift_r(hi.z, hi.w, shift));
    }
    if (lane != 0) {
        auto* packet_d = reinterpret_cast<uint4*>(dst_d - skew);
        if ((reinterpret_cast<uintptr_t>(packet_d) & 31) == 0) {
            store8(packet_d, a, b);
        } else {
            __stwb(packet_d, a);
            __stwb(packet_d + 1, b);
        }
    } else {
        // Do not align the first store down below the tile's output.
        auto* word_d = reinterpret_cast<uint32_t*>(dst_d + 4 - skew);
        __stwb(word_d, a.y);
        __stwb(word_d + 1, a.z);
        __stwb(word_d + 2, a.w);
        __stwb(reinterpret_cast<uint4*>(dst_d + 16 - skew), b);
#pragma unroll
        for (unsigned byte = 0; byte < 3; ++byte) {
            if (byte < 4 - skew) {
                __stwb(dst_d + byte, static_cast<uint8_t>(lo.x >> (8 * byte)));
            }
        }
    }
    if (lane == kWarp - 1) {
        // The last lane owns the bytes that do not fit in its vector.
#pragma unroll
        for (unsigned byte = 1; byte <= 3; ++byte) {
            if (byte <= skew) {
                __stwb(dst_d + 32 - byte,
                       static_cast<uint8_t>(hi.w >> (8 * (4 - byte))));
            }
        }
    }
}

template <bool Realign, bool SplitStore = false, bool ShiftedStore = false>
__device__ __forceinline__ size_t
decodePrefetched(const BitpackRange& run, uint4* stage, unsigned lane)
{
    constexpr unsigned kVectorMask  = sizeof(uint4) - 1;
    constexpr unsigned kDstMask     = (SplitStore ? 1 : 2) * sizeof(uint4) - 1;
    constexpr unsigned kSlotVectors = kStageVectors + Realign;
    size_t tiles                    = run.nbElts / kStagedTile;
    const unsigned srcSkew =
            reinterpret_cast<uintptr_t>(run.src_d) & kVectorMask;
    const unsigned dstSkew = reinterpret_cast<uintptr_t>(run.dst_d) & kDstMask;
    if (tiles == 0 || (!Realign && srcSkew != 0)
        || (!ShiftedStore && dstSkew != 0)
        || (ShiftedStore && (dstSkew == 0 || dstSkew > 3))) {
        return 0;
    }
    unsigned head        = 0;
    unsigned skew        = 0;
    unsigned alignedByte = 0;
    if constexpr (Realign) {
        // Peel one eight-value packet when needed. Seventeen packed bytes
        // put the aligned-down first copy inside the payload, while the
        // 32-byte output packet leaves the staged stores aligned.
        const unsigned headBytes = srcSkew != 0 ? kLaneBytes : 0;
        head                     = srcSkew != 0 ? kStagedValues : 0;
        skew                     = (srcSkew + headBytes) & kVectorMask;
        alignedByte              = headBytes - skew;

        // Successive windows keep the same byte phase. A skewed window
        // copies one extra full vector, overlapping the next window.
        // The full-tile check above guarantees at least 544 input bytes,
        // so subtracting this prefix (at most 32 bytes) cannot underflow.
        const unsigned overlapBytes = skew != 0 ? sizeof(uint4) : 0;
        const size_t safeTiles =
                (run.srcBytes - alignedByte - overlapBytes) / kStageBytes;
        tiles = (run.nbElts - head) / kStagedTile;
        if (tiles > safeTiles) {
            tiles = safeTiles;
        }
        if (tiles == 0) {
            return 0;
        }
    }
    const unsigned byte  = lane * kLaneBytes + skew;
    const unsigned word  = byte / sizeof(uint32_t);
    const unsigned shift = (byte % sizeof(uint32_t)) * 8;
    const auto* src = reinterpret_cast<const uint4*>(run.src_d + alignedByte);
    auto* dst_d = run.dst_d + (head + kStagedValues * lane) * sizeof(uint32_t);
    for (unsigned slot = 0; slot < kSlots && slot < tiles; ++slot) {
        issueStage(
                stage + slot * kSlotVectors,
                src + slot * kStageVectors,
                lane,
                skew != 0);
    }
    if constexpr (Realign) {
        if (head != 0) {
            decodeScalar(run, 0, kStagedValues, lane);
        }
    }

    unsigned slot = 0;
#pragma unroll 1
    for (size_t tile = 0; tile < tiles; ++tile) {
        const size_t remaining = tiles - tile;
        if (remaining >= kSlots) {
            __pipeline_wait_prior(kSlots - 1);
        } else if (remaining == 2) {
            __pipeline_wait_prior(1);
        } else {
            __pipeline_wait_prior(0);
        }
        __syncwarp();
        const auto* packed =
                reinterpret_cast<const uint32_t*>(stage + slot * kSlotVectors)
                + word;
        const uint32_t w0 = packed[0];
        const uint32_t w1 = packed[1];
        const uint32_t w2 = packed[2];
        const uint32_t w3 = packed[3];
        const uint32_t w4 = packed[4];
        __syncwarp();
        if (remaining > kSlots) {
            issueStage(
                    stage + slot * kSlotVectors,
                    src + (tile + kSlots) * kStageVectors,
                    lane,
                    skew != 0);
        }
        slot = slot + 1 == kSlots ? 0 : slot + 1;

        const auto [lo, hi] = unpackPacket<kBits, kStagedValues>(
                { w0, w1, w2, w3, w4 }, shift);
        auto* bytes_d = dst_d + tile * kStagedTile * sizeof(uint32_t);
        if constexpr (ShiftedStore) {
            store8Shifted(bytes_d, lo, hi, lane, dstSkew);
        } else {
            auto* packet_d = reinterpret_cast<uint4*>(bytes_d);
            if constexpr (SplitStore) {
                __stwb(packet_d, lo);
                __stwb(packet_d + 1, hi);
            } else {
                store8(packet_d, lo, hi);
            }
        }
    }
    return head + tiles * kStagedTile;
}

template <bool Realign, bool MixedOutput = false, bool ShiftedOutput = false>
__device__ __forceinline__ void decodeStagedU32Batch(
        const BitpackRange* runs,
        uint32_t count,
        uint4 (*stages)[kSlots * (kStageVectors + Realign)])
{
    const unsigned warp = threadIdx.x / kWarp;
    const unsigned lane = threadIdx.x % kWarp;
    for (size_t i = size_t{ blockIdx.x } * kWarpsPerBlock + warp; i < count;
         i += size_t{ gridDim.x } * kWarpsPerBlock) {
        const BitpackRange run = runs[i];
        if (run.nbElts == 0) {
            continue;
        }
        size_t first;
        if constexpr (ShiftedOutput) {
            if ((reinterpret_cast<uintptr_t>(run.dst_d) & 3) != 0) {
                first = decodePrefetched<Realign, true, true>(
                        run, stages[warp], lane);
                if (first < run.nbElts) {
                    decodeDirect(run, first, lane);
                }
                continue;
            }
        }
        if constexpr (MixedOutput) {
            // Warp-uniform; keep the 32-byte store on aligned runs.
            const bool aligned32 = (reinterpret_cast<uintptr_t>(run.dst_d)
                                    & (2 * sizeof(uint4) - 1))
                    == 0;
            first = aligned32
                    ? decodePrefetched<Realign>(run, stages[warp], lane)
                    : decodePrefetched<Realign, true>(run, stages[warp], lane);
        } else {
            first = decodePrefetched<Realign>(run, stages[warp], lane);
        }
        if (first < run.nbElts) {
            decodeDirect(run, first, lane);
        }
    }
}

__global__
__launch_bounds__(kBlockThreads) void decodeBitpackStagedU32AlignedWarps(
        const BitpackRange* runs,
        uint32_t count)
{
    __shared__ uint4 stages[kWarpsPerBlock][kSlots * kStageVectors];
    decodeStagedU32Batch<false>(runs, count, stages);
}

__global__
__launch_bounds__(kBlockThreads) void decodeBitpackStagedU32RealignedWarps(
        const BitpackRange* runs,
        uint32_t count)
{
    __shared__ uint4 stages[kWarpsPerBlock][kSlots * (kStageVectors + 1)];
    decodeStagedU32Batch<true>(runs, count, stages);
}

__global__
__launch_bounds__(kBlockThreads) void decodeBitpackStagedU32SplitStoreWarps(
        const BitpackRange* runs,
        uint32_t count)
{
    __shared__ uint4 stages[kWarpsPerBlock][kSlots * (kStageVectors + 1)];
    decodeStagedU32Batch<true, true>(runs, count, stages);
}

__global__
__launch_bounds__(kBlockThreads) void decodeBitpackStagedU32ShiftedWarps(
        const BitpackRange* runs,
        uint32_t count)
{
    __shared__ uint4 stages[kWarpsPerBlock][kSlots * (kStageVectors + 1)];
    decodeStagedU32Batch<true, true, true>(runs, count, stages);
}

// Stage the entire CTA's input once. Matching the source's skew in
// shared memory allows aligned vector copies for the body. Only the
// shared-memory window gets guard bytes, never the caller's input.
__device__ void decodeStagedU32Chunk(const BitpackRange& chunk, uint4* stage)
{
    const unsigned dstSkew = reinterpret_cast<uintptr_t>(chunk.dst_d) & 31;
    if ((dstSkew & 15) > 3) {
        decodeScalar<kBlockThreads>(chunk, 0, chunk.nbElts, threadIdx.x);
        return;
    }
    const unsigned skew     = reinterpret_cast<uintptr_t>(chunk.src_d) & 15;
    auto* stageBytes        = reinterpret_cast<uint8_t*>(stage);
    auto* input             = stageBytes + skew;
    const size_t alignBytes = -skew & 15;
    const size_t head =
            alignBytes < chunk.srcBytes ? alignBytes : chunk.srcBytes;
    const size_t packets = (chunk.srcBytes - head) / sizeof(uint4);
    const size_t body    = packets * sizeof(uint4);
    auto* packedStage    = reinterpret_cast<uint4*>(input + head);
    const auto* packedSrc_d =
            reinterpret_cast<const uint4*>(chunk.src_d + head);
    for (size_t i = threadIdx.x; i < packets; i += kBlockThreads) {
        __pipeline_memcpy_async(
                packedStage + i, packedSrc_d + i, sizeof(uint4));
    }
    __pipeline_commit();
    for (size_t edge = threadIdx.x; edge < chunk.srcBytes - body;
         edge += kBlockThreads) {
        const size_t byte = edge < head ? edge : edge + body;
        input[byte]       = chunk.src_d[byte];
    }
    if (threadIdx.x < skew) {
        stageBytes[threadIdx.x] = 0;
    }
    if (threadIdx.x < 8) {
        input[chunk.srcBytes + threadIdx.x] = 0;
    }
    __pipeline_wait_prior(0);
    __syncthreads();

    const unsigned byteSkew = dstSkew & 3;
    const size_t granule    = byteSkew == 0 ? kStagedValues : kStagedTile;
    const size_t end        = chunk.nbElts / granule * granule;
    for (size_t elt = threadIdx.x * kStagedValues; elt < end;
         elt += kBlockThreads * kStagedValues) {
        const size_t byte  = skew + (elt / 8) * kBits;
        const auto* packed = reinterpret_cast<const uint32_t*>(stageBytes)
                + byte / sizeof(uint32_t);
        const auto [lo, hi] = unpackPacket<kBits, kStagedValues>(
                { packed[0], packed[1], packed[2], packed[3], packed[4] },
                (byte % sizeof(uint32_t)) * 8);
        auto* dst_d = chunk.dst_d + elt * sizeof(uint32_t);
        if (byteSkew != 0) {
            store8Shifted(dst_d, lo, hi, threadIdx.x % kWarp, byteSkew);
        } else {
            auto* packet_d = reinterpret_cast<uint4*>(dst_d);
            if (dstSkew == 0) {
                store8(packet_d, lo, hi);
            } else {
                __stwb(packet_d, lo);
                __stwb(packet_d + 1, hi);
            }
        }
    }
    decodeScalar<kBlockThreads>(chunk, end, chunk.nbElts, threadIdx.x);
}

__global__ __launch_bounds__(kBlockThreads) void decodeBitpackStagedU32Chunks(
        const BitpackRange* chunks_d,
        uint32_t count)
{
    constexpr size_t kPackedChunk =
            kBitpackPacketChunkBytes / sizeof(uint32_t) * kBits / 8;
    __shared__ uint4 stage[kPackedChunk / sizeof(uint4) + 2];
    for (size_t i = blockIdx.x; i < count; i += gridDim.x) {
        decodeStagedU32Chunk(chunks_d[i], stage);
        __syncthreads();
    }
}

} // namespace

void launchStagedU32BitpackRuns(
        const BitpackRange* runs_d,
        uint32_t count,
        cudaStream_t stream,
        StagedU32BitpackMode mode,
        bool blockChunks)
{
    if (count == 0) {
        return;
    }
    if (blockChunks) {
        ZL_CUDA_CHECK(launchKernel(
                decodeBitpackStagedU32Chunks,
                std::min(count, kMaxBlocks),
                kBlockThreads,
                0,
                stream,
                runs_d,
                count));
        return;
    }
    auto kernel = decodeBitpackStagedU32AlignedWarps;
    switch (mode) {
        case StagedU32BitpackMode::Aligned:
            break;
        case StagedU32BitpackMode::Realigned:
            kernel = decodeBitpackStagedU32RealignedWarps;
            break;
        case StagedU32BitpackMode::SplitStore:
            kernel = decodeBitpackStagedU32SplitStoreWarps;
            break;
        case StagedU32BitpackMode::ShiftedStore:
            kernel = decodeBitpackStagedU32ShiftedWarps;
            break;
    }
    ZL_CUDA_CHECK(launchKernel(
            kernel,
            std::min((count - 1) / kWarpsPerBlock + 1, kMaxBlocks),
            kBlockThreads,
            0,
            stream,
            runs_d,
            count));
}

} // namespace openzl::gpu
