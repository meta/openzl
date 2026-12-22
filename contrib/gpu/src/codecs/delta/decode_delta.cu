// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/delta/decode_delta.cuh"

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <cuda/atomic>

#include "contrib/gpu/src/common/cuda_launch.cuh"
#include "contrib/gpu/src/common/look_back.cuh"

namespace openzl::gpu {
namespace {

constexpr unsigned kWarp            = 32;
constexpr unsigned kWarpMask        = 0xffffffffu;
constexpr unsigned kThreads         = 128;
constexpr unsigned kWarps           = kThreads / kWarp;
constexpr unsigned kTilePacketBytes = 32;
constexpr unsigned kTileThreads     = kDeltaTileBytes / kTilePacketBytes;

template <typename Value>
using DeltaSum = std::conditional_t<sizeof(Value) == 8, uint64_t, uint32_t>;

template <typename T>
__device__ __forceinline__ unsigned alignmentOffset(const void* ptr_d)
{
    return reinterpret_cast<uintptr_t>(ptr_d) & (alignof(T) - 1);
}

template <typename Sum, unsigned Width = kWarp>
__device__ __forceinline__ Sum warpPrefix(Sum value)
{
    const unsigned lane = threadIdx.x % kWarp;
#pragma unroll
    for (unsigned offset = 1; offset < Width; offset *= 2) {
        const Sum prior = __shfl_up_sync(kWarpMask, value, offset);
        // All lanes shuffle, but lanes without a predecessor add nothing.
        value += lane >= offset ? prior : Sum{ 0 };
    }
    return value;
}

template <typename Value>
__device__ __forceinline__ Value loadScalar(const uint8_t* src_d, bool aligned)
{
    if (aligned) {
        return *reinterpret_cast<const Value*>(src_d);
    }
    // Keep the skewed access explicitly bytewise. NVCC can fold a
    // fixed-size memcpy and the aligned branch into one wide load.
    Value value = 0;
#pragma unroll
    for (unsigned i = 0; i < sizeof(Value); ++i) {
        value |= static_cast<Value>(src_d[i]) << (8 * i);
    }
    return value;
}

template <typename Value>
__device__ __forceinline__ void
storeScalar(uint8_t* dst_d, Value value, bool aligned)
{
    if (aligned) {
        *reinterpret_cast<Value*>(dst_d) = value;
        return;
    }
#pragma unroll
    for (unsigned i = 0; i < sizeof(Value); ++i) {
        dst_d[i] = static_cast<uint8_t>(value >> (8 * i));
    }
}

// Emit an exclusive prefix for each delta and return the withheld value.
template <typename Value>
__device__ __forceinline__ DeltaSum<Value> scanScalars(
        const uint8_t* src_d,
        uint8_t* dst_d,
        unsigned count,
        unsigned lane,
        bool srcAligned,
        bool dstAligned,
        DeltaSum<Value> carry)
{
    using Sum        = DeltaSum<Value>;
    const Sum delta  = lane < count
             ? loadScalar<Value>(src_d + lane * sizeof(Value), srcAligned)
             : 0;
    const Sum prefix = warpPrefix(delta);
    if (lane < count) {
        storeScalar(
                dst_d + lane * sizeof(Value),
                static_cast<Value>(carry + prefix - delta),
                dstAligned);
    }
    return carry + __shfl_sync(kWarpMask, prefix, kWarp - 1);
}

// There are fewer than 32 deltas left. Lane 0 writes the withheld value;
// the other lanes read and reconstruct the rest without touching padding.
template <typename Value>
__device__ __forceinline__ void finishTail(
        const uint8_t* src_d,
        uint8_t* dst_d,
        unsigned remaining,
        unsigned lane,
        bool srcAligned,
        bool dstAligned,
        DeltaSum<Value> carry)
{
    if (remaining == 0) {
        if (lane == 0) {
            storeScalar(dst_d, static_cast<Value>(carry), dstAligned);
        }
        return;
    }
    using Sum        = DeltaSum<Value>;
    const Sum delta  = lane != 0 && lane <= remaining
             ? loadScalar<Value>(src_d + (lane - 1) * sizeof(Value), srcAligned)
             : 0;
    const Sum prefix = warpPrefix(delta);
    if (lane <= remaining) {
        storeScalar(
                dst_d + lane * sizeof(Value),
                static_cast<Value>(carry + prefix),
                dstAligned);
    }
}

template <typename Value>
__device__ __noinline__ void decodeScalarRun(
        const uint8_t* src_d,
        uint8_t* dst_d,
        size_t remaining,
        unsigned lane,
        bool srcAligned,
        bool dstAligned,
        DeltaSum<Value> carry)
{
    for (; remaining >= kWarp; remaining -= kWarp) {
        carry = scanScalars<Value>(
                src_d, dst_d, kWarp, lane, srcAligned, dstAligned, carry);
        src_d += kWarp * sizeof(Value);
        dst_d += kWarp * sizeof(Value);
    }
    finishTail<Value>(
            src_d,
            dst_d,
            static_cast<unsigned>(remaining),
            lane,
            srcAligned,
            dstAligned,
            carry);
}

__device__ __forceinline__ void unpack(uint4 packet, uint32_t (&words)[4])
{
    words[0] = packet.x;
    words[1] = packet.y;
    words[2] = packet.z;
    words[3] = packet.w;
}

__device__ __forceinline__ uint4 pack(const uint32_t (&words)[4])
{
    return make_uint4(words[0], words[1], words[2], words[3]);
}

template <typename Packet>
__device__ __forceinline__ Packet loadRealignmentPacket(const Packet* src_d)
{
    return *src_d;
}

#if __CUDA_ARCH__ >= 1000 && CUDART_VERSION >= 13000
__device__ __forceinline__ void unpack(
        ulonglong4_32a packet,
        uint32_t (&words)[8])
{
    const unsigned long long pairs[] = {
        packet.x, packet.y, packet.z, packet.w
    };
#    pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        words[2 * j]     = static_cast<uint32_t>(pairs[j]);
        words[2 * j + 1] = static_cast<uint32_t>(pairs[j] >> 32);
    }
}

__device__ __forceinline__ ulonglong4_32a pack(const uint32_t (&words)[8])
{
    unsigned long long pairs[4];
#    pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        pairs[j] = words[2 * j]
                | (static_cast<unsigned long long>(words[2 * j + 1]) << 32);
    }
    return make_ulonglong4_32a(pairs[0], pairs[1], pairs[2], pairs[3]);
}

__device__ __forceinline__ ulonglong4_32a
loadRealignmentPacket(const ulonglong4_32a* src_d)
{
    // In the shifted path, keep these accesses explicitly global and wide.
    ulonglong4_32a value;
    asm volatile("ld.global.v4.b64 {%0, %1, %2, %3}, [%4];"
                 : "=l"(value.x), "=l"(value.y), "=l"(value.z), "=l"(value.w)
                 : "l"(__cvta_generic_to_global(src_d))
                 : "memory");
    return value;
}
#endif

template <typename Sum>
__device__ __forceinline__ Sum scanLaneTotals(Sum total, Sum& carry)
{
    const Sum inclusive  = warpPrefix(total);
    const Sum beforeLane = carry + inclusive - total;
    carry += __shfl_sync(kWarpMask, inclusive, kWarp - 1);
    return beforeLane;
}

struct alignas(kTilePacketBytes) PortableTilePacket {
    uint4 lo;
    uint4 hi;
};

__device__ __forceinline__ void unpack(
        PortableTilePacket packet,
        uint32_t (&words)[8])
{
    words[0] = packet.lo.x;
    words[1] = packet.lo.y;
    words[2] = packet.lo.z;
    words[3] = packet.lo.w;
    words[4] = packet.hi.x;
    words[5] = packet.hi.y;
    words[6] = packet.hi.z;
    words[7] = packet.hi.w;
}

template <typename Packet, size_t Words>
__device__ __forceinline__ Packet packWords(const uint32_t (&words)[Words])
{
    if constexpr (std::is_same_v<Packet, PortableTilePacket>) {
        static_assert(Words == 8);
        return { make_uint4(words[0], words[1], words[2], words[3]),
                 make_uint4(words[4], words[5], words[6], words[7]) };
    } else {
        return pack(words);
    }
}

template <typename Value, typename Packet, typename StartSum>
__device__ __forceinline__ Packet scanPacket(Packet encoded, StartSum startSum)
{
    constexpr unsigned kWords = sizeof(Packet) / sizeof(uint32_t);
    uint32_t words[kWords];
    unpack(encoded, words);

    // Store the prefix *before* each delta, starting with the header seed.
    // That keeps vector stores aligned. The scalar tail stores the last carry.
    if constexpr (sizeof(Value) == 8) {
        uint64_t beforeValue[kWords / 2];
        uint64_t total = 0;
#pragma unroll
        for (unsigned j = 0; j < kWords / 2; ++j) {
            beforeValue[j] = total;
            total += words[2 * j] | (uint64_t{ words[2 * j + 1] } << 32);
        }
        const uint64_t beforeLane = startSum(total);
#pragma unroll
        for (unsigned j = 0; j < kWords / 2; ++j) {
            const uint64_t before = beforeLane + beforeValue[j];
            words[2 * j]          = static_cast<uint32_t>(before);
            words[2 * j + 1]      = static_cast<uint32_t>(before >> 32);
        }
    } else {
        uint32_t beforeWord[kWords];
        uint32_t total = 0;
#pragma unroll
        for (unsigned j = 0; j < kWords; ++j) {
            beforeWord[j] = total;
            if constexpr (sizeof(Value) == 1) {
                // Prefix sums modulo 256 in the four bytes of each word.
                const uint32_t pair = __vadd4(words[j], words[j] << 8);
                words[j]            = __vadd4(pair, pair << 16);
                total += words[j] >> 24;
            } else if constexpr (sizeof(Value) == 2) {
                // The high half of the unshifted word cannot affect the
                // low 16 bits of the modular sum.
                total += words[j] + (words[j] >> 16);
            } else {
                total += words[j];
            }
        }
        const uint32_t beforeLane = startSum(total);
#pragma unroll
        for (unsigned j = 0; j < kWords; ++j) {
            const uint32_t before = beforeLane + beforeWord[j];
            if constexpr (sizeof(Value) == 1) {
                const uint32_t add = (before & 0xff) * 0x01010101u;
                words[j]           = __vadd4(words[j] << 8, add);
            } else if constexpr (sizeof(Value) == 2) {
                words[j] = __byte_perm(before, before + words[j], 0x5410);
            } else {
                words[j] = before;
            }
        }
    }
    return packWords<Packet>(words);
}

__device__ __forceinline__ uint4 realignPair(uint4 lo, uint4 hi, unsigned skew)
{
    const unsigned shift = (skew & 3u) * 8;
    const auto slide     = [shift](uint4 words, uint32_t next) {
        return make_uint4(
                __funnelshift_r(words.x, words.y, shift),
                __funnelshift_r(words.y, words.z, shift),
                __funnelshift_r(words.z, words.w, shift),
                __funnelshift_r(words.w, next, shift));
    };
    switch (skew / sizeof(uint32_t)) {
        case 1:
            return slide(make_uint4(lo.y, lo.z, lo.w, hi.x), hi.y);
        case 2:
            return slide(make_uint4(lo.z, lo.w, hi.x, hi.y), hi.z);
        default: // Three whole words.
            return slide(make_uint4(lo.w, hi.x, hi.y, hi.z), hi.w);
    }
}

template <typename Packet, bool kShifted>
__device__ __forceinline__ Packet loadVectorPacket(
        const uint8_t* src_d,
        unsigned skew,
        unsigned lane,
        unsigned packets)
{
    const auto* aligned_d = reinterpret_cast<const Packet*>(src_d - skew);
    if constexpr (!kShifted) {
        return lane < packets ? aligned_d[lane] : Packet{};
    } else {
        if constexpr (std::is_same_v<Packet, uint4>) {
            if (skew >= sizeof(uint32_t)) {
                return lane < packets
                        ? realignPair(
                                  aligned_d[lane], aligned_d[lane + 1], skew)
                        : Packet{};
            }
        }
        // A skew of 1–3 bytes needs only the first word of the next packet.
        // Borrow it from the next lane except at the end of this tile.
        constexpr unsigned kWords = sizeof(Packet) / sizeof(uint32_t);
        uint32_t words[kWords];
        unpack(lane < packets ? loadRealignmentPacket(aligned_d + lane)
                              : Packet{},
               words);
        const uint32_t next  = __shfl_down_sync(kWarpMask, words[0], 1);
        const uint32_t last  = lane + 1 == packets
                 ? *reinterpret_cast<const uint32_t*>(aligned_d + packets)
                 : next;
        const unsigned shift = skew * 8;
#pragma unroll
        for (unsigned j = 0; j < kWords - 1; ++j) {
            words[j] = __funnelshift_r(words[j], words[j + 1], shift);
        }
        words[kWords - 1] = __funnelshift_r(words[kWords - 1], last, shift);
        return pack(words);
    }
}

template <typename Packet, bool kShifted>
__device__ __forceinline__ void storeVectorPacket(Packet* dst_d, Packet decoded)
{
#if __CUDA_ARCH__ >= 1000 && CUDART_VERSION >= 13000
    if constexpr (kShifted && std::is_same_v<Packet, ulonglong4_32a>) {
        uint32_t words[8];
        unpack(decoded, words);
        auto* halves_d = reinterpret_cast<uint4*>(dst_d);
        halves_d[0]    = make_uint4(words[0], words[1], words[2], words[3]);
        halves_d[1]    = make_uint4(words[4], words[5], words[6], words[7]);
        return;
    }
#endif
    *dst_d = decoded;
}

template <typename Value, typename Packet, bool kShifted = false>
__device__ __forceinline__ void decodeVectorRun(
        const uint8_t* src_d,
        uint8_t* dst_d,
        size_t remaining,
        unsigned lane,
        DeltaSum<Value> carry)
{
    static_assert(alignof(Packet) == sizeof(Packet));
    constexpr unsigned kPacketElts = sizeof(Packet) / sizeof(Value);
    constexpr unsigned kTileElts   = kWarp * kPacketElts;
    constexpr unsigned kTileBytes  = kWarp * sizeof(Packet);
    unsigned skew                  = 0;
    unsigned trailer               = 0;
    bool srcAligned                = true;
    const auto startSum            = [&carry](DeltaSum<Value> total) {
        return scanLaneTotals(total, carry);
    };
    if constexpr (kShifted) {
        skew       = alignmentOffset<Packet>(src_d);
        srcAligned = skew % alignof(Value) == 0;
        // Reserve enough tail elements that the aligned lookahead load
        // stays within the payload, even if no padding follows it.
        const unsigned lookaheadBytes =
                std::is_same_v<Packet, uint4> && skew >= sizeof(uint32_t)
                ? sizeof(Packet)
                : sizeof(uint32_t);
        trailer = (lookaheadBytes - skew + sizeof(Value) - 1) / sizeof(Value);
        if (remaining < 2 * kPacketElts + trailer) {
            decodeScalarRun<Value>(
                    src_d, dst_d, remaining, lane, srcAligned, true, carry);
            return;
        }
        // Peel one packet so the first aligned-down vector read stays in
        // the payload. The test above leaves a full packet after the peel.
        carry = scanScalars<Value>(
                src_d, dst_d, kPacketElts, lane, srcAligned, true, carry);
        src_d += sizeof(Packet);
        dst_d += sizeof(Packet);
        remaining -= kPacketElts;
    }

    for (; remaining >= kTileElts + trailer; remaining -= kTileElts) {
        const Packet encoded =
                loadVectorPacket<Packet, kShifted>(src_d, skew, lane, kWarp);
        const Packet decoded = scanPacket<Value>(encoded, startSum);
        storeVectorPacket<Packet, kShifted>(
                reinterpret_cast<Packet*>(dst_d) + lane, decoded);
        src_d += kTileBytes;
        dst_d += kTileBytes;
    }

    const auto packets =
            static_cast<unsigned>((remaining - trailer) / kPacketElts);
    if (packets != 0) {
        const Packet encoded =
                loadVectorPacket<Packet, kShifted>(src_d, skew, lane, packets);
        const Packet decoded = scanPacket<Value>(encoded, startSum);
        if (lane < packets) {
            storeVectorPacket<Packet, kShifted>(
                    reinterpret_cast<Packet*>(dst_d) + lane, decoded);
        }
        src_d += packets * sizeof(Packet);
        dst_d += packets * sizeof(Packet);
        remaining -= packets * kPacketElts;
    }

    if constexpr (kShifted && kPacketElts == kWarp) {
        // Only a shifted 32-byte packet of byte deltas can leave a full
        // warp of deltas in the tail, because of the reserved lookahead.
        if (remaining >= kWarp) {
            carry = scanScalars<Value>(
                    src_d, dst_d, kWarp, lane, srcAligned, true, carry);
            src_d += kWarp;
            dst_d += kWarp;
            remaining -= kWarp;
        }
    }
    finishTail<Value>(
            src_d,
            dst_d,
            static_cast<unsigned>(remaining),
            lane,
            srcAligned,
            true,
            carry);
}

// Isolate the 16-byte shifted path, including two-packet realignment, from
// the other packet paths to limit register use.
template <typename Value>
__device__ __noinline__ void decodeShifted16ByteRun(
        const uint8_t* src_d,
        uint8_t* dst_d,
        size_t remaining,
        unsigned lane,
        DeltaSum<Value> carry)
{
    decodeVectorRun<Value, uint4, true>(src_d, dst_d, remaining, lane, carry);
}

template <typename Value, bool WidePackets>
__device__ __noinline__ void decodeRun(const DeltaRange& run, unsigned lane)
{
    const uint8_t* src_d  = run.src_d;
    uint8_t* dst_d        = run.dst_d;
    size_t remaining      = run.nbElts - 1;
    DeltaSum<Value> carry = static_cast<Value>(run.firstValue);
    if (!run.firstInHeader) {
        // Normalize legacy runs to the same seed and delta span.
        carry = loadScalar<Value>(src_d, alignmentOffset<Value>(src_d) == 0);
        src_d += sizeof(Value);
    }
    const unsigned dstOffset = alignmentOffset<uint4>(dst_d);
    if (dstOffset != 0) {
        const bool srcAligned = alignmentOffset<Value>(src_d) == 0;
        const bool dstAligned = alignmentOffset<Value>(dst_d) == 0;
        const unsigned peel   = (alignof(uint4) - dstOffset) / sizeof(Value);
        // A byte-skewed output cannot be vector-aligned by skipping values.
        if (!dstAligned || remaining < peel) {
            decodeScalarRun<Value>(
                    src_d,
                    dst_d,
                    remaining,
                    lane,
                    srcAligned,
                    dstAligned,
                    carry);
            return;
        }
        carry = scanScalars<Value>(
                src_d, dst_d, peel, lane, srcAligned, true, carry);
        src_d += peel * sizeof(Value);
        dst_d += peel * sizeof(Value);
        remaining -= peel;
    }
#if __CUDA_ARCH__ >= 1000 && CUDART_VERSION >= 13000
    if constexpr (WidePackets) {
        if (alignmentOffset<ulonglong4_32a>(dst_d) == 0) {
            const unsigned skew = alignmentOffset<ulonglong4_32a>(src_d);
            if (skew == 0) {
                decodeVectorRun<Value, ulonglong4_32a>(
                        src_d, dst_d, remaining, lane, carry);
                return;
            }
            if (skew < sizeof(uint32_t)) {
                decodeVectorRun<Value, ulonglong4_32a, true>(
                        src_d, dst_d, remaining, lane, carry);
                return;
            }
        }
    }
#endif
    if (alignmentOffset<uint4>(src_d) != 0) {
        decodeShifted16ByteRun<Value>(src_d, dst_d, remaining, lane, carry);
    } else {
        decodeVectorRun<Value, uint4>(src_d, dst_d, remaining, lane, carry);
    }
}

// Each warp takes its own descriptor; sizes, alignments, widths and seed
// placements can all differ within the same launch. With four warps per
// block, any uint32_t descriptor count fits in a 1D grid.
template <DeltaCudaMode Mode, bool SmallOnly = false>
__global__ __launch_bounds__(kThreads) void decodeDeltaKernel(
        const DeltaRange* runs_d,
        uint32_t count,
        DeltaWarpTail tail)
{
    const uint32_t i = blockIdx.x * kWarps + threadIdx.x / kWarp;
    if (i >= count || runs_d[i].nbElts == 0) {
        return;
    }
    const DeltaRange& run = runs_d[i];
    const unsigned lane   = threadIdx.x % kWarp;
    if constexpr (SmallOnly) {
        if ((run.nbElts - 1) * run.eltWidth
            > deltaSmallRunBytes(run.eltWidth, Mode)) {
            if (lane == 0 && tail.runs_d != nullptr) {
                tail.runs_d[atomicAdd(tail.count_d, 1u)] = run;
            }
            return;
        }
    }
    constexpr bool WidePackets = Mode == DeltaCudaMode::widePackets;
    switch (run.eltWidth) {
        case 1:
            decodeRun<uint8_t, WidePackets>(run, lane);
            break;
        case 2:
            decodeRun<uint16_t, WidePackets>(run, lane);
            break;
        case 4:
            decodeRun<uint32_t, WidePackets>(run, lane);
            break;
        case 8:
            decodeRun<uint64_t, WidePackets>(run, lane);
            break;
    }
}

#if __CUDA_ARCH__ >= 1000 && CUDART_VERSION >= 13000
__device__ __forceinline__ ulonglong4_32a
loadShiftedTilePacket(const uint4* src_d, unsigned skew)
{
    const uint4 lo       = __ldg(src_d);
    const uint4 mid      = __ldg(src_d + 1);
    const uint4 hi       = __ldg(src_d + 2);
    const uint32_t raw[] = { lo.x,  lo.y,  lo.z, lo.w, mid.x, mid.y,
                             mid.z, mid.w, hi.x, hi.y, hi.z,  hi.w };
    const unsigned shift = (skew & 3u) * 8;
    // Keep the overlapping words in registers with constant word indices.
    const auto slide = [&](auto wordOffset) {
        constexpr unsigned kFirst = decltype(wordOffset)::value;
        uint32_t words[8];
#    pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            words[j] = __funnelshift_r(
                    raw[kFirst + j], raw[kFirst + j + 1], shift);
        }
        return pack(words);
    };
    switch (skew / sizeof(uint32_t)) {
        case 0:
            return slide(std::integral_constant<unsigned, 0>{});
        case 1:
            return slide(std::integral_constant<unsigned, 1>{});
        case 2:
            return slide(std::integral_constant<unsigned, 2>{});
        default:
            return slide(std::integral_constant<unsigned, 3>{});
    }
}
#endif

template <typename Value, typename Packet>
__device__ __forceinline__ Packet loadTilePacket(
        const uint8_t* src_d,
        unsigned deltaCount,
        unsigned lane,
        unsigned warp)
{
    constexpr unsigned kElts  = sizeof(Packet) / sizeof(Value);
    constexpr unsigned kWords = sizeof(Packet) / sizeof(uint32_t);
    const unsigned elt        = threadIdx.x * kElts;
    const unsigned skew       = alignmentOffset<Packet>(src_d);
    if (skew == 0 && elt + kElts <= deltaCount) {
        return loadRealignmentPacket(
                reinterpret_cast<const Packet*>(src_d) + threadIdx.x);
    }
    if (skew != 0 && skew < sizeof(uint32_t)) {
        const unsigned end = (warp + 1) * kWarp * sizeof(Packet);
        if (end + sizeof(uint32_t) - skew <= deltaCount * sizeof(Value)) {
            uint32_t words[kWords]{};
            const unsigned offset = elt * sizeof(Value);
            // Only the first lane of the tile needs a scalar head. The other
            // lanes can share the aligned words without reading before src_d.
            if (offset >= skew) {
                unpack(loadRealignmentPacket(
                               reinterpret_cast<const Packet*>(
                                       src_d + offset - skew)),
                       words);
            }
            const uint32_t next = __shfl_down_sync(kWarpMask, words[0], 1);
            const uint32_t last = lane == kWarp - 1
                    ? *reinterpret_cast<const uint32_t*>(src_d + end - skew)
                    : next;
            if (offset >= skew) {
#pragma unroll
                for (unsigned j = 0; j < kWords - 1; ++j) {
                    words[j] =
                            __funnelshift_r(words[j], words[j + 1], skew * 8);
                }
                words[kWords - 1] =
                        __funnelshift_r(words[kWords - 1], last, skew * 8);
                return packWords<Packet>(words);
            }
        }
    }

    const bool aligned = skew % alignof(Value) == 0;
#if __CUDA_ARCH__ >= 1000 && CUDART_VERSION >= 13000
    if constexpr (
            std::is_same_v<Packet, ulonglong4_32a>
            && sizeof(Value) == sizeof(uint64_t)) {
        const unsigned offset = elt * sizeof(Value);
        const unsigned skew16 = skew % sizeof(uint4);
        // Use three aligned 16-byte loads to avoid bytewise u64 loads.
        // Every loaded byte must be inside this tile's delta span.
        if (skew >= sizeof(uint32_t) && !aligned && offset >= skew16
            && offset + 3 * sizeof(uint4) - skew16
                    <= deltaCount * sizeof(Value)) {
            return loadShiftedTilePacket(
                    reinterpret_cast<const uint4*>(src_d + offset - skew16),
                    skew16);
        }
    }
#endif

    // A partial packet, or one too close to either input boundary to realign.
    uint32_t words[kWords]{};
#pragma unroll
    for (unsigned v = 0; v < kElts; ++v) {
        if (elt + v < deltaCount) {
            const Value value = loadScalar<Value>(
                    src_d + (elt + v) * sizeof(Value), aligned);
            if constexpr (sizeof(Value) == 8) {
                words[2 * v]     = static_cast<uint32_t>(value);
                words[2 * v + 1] = static_cast<uint32_t>(value >> 32);
            } else {
                constexpr unsigned kPerWord = sizeof(uint32_t) / sizeof(Value);
                words[v / kPerWord] |= uint32_t{ value }
                        << (8 * sizeof(Value) * (v % kPerWord));
            }
        }
    }
    return packWords<Packet>(words);
}

template <typename Value, typename Packet>
__device__ __forceinline__ void
storeTilePacket(uint8_t* dst_d, unsigned count, Packet packet)
{
    constexpr unsigned kElts = sizeof(Packet) / sizeof(Value);
    const unsigned elt       = threadIdx.x * kElts;
    if (alignmentOffset<Packet>(dst_d) == 0 && elt + kElts <= count) {
        storeVectorPacket<Packet, false>(
                reinterpret_cast<Packet*>(dst_d) + threadIdx.x, packet);
        return;
    }

    uint32_t words[sizeof(Packet) / sizeof(uint32_t)];
    unpack(packet, words);
    const bool aligned = alignmentOffset<Value>(dst_d) == 0;
#pragma unroll
    for (unsigned v = 0; v < kElts; ++v) {
        if (elt + v < count) {
            Value value;
            if constexpr (sizeof(Value) == 8) {
                value = words[2 * v] | (uint64_t{ words[2 * v + 1] } << 32);
            } else {
                constexpr unsigned kPerWord = sizeof(uint32_t) / sizeof(Value);
                value                       = static_cast<Value>(
                        words[v / kPerWord]
                        >> (8 * sizeof(Value) * (v % kPerWord)));
            }
            storeScalar(dst_d + (elt + v) * sizeof(Value), value, aligned);
        }
    }
}

struct DeltaLookBackOps {
    using T = uint64_t;

    static __device__ T identity()
    {
        return 0;
    }
    static __device__ T load(const T* ptr_d)
    {
        return __ldcg(reinterpret_cast<const unsigned long long*>(ptr_d));
    }
    static __device__ void store(T* ptr_d, T value)
    {
        *ptr_d = value;
    }
    template <typename Shuffle>
    static __device__ T shfl(T value, Shuffle shift)
    {
        return shift(value);
    }
    static __device__ T combine(T a, T b)
    {
        return a + b;
    }
};

template <unsigned Threads>
struct TileShared {
    uint64_t warps[Threads / kWarp];
    uint64_t carry;
    uint32_t index;
};

#if __CUDA_ARCH__ >= 1000 && CUDART_VERSION >= 13000
template <typename Value>
__device__ __forceinline__ uint32_t chainNarrowTile(
        uint32_t* flags_d,
        uint32_t first,
        uint32_t tile,
        unsigned lane,
        uint32_t total)
{
    static_assert(sizeof(Value) <= sizeof(uint16_t));
    using TileWord = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;
    constexpr unsigned kFlagShift = 16;
    constexpr uint32_t kInclusive = kFlagInclusive << kFlagShift;
    const auto publish            = [&](uint32_t flag, uint32_t sum) {
        // Prefixes are modulo Value. Publish the tag and its value in one
        // atomic word, so a reader never needs to order a separate load.
        TileWord(flags_d[tile])
                .store(flag | static_cast<Value>(sum),
                       cuda::memory_order_relaxed);
    };

    if (tile == first) {
        if (lane == 0) {
            publish(kInclusive, total);
        }
        return 0;
    }

    uint32_t previous = 0;
    if (lane == 0) {
        previous = TileWord(flags_d[tile - 1]).load(cuda::memory_order_relaxed);
        if (previous >> kFlagShift != kFlagInclusive) {
            publish(kFlagAggregate << kFlagShift, total);
        }
    }
    previous = __shfl_sync(kWarpMask, previous, 0);
    if (previous >> kFlagShift == kFlagInclusive) {
        const uint32_t prefix = static_cast<Value>(previous);
        if (lane == 0) {
            publish(kInclusive, prefix + total);
        }
        return prefix;
    }

    uint32_t prefix = 0;
    for (uint32_t remaining = tile - first;; remaining -= kWarp) {
        uint32_t packed = kInclusive;
        if (lane < remaining) {
            TileWord entry(flags_d[first + remaining - 1 - lane]);
            do {
                packed = entry.load(cuda::memory_order_relaxed);
            } while (packed == 0);
        }
        const unsigned inclusive = __ballot_sync(
                kWarpMask, packed >> kFlagShift == kFlagInclusive);
        const uint32_t add = inclusive == 0
                        || lane <= static_cast<unsigned>(__ffs(inclusive) - 1)
                ? static_cast<Value>(packed)
                : 0;
        prefix += __reduce_add_sync(kWarpMask, add);
        if (inclusive != 0) {
            break;
        }
    }
    if (lane == 0) {
        publish(kInclusive, prefix + total);
    }
    return prefix;
}
#endif

template <typename Value, typename Packet, unsigned Threads>
__device__ __forceinline__ void decodeTile(
        const DeltaRange& run,
        uint32_t indexInRun,
        DeltaTileState state,
        TileShared<Threads>& shared)
{
    using Sum                     = DeltaSum<Value>;
    constexpr size_t kElts        = Threads * sizeof(Packet) / sizeof(Value);
    constexpr unsigned kTileWarps = Threads / kWarp;
    const size_t first            = size_t{ indexInRun } * kElts;
    const auto count = static_cast<unsigned>(min(kElts, run.nbElts - first));
    // Output j is the prefix before delta j. The last output has no delta.
    const unsigned deltaCount = count - (first + count == run.nbElts);
    const bool emitCarry      = run.nbElts - first == kElts + 1;
    const auto* src_d =
            run.src_d + (first + !run.firstInHeader) * sizeof(Value);
    auto* dst_d         = run.dst_d + first * sizeof(Value);
    const unsigned warp = threadIdx.x / kWarp;
    const unsigned lane = threadIdx.x % kWarp;
    const auto input =
            loadTilePacket<Value, Packet>(src_d, deltaCount, lane, warp);
    const auto startSum = [&](Sum total) {
        const Sum inclusive = warpPrefix(total);
        if (lane == kWarp - 1) {
            shared.warps[warp] = inclusive;
        }
        __syncthreads();
        if (warp == 0) {
            const Sum warpTotal   = lane < kTileWarps ? shared.warps[lane] : 0;
            const Sum throughWarp = warpPrefix<Sum, kTileWarps>(warpTotal);
            if (lane < kTileWarps) {
                shared.warps[lane] = throughWarp - warpTotal;
            }
            const Sum tileTotal =
                    __shfl_sync(kWarpMask, throughWarp, kTileWarps - 1);
            uint64_t beforeTile = 0;
#if __CUDA_ARCH__ >= 1000 && CUDART_VERSION >= 13000
            if constexpr (
                    std::is_same_v<Packet, ulonglong4_32a>
                    && sizeof(Value) <= sizeof(uint16_t)) {
                beforeTile = chainNarrowTile<Value>(
                        state.flags_d,
                        shared.index - indexInRun,
                        shared.index,
                        lane,
                        tileTotal);
            } else {
#endif
                uint32_t previousFlag = 0;
                if (indexInRun != 0 && lane == 0) {
                    previousFlag = *reinterpret_cast<const volatile uint32_t*>(
                            state.flags_d + shared.index - 1);
                }
                if (__shfl_sync(kWarpMask, previousFlag, 0) == kFlagInclusive) {
                    // A finished predecessor already has the entire prefix.
                    if (lane == 0) {
                        __threadfence();
                        beforeTile = DeltaLookBackOps::load(
                                state.inclusives_d + shared.index - 1);
                        state.inclusives_d[shared.index] =
                                beforeTile + tileTotal;
                        publishFlag(
                                state.flags_d + shared.index, kFlagInclusive);
                    }
                } else {
                    beforeTile = chainTile<DeltaLookBackOps>(
                            state.flags_d,
                            state.aggregates_d,
                            state.inclusives_d,
                            shared.index - indexInRun,
                            shared.index,
                            lane,
                            tileTotal);
                }
#if __CUDA_ARCH__ >= 1000 && CUDART_VERSION >= 13000
            }
#endif
            if (lane == 0) {
                const auto seed = run.firstInHeader
                        ? static_cast<Value>(run.firstValue)
                        : loadScalar<Value>(
                                  run.src_d,
                                  alignmentOffset<Value>(run.src_d) == 0);
                shared.carry    = beforeTile + seed;
                if (emitCarry) {
                    auto* tail_d = dst_d + kElts * sizeof(Value);
                    storeScalar(
                            tail_d,
                            static_cast<Value>(shared.carry + tileTotal),
                            alignmentOffset<Value>(tail_d) == 0);
                }
            }
        }
        __syncthreads();
        return static_cast<Sum>(shared.carry + shared.warps[warp]) + inclusive
                - total;
    };
    storeTilePacket<Value>(dst_d, count, scanPacket<Value>(input, startSum));
}

template <bool WidePackets, typename Descriptor, unsigned Threads>
__device__ __forceinline__ void decodeExtents(
        const Descriptor* descriptors_d,
        DeltaTileState state,
        unsigned tileShift,
        TileShared<Threads>& shared)
{
#if __CUDA_ARCH__ >= 1000 && CUDART_VERSION >= 13000
    using Packet =
            std::conditional_t<WidePackets, ulonglong4_32a, PortableTilePacket>;
#else
    using Packet = PortableTilePacket;
#endif
    // Take tiles in increasing order, so a waiting block only depends on
    // blocks that have already started.
    if (threadIdx.x == 0) {
        shared.index = atomicAdd(state.next_d, 1u);
    }
    __syncthreads();
    const auto& descriptor = descriptors_d[shared.index >> tileShift];
    const auto& run        = [&]() -> const DeltaRange& {
        if constexpr (std::is_same_v<Descriptor, DeltaExtent>) {
            return descriptor.run;
        } else {
            return descriptor;
        }
    }();
    uint32_t indexInRun = shared.index & ((1u << tileShift) - 1);
    if constexpr (std::is_same_v<Descriptor, DeltaExtent>) {
        static_assert(Threads == kTileThreads);
        indexInRun += descriptor.firstTile;
    }
    // Only a run's last extent can have unused slots. No look-back reads
    // past the first tile of its own run, so those slots never publish.
    if (indexInRun != 0
        && uint64_t{ indexInRun } * (Threads * kTilePacketBytes)
                >= (run.nbElts - 1) * run.eltWidth) {
        return;
    }
    switch (run.eltWidth) {
        case 1:
            decodeTile<uint8_t, Packet>(run, indexInRun, state, shared);
            break;
        case 2:
            decodeTile<uint16_t, Packet>(run, indexInRun, state, shared);
            break;
        case 4:
            decodeTile<uint32_t, Packet>(run, indexInRun, state, shared);
            break;
        case 8:
            decodeTile<uint64_t, Packet>(run, indexInRun, state, shared);
            break;
    }
}

template <bool WidePackets, typename Descriptor>
__global__ __launch_bounds__(kTileThreads) void decodeDeltaTilesKernel(
        const Descriptor* descriptors_d,
        DeltaTileState state,
        unsigned tileShift)
{
    __shared__ TileShared<kTileThreads> shared;
    decodeExtents<WidePackets>(descriptors_d, state, tileShift, shared);
}

#if CUDART_VERSION >= 13000
constexpr unsigned kLargeTileThreads = 2 * kTileThreads;

__global__
__launch_bounds__(kLargeTileThreads) void decodeDeltaTilesKernelLarge(
        const DeltaRange* runs_d,
        DeltaTileState state,
        unsigned tileShift)
{
    __shared__ TileShared<kLargeTileThreads> shared;
    decodeExtents<true>(runs_d, state, tileShift, shared);
}
#endif

template <bool WidePackets>
__global__ __launch_bounds__(kTileThreads) void decodeInlineDeltaTilesKernel(
        const __grid_constant__ DeltaInlineExtents inlineExtents,
        DeltaTileState state,
        unsigned tileShift)
{
    __shared__ TileShared<kTileThreads> shared;
    decodeExtents<WidePackets>(inlineExtents.extents, state, tileShift, shared);
}

template <typename Descriptor>
void launchTiledDescriptors(
        const Descriptor* descriptors_d,
        DeltaTileState state,
        uint32_t count,
        unsigned tileShift,
        bool widePackets,
        cudaStream_t stream)
{
    if (count != 0) {
        ZL_CUDA_CHECK(launchKernel(
                widePackets ? decodeDeltaTilesKernel<true, Descriptor>
                            : decodeDeltaTilesKernel<false, Descriptor>,
                count << tileShift,
                kTileThreads,
                0,
                stream,
                descriptors_d,
                state,
                tileShift));
    }
}

} // namespace

void launchDeltaRuns(
        const DeltaRange* runs_d,
        uint32_t count,
        DeltaCudaMode mode,
        cudaStream_t stream,
        bool smallOnly,
        DeltaWarpTail tail)
{
    if (count == 0) {
        return;
    }
    const unsigned blocks = 1 + (count - 1) / kWarps;
    auto kernel = smallOnly ? decodeDeltaKernel<DeltaCudaMode::portable, true>
                            : decodeDeltaKernel<DeltaCudaMode::portable>;
    if (mode == DeltaCudaMode::widePackets) {
        kernel = smallOnly ? decodeDeltaKernel<DeltaCudaMode::widePackets, true>
                           : decodeDeltaKernel<DeltaCudaMode::widePackets>;
    } else if (mode == DeltaCudaMode::sm80 && smallOnly) {
        kernel = decodeDeltaKernel<DeltaCudaMode::sm80, true>;
    }
    ZL_CUDA_CHECK(launchKernel(
            kernel, blocks, kThreads, 0, stream, runs_d, count, tail));
}

void launchDeltaExtents(
        const DeltaExtent* extents_d,
        DeltaTileState state,
        uint32_t count,
        unsigned tileShift,
        bool widePackets,
        cudaStream_t stream)
{
    launchTiledDescriptors(
            extents_d, state, count, tileShift, widePackets, stream);
}

void launchDeltaTiledRuns(
        const DeltaRange* runs_d,
        DeltaTileState state,
        uint32_t count,
        unsigned tileShift,
        bool widePackets,
        cudaStream_t stream,
        [[maybe_unused]] bool denseWideExtents)
{
#if CUDART_VERSION >= 13000
    const unsigned denseShift = deltaDenseExtentTileShift(count, widePackets);
    if (denseWideExtents && tileShift == kDeltaExtentTileShift
        && denseShift < tileShift) {
        // Each dense single extent keeps the same input coverage but uses
        // fewer blocks and look-back prefixes. State was sized for 8 KiB.
        ZL_CUDA_CHECK(launchKernel(
                decodeDeltaTilesKernelLarge,
                count << denseShift,
                kLargeTileThreads,
                0,
                stream,
                runs_d,
                state,
                denseShift));
        return;
    }
#endif
    launchTiledDescriptors(
            runs_d, state, count, tileShift, widePackets, stream);
}

void launchInlineDeltaExtents(
        const DeltaInlineExtents& extents,
        DeltaTileState state,
        uint32_t count,
        unsigned tileShift,
        bool widePackets,
        cudaStream_t stream)
{
    static_assert(
            sizeof(DeltaInlineExtents) + sizeof(DeltaTileState)
                    + sizeof(tileShift)
            <= 4096);
    ZL_CUDA_CHECK(launchKernel(
            widePackets ? decodeInlineDeltaTilesKernel<true>
                        : decodeInlineDeltaTilesKernel<false>,
            count << tileShift,
            kTileThreads,
            0,
            stream,
            extents,
            state,
            tileShift));
}

} // namespace openzl::gpu
