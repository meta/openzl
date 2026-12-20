// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/delta/decode_delta.cuh"

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "contrib/gpu/src/common/cuda_launch.cuh"

namespace openzl::gpu {
namespace {

constexpr unsigned kWarp     = 32;
constexpr unsigned kWarpMask = 0xffffffffu;
constexpr unsigned kThreads  = 128;
constexpr unsigned kWarps    = kThreads / kWarp;

template <typename Value>
using DeltaSum = std::conditional_t<sizeof(Value) == 8, uint64_t, uint32_t>;

template <typename T>
__device__ __forceinline__ unsigned alignmentOffset(const void* ptr_d)
{
    return reinterpret_cast<uintptr_t>(ptr_d) & (alignof(T) - 1);
}

template <typename Sum>
__device__ __forceinline__ Sum warpPrefix(Sum value)
{
    const unsigned lane = threadIdx.x % kWarp;
#pragma unroll
    for (unsigned offset = 1; offset < kWarp; offset *= 2) {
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

template <typename Value, typename Packet>
__device__ __forceinline__ Packet
scanPacket(Packet encoded, DeltaSum<Value>& carry)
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
        const uint64_t beforeLane = scanLaneTotals(total, carry);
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
        const uint32_t beforeLane = scanLaneTotals(total, carry);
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
    return pack(words);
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
        const Packet decoded = scanPacket<Value>(encoded, carry);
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
        const Packet decoded = scanPacket<Value>(encoded, carry);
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
template <bool WidePackets>
__global__ __launch_bounds__(kThreads) void decodeDeltaKernel(
        const DeltaRange* runs_d,
        uint32_t count)
{
    const uint32_t i = blockIdx.x * kWarps + threadIdx.x / kWarp;
    if (i >= count || runs_d[i].nbElts == 0) {
        return;
    }
    const DeltaRange& run = runs_d[i];
    const unsigned lane   = threadIdx.x % kWarp;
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

} // namespace

void launchDeltaRuns(
        const DeltaRange* runs_d,
        uint32_t count,
        bool widePackets,
        cudaStream_t stream)
{
    if (count == 0) {
        return;
    }
    const unsigned blocks = 1 + (count - 1) / kWarps;
    ZL_CUDA_CHECK(launchKernel(
            widePackets ? decodeDeltaKernel<true> : decodeDeltaKernel<false>,
            blocks,
            kThreads,
            0,
            stream,
            runs_d,
            count));
}

} // namespace openzl::gpu
