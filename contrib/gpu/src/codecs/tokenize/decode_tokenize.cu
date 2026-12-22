// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/tokenize/decode_tokenize.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "contrib/gpu/src/common/cuda_error.cuh"

namespace openzl::gpu {
namespace {

constexpr int kWarpThreads       = 32;
constexpr int kWarpsPerBlock     = 4;
constexpr int kThreads           = kWarpsPerBlock * kWarpThreads;
constexpr unsigned kCompactLanes = 8;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 \
        && __CUDACC_VER_MAJOR__ >= 13
#    define OPENZL_TOKENIZE_HAS_SECTOR_STORES 1
#else
#    define OPENZL_TOKENIZE_HAS_SECTOR_STORES 0
#endif

// The GB200 build fits 48 registers and ten 128-thread blocks.
constexpr int kMinBlocksPerSM = OPENZL_TOKENIZE_HAS_SECTOR_STORES ? 10 : 8;
// Cache at most 2 KiB of whole dictionary entries: 256 8-byte entries,
// 512 4-byte entries, and so on. Short runs get one prefix per warp;
// all threads of a long tile share one. This limits caching, not the
// supported alphabet size: entries beyond the prefix use global loads.
constexpr size_t kWarpDictionaryBytes = kTokenizeDictionaryPrefixBytes;

template <int GroupThreads>
__device__ __forceinline__ unsigned groupLane()
{
    return threadIdx.x % GroupThreads;
}

template <int GroupThreads>
__device__ __forceinline__ void syncGroup()
{
    if constexpr (GroupThreads == kThreads) {
        __syncthreads();
    } else {
        static_assert(GroupThreads == kWarpThreads);
        __syncwarp();
    }
}

template <typename Word>
__device__ __forceinline__ bool alignedFor(const void* ptr)
{
    return reinterpret_cast<uintptr_t>(ptr) % alignof(Word) == 0;
}

template <typename Word>
__device__ __forceinline__ Word loadExact(const uint8_t* src, bool aligned)
{
    if (aligned) {
        return *reinterpret_cast<const Word*>(src);
    }
    // A stored stream can start at any byte. Copy exactly one word, without
    // reading the bytes before it or after it.
    Word value;
    memcpy(&value, src, sizeof(value));
    return value;
}

template <typename Index>
__device__ __forceinline__ size_t dictionaryEntry(Index index, size_t count)
{
    // The CPU decoder uses dictionary entry zero for out-of-range indices.
    return index < count ? static_cast<size_t>(index) : 0;
}

template <typename Value, typename Index>
__device__ __forceinline__ Value
gather(const TokenizeRange& run,
       const uint8_t* prefix,
       Index index,
       bool alignedAlphabet)
{
    const size_t entry = dictionaryEntry(index, run.alphabetSize);
    if (entry < kWarpDictionaryBytes / sizeof(Value)) {
        // The staged prefix is 16-byte aligned in shared memory regardless of
        // run.alphabet_d's alignment.
        return loadExact<Value>(prefix + entry * sizeof(Value), true);
    }
    return loadExact<Value>(
            run.alphabet_d + entry * sizeof(Value), alignedAlphabet);
}

template <typename Index, typename Value>
__device__ __forceinline__ void decodeElement(
        const TokenizeRange& run,
        const uint8_t* prefix,
        size_t i,
        bool alignedIndices,
        bool alignedAlphabet,
        bool alignedDst)
{
    const Index index =
            loadExact<Index>(run.indices_d + i * sizeof(Index), alignedIndices);
    const Value value  = gather<Value>(run, prefix, index, alignedAlphabet);
    uint8_t* const dst = run.dst_d + i * sizeof(Value);
    if (alignedDst) {
        *reinterpret_cast<Value*>(dst) = value;
    } else {
        memcpy(dst, &value, sizeof(value));
    }
}

template <size_t Bytes>
using PackedWord = std::conditional_t<
        Bytes == 2,
        uint16_t,
        std::conditional_t<
                Bytes == 4,
                uint32_t,
                std::conditional_t<Bytes == 8, uint2, uint4>>>;

template <size_t Bytes>
constexpr size_t kIndexWordBytes = Bytes == 2 ? 2 : 4;

// The caller has classified the whole vector region. For a nonzero skew,
// the aligned words containing the group's first and last bytes are fully
// inside the run, including their unused bytes.
template <typename Index, size_t Elts>
__device__ __forceinline__ void loadIndexGroup(
        Index (&indices)[Elts],
        const uint8_t* src,
        unsigned skew,
        bool packedAligned)
{
    constexpr size_t kBytes = sizeof(indices);
    using Pack              = PackedWord<kBytes>;
    static_assert(sizeof(Pack) == kBytes && alignof(Pack) == kBytes);
    if (kBytes <= 4 ? skew == 0 : packedAligned) {
        const Pack pack = *reinterpret_cast<const Pack*>(src);
        memcpy(indices, &pack, kBytes);
        return;
    }

    if constexpr (kBytes == 2) {
        // A 2-byte group can only be skewed by one byte.
        const auto* words = reinterpret_cast<const uint16_t*>(src - skew);
        const auto pack =
                static_cast<uint16_t>((words[0] >> 8) | (words[1] << 8));
        memcpy(indices, &pack, kBytes);
    } else {
        const auto* words = reinterpret_cast<const uint32_t*>(src - skew);
        auto* const bytes = reinterpret_cast<uint8_t*>(indices);
        if constexpr (kBytes > 4) {
            if (skew == 0) {
                // Word-aligned, but not aligned for a single packed load.
#pragma unroll
                for (size_t j = 0; j < kBytes / 4; ++j) {
                    const uint32_t word = words[j];
                    memcpy(bytes + j * 4, &word, sizeof(word));
                }
                return;
            }
        }
        uint32_t lo = words[0];
#pragma unroll
        for (size_t j = 0; j < kBytes / 4; ++j) {
            const uint32_t hi = words[j + 1];
            // CUDA indices use little-endian byte order: discard the bytes
            // before this group and fill from the next aligned word.
            const uint32_t word = __funnelshift_r(lo, hi, skew * 8);
            memcpy(bytes + j * 4, &word, sizeof(word));
            lo = hi;
        }
    }
}

template <int GroupThreads, typename Index, typename Value, size_t Elts>
__device__ bool tryDecodeVectors(
        const TokenizeRange& run,
        const uint8_t* prefix,
        bool alignedIndices,
        bool alignedAlphabet)
{
    constexpr size_t kLoadBytes  = Elts * sizeof(Index);
    constexpr size_t kWordBytes  = kIndexWordBytes<kLoadBytes>;
    constexpr size_t kStoreBytes = Elts * sizeof(Value);
    using Store                  = PackedWord<kStoreBytes>;
    static_assert(
            sizeof(Store) == kStoreBytes && alignof(Store) == kStoreBytes);

    // The caller checked natural value alignment. A prefix of whole elements
    // can therefore reach the first aligned packed store.
    const auto dstAddr = reinterpret_cast<uintptr_t>(run.dst_d);
    size_t head        = ((-dstAddr) & (kStoreBytes - 1)) / sizeof(Value);
    // A shifted packet can lose one group at each edge.
    if (run.nbElts < head || (run.nbElts - head) / Elts < 2) {
        return false;
    }
    size_t groups = (run.nbElts - head) / Elts;
    size_t tail   = (run.nbElts - head) % Elts;
    const auto indexAddr =
            reinterpret_cast<uintptr_t>(run.indices_d + head * sizeof(Index));
    const unsigned skew      = indexAddr % kWordBytes;
    const bool packedAligned = indexAddr % kLoadBytes == 0;

    // A shifted group starting at byte p reads
    // [p - skew, p + kLoadBytes + kWordBytes - skew). Group strides
    // preserve the skew and are at least one word. If the first or last
    // group lacks enough bytes on its outside edge, move that group to
    // the exact scalar path; all remaining groups are then in bounds.
    if (skew != 0) {
        if (head * sizeof(Index) < skew) {
            head += Elts;
            --groups;
        }
        if (tail * sizeof(Index) < kWordBytes - skew) {
            tail += Elts;
            --groups;
        }
    }

    const uint8_t* const indices = run.indices_d + head * sizeof(Index);
    uint8_t* const dst           = run.dst_d + head * sizeof(Value);
    for (size_t group = groupLane<GroupThreads>(); group < groups;
         group += GroupThreads) {
        Index keys[Elts];
        loadIndexGroup(keys, indices + group * kLoadBytes, skew, packedAligned);
        Value values[Elts];
#pragma unroll
        for (size_t j = 0; j < Elts; ++j) {
            values[j] = gather<Value>(run, prefix, keys[j], alignedAlphabet);
        }
        Store packed;
        memcpy(&packed, values, sizeof(packed));
        *reinterpret_cast<Store*>(dst + group * kStoreBytes) = packed;
    }

    // Each edge contains less than two groups, so one thread per element
    // covers both edges in this group.
    const size_t edge = groupLane<GroupThreads>();
    if (edge < head + tail) {
        const size_t i =
                edge < head ? edge : head + groups * Elts + (edge - head);
        decodeElement<Index, Value>(
                run, prefix, i, alignedIndices, alignedAlphabet, true);
    }
    return true;
}

template <int GroupThreads, typename Index, typename Value>
__device__ void decodeGroup(const TokenizeRange& run, const uint8_t* prefix)
{
    const bool alignedIndices = alignedFor<Index>(run.indices_d);
    if constexpr (std::is_void_v<Value>) {
        // Struct elements of other widths have no typed packed path.
        for (size_t i = groupLane<GroupThreads>(); i < run.nbElts;
             i += GroupThreads) {
            const Index index = loadExact<Index>(
                    run.indices_d + i * sizeof(Index), alignedIndices);
            const size_t entry      = dictionaryEntry(index, run.alphabetSize);
            const size_t offset     = entry * run.eltWidth;
            const uint8_t* alphabet = run.alphabet_d;
            if (offset + run.eltWidth <= kWarpDictionaryBytes) {
                alphabet = prefix;
            }
            memcpy(run.dst_d + i * run.eltWidth,
                   alphabet + offset,
                   run.eltWidth);
        }
    } else {
        const bool alignedAlphabet = alignedFor<Value>(run.alphabet_d);
        const bool alignedDst      = alignedFor<Value>(run.dst_d);
        // Four byte outputs form a 32-bit packed store (64-bit indices skip
        // vectorization below). For wider values, step by two when either side
        // would use too many registers.
        constexpr size_t kElts =
                sizeof(Value) == 8 || (sizeof(Value) > 1 && sizeof(Index) >= 4)
                ? 2
                : 4;
        // Avoid a 32-byte index group for the 64-bit-index/byte-output pair.
        if constexpr (kElts * sizeof(Index) <= 16) {
            if (alignedDst
                && tryDecodeVectors<GroupThreads, Index, Value, kElts>(
                        run, prefix, alignedIndices, alignedAlphabet)) {
                return;
            }
        }
        for (size_t i = groupLane<GroupThreads>(); i < run.nbElts;
             i += GroupThreads) {
            decodeElement<Index, Value>(
                    run,
                    prefix,
                    i,
                    alignedIndices,
                    alignedAlphabet,
                    alignedDst);
        }
    }
}

template <int GroupThreads, typename Index>
__device__ void decodeByElementWidth(
        const TokenizeRange& run,
        const uint8_t* prefix)
{
    switch (run.eltWidth) {
        case 1:
            return decodeGroup<GroupThreads, Index, uint8_t>(run, prefix);
        case 2:
            return decodeGroup<GroupThreads, Index, uint16_t>(run, prefix);
        case 4:
            return decodeGroup<GroupThreads, Index, uint32_t>(run, prefix);
        case 8:
            return decodeGroup<GroupThreads, Index, uint64_t>(run, prefix);
        default:
            return decodeGroup<GroupThreads, Index, void>(run, prefix);
    }
}

// Widths are uniform within a run, so every lane in a warp takes the same
// path. Different warps can handle different widths in the same block.
template <int GroupThreads>
__device__ void decodeByIndexWidth(
        const TokenizeRange& run,
        const uint8_t* prefix)
{
    switch (run.indexWidth) {
        case 1:
            return decodeByElementWidth<GroupThreads, uint8_t>(run, prefix);
        case 2:
            return decodeByElementWidth<GroupThreads, uint16_t>(run, prefix);
        case 4:
            return decodeByElementWidth<GroupThreads, uint32_t>(run, prefix);
        case 8:
            return decodeByElementWidth<GroupThreads, uint64_t>(run, prefix);
    }
}

#if OPENZL_TOKENIZE_HAS_SECTOR_STORES

constexpr unsigned kWideStoreBytes = 32;

template <typename Value>
__device__ __forceinline__ void storeTokenizeSector(
        void* dst,
        const Value* values)
{
    ulonglong4_32a pack;
    memcpy(&pack, values, sizeof(pack));
    asm volatile("st.global.v4.b64 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(__cvta_generic_to_global(dst)),
                   "l"(pack.x),
                   "l"(pack.y),
                   "l"(pack.z),
                   "l"(pack.w)
                 : "memory");
}

__device__ __forceinline__ uint4
shiftIndexPacketByOne(uint4 packet, uint32_t next)
{
    return make_uint4(
            __funnelshift_r(packet.x, packet.y, 8),
            __funnelshift_r(packet.y, packet.z, 8),
            __funnelshift_r(packet.z, packet.w, 8),
            __funnelshift_r(packet.w, next, 8));
}

template <unsigned Bytes, unsigned ExtraWords>
__device__ __forceinline__ void
loadWideIndices(uint32_t (&keys)[Bytes / 4], const uint8_t* src, unsigned shift)
{
    static_assert(Bytes == 8 || Bytes == 16);
    static_assert(ExtraWords <= 1 || (ExtraWords == 2 && Bytes == 16));
    using Packet = std::conditional_t<Bytes == 8, uint2, uint4>;
    static_assert(sizeof(Packet) == Bytes && alignof(Packet) == Bytes);
    Packet packet;
    if constexpr (ExtraWords == 2) {
        // Keep one 128-bit load even when the first word is unused.
        asm("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];"
            : "=r"(packet.x), "=r"(packet.y), "=r"(packet.z), "=r"(packet.w)
            : "l"(__cvta_generic_to_global(src))
            : "memory");
    } else {
        packet = *reinterpret_cast<const Packet*>(src);
    }
    memcpy(keys, &packet, Bytes);

    if constexpr (ExtraWords == 2) {
        // The whole-word part of the skew skips keys[0].
        const auto next = *reinterpret_cast<const uint2*>(src + Bytes);
#    pragma unroll
        for (unsigned j = 0; j + 2 < Bytes / 4; ++j) {
            keys[j] = __funnelshift_r(keys[j + 1], keys[j + 2], shift);
        }
        keys[Bytes / 4 - 2] =
                __funnelshift_r(keys[Bytes / 4 - 1], next.x, shift);
        keys[Bytes / 4 - 1] = __funnelshift_r(next.x, next.y, shift);
    } else if constexpr (ExtraWords == 1) {
        const auto next = *reinterpret_cast<const uint32_t*>(src + Bytes);
#    pragma unroll
        for (unsigned j = 0; j < Bytes / 4; ++j) {
            keys[j] = __funnelshift_r(
                    keys[j], j + 1 < Bytes / 4 ? keys[j + 1] : next, shift);
        }
    }
}

template <bool FullByteAlphabet>
__device__ __forceinline__ unsigned byteEntry(uint8_t key, unsigned count)
{
    if constexpr (FullByteAlphabet) {
        return key;
    }
    return key < count ? key : 0;
}

template <bool OneByteSkew, unsigned Words>
__device__ __forceinline__ uint8_t wideIndex(
        const uint32_t (&keys)[Words],
        unsigned w,
        unsigned byte,
        uint32_t next)
{
    if constexpr (OneByteSkew) {
        if (byte == 3) {
            return static_cast<uint8_t>(w + 1 < Words ? keys[w + 1] : next);
        }
        ++byte;
    }
    return static_cast<uint8_t>(keys[w] >> (8 * byte));
}

template <
        bool FullByteAlphabet,
        bool OneByteSkew = false,
        typename Value,
        unsigned Words>
__device__ __forceinline__ void gatherWideIndices(
        const uint32_t (&keys)[Words],
        const Value* table,
        unsigned count,
        Value* dst,
        uint32_t next = 0)
{
    constexpr unsigned kStoreElts = kWideStoreBytes / sizeof(Value);
    static_assert(Words % 2 == 0);
#    pragma unroll
    for (unsigned word = 0; word < Words; word += 2) {
        // Keep eight independent lookups in flight without holding an
        // entire packet's output in registers at once.
        Value values[8];
#    pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            values[j]     = table[byteEntry<FullByteAlphabet>(
                    wideIndex<OneByteSkew>(keys, word, j, next), count)];
            values[j + 4] = table[byteEntry<FullByteAlphabet>(
                    wideIndex<OneByteSkew>(keys, word + 1, j, next), count)];
        }
#    pragma unroll
        for (unsigned j = 0; j < 8; j += kStoreElts) {
            storeTokenizeSector(dst + 4 * word + j, values + j);
        }
    }
}

template <
        int GroupThreads,
        bool FullByteAlphabet,
        typename Value,
        unsigned Bytes,
        unsigned ExtraWords>
__device__ __forceinline__ void decodeWidePackets(
        const uint8_t* src,
        const Value* table,
        Value* dst,
        unsigned entries,
        size_t packets,
        unsigned shift)
{
    for (size_t i = groupLane<GroupThreads>(); i < packets; i += GroupThreads) {
        uint32_t keys[Bytes / 4];
        loadWideIndices<Bytes, ExtraWords>(keys, src + i * Bytes, shift);
        gatherWideIndices<FullByteAlphabet>(
                keys, table, entries, dst + i * Bytes);
    }
}

template <
        int GroupThreads,
        bool FullByteAlphabet,
        typename Value,
        unsigned Bytes>
__device__ __forceinline__ void decodeWidePacketsForSkew(
        const uint8_t* src,
        const Value* table,
        Value* dst,
        unsigned entries,
        size_t packets,
        unsigned skew)
{
    // All lanes in the run have the same skew. Choose the load sequence
    // once per run, outside the packet loop.
    if (skew == 0) {
        return decodeWidePackets<
                GroupThreads,
                FullByteAlphabet,
                Value,
                Bytes,
                0>(src, table, dst, entries, packets, 0);
    }
    if constexpr (kWideStoreBytes / sizeof(Value) > 4) {
        // With 4-byte values a 32-byte store can require up to seven
        // bytes from the next input packet.
        constexpr unsigned kWordBytes = sizeof(uint32_t);
        if (skew >= kWordBytes) {
            return decodeWidePackets<
                    GroupThreads,
                    FullByteAlphabet,
                    Value,
                    Bytes,
                    2>(
                    src, table, dst, entries, packets, (skew - kWordBytes) * 8);
        }
    }
    decodeWidePackets<GroupThreads, FullByteAlphabet, Value, Bytes, 1>(
            src, table, dst, entries, packets, skew * 8);
}

template <bool FullByteAlphabet, typename Value, unsigned Bytes>
__device__ __forceinline__ void decodeInteriorSkew(
        const uint8_t* alignedIndices,
        const Value* table,
        Value* dst,
        unsigned entries,
        size_t packets)
{
    // Full block iterations. Pick byte positions directly from the aligned
    // packet instead of assembling shifted words before the gathers.
    for (size_t i = threadIdx.x; i < packets; i += kThreads) {
        uint32_t keys[Bytes / 4];
        const auto* src = alignedIndices + i * Bytes;
        loadWideIndices<Bytes, 0>(keys, src, 0);
        gatherWideIndices<FullByteAlphabet, true>(
                keys, table, entries, dst + i * Bytes, src[Bytes]);
    }
}

template <int GroupThreads, bool FullByteAlphabet = false, typename Value>
__device__ __forceinline__ void decodeWideGroup(
        const TokenizeRange& run,
        const Value* table)
{
    constexpr unsigned kIndexBytes = sizeof(Value) == 4 ? 16 : 8;
    constexpr unsigned kStoreElts  = kWideStoreBytes / sizeof(Value);
    const auto srcAddr             = reinterpret_cast<uintptr_t>(run.indices_d);
    const auto dstAddr             = reinterpret_cast<uintptr_t>(run.dst_d);
    if constexpr (GroupThreads == kThreads) {
        if (run.interior && srcAddr % kIndexBytes == 1
            && dstAddr % kWideStoreBytes == 0
            && run.nbElts % (kThreads * kIndexBytes) == 0) {
            // Borrow aligned words only within the original run. The first
            // and last tiles retain the fully bounded head and tail path.
            return decodeInteriorSkew<FullByteAlphabet, Value, kIndexBytes>(
                    run.indices_d - 1,
                    table,
                    reinterpret_cast<Value*>(run.dst_d),
                    static_cast<unsigned>(run.alphabetSize),
                    run.nbElts / kIndexBytes);
        }
    }
    const unsigned alignedHead = -srcAddr & (kIndexBytes - 1);
    // Start at the first aligned index packet inside the run, then skip
    // any bytes needed to align the output too. The shift is at most seven.
    const unsigned skew =
            -(dstAddr / sizeof(Value) + alignedHead) & (kStoreElts - 1);
    const size_t count     = run.nbElts;
    const unsigned entries = static_cast<unsigned>(run.alphabetSize);
    const size_t head      = min(count, size_t{ alignedHead } + skew);
    const size_t body      = count - head;
    size_t packets         = body / kIndexBytes;
    // Shifted loads read up to one word past the last index they use.
    // Leave that extra space inside the run or handle the packet scalarly.
    if (packets != 0 && skew != 0 && body % kIndexBytes < 4 - (skew % 4)) {
        --packets;
    }
    const size_t tail = head + packets * kIndexBytes;
    auto* const dst   = reinterpret_cast<Value*>(run.dst_d);
    if (packets != 0) {
        decodeWidePacketsForSkew<
                GroupThreads,
                FullByteAlphabet,
                Value,
                kIndexBytes>(
                run.indices_d + alignedHead,
                table,
                dst + head,
                entries,
                packets,
                skew);
    }
    for (size_t j = groupLane<GroupThreads>(); j < head + (count - tail);
         j += GroupThreads) {
        const size_t i = j < head ? j : tail + (j - head);
        dst[i] = table[byteEntry<FullByteAlphabet>(run.indices_d[i], entries)];
    }
}

template <int GroupThreads>
__device__ void decodeAlignedFixed2(const TokenizeRange& run)
{
    // One index packet produces one complete output sector. For aligned
    // inputs the small alphabet can use cached global loads with no barrier.
    constexpr size_t kElts = 16;
    const unsigned lane    = groupLane<GroupThreads>();
    const auto* alphabet   = reinterpret_cast<const uint16_t*>(run.alphabet_d);
    const auto* packets    = reinterpret_cast<const uint4*>(run.indices_d);
    auto* output           = reinterpret_cast<uint16_t*>(run.dst_d);
    const size_t groups    = run.nbElts / kElts;
    for (size_t g = lane; g < groups; g += GroupThreads) {
        const uint4 packet = packets[g];
        uint8_t keys[kElts];
        memcpy(keys, &packet, sizeof(packet));
        uint16_t values[kElts];
#    pragma unroll
        for (size_t j = 0; j < kElts; ++j) {
            values[j] = alphabet[dictionaryEntry(keys[j], run.alphabetSize)];
        }
        storeTokenizeSector(output + kElts * g, values);
    }
    for (size_t i = kElts * groups + lane; i < run.nbElts; i += GroupThreads) {
        output[i] =
                alphabet[dictionaryEntry(run.indices_d[i], run.alphabetSize)];
    }
}

#endif // OPENZL_TOKENIZE_HAS_SECTOR_STORES

struct alignas(16) WarpDictionary {
    uint8_t bytes[kWarpDictionaryBytes];
};

template <int GroupThreads, typename Value>
__device__ __forceinline__ void
stageDictionaryEntries(const uint8_t* src, uint8_t* prefix, size_t bytes)
{
    auto* dst          = reinterpret_cast<Value*>(prefix);
    const bool aligned = alignedFor<Value>(src);
    for (size_t i = groupLane<GroupThreads>(); i < bytes / sizeof(Value);
         i += GroupThreads) {
        dst[i] = loadExact<Value>(src + i * sizeof(Value), aligned);
    }
}

// A group can reuse its dictionary storage for later work. Order the
// preceding reads before writing it again.
template <int GroupThreads>
__device__ void
stageDictionaryPrefix(const TokenizeRange& run, uint8_t* prefix, size_t bytes)
{
    if (bytes == 0) {
        return;
    }
    syncGroup<GroupThreads>();
    size_t copied = 0;
    if (alignedFor<uint4>(run.alphabet_d)) {
        const size_t words = bytes / sizeof(uint4);
        auto* dst          = reinterpret_cast<uint4*>(prefix);
        const auto* src    = reinterpret_cast<const uint4*>(run.alphabet_d);
        for (size_t i = groupLane<GroupThreads>(); i < words;
             i += GroupThreads) {
            dst[i] = src[i];
        }
        copied = words * sizeof(uint4);
    } else if (run.eltWidth == sizeof(uint32_t)) {
        // Even when global input is unaligned, store whole entries to shared
        // memory. loadExact keeps the reads inside the dictionary.
        stageDictionaryEntries<GroupThreads, uint32_t>(
                run.alphabet_d, prefix, bytes);
        copied = bytes;
    } else if (run.eltWidth == sizeof(uint64_t)) {
        stageDictionaryEntries<GroupThreads, uint64_t>(
                run.alphabet_d, prefix, bytes);
        copied = bytes;
    }
    for (size_t i = copied + groupLane<GroupThreads>(); i < bytes;
         i += GroupThreads) {
        prefix[i] = run.alphabet_d[i];
    }
    syncGroup<GroupThreads>();
}

template <typename Value>
__device__ __forceinline__ void directWideDictionary(const TokenizeRange& run)
{
    // For a large alphabet, most lookups miss the shared prefix. Keep
    // coalesced index reads and stores, and issue several independent
    // global lookups before consuming their results.
    constexpr size_t kUnroll = 8;
    const auto* index        = reinterpret_cast<const uint16_t*>(run.indices_d);
    const auto* alphabet     = reinterpret_cast<const Value*>(run.alphabet_d);
    auto* output             = reinterpret_cast<Value*>(run.dst_d);
    size_t i                 = threadIdx.x;
    for (; i + (kUnroll - 1) * size_t{ kThreads } < run.nbElts;
         i += kUnroll * size_t{ kThreads }) {
        uint16_t keys[kUnroll];
#pragma unroll
        for (size_t j = 0; j < kUnroll; ++j) {
            keys[j] = index[i + j * size_t{ kThreads }];
        }
        Value values[kUnroll];
#pragma unroll
        for (size_t j = 0; j < kUnroll; ++j) {
            const size_t key = dictionaryEntry(keys[j], run.alphabetSize);
            values[j]        = alphabet[key];
        }
#pragma unroll
        for (size_t j = 0; j < kUnroll; ++j) {
            output[i + j * size_t{ kThreads }] = values[j];
        }
    }
    for (; i < run.nbElts; i += kThreads) {
        output[i] = alphabet[dictionaryEntry(index[i], run.alphabetSize)];
    }
}

__device__ void directOffsetWideU64(const TokenizeRange& run)
{
    // Keep the wide gather direct even at offset addresses. Aligned
    // containing words are safe to read only for interior entries.
    constexpr size_t kWidth = sizeof(uint64_t);
    const unsigned skew = reinterpret_cast<uintptr_t>(run.alphabet_d) % kWidth;
    const bool alignedIndices = alignedFor<uint16_t>(run.indices_d);
    auto* dst                 = reinterpret_cast<uint64_t*>(run.dst_d);
    const auto loadValue      = [&](uint16_t key) {
        const size_t entry = dictionaryEntry(key, run.alphabetSize);
        const auto* src    = run.alphabet_d + kWidth * entry;
        if (skew != 0 && entry != 0 && entry + 1 < run.alphabetSize) {
            const auto* words = reinterpret_cast<const uint64_t*>(src - skew);
            const unsigned shift = 8 * skew;
            return (words[0] >> shift) | (words[1] << (64 - shift));
        }
        return loadExact<uint64_t>(src, skew == 0);
    };

    // Offset lookups read up to two words, so keep fewer in flight than
    // the aligned gather to limit register pressure.
    constexpr size_t kUnroll = 4;
    size_t i                 = threadIdx.x;
    for (; i + (kUnroll - 1) * kThreads < run.nbElts; i += kUnroll * kThreads) {
        uint16_t keys[kUnroll];
#pragma unroll
        for (size_t j = 0; j < kUnroll; ++j) {
            keys[j] = loadExact<uint16_t>(
                    run.indices_d + sizeof(uint16_t) * (i + j * kThreads),
                    alignedIndices);
        }
        uint64_t values[kUnroll];
#pragma unroll
        for (size_t j = 0; j < kUnroll; ++j) {
            values[j] = loadValue(keys[j]);
        }
#pragma unroll
        for (size_t j = 0; j < kUnroll; ++j) {
            dst[i + j * kThreads] = values[j];
        }
    }
    for (; i < run.nbElts; i += kThreads) {
        dst[i] = loadValue(
                loadExact<uint16_t>(
                        run.indices_d + sizeof(uint16_t) * i, alignedIndices));
    }
}

template <int GroupThreads>
__device__ void decodePackedFixed3(const TokenizeRange& run, uint8_t* prefix)
{
    auto* table         = reinterpret_cast<uint32_t*>(prefix);
    const unsigned lane = groupLane<GroupThreads>();
    // Pad each staged entry to a word, then pack four decoded records into
    // three aligned output words. The wire dictionary stays tightly packed.
    syncGroup<GroupThreads>();
    for (size_t j = lane; j < run.alphabetSize; j += GroupThreads) {
        const auto* p = run.alphabet_d + 3 * j;
        table[j] = p[0] | (uint32_t{ p[1] } << 8) | (uint32_t{ p[2] } << 16);
    }
    syncGroup<GroupThreads>();
    const bool aligned  = alignedFor<uint32_t>(run.indices_d);
    const size_t groups = run.nbElts / 4;
    auto* out           = reinterpret_cast<uint32_t*>(run.dst_d);
    for (size_t g = lane; g < groups; g += GroupThreads) {
        const uint32_t keys =
                loadExact<uint32_t>(run.indices_d + 4 * g, aligned);
        const uint32_t a =
                table[dictionaryEntry(uint8_t(keys), run.alphabetSize)];
        const uint32_t b =
                table[dictionaryEntry(uint8_t(keys >> 8), run.alphabetSize)];
        const uint32_t c =
                table[dictionaryEntry(uint8_t(keys >> 16), run.alphabetSize)];
        const uint32_t d =
                table[dictionaryEntry(uint8_t(keys >> 24), run.alphabetSize)];
        out[3 * g]     = a | (b << 24);
        out[3 * g + 1] = (b >> 8) | (c << 16);
        out[3 * g + 2] = (c >> 16) | (d << 8);
    }
    for (size_t i = 4 * groups + lane; i < run.nbElts; i += GroupThreads) {
        const uint32_t v =
                table[dictionaryEntry(run.indices_d[i], run.alphabetSize)];
        run.dst_d[3 * i]     = uint8_t(v);
        run.dst_d[3 * i + 1] = uint8_t(v >> 8);
        run.dst_d[3 * i + 2] = uint8_t(v >> 16);
    }
}

template <int GroupThreads, typename Index>
__device__ void decodeCachedU64(const TokenizeRange& run, const uint64_t* table)
{
    // Independent, lane-contiguous stripes cover the shared-load latency
    // without having each lane store to a separate partially filled sector.
    constexpr size_t kSteps = 8;
    const auto* indices     = reinterpret_cast<const Index*>(run.indices_d);
    auto* output            = reinterpret_cast<uint64_t*>(run.dst_d);
    size_t i                = groupLane<GroupThreads>();
    for (; i + (kSteps - 1) * size_t{ GroupThreads } < run.nbElts;
         i += kSteps * size_t{ GroupThreads }) {
        Index keys[kSteps];
#pragma unroll
        for (size_t j = 0; j < kSteps; ++j) {
            keys[j] = indices[i + j * size_t{ GroupThreads }];
        }
        uint64_t values[kSteps];
#pragma unroll
        for (size_t j = 0; j < kSteps; ++j) {
            values[j] = table[keys[j] < 256 ? keys[j] : 0];
        }
#pragma unroll
        for (size_t j = 0; j < kSteps; ++j) {
            output[i + j * size_t{ GroupThreads }] = values[j];
        }
    }
    for (; i < run.nbElts; i += GroupThreads) {
        const Index key = indices[i];
        output[i]       = table[key < 256 ? key : 0];
    }
}

#if OPENZL_TOKENIZE_HAS_SECTOR_STORES
// Conserve index-load transactions even when the stored stream starts one
// byte late. Interior tiles have enough original-run data at both ends
// for every lane to lend its first aligned word to the preceding lane.
template <
        typename Value,
        typename Index,
        int GroupThreads = kThreads,
        typename Lookup>
__device__ void decodeSectorPackets(const TokenizeRange& run, Lookup lookup)
{
    constexpr size_t kIndexBytes = 16;
    constexpr size_t kElts       = kIndexBytes / sizeof(Index);
    constexpr size_t kSectorElts = sizeof(ulonglong4_32a) / sizeof(Value);
    static_assert(kElts % kSectorElts == 0);
    const auto indexAddr     = reinterpret_cast<uintptr_t>(run.indices_d);
    const unsigned skew      = indexAddr % sizeof(uint32_t);
    const bool packedAligned = indexAddr % kIndexBytes == 0;
    const bool oneByteSkew   = indexAddr % kIndexBytes == 1;
    const size_t lane =
            GroupThreads == kThreads ? threadIdx.x : groupLane<GroupThreads>();
    const bool shareLookahead = GroupThreads == kThreads && oneByteSkew
            && run.interior && run.nbElts % (kElts * kThreads) == 0;
    const size_t groups = run.nbElts / kElts;
    const size_t begin  = skew != 0 && !shareLookahead ? 1 : 0;
    const size_t end    = groups == 0 ? 0
                                      : groups
                    - (!shareLookahead && skew != 0
                       && (run.nbElts % kElts) * sizeof(Index) < 4 - skew);
    auto* out           = reinterpret_cast<Value*>(run.dst_d);
    for (size_t g = begin + lane; g < end; g += GroupThreads) {
        const auto* p = run.indices_d + kIndexBytes * g;
        Index keys[kElts];
        if (shareLookahead) {
            const uint4 packet = *reinterpret_cast<const uint4*>(p - 1);
            uint32_t next      = __shfl_down_sync(0xffffffff, packet.x, 1);
            if (threadIdx.x % kWarpThreads == kWarpThreads - 1) {
                next = *reinterpret_cast<const uint32_t*>(p - 1 + kIndexBytes);
            }
            const uint4 shifted = shiftIndexPacketByOne(packet, next);
            memcpy(keys, &shifted, sizeof(keys));
        } else if (oneByteSkew) {
            uint32_t words[4];
            loadWideIndices<16, 1>(words, p - 1, 8);
            memcpy(keys, words, sizeof(keys));
        } else {
            loadIndexGroup(keys, p, skew, packedAligned);
        }
        Value values[kElts];
#    pragma unroll
        for (unsigned j = 0; j < kElts; ++j) {
            values[j] = lookup(keys[j]);
        }
#    pragma unroll
        for (unsigned j = 0; j < kElts; j += kSectorElts) {
            storeTokenizeSector(
                    run.dst_d + (g * kElts + j) * sizeof(Value), values + j);
        }
    }
    const size_t head  = end > begin ? begin * kElts : 0;
    const size_t tail  = end > begin ? end * kElts : 0;
    const bool aligned = alignedFor<Index>(run.indices_d);
    for (size_t j = lane; j < head + run.nbElts - tail; j += GroupThreads) {
        const size_t i = j < head ? j : tail + j - head;
        out[i]         = lookup(
                loadExact<Index>(run.indices_d + sizeof(Index) * i, aligned));
    }
}

template <bool Aligned>
__device__ __forceinline__ uint32_t
loadWideEntry(const TokenizeRange& run, size_t entry, unsigned skew)
{
    const auto* src = run.alphabet_d + sizeof(uint32_t) * entry;
    if constexpr (Aligned) {
        return __ldg(reinterpret_cast<const uint32_t*>(src));
    } else {
        // Aligned containing words are in bounds except at the two ends.
        if (entry == 0 || entry + 1 == run.alphabetSize) {
            return loadExact<uint32_t>(src, false);
        }
        const auto* words = reinterpret_cast<const uint32_t*>(src - skew);
        return __funnelshift_r(__ldg(words), __ldg(words + 1), 8 * skew);
    }
}

__device__ bool tryDecodeSectorTile(const TokenizeRange& run, uint8_t* prefix)
{
    if (!alignedFor<ulonglong4_32a>(run.dst_d)) {
        return false;
    }
    if (run.eltWidth == 8 && run.indexWidth == 2 && run.alphabetSize == 256
        && !alignedFor<uint16_t>(run.indices_d)) {
        stageDictionaryPrefix<kThreads>(run, prefix, 256 * sizeof(uint64_t));
        const auto* table = reinterpret_cast<const uint64_t*>(prefix);
        decodeSectorPackets<uint64_t, uint16_t>(run, [&](uint16_t key) {
            return table[dictionaryEntry(key, run.alphabetSize)];
        });
        return true;
    }
    if (run.eltWidth == 2 && run.indexWidth == 1 && run.alphabetSize <= 256) {
        if (run.nbElts >= 8192) {
            // Expand all byte codes once on a long tile so the gather does
            // not test code bounds for every record.
            auto* table        = reinterpret_cast<uint16_t*>(prefix);
            const bool aligned = alignedFor<uint16_t>(run.alphabet_d);
            __syncthreads();
            for (unsigned j = threadIdx.x; j < 256; j += kThreads) {
                const auto entry = dictionaryEntry(j, run.alphabetSize);
                table[j]         = loadExact<uint16_t>(
                        run.alphabet_d + sizeof(uint16_t) * entry, aligned);
            }
            __syncthreads();
            decodeSectorPackets<uint16_t, uint8_t>(
                    run, [&](uint8_t key) { return table[key]; });
        } else if (
                alignedFor<uint16_t>(run.alphabet_d)
                && alignedFor<uint4>(run.indices_d)) {
            decodeAlignedFixed2<kThreads>(run);
        } else {
            stageDictionaryPrefix<kThreads>(
                    run, prefix, run.alphabetSize * sizeof(uint16_t));
            const auto* table = reinterpret_cast<const uint16_t*>(prefix);
            decodeSectorPackets<uint16_t, uint8_t>(run, [&](uint8_t key) {
                return table[dictionaryEntry(key, run.alphabetSize)];
            });
        }
        return true;
    }
    if (isWideDictionaryGather<uint32_t>(
                run.eltWidth, run.indexWidth, run.alphabetSize)) {
        const unsigned skew =
                reinterpret_cast<uintptr_t>(run.alphabet_d) % sizeof(uint32_t);
        if (skew == 0 && !alignedFor<uint16_t>(run.indices_d)) {
            decodeSectorPackets<uint32_t, uint16_t>(run, [&](uint16_t key) {
                return loadWideEntry<true>(
                        run, dictionaryEntry(key, run.alphabetSize), 0);
            });
            return true;
        }
        if (skew != 0) {
            decodeSectorPackets<uint32_t, uint16_t>(run, [&](uint16_t key) {
                return loadWideEntry<false>(
                        run, dictionaryEntry(key, run.alphabetSize), skew);
            });
            return true;
        }
    }
    return false;
}

__device__ void decodeFixed3Sectors(const TokenizeRange& run, uint8_t* prefix)
{
    auto* table         = reinterpret_cast<uint32_t*>(prefix);
    const unsigned lane = groupLane<kWarpThreads>();
    __syncwarp();
    for (unsigned j = lane; j < run.alphabetSize; j += kWarpThreads) {
        const auto* p = run.alphabet_d + 3 * j;
        table[j] = p[0] | (uint32_t{ p[1] } << 8) | (uint32_t{ p[2] } << 16);
    }
    __syncwarp();

    const auto bytes = 3 * static_cast<unsigned>(run.nbElts);
    const auto head =
            static_cast<unsigned>(-reinterpret_cast<uintptr_t>(run.dst_d) & 31);
    // Leave one full sector for exact loads at the end. This makes all
    // lookahead words of the packed body valid, even for a three-byte record.
    const unsigned sectors = (bytes - head) / 32 - 1;
    const unsigned tail    = head + 32 * sectors;
    for (unsigned g = lane; g < sectors; g += kWarpThreads) {
        const unsigned byte   = head + 32 * g;
        const unsigned record = byte / 3;
        const unsigned shift  = 8 * (byte % 3);
        const unsigned skew =
                reinterpret_cast<uintptr_t>(run.indices_d + record) % 4;
        uint32_t words[9];
#    pragma unroll
        for (unsigned j = 0; j < 3; ++j) {
            const auto* p = run.indices_d + record + 4 * j;
            uint32_t keys;
            if (skew == 0) {
                keys = *reinterpret_cast<const uint32_t*>(p);
            } else if (record >= skew) {
                const auto* aligned =
                        reinterpret_cast<const uint32_t*>(p - skew);
                keys = __funnelshift_r(aligned[0], aligned[1], 8 * skew);
            } else {
                keys = loadExact<uint32_t>(p, false);
            }
            const uint32_t a =
                    table[dictionaryEntry(uint8_t(keys), run.alphabetSize)];
            const uint32_t b = table[dictionaryEntry(
                    uint8_t(keys >> 8), run.alphabetSize)];
            const uint32_t c = table[dictionaryEntry(
                    uint8_t(keys >> 16), run.alphabetSize)];
            const uint32_t d = table[dictionaryEntry(
                    uint8_t(keys >> 24), run.alphabetSize)];
            // Concatenate the low three bytes of each dictionary word.
            words[3 * j]     = __byte_perm(a, b, 0x4210);
            words[3 * j + 1] = __byte_perm(b, c, 0x5421);
            words[3 * j + 2] = __byte_perm(c, d, 0x6542);
        }
        uint32_t sector[8];
#    pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            sector[j] = __funnelshift_r(words[j], words[j + 1], shift);
        }
        storeTokenizeSector(run.dst_d + byte, sector);
    }
    for (unsigned j = lane; j < head + bytes - tail; j += kWarpThreads) {
        const unsigned byte  = j < head ? j : tail + j - head;
        const auto key       = run.indices_d[byte / 3];
        const uint32_t value = table[dictionaryEntry(key, run.alphabetSize)];
        run.dst_d[byte]      = uint8_t(value >> (8 * (byte % 3)));
    }
}

// Unlike the tiled loader, this must not borrow bytes outside the run.
__device__ __forceinline__ uint4 loadCompactFixed2Keys(
        const uint8_t* p,
        unsigned skew,
        unsigned lane,
        unsigned mask)
{
    if (skew == 0) {
        return *reinterpret_cast<const uint4*>(p);
    }
    if (skew != 1) {
        return loadExact<uint4>(p, false);
    }

    uint4 packet;
    if (lane == 0) {
        // Form the first word without reading the byte before the run.
        const uint32_t first = (uint32_t{ p[0] } << 8)
                | (uint32_t{ p[1] } << 16) | (uint32_t{ p[2] } << 24);
        const auto* rest = reinterpret_cast<const uint32_t*>(p + 3);
        packet           = make_uint4(first, rest[0], rest[1], rest[2]);
    } else {
        packet = *reinterpret_cast<const uint4*>(p - 1);
    }
    uint32_t next = __shfl_down_sync(mask, packet.x, 1, kCompactLanes);
    if (lane == kCompactLanes - 1) {
        next = p[15];
    }
    return shiftIndexPacketByOne(packet, next);
}

// A warp handles four independent 128-record runs in eight-lane groups.
// Each lane writes one complete 32-byte output sector.
__device__ void decodeCompactFixed2(const TokenizeRange& run, uint32_t* table)
{
    const unsigned warpLane = groupLane<kWarpThreads>();
    const unsigned lane     = warpLane % kCompactLanes;
    const unsigned mask     = 0xffu << (warpLane - lane);
    const bool aligned      = alignedFor<uint16_t>(run.alphabet_d);
    const auto entries      = static_cast<unsigned>(run.alphabetSize);
    if (aligned) {
        __syncwarp(mask);
        for (unsigned j = lane; j < entries; j += kCompactLanes) {
            table[j] = reinterpret_cast<const uint16_t*>(run.alphabet_d)[j];
        }
        __syncwarp(mask);
    }

    const unsigned skew = reinterpret_cast<uintptr_t>(run.indices_d) % 16;
    const uint4 packet =
            loadCompactFixed2Keys(run.indices_d + 16 * lane, skew, lane, mask);
    uint8_t keys[16];
    memcpy(keys, &packet, sizeof(keys));
    uint16_t values[16];
#    pragma unroll
    for (unsigned j = 0; j < 16; ++j) {
        const unsigned entry = keys[j] < entries ? keys[j] : 0;
        values[j]            = aligned
                           ? static_cast<uint16_t>(table[entry])
                           : loadExact<uint16_t>(run.alphabet_d + 2 * entry, false);
    }
    storeTokenizeSector(run.dst_d + 32 * lane, values);
}
#endif

template <int GroupThreads>
__device__ __forceinline__ bool tryDecodeCachedU64(
        const TokenizeRange& run,
        uint8_t* prefix)
{
    if constexpr (GroupThreads == kThreads) {
        if (run.eltWidth == 8 && run.indexWidth == 2 && run.alphabetSize == 256
            && alignedFor<uint16_t>(run.indices_d)
            && alignedFor<uint64_t>(run.dst_d)) {
            // Keep the copy size constant for the aligned tiled fast path.
            stageDictionaryPrefix<GroupThreads>(
                    run, prefix, 256 * sizeof(uint64_t));
            decodeCachedU64<GroupThreads, uint16_t>(
                    run, reinterpret_cast<const uint64_t*>(prefix));
            return true;
        }
    } else if (
            run.eltWidth == 8 && run.alphabetSize == 256
            && alignedFor<uint64_t>(run.alphabet_d)
            && alignedFor<uint64_t>(run.dst_d)) {
        const auto* table = reinterpret_cast<const uint64_t*>(prefix);
        if (run.indexWidth == 2 && alignedFor<uint16_t>(run.indices_d)) {
            decodeCachedU64<GroupThreads, uint16_t>(run, table);
            return true;
        }
        if (run.indexWidth == 4 && alignedFor<uint32_t>(run.indices_d)) {
            decodeCachedU64<GroupThreads, uint32_t>(run, table);
            return true;
        }
    }
    return false;
}

#if OPENZL_TOKENIZE_HAS_SECTOR_STORES
template <int GroupThreads, typename Value>
__device__ __forceinline__ void decodeCachedByteIndices(
        const TokenizeRange& run,
        const uint8_t* prefix,
        size_t cachedEntries)
{
    const auto* table = reinterpret_cast<const Value*>(prefix);
    if constexpr (GroupThreads == kThreads) {
        if (cachedEntries == 256) {
            return decodeWideGroup<GroupThreads, true>(run, table);
        }
    }
    decodeWideGroup<GroupThreads>(run, table);
}
#endif

template <int GroupThreads, bool SectorStores>
__device__ void decodeRange(const TokenizeRange& run, uint8_t* prefix)
{
#if OPENZL_TOKENIZE_HAS_SECTOR_STORES
    if constexpr (SectorStores && GroupThreads == kWarpThreads) {
        if (run.eltWidth == 3 && run.indexWidth == 1 && run.alphabetSize <= 256
            && run.nbElts >= 32) {
            return decodeFixed3Sectors(run, prefix);
        }
    }
#endif
    if (run.eltWidth == 3 && run.indexWidth == 1 && run.alphabetSize <= 256
        && alignedFor<uint32_t>(run.dst_d)) {
        return decodePackedFixed3<GroupThreads>(run, prefix);
    }
    if constexpr (GroupThreads == kThreads) {
        if (isWideDictionaryGather<uint64_t>(
                    run.eltWidth, run.indexWidth, run.alphabetSize)
            && alignedFor<uint64_t>(run.dst_d)) {
            if (alignedFor<uint16_t>(run.indices_d)
                && alignedFor<uint64_t>(run.alphabet_d)) {
                return directWideDictionary<uint64_t>(run);
            }
            return directOffsetWideU64(run);
        }
#if OPENZL_TOKENIZE_HAS_SECTOR_STORES
        if constexpr (SectorStores) {
            if (tryDecodeSectorTile(run, prefix)) {
                return;
            }
        }
#endif
        if (isWideDictionaryGather<uint32_t>(
                    run.eltWidth, run.indexWidth, run.alphabetSize)
            && alignedFor<uint16_t>(run.indices_d)
            && alignedFor<uint32_t>(run.alphabet_d)
            && alignedFor<uint32_t>(run.dst_d)) {
            return directWideDictionary<uint32_t>(run);
        }
        if (tryDecodeCachedU64<GroupThreads>(run, prefix)) {
            return;
        }
    }
    const size_t cachedEntries =
            min(run.alphabetSize, kWarpDictionaryBytes / run.eltWidth);
    stageDictionaryPrefix<GroupThreads>(
            run, prefix, cachedEntries * run.eltWidth);
    if constexpr (GroupThreads == kWarpThreads) {
        if (tryDecodeCachedU64<GroupThreads>(run, prefix)) {
            return;
        }
    }
#if OPENZL_TOKENIZE_HAS_SECTOR_STORES
    if constexpr (SectorStores) {
        if (run.indexWidth == 1 && cachedEntries == run.alphabetSize) {
            if (run.eltWidth == 4 && alignedFor<uint32_t>(run.dst_d)) {
                return decodeCachedByteIndices<GroupThreads, uint32_t>(
                        run, prefix, cachedEntries);
            }
            if (run.eltWidth == 8 && alignedFor<uint64_t>(run.dst_d)) {
                return decodeCachedByteIndices<GroupThreads, uint64_t>(
                        run, prefix, cachedEntries);
            }
        }
    }
#endif
    decodeByIndexWidth<GroupThreads>(run, prefix);
}

template <bool SectorStores, TokenizeShortPath Path>
__global__ __launch_bounds__(kThreads, kMinBlocksPerSM) void decodeTokenizeRuns(
        const TokenizeRange* runs,
        uint32_t numRuns)
{
    const unsigned warp = threadIdx.x / kWarpThreads;
    __shared__ WarpDictionary dictionaries[kWarpsPerBlock];
#if OPENZL_TOKENIZE_HAS_SECTOR_STORES
    if constexpr (SectorStores && Path == TokenizeShortPath::compactFixed2) {
        constexpr unsigned groups              = kThreads / kCompactLanes;
        constexpr unsigned kCompactRunsPerWarp = kWarpThreads / kCompactLanes;
        __shared__ uint32_t smallTables[groups][32];
        const unsigned subgroup = threadIdx.x / kCompactLanes;
        for (size_t begin =
                     size_t{ blockIdx.x } * groups + kCompactRunsPerWarp * warp;
             begin < numRuns;
             begin += size_t{ gridDim.x } * groups) {
            const size_t at         = begin + subgroup % kCompactRunsPerWarp;
            const TokenizeRange run = at < numRuns ? runs[at] : TokenizeRange{};
            const bool eligible     = at >= numRuns
                    || (isCompactFixed2Run(
                                run.nbElts,
                                run.eltWidth,
                                run.indexWidth,
                                run.alphabetSize)
                        && alignedFor<ulonglong4_32a>(run.dst_d));
            if (__all_sync(0xffffffff, eligible)) {
                if (at < numRuns) {
                    decodeCompactFixed2(run, smallTables[subgroup]);
                }
            } else {
                // A caller may place any output on an unaligned address.
                // Fall back to the ordinary warp decoder for the group.
                for (size_t i = begin;
                     i < begin + kCompactRunsPerWarp && i < numRuns;
                     ++i) {
                    const auto ordinary = runs[i];
                    if (ordinary.nbElts) {
                        decodeRange<kWarpThreads, SectorStores>(
                                ordinary, dictionaries[warp].bytes);
                    }
                }
            }
        }
    } else
#endif
    {
        // One warp owns each run, independent of its length. Striding over
        // runs keeps the grid bounded while allowing arbitrary batch sizes.
        for (size_t i = size_t{ blockIdx.x } * kWarpsPerBlock + warp;
             i < numRuns;
             i += size_t{ gridDim.x } * kWarpsPerBlock) {
            const TokenizeRange run = runs[i];
            if (run.nbElts == 0) {
                continue;
            }
#if OPENZL_TOKENIZE_HAS_SECTOR_STORES
            if constexpr (
                    SectorStores && Path == TokenizeShortPath::sectorFixed2) {
                if (isFixed2SectorRun(
                            run.nbElts,
                            run.eltWidth,
                            run.indexWidth,
                            run.alphabetSize)
                    && alignedFor<ulonglong4_32a>(run.dst_d)) {
                    if (alignedFor<uint16_t>(run.alphabet_d)
                        && alignedFor<uint4>(run.indices_d)) {
                        decodeAlignedFixed2<kWarpThreads>(run);
                    } else {
                        auto* prefix = dictionaries[warp].bytes;
                        stageDictionaryPrefix<kWarpThreads>(
                                run,
                                prefix,
                                run.alphabetSize * sizeof(uint16_t));
                        const auto* table =
                                reinterpret_cast<const uint16_t*>(prefix);
                        decodeSectorPackets<uint16_t, uint8_t, kWarpThreads>(
                                run, [&](uint8_t key) {
                                    return table[dictionaryEntry(
                                            key, run.alphabetSize)];
                                });
                    }
                    continue;
                }
            }
#endif
            decodeRange<kWarpThreads, SectorStores>(
                    run, dictionaries[warp].bytes);
        }
    }
}

template <bool SectorStores>
auto tokenizeShortKernel(TokenizeShortPath path)
{
    if constexpr (SectorStores) {
        if (path == TokenizeShortPath::compactFixed2) {
            return decodeTokenizeRuns<true, TokenizeShortPath::compactFixed2>;
        }
        if (path == TokenizeShortPath::sectorFixed2) {
            return decodeTokenizeRuns<true, TokenizeShortPath::sectorFixed2>;
        }
    }
    return decodeTokenizeRuns<SectorStores, TokenizeShortPath::generic>;
}

// Skip dictionary staging when a byte-indexed range fits in one block step.
// Use one packed load and one packed store per lane for aligned values up to
// 4 bytes wide, and scalar gathers for 8-byte values or misaligned packets.
template <typename Value>
__device__ void decodeTinyByteKeys(const TokenizeRange& run)
{
    constexpr size_t kElts = 4;
    const auto* alphabet   = reinterpret_cast<const Value*>(run.alphabet_d);
    auto* out              = reinterpret_cast<Value*>(run.dst_d);
    size_t head            = 0;
    if constexpr (sizeof(Value) <= 4) {
        using Pack = PackedWord<kElts * sizeof(Value)>;
        if (alignedFor<uint32_t>(run.indices_d) && alignedFor<Pack>(out)) {
            const auto* indices =
                    reinterpret_cast<const uint32_t*>(run.indices_d);
            auto* packets       = reinterpret_cast<Pack*>(out);
            const size_t groups = run.nbElts / kElts;
            const size_t g      = threadIdx.x;
            if (g < groups) {
                const uint32_t keys = indices[g];
                Value values[kElts];
#pragma unroll
                for (size_t j = 0; j < kElts; ++j) {
                    const auto key = static_cast<uint8_t>(keys >> (8 * j));
                    values[j] =
                            alphabet[dictionaryEntry(key, run.alphabetSize)];
                }
                Pack packet;
                memcpy(&packet, values, sizeof(packet));
                packets[g] = packet;
            }
            head = groups * kElts;
        }
    }
    for (size_t i = head + threadIdx.x; i < run.nbElts; i += kThreads) {
        out[i] = alphabet[dictionaryEntry(run.indices_d[i], run.alphabetSize)];
    }
}

template <typename Value>
__device__ bool tryDecodeLatencyTile(const TokenizeRange& run)
{
    if (run.eltWidth != sizeof(Value) || !alignedFor<Value>(run.alphabet_d)
        || !alignedFor<Value>(run.dst_d)) {
        return false;
    }
    if (run.indexWidth == 1 && run.nbElts <= 4 * kThreads) {
        decodeTinyByteKeys<Value>(run);
        return true;
    }
    if (run.indexWidth == 2 && alignedFor<uint16_t>(run.indices_d)) {
        directWideDictionary<Value>(run);
        return true;
    }
    return false;
}

template <bool SectorStores>
__global__
__launch_bounds__(kThreads, kMinBlocksPerSM) void decodeTokenizeTiles(
        const TokenizeRange* tiles,
        uint32_t numTiles)
{
    __shared__ WarpDictionary dictionary;
    for (size_t i = blockIdx.x; i < numTiles; i += gridDim.x) {
        decodeRange<kThreads, SectorStores>(tiles[i], dictionary.bytes);
    }
}

template <bool SectorStores>
__global__
__launch_bounds__(kThreads, kMinBlocksPerSM) void decodeTokenizeTilesLatency(
        const TokenizeRange* ranges,
        uint32_t numRanges)
{
    __shared__ WarpDictionary dictionary;
    for (size_t i = blockIdx.x; i < numRanges; i += gridDim.x) {
        const auto run = ranges[i];
        if (tryDecodeLatencyTile<uint16_t>(run)
            || tryDecodeLatencyTile<uint32_t>(run)
            || tryDecodeLatencyTile<uint64_t>(run)) {
            continue;
        }
        decodeRange<kThreads, SectorStores>(run, dictionary.bytes);
    }
}

// Keep the low-latency two-byte lookup separate from the larger throughput
// kernel when all tiles have this shape.
__global__
__launch_bounds__(kThreads, kMinBlocksPerSM) void decodeTokenizeTilesFixed2(
        const TokenizeRange* tiles,
        uint32_t numTiles)
{
    __shared__ WarpDictionary dictionary;
    for (size_t i = blockIdx.x; i < numTiles; i += gridDim.x) {
        const auto run = tiles[i];
#if OPENZL_TOKENIZE_HAS_SECTOR_STORES
        if (alignedFor<uint16_t>(run.alphabet_d)
            && alignedFor<uint4>(run.indices_d)
            && alignedFor<ulonglong4_32a>(run.dst_d)) {
            decodeAlignedFixed2<kThreads>(run);
            continue;
        }
#endif
        stageDictionaryPrefix<kThreads>(
                run, dictionary.bytes, run.alphabetSize * sizeof(uint16_t));
#if OPENZL_TOKENIZE_HAS_SECTOR_STORES
        if (alignedFor<ulonglong4_32a>(run.dst_d)) {
            const auto* table =
                    reinterpret_cast<const uint16_t*>(dictionary.bytes);
            decodeSectorPackets<uint16_t, uint8_t>(run, [&](uint8_t key) {
                return table[dictionaryEntry(key, run.alphabetSize)];
            });
            continue;
        }
#endif
        decodeGroup<kThreads, uint8_t, uint16_t>(run, dictionary.bytes);
    }
}

template <bool SectorStores>
auto tokenizeTiledKernel(TokenizeTilePath path)
{
    if (path == TokenizeTilePath::lowLatency) {
        return decodeTokenizeTilesLatency<SectorStores>;
    }
    if constexpr (SectorStores) {
        if (path == TokenizeTilePath::smallFixed2) {
            return decodeTokenizeTilesFixed2;
        }
    }
    return decodeTokenizeTiles<SectorStores>;
}

} // namespace

bool tokenizeSectorStoresAvailable()
{
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 13
    int device = 0;
    ZL_CUDA_CHECK(cudaGetDevice(&device));
    // Cache per device ordinal: hardware compute capability and the loaded
    // binary's compiled PTX version stay fixed for the process lifetime.
    constexpr int kCachedDevices = 64;
    static std::atomic<uint8_t> kCached[kCachedDevices];
    if (device >= 0 && device < kCachedDevices) {
        const uint8_t state = kCached[device].load(std::memory_order_relaxed);
        if (state != 0) {
            return state == 2;
        }
    }
    int major = 0;
    ZL_CUDA_CHECK(cudaDeviceGetAttribute(
            &major, cudaDevAttrComputeCapabilityMajor, device));
    bool available = false;
    if (major >= 10) {
        // Guard against JIT-compiled compute_80/90 PTX running on SM 100+:
        // sector-store code is compiled only when __CUDA_ARCH__ >= 1000.
        cudaFuncAttributes attr{};
        ZL_CUDA_CHECK(cudaFuncGetAttributes(
                &attr,
                reinterpret_cast<const void*>(
                        decodeTokenizeRuns<true, TokenizeShortPath::generic>)));
        available = attr.ptxVersion >= 100;
    }
    if (device >= 0 && device < kCachedDevices) {
        kCached[device].store(
                available ? uint8_t{ 2 } : uint8_t{ 1 },
                std::memory_order_relaxed);
    }
    return available;
#else
    return false;
#endif
}

template <bool SectorStores>
void launchTokenizeRuns(
        const TokenizeRange* runs_d,
        uint32_t numRuns,
        cudaStream_t stream,
        TokenizeShortPath path)
{
    if (numRuns == 0) {
        return;
    }
    if constexpr (SectorStores) {
        if (!tokenizeSectorStoresAvailable()) {
            launchTokenizeRuns<false>(runs_d, numRuns, stream, path);
            return;
        }
    }
    const unsigned runsPerBlock =
            SectorStores && path == TokenizeShortPath::compactFixed2
            ? kThreads / kCompactLanes
            : kWarpsPerBlock;
    const uint32_t blocks =
            static_cast<uint32_t>(sliceCount(numRuns, runsPerBlock));
    const auto kernel = tokenizeShortKernel<SectorStores>(path);
    // When runs differ in size, some blocks finish their share early.
    // Queue extra blocks so those SMs can pick up work while the longer
    // blocks finish, without increasing the number of resident blocks.
    constexpr uint32_t kGridWaves = 4;
    const auto resident =
            fillGpuGrid(reinterpret_cast<const void*>(kernel), kThreads);
    const auto grid = std::min(blocks, kGridWaves * resident);
    ZL_CUDA_CHECK(
            launchKernel(kernel, grid, kThreads, 0, stream, runs_d, numRuns));
}

template <bool SectorStores>
KernelLaunchInfo tokenizeDecodeLaunchInfo(TokenizeShortPath path)
{
    if constexpr (SectorStores) {
        if (!tokenizeSectorStoresAvailable()) {
            return tokenizeDecodeLaunchInfo<false>(path);
        }
    }
    const auto kernel = tokenizeShortKernel<SectorStores>(path);
    return launchInfoFor(reinterpret_cast<const void*>(kernel), kThreads);
}

template <bool SectorStores>
void launchTokenizeTiles(
        const TokenizeRange* tiles_d,
        uint32_t numTiles,
        cudaStream_t stream,
        TokenizeTilePath path)
{
    if (numTiles == 0) {
        return;
    }
    if constexpr (SectorStores) {
        if (!tokenizeSectorStoresAvailable()) {
            launchTokenizeTiles<false>(tiles_d, numTiles, stream, path);
            return;
        }
    }
    // Sustained runs benefit from more queued work than the short path.
    constexpr uint32_t kTileGridWaves = 8;
    const auto kernel                 = tokenizeTiledKernel<SectorStores>(path);
    const auto resident =
            fillGpuGrid(reinterpret_cast<const void*>(kernel), kThreads);
    const auto grid = std::min(numTiles, kTileGridWaves * resident);
    ZL_CUDA_CHECK(
            launchKernel(kernel, grid, kThreads, 0, stream, tiles_d, numTiles));
}

template <bool SectorStores>
KernelLaunchInfo tokenizeTileLaunchInfo(TokenizeTilePath path)
{
    if constexpr (SectorStores) {
        if (!tokenizeSectorStoresAvailable()) {
            return tokenizeTileLaunchInfo<false>(path);
        }
    }
    return launchInfoFor(
            reinterpret_cast<const void*>(
                    tokenizeTiledKernel<SectorStores>(path)),
            kThreads);
}

template void launchTokenizeRuns<false>(
        const TokenizeRange*,
        uint32_t,
        cudaStream_t,
        TokenizeShortPath);
template void launchTokenizeRuns<true>(
        const TokenizeRange*,
        uint32_t,
        cudaStream_t,
        TokenizeShortPath);
template void launchTokenizeTiles<false>(
        const TokenizeRange*,
        uint32_t,
        cudaStream_t,
        TokenizeTilePath);
template void launchTokenizeTiles<true>(
        const TokenizeRange*,
        uint32_t,
        cudaStream_t,
        TokenizeTilePath);
template KernelLaunchInfo tokenizeDecodeLaunchInfo<false>(TokenizeShortPath);
template KernelLaunchInfo tokenizeDecodeLaunchInfo<true>(TokenizeShortPath);
template KernelLaunchInfo tokenizeTileLaunchInfo<false>(TokenizeTilePath);
template KernelLaunchInfo tokenizeTileLaunchInfo<true>(TokenizeTilePath);

} // namespace openzl::gpu
