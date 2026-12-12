// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/tokenize/decode_tokenize.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "contrib/gpu/src/common/cuda_error.cuh"

namespace openzl::gpu {
namespace {

constexpr int kWarpThreads   = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kThreads       = kWarpsPerBlock * kWarpThreads;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 \
        && __CUDACC_VER_MAJOR__ >= 13
#    define OPENZL_TOKENIZE_HAS_SECTOR_STORES 1
#else
#    define OPENZL_TOKENIZE_HAS_SECTOR_STORES 0
#endif

// The GB200 build fits 48 registers and ten 128-thread blocks.
constexpr int kMinBlocksPerSM = OPENZL_TOKENIZE_HAS_SECTOR_STORES ? 10 : 8;
// A byte index can address 256 entries. Cache a full dictionary even
// with 8-byte entries, using 8 KiB of static shared memory per block.
constexpr size_t kWarpDictionaryBytes = 256 * sizeof(uint64_t);

__device__ __forceinline__ unsigned warpLane()
{
    return threadIdx.x % kWarpThreads;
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
    const size_t entry      = dictionaryEntry(index, run.alphabetSize);
    const uint8_t* alphabet = run.alphabet;
    if (entry < kWarpDictionaryBytes / sizeof(Value)) {
        alphabet = prefix;
    }
    return loadExact<Value>(alphabet + entry * sizeof(Value), alignedAlphabet);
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
            loadExact<Index>(run.indices + i * sizeof(Index), alignedIndices);
    const Value value  = gather<Value>(run, prefix, index, alignedAlphabet);
    uint8_t* const dst = run.dst + i * sizeof(Value);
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

template <typename Index, typename Value, size_t Elts>
__device__ bool tryDecodeWarpVectors(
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
    const auto dstAddr = reinterpret_cast<uintptr_t>(run.dst);
    size_t head        = ((-dstAddr) & (kStoreBytes - 1)) / sizeof(Value);
    // A shifted packet can lose one group at each edge.
    if (run.nbElts < head || (run.nbElts - head) / Elts < 2) {
        return false;
    }
    size_t groups = (run.nbElts - head) / Elts;
    size_t tail   = (run.nbElts - head) % Elts;
    const auto indexAddr =
            reinterpret_cast<uintptr_t>(run.indices + head * sizeof(Index));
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

    const uint8_t* const indices = run.indices + head * sizeof(Index);
    uint8_t* const dst           = run.dst + head * sizeof(Value);
    for (size_t group = warpLane(); group < groups; group += kWarpThreads) {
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
    // covers both edges in this warp.
    const size_t edge = warpLane();
    if (edge < head + tail) {
        const size_t i =
                edge < head ? edge : head + groups * Elts + (edge - head);
        decodeElement<Index, Value>(
                run, prefix, i, alignedIndices, alignedAlphabet, true);
    }
    return true;
}

template <typename Index, typename Value>
__device__ void decodeWarp(const TokenizeRange& run, const uint8_t* prefix)
{
    const bool alignedIndices = alignedFor<Index>(run.indices);
    if constexpr (std::is_void_v<Value>) {
        // Struct elements of other widths have no typed packed path.
        for (size_t i = warpLane(); i < run.nbElts; i += kWarpThreads) {
            const Index index = loadExact<Index>(
                    run.indices + i * sizeof(Index), alignedIndices);
            const size_t entry      = dictionaryEntry(index, run.alphabetSize);
            const size_t offset     = entry * run.eltWidth;
            const uint8_t* alphabet = run.alphabet;
            if (offset + run.eltWidth <= kWarpDictionaryBytes) {
                alphabet = prefix;
            }
            memcpy(run.dst + i * run.eltWidth, alphabet + offset, run.eltWidth);
        }
    } else {
        const bool alignedAlphabet = alignedFor<Value>(run.alphabet);
        const bool alignedDst      = alignedFor<Value>(run.dst);
        // Four is the smallest usable group for byte outputs. For wider
        // values, step by two when either side would use too many registers.
        constexpr size_t kElts =
                sizeof(Value) == 8 || (sizeof(Value) > 1 && sizeof(Index) >= 4)
                ? 2
                : 4;
        // Avoid a 32-byte index group for the 64-bit-index/byte-output pair.
        if constexpr (kElts * sizeof(Index) <= 16) {
            if (alignedDst
                && tryDecodeWarpVectors<Index, Value, kElts>(
                        run, prefix, alignedIndices, alignedAlphabet)) {
                return;
            }
        }
        for (size_t i = warpLane(); i < run.nbElts; i += kWarpThreads) {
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

template <typename Index>
__device__ void decodeByElementWidth(
        const TokenizeRange& run,
        const uint8_t* prefix)
{
    switch (run.eltWidth) {
        case 1:
            return decodeWarp<Index, uint8_t>(run, prefix);
        case 2:
            return decodeWarp<Index, uint16_t>(run, prefix);
        case 4:
            return decodeWarp<Index, uint32_t>(run, prefix);
        case 8:
            return decodeWarp<Index, uint64_t>(run, prefix);
        default:
            return decodeWarp<Index, void>(run, prefix);
    }
}

// Widths are uniform within a run, so every lane in a warp takes the same
// path. Different warps can handle different widths in the same block.
__device__ void decodeByIndexWidth(
        const TokenizeRange& run,
        const uint8_t* prefix)
{
    switch (run.indexWidth) {
        case 1:
            return decodeByElementWidth<uint8_t>(run, prefix);
        case 2:
            return decodeByElementWidth<uint16_t>(run, prefix);
        case 4:
            return decodeByElementWidth<uint32_t>(run, prefix);
        case 8:
            return decodeByElementWidth<uint64_t>(run, prefix);
    }
}

#if OPENZL_TOKENIZE_HAS_SECTOR_STORES

constexpr unsigned kWideStoreBytes = 32;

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

template <typename Value, unsigned Words>
__device__ __forceinline__ void gatherWideIndices(
        const uint32_t (&keys)[Words],
        const Value* table,
        unsigned count,
        Value* dst)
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
            values[j]     = table[dictionaryEntry(
                    static_cast<uint8_t>(keys[word] >> (8 * j)), count)];
            values[j + 4] = table[dictionaryEntry(
                    static_cast<uint8_t>(keys[word + 1] >> (8 * j)), count)];
        }
#    pragma unroll
        for (unsigned j = 0; j < 8; j += kStoreElts) {
            ulonglong4_32a pack;
            memcpy(&pack, values + j, sizeof(pack));
            // Consecutive index packets give each lane a separate output
            // span. Write whole 32-byte sectors so the wider input loads
            // don't trade fewer reads for more output transactions.
            asm volatile("st.global.v4.b64 [%0], {%1, %2, %3, %4};"
                         :
                         : "l"(__cvta_generic_to_global(dst + 4 * word + j)),
                           "l"(pack.x),
                           "l"(pack.y),
                           "l"(pack.z),
                           "l"(pack.w)
                         : "memory");
        }
    }
}

template <typename Value, unsigned Bytes, unsigned ExtraWords>
__device__ __forceinline__ void decodeWidePackets(
        const uint8_t* src,
        const Value* table,
        Value* dst,
        unsigned entries,
        size_t packets,
        unsigned shift)
{
    for (size_t i = warpLane(); i < packets; i += kWarpThreads) {
        uint32_t keys[Bytes / 4];
        loadWideIndices<Bytes, ExtraWords>(keys, src + i * Bytes, shift);
        gatherWideIndices(keys, table, entries, dst + i * Bytes);
    }
}

template <typename Value, unsigned Bytes>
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
        return decodeWidePackets<Value, Bytes, 0>(
                src, table, dst, entries, packets, 0);
    }
    if constexpr (kWideStoreBytes / sizeof(Value) > 4) {
        // With 4-byte values a 32-byte store can require up to seven
        // bytes from the next input packet.
        constexpr unsigned kWordBytes = sizeof(uint32_t);
        if (skew >= kWordBytes) {
            return decodeWidePackets<Value, Bytes, 2>(
                    src, table, dst, entries, packets, (skew - kWordBytes) * 8);
        }
    }
    decodeWidePackets<Value, Bytes, 1>(
            src, table, dst, entries, packets, skew * 8);
}

template <typename Value>
__device__ __forceinline__ void decodeWideWarp(
        const TokenizeRange& run,
        const Value* table)
{
    constexpr unsigned kIndexBytes = sizeof(Value) == 4 ? 16 : 8;
    constexpr unsigned kStoreElts  = kWideStoreBytes / sizeof(Value);
    const auto srcAddr             = reinterpret_cast<uintptr_t>(run.indices);
    const auto dstAddr             = reinterpret_cast<uintptr_t>(run.dst);
    const unsigned alignedHead     = -srcAddr & (kIndexBytes - 1);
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
    auto* const dst   = reinterpret_cast<Value*>(run.dst);
    if (packets != 0) {
        decodeWidePacketsForSkew<Value, kIndexBytes>(
                run.indices + alignedHead,
                table,
                dst + head,
                entries,
                packets,
                skew);
    }
    for (size_t j = warpLane(); j < head + (count - tail); j += kWarpThreads) {
        const size_t i = j < head ? j : tail + (j - head);
        dst[i]         = table[dictionaryEntry(run.indices[i], entries)];
    }
}

#endif // OPENZL_TOKENIZE_HAS_SECTOR_STORES

struct alignas(16) WarpDictionary {
    uint8_t bytes[kWarpDictionaryBytes];
};

template <typename Value>
__device__ __forceinline__ void
stageDictionaryEntries(const uint8_t* src, uint8_t* prefix, size_t bytes)
{
    auto* dst          = reinterpret_cast<Value*>(prefix);
    const bool aligned = alignedFor<Value>(src);
    for (size_t i = warpLane(); i < bytes / sizeof(Value); i += kWarpThreads) {
        dst[i] = loadExact<Value>(src + i * sizeof(Value), aligned);
    }
}

// Only this warp accesses its shared dictionary. A warp can be assigned
// another run after this one, so order the prior reads before writing it.
__device__ void
stageDictionaryPrefix(const TokenizeRange& run, uint8_t* prefix, size_t bytes)
{
    if (bytes == 0) {
        return;
    }
    __syncwarp();
    size_t copied = 0;
    if (alignedFor<uint4>(run.alphabet)) {
        const size_t words = bytes / sizeof(uint4);
        auto* dst          = reinterpret_cast<uint4*>(prefix);
        const auto* src    = reinterpret_cast<const uint4*>(run.alphabet);
        for (size_t i = warpLane(); i < words; i += kWarpThreads) {
            dst[i] = src[i];
        }
        copied = words * sizeof(uint4);
    } else if (run.eltWidth == sizeof(uint32_t)) {
        // Even when global input is unaligned, store whole entries to shared
        // memory. loadExact keeps the reads inside the dictionary.
        stageDictionaryEntries<uint32_t>(run.alphabet, prefix, bytes);
        copied = bytes;
    } else if (run.eltWidth == sizeof(uint64_t)) {
        stageDictionaryEntries<uint64_t>(run.alphabet, prefix, bytes);
        copied = bytes;
    }
    for (size_t i = copied + warpLane(); i < bytes; i += kWarpThreads) {
        prefix[i] = run.alphabet[i];
    }
    __syncwarp();
}

__global__ __launch_bounds__(kThreads, kMinBlocksPerSM) void decodeTokenizeRuns(
        const TokenizeRange* runs,
        uint32_t numRuns)
{
    const unsigned warp = threadIdx.x / kWarpThreads;
    __shared__ WarpDictionary dictionaries[kWarpsPerBlock];
    // One warp owns each run, independent of its length. Striding over
    // runs keeps the grid bounded while allowing arbitrary batch sizes.
    for (size_t i = size_t{ blockIdx.x } * kWarpsPerBlock + warp; i < numRuns;
         i += size_t{ gridDim.x } * kWarpsPerBlock) {
        const TokenizeRange run = runs[i];
        if (run.nbElts == 0) {
            continue;
        }
        uint8_t* const prefix = dictionaries[warp].bytes;
        const size_t cachedEntries =
                min(run.alphabetSize, kWarpDictionaryBytes / run.eltWidth);
        stageDictionaryPrefix(run, prefix, cachedEntries * run.eltWidth);
#if OPENZL_TOKENIZE_HAS_SECTOR_STORES
        if (run.indexWidth == 1 && cachedEntries == run.alphabetSize) {
            if (run.eltWidth == 4 && alignedFor<uint32_t>(run.dst)) {
                decodeWideWarp(run, reinterpret_cast<const uint32_t*>(prefix));
                continue;
            }
            if (run.eltWidth == 8 && alignedFor<uint64_t>(run.dst)) {
                decodeWideWarp(run, reinterpret_cast<const uint64_t*>(prefix));
                continue;
            }
        }
#endif
        decodeByIndexWidth(run, prefix);
    }
}

} // namespace

void launchTokenizeRuns(
        const TokenizeRange* runs_d,
        uint32_t numRuns,
        cudaStream_t stream)
{
    if (numRuns == 0) {
        return;
    }
    const uint32_t blocks =
            numRuns / kWarpsPerBlock + (numRuns % kWarpsPerBlock != 0);
    // When runs differ in size, some blocks finish their share early.
    // Queue extra blocks so those SMs can pick up work while the longer
    // blocks finish, without increasing the number of resident blocks.
    constexpr uint32_t kGridWaves = 4;
    const auto resident           = fillGpuGrid(
            reinterpret_cast<const void*>(decodeTokenizeRuns), kThreads);
    const auto grid = std::min(blocks, kGridWaves * resident);
    ZL_CUDA_CHECK(launchKernel(
            decodeTokenizeRuns, grid, kThreads, 0, stream, runs_d, numRuns));
}

KernelLaunchInfo tokenizeDecodeLaunchInfo()
{
    return launchInfoFor(
            reinterpret_cast<const void*>(decodeTokenizeRuns), kThreads);
}

} // namespace openzl::gpu
