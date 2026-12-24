// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/bitpack/decode_bitpack_optimized.cuh"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

#include <cuda_pipeline.h>

#include "contrib/gpu/src/codecs/bitpack/decode_bitpack_device.cuh"
#include "contrib/gpu/src/common/cuda_launch.cuh"

namespace openzl::gpu {
namespace {

constexpr unsigned kThreads     = 128;
constexpr unsigned kWarpThreads = 32;
constexpr unsigned kVector      = sizeof(uint4);
constexpr uint32_t kMaxBlocks   = 65535;

// The CTA owns the stage. Its capacity must cover the exact packed bytes
// plus two vectors for the prefix and lookahead. Return the input's start
// bit within the stage; the caller never reads past the global allocation.
__device__ __forceinline__ unsigned stageBitpackInput(
        const BitpackRange& chunk,
        uint4* stage)
{
    const unsigned bytes = static_cast<unsigned>(chunk.srcBytes);
    const unsigned skew =
            reinterpret_cast<uintptr_t>(chunk.src_d) & (kVector - 1);
    auto* storage          = reinterpret_cast<uint8_t*>(stage);
    auto* input            = storage + skew;
    const unsigned peel    = -skew & (kVector - 1);
    const unsigned head    = peel < bytes ? peel : bytes;
    const unsigned vectors = (bytes - head) / kVector;
    const unsigned body    = vectors * kVector;
    if (vectors != 0) {
        const auto* src = reinterpret_cast<const uint4*>(chunk.src_d + head);
        auto* dst       = reinterpret_cast<uint4*>(input + head);
        for (unsigned i = threadIdx.x; i < vectors; i += kThreads) {
            __pipeline_memcpy_async(dst + i, src + i, kVector);
        }
    }
    __pipeline_commit();
    for (unsigned i = threadIdx.x; i < bytes - body; i += kThreads) {
        const unsigned offset = i < head ? i : i + body;
        input[offset]         = chunk.src_d[offset];
    }
    if (threadIdx.x < skew) {
        storage[threadIdx.x] = 0;
    }
    if (threadIdx.x < kVector) {
        input[bytes + threadIdx.x] = 0;
    }
    __pipeline_wait_prior(0);
    __syncthreads();
    return skew * 8;
}

// Byte output: direct 32-byte packets or staged 16-byte packets.
template <unsigned Bits>
constexpr unsigned kBytePacketWords = (kVector * Bits + 31) / 32;

template <unsigned Bits>
__device__ __forceinline__ uint4
expandStagedPacket(const uint32_t* input, unsigned phase)
{
    uint32_t packed[kBytePacketWords<Bits>];
#pragma unroll
    for (unsigned i = 0; i < kBytePacketWords<Bits>; ++i) {
        packed[i] = __funnelshift_r(input[i], input[i + 1], phase);
    }
    return detail::unpackBytePacket<Bits>(packed);
}

template <unsigned Bits, typename Index>
__device__ __forceinline__ uint8_t readByteField(const uint8_t* src, Index elt)
{
    const auto bit       = elt * Bits;
    const auto* bytes    = src + bit / 8;
    const unsigned phase = bit % 8;
    unsigned value       = bytes[0] >> phase;
    if (phase + Bits > 8) {
        value |= unsigned(bytes[1]) << (8 - phase);
    }
    return static_cast<uint8_t>(value & ((1u << Bits) - 1));
}

template <unsigned Words>
struct BytePacketWindow {
    uint32_t words[Words + 1];
    unsigned shift;
};

template <unsigned Bits, unsigned Bytes, typename Index>
__device__ __forceinline__ auto
loadDirectPacket(const uint8_t* src, Index packet, unsigned phase)
{
    static_assert((Bytes * Bits) % 32 == 0);
    constexpr unsigned kWords     = Bytes * Bits / 32;
    constexpr uintptr_t kWordMask = sizeof(uint32_t) - 1;
    constexpr Index kPackedBytes  = Bytes * Bits / 8;
    const auto addr = reinterpret_cast<uintptr_t>(src + packet * kPackedBytes);
    const auto* input = reinterpret_cast<const uint32_t*>(addr & ~kWordMask);
    BytePacketWindow<kWords> window;
    window.shift = unsigned(addr & kWordMask) * 8 + phase;
#pragma unroll
    for (unsigned word = 0; word <= kWords; ++word) {
        window.words[word] = input[word];
    }
    return window;
}

template <unsigned Bits, unsigned Bytes, unsigned Words>
__device__ __forceinline__ void storeDirectPacket(
        uint8_t* dst,
        BytePacketWindow<Words> window)
{
    static_assert(Bytes == 32);
    uint32_t packed[Words];
#pragma unroll
    for (unsigned word = 0; word < Words; ++word) {
        packed[word] = __funnelshift_r(
                window.words[word], window.words[word + 1], window.shift);
    }
    const uint4 a = detail::unpackBytePacket<Bits>(packed);
    const uint4 b = detail::unpackBytePacket<Bits, 4>(packed);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && CUDART_VERSION >= 12090
    asm volatile("st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                 :
                 : "l"(__cvta_generic_to_global(dst)),
                   "r"(a.x),
                   "r"(a.y),
                   "r"(a.z),
                   "r"(a.w),
                   "r"(b.x),
                   "r"(b.y),
                   "r"(b.z),
                   "r"(b.w)
                 : "memory");
#else
    auto* out = reinterpret_cast<uint4*>(dst);
    out[0]    = a;
    out[1]    = b;
#endif
}

// Both schedules peel to vector-aligned output. The direct version also
// peels unsafe input windows and issues two loads ahead of their stores.
template <unsigned Bits, unsigned Bytes, unsigned Lanes, bool Staged>
__device__ __forceinline__ void
decodeBytePackets(const BitpackRange& run, unsigned lane, uint4* stage)
{
    unsigned firstBit = 0;
    if constexpr (Staged) {
        static_assert(Bytes == kVector && Lanes == kThreads);
        assert(run.srcBytes <= kBitpackDefaultChunkBytes);
        firstBit = stageBitpackInput(run, stage);
    }
    using Index        = std::conditional_t<Staged, unsigned, size_t>;
    const Index peel   = -reinterpret_cast<uintptr_t>(run.dst_d) & (Bytes - 1);
    const Index head   = peel < run.nbElts ? peel : run.nbElts;
    Index first        = 0;
    Index end          = (run.nbElts - head) / Bytes;
    const uint8_t* src = nullptr;
    unsigned phase     = 0;
    if constexpr (!Staged) {
        constexpr uintptr_t kWordMask = sizeof(uint32_t) - 1;
        constexpr Index kPackedBytes  = Bytes * Bits / 8;
        const Index start             = head * Bits / 8;
        src                           = run.src_d + start;
        phase                         = head * Bits % 8;
        if (end != 0) {
            first = (reinterpret_cast<uintptr_t>(src) & kWordMask) > start;
            const Index last = start + (end - 1) * kPackedBytes;
            const auto skew =
                    reinterpret_cast<uintptr_t>(run.src_d + last) & kWordMask;
            end -= run.srcBytes - last < kPackedBytes + sizeof(uint32_t) - skew;
            end = end < first ? first : end;
        }
    }
    auto* dst    = run.dst_d + head;
    Index packet = first + lane;
    if constexpr (!Staged) {
        for (; packet + Lanes < end; packet += 2 * Lanes) {
            const auto a = loadDirectPacket<Bits, Bytes>(src, packet, phase);
            const auto b =
                    loadDirectPacket<Bits, Bytes>(src, packet + Lanes, phase);
            storeDirectPacket<Bits, Bytes>(dst + packet * Bytes, a);
            storeDirectPacket<Bits, Bytes>(dst + (packet + Lanes) * Bytes, b);
        }
    }
    for (; packet < end; packet += Lanes) {
        if constexpr (Staged) {
            const unsigned elt = head + packet * Bytes;
            const unsigned bit = firstBit + elt * Bits;
            const auto* input  = reinterpret_cast<const uint32_t*>(stage);
            auto* output       = reinterpret_cast<uint4*>(dst);
            output[packet] =
                    expandStagedPacket<Bits>(input + bit / 32, bit % 32);
        } else {
            storeDirectPacket<Bits, Bytes>(
                    dst + packet * Bytes,
                    loadDirectPacket<Bits, Bytes>(src, packet, phase));
        }
    }
    const Index front = head + first * Bytes;
    const Index body  = (end - first) * Bytes;
    for (Index edge = lane; edge < run.nbElts - body; edge += Lanes) {
        const Index elt = edge < front ? edge : edge + body;
        run.dst_d[elt]  = readByteField<Bits>(run.src_d, elt);
    }
    if constexpr (Staged) {
        __syncthreads();
    }
}

template <unsigned Bits, unsigned Bytes, unsigned Lanes, bool Staged>
__device__ __forceinline__ void decodeByteRuns(
        const std::conditional_t<Staged, BitpackPacketTile, BitpackRange>* runs,
        uint32_t count,
        uint4* stage)
{
    constexpr unsigned kRanges = kThreads / Lanes;
    const unsigned localRange  = Staged ? 0 : threadIdx.x / Lanes;
    const unsigned lane        = Staged ? threadIdx.x : threadIdx.x % Lanes;
    for (size_t i = size_t{ blockIdx.x } * kRanges + localRange; i < count;
         i += size_t{ gridDim.x } * kRanges) {
        if constexpr (Staged) {
            decodeBytePackets<Bits, Bytes, Lanes, true>(
                    runs[i].range(1, Bits), lane, stage);
        } else {
            const BitpackRange run = runs[i];
            if (run.nbElts == 0) {
                continue;
            }
            decodeBytePackets<Bits, Bytes, Lanes, false>(run, lane, stage);
        }
    }
}

constexpr unsigned kByteStageVectors = kBitpackDefaultChunkBytes / kVector + 2;

template <unsigned Bits, unsigned Bytes, unsigned Lanes, bool Staged>
__global__ __launch_bounds__(kThreads) void decodeBitpackU8Packets(
        const std::conditional_t<Staged, BitpackPacketTile, BitpackRange>* runs,
        uint32_t count)
{
    __shared__ uint4 stage[Staged ? kByteStageVectors : 1];
    decodeByteRuns<Bits, Bytes, Lanes, Staged>(runs, count, stage);
}

constexpr uint32_t kInlinePacketTiles = 128;

struct InlinePacketTiles {
    BitpackPacketTile tiles[kInlinePacketTiles];
};

static_assert(sizeof(InlinePacketTiles) + sizeof(uint32_t) <= 4096);

template <unsigned Bits>
__global__ __launch_bounds__(kThreads) void decodeInlineStagedBitpackBytes(
        __grid_constant__ const InlinePacketTiles chunks,
        uint32_t count)
{
    __shared__ uint4 stage[kByteStageVectors];
    decodeByteRuns<Bits, 16, kThreads, true>(chunks.tiles, count, stage);
}

// Numeric output: each thread writes one 16-byte packet from staged input.
template <unsigned Offset, unsigned Bits, size_t Words>
__device__ __forceinline__ uint32_t extractWord(const uint32_t (&packed)[Words])
{
    static_assert(Bits >= 1 && Bits <= 32 && Offset + Bits <= Words * 32);
    constexpr unsigned kWord  = Offset / 32;
    constexpr unsigned kShift = Offset % 32;
    constexpr uint32_t kMask  = UINT32_MAX >> (32 - Bits);
    if constexpr (kShift + Bits > 32) {
        return __funnelshift_r(packed[kWord], packed[kWord + 1], kShift)
                & kMask;
    } else {
        return (packed[kWord] >> kShift) & kMask;
    }
}

template <typename Value, unsigned Bits, unsigned Field, size_t Words>
__device__ __forceinline__ Value extractField(const uint32_t (&packed)[Words])
{
    constexpr unsigned kStart = Field * Bits;
    if constexpr (Bits <= 32) {
        return extractWord<kStart, Bits>(packed);
    } else {
        static_assert(sizeof(Value) == 8);
        return uint64_t{ extractWord<kStart, 32>(packed) }
        | (uint64_t{ extractWord<kStart + 32, Bits - 32>(packed) } << 32);
    }
}

template <typename Value, unsigned Bits>
__device__ __forceinline__ Value
readStagedField(const uint32_t* input, unsigned bit)
{
    const auto* words    = input + bit / 32;
    const unsigned phase = bit % 32;
    const uint32_t lo    = __funnelshift_r(words[0], words[1], phase);
    if constexpr (Bits <= 32) {
        return lo & (UINT32_MAX >> (32 - Bits));
    } else {
        const uint32_t hi = __funnelshift_r(words[1], words[2], phase);
        return (uint64_t{ lo } | (uint64_t{ hi } << 32))
                & (UINT64_MAX >> (64 - Bits));
    }
}

template <typename Value, unsigned Bits, unsigned Field, size_t In, size_t Out>
__device__ __forceinline__ void writeDecodedWords(
        const uint32_t (&packed)[In],
        uint32_t (&out)[Out])
{
    const auto value = extractField<Value, Bits, Field>(packed);
    if constexpr (sizeof(Value) == 4) {
        out[Field] = value;
    } else {
        out[2 * Field]     = static_cast<uint32_t>(value);
        out[2 * Field + 1] = static_cast<uint32_t>(value >> 32);
    }
}

template <
        typename Value,
        unsigned Bits,
        size_t In,
        size_t Out,
        size_t... Fields>
__device__ __forceinline__ void decodeWords(
        const uint32_t (&packed)[In],
        uint32_t (&out)[Out],
        std::index_sequence<Fields...>)
{
    (writeDecodedWords<Value, Bits, Fields>(packed, out), ...);
}

template <unsigned Bytes>
__device__ __forceinline__ void storePacket(
        uint8_t* dst,
        const uint32_t (&out)[Bytes / 4])
{
    static_assert(Bytes == kVector);
    *reinterpret_cast<uint4*>(dst) = make_uint4(out[0], out[1], out[2], out[3]);
}

template <unsigned Bytes, unsigned Skip, size_t Words>
__device__ __forceinline__ void
storeShiftedPacket(uint8_t* dst, const uint32_t (&out)[Words], unsigned shift)
{
    uint32_t packet[Bytes / 4];
#pragma unroll
    for (unsigned i = 0; i < Bytes / 4; ++i) {
        packet[i] = __funnelshift_r(out[i + Skip], out[i + Skip + 1], shift);
    }
    storePacket<Bytes>(dst, packet);
}

template <typename Value, unsigned Bits, unsigned Bytes, bool Shifted>
__device__ __forceinline__ void
decodePacket(uint8_t* dst, const uint32_t* input, unsigned bit, unsigned spill)
{
    constexpr unsigned kValues = Bytes / sizeof(Value) + Shifted;
    constexpr unsigned kWords  = (kValues * Bits + 31) / 32;
    const auto* src            = input + bit / 32;
    const unsigned phase       = bit % 32;
    uint32_t packed[kWords];
#pragma unroll
    for (unsigned i = 0; i < kWords; ++i) {
        packed[i] = __funnelshift_r(src[i], src[i + 1], phase);
    }
    uint32_t out[kValues * sizeof(Value) / 4];
    decodeWords<Value, Bits>(packed, out, std::make_index_sequence<kValues>{});
    if constexpr (Shifted) {
        if constexpr (sizeof(Value) == 8) {
            if (spill >= 4) {
                storeShiftedPacket<Bytes, 1>(dst, out, (spill - 4) * 8);
                return;
            }
        }
        storeShiftedPacket<Bytes, 0>(dst, out, spill * 8);
    } else {
        storePacket<Bytes>(dst, out);
    }
}

template <typename Value, unsigned Bits, unsigned Bytes, bool Shifted>
__device__ __forceinline__ void decodeBody(
        uint8_t* dst,
        const uint32_t* input,
        unsigned prefixBits,
        unsigned head,
        unsigned packets)
{
    constexpr unsigned kValues = Bytes / sizeof(Value);
    const unsigned base        = prefixBits + (head / sizeof(Value)) * Bits;
    for (unsigned i = threadIdx.x; i < packets; i += kThreads) {
        decodePacket<Value, Bits, Bytes, Shifted>(
                dst + head + i * Bytes,
                input,
                base + i * kValues * Bits,
                head % sizeof(Value));
    }
}

template <typename Value, unsigned Bits, unsigned Bytes>
__device__ __forceinline__ void decodeChunk(
        const BitpackRange& range,
        uint4* stage)
{
    const unsigned prefixBits = stageBitpackInput(range, stage);
    const auto* input         = reinterpret_cast<const uint32_t*>(stage);
    const unsigned outBytes   = range.nbElts * sizeof(Value);
    const unsigned peel =
            -reinterpret_cast<uintptr_t>(range.dst_d) & (Bytes - 1);
    const unsigned head    = peel < outBytes ? peel : outBytes;
    const unsigned packets = (outBytes - head) / Bytes;
    if (head % sizeof(Value) != 0) {
        decodeBody<Value, Bits, Bytes, true>(
                range.dst_d, input, prefixBits, head, packets);
    } else {
        decodeBody<Value, Bits, Bytes, false>(
                range.dst_d, input, prefixBits, head, packets);
    }
    const unsigned body = packets * Bytes;
    for (unsigned i = threadIdx.x; i < outBytes - body; i += kThreads) {
        const unsigned offset = i < head ? i : i + body;
        const auto value      = readStagedField<Value, Bits>(
                input, prefixBits + (offset / sizeof(Value)) * Bits);
        range.dst_d[offset] =
                static_cast<uint8_t>(value >> (8 * (offset % sizeof(Value))));
    }
    __syncthreads();
}

template <typename Value, unsigned Bits>
__device__ __forceinline__ void decodeNumericChunks(
        const BitpackPacketTile* chunks_d,
        uint32_t count)
{
    static_assert(Bits < sizeof(Value) * 8);
    constexpr unsigned kDecodedCapacity =
            Bits > 32 ? 2048 : kBitpackDefaultChunkBytes;
    constexpr unsigned kCapacity = kDecodedCapacity / sizeof(Value) * Bits / 8;
    __shared__ uint4 stage[(kCapacity + kVector - 1) / kVector + 2];
    for (size_t i = blockIdx.x; i < count; i += gridDim.x) {
        const auto range = chunks_d[i].range(sizeof(Value), Bits);
        assert(range.srcBytes <= kCapacity);
        decodeChunk<Value, Bits, kVector>(range, stage);
    }
}

template <unsigned Bits>
__global__ __launch_bounds__(kThreads) void decodeBitpackStagedU32Packets(
        const BitpackPacketTile* chunks_d,
        uint32_t count)
{
    decodeNumericChunks<uint32_t, Bits>(chunks_d, count);
}

template <unsigned Bits>
__global__ __launch_bounds__(kThreads) void decodeBitpackStagedU64Packets(
        const BitpackPacketTile* chunks_d,
        uint32_t count)
{
    decodeNumericChunks<uint64_t, Bits>(chunks_d, count);
}

using PacketKernel = void (*)(const BitpackPacketTile*, uint32_t);

struct BytePacketKernels {
    PacketKernel device;
    void (*byValue)(InlinePacketTiles, uint32_t);
};

template <unsigned Bits>
constexpr BytePacketKernels bytePacketKernels()
{
    return { decodeBitpackU8Packets<Bits, 16, kThreads, true>,
             decodeInlineStagedBitpackBytes<Bits> };
}

BytePacketKernels stagedByteKernels(unsigned bits)
{
    switch (bits) {
        case 2:
            return bytePacketKernels<2>();
        case 5:
            return bytePacketKernels<5>();
        case 7:
            return bytePacketKernels<7>();
        default:
            return {};
    }
}

template <unsigned Width, size_t... Fields>
constexpr auto numericKernels(std::index_sequence<Fields...>)
{
    if constexpr (Width == 4) {
        return std::array<PacketKernel, sizeof...(Fields)>{
            decodeBitpackStagedU32Packets<Fields + 1>...
        };
    } else {
        static_assert(Width == 8);
        return std::array<PacketKernel, sizeof...(Fields)>{
            decodeBitpackStagedU64Packets<Fields + 1>...
        };
    }
}

PacketKernel stagedPacketKernel(unsigned width, unsigned bits)
{
    if (width == 1) {
        return stagedByteKernels(bits).device;
    }
    if ((width != 4 && width != 8) || bits == 0 || bits >= width * 8) {
        return nullptr;
    }
    static constexpr auto kU32 =
            numericKernels<4>(std::make_index_sequence<31>{});
    static constexpr auto kU64 =
            numericKernels<8>(std::make_index_sequence<63>{});
    return width == 4 ? kU32[bits - 1] : kU64[bits - 1];
}

} // namespace

bool tryLaunchInlineStagedBitpackBytes(
        const std::byte* chunks_h,
        uint32_t count,
        unsigned bits,
        cudaStream_t stream)
{
    if (count == 0 || count > kInlinePacketTiles) {
        return false;
    }
    const auto kernel = stagedByteKernels(bits).byValue;
    if (kernel == nullptr) {
        return false;
    }
    InlinePacketTiles args{};
    std::memcpy(args.tiles, chunks_h, count * sizeof(BitpackPacketTile));
    ZL_CUDA_CHECK(
            launchKernel(kernel, count, kThreads, 0, stream, args, count));
    return true;
}

void launchDirectBytePackets(
        const BitpackRange* runs_d,
        uint32_t count,
        cudaStream_t stream,
        bool blockChunks)
{
    if (count == 0) {
        return;
    }
    constexpr unsigned kWarpsPerBlock = kThreads / kWarpThreads;
    ZL_CUDA_CHECK(launchKernel(
            blockChunks ? decodeBitpackU8Packets<3, 32, kThreads, false>
                        : decodeBitpackU8Packets<3, 32, kWarpThreads, false>,
            std::min(
                    blockChunks ? count : (count - 1) / kWarpsPerBlock + 1,
                    kMaxBlocks),
            kThreads,
            0,
            stream,
            runs_d,
            count));
}

void launchStagedBitpackPackets(
        const BitpackPacketTile* chunks_d,
        uint32_t count,
        unsigned width,
        unsigned bits,
        cudaStream_t stream)
{
    const auto kernel = stagedPacketKernel(width, bits);
    if (kernel == nullptr) {
        ZL_CUDA_CHECK(cudaErrorInvalidValue);
        return;
    }
    ZL_CUDA_CHECK(launchKernel(
            kernel,
            std::min(count, kMaxBlocks),
            kThreads,
            0,
            stream,
            chunks_d,
            count));
}

} // namespace openzl::gpu
