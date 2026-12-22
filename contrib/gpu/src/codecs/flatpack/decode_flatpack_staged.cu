// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/flatpack/decode_flatpack_device.cuh"

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "contrib/gpu/src/common/cuda_launch.cuh"

namespace openzl::gpu {
namespace {

constexpr unsigned kWarpThreads  = detail::kFlatpackWarpThreads;
constexpr unsigned kCtaThreads   = detail::kFlatpackCtaThreads;
constexpr unsigned kAlphabetMax  = 256;
constexpr unsigned kWordBytes    = sizeof(uint32_t);
constexpr uint32_t kInvalidIndex = uint32_t{ 1 } << 31;

struct alignas(32) CtaPacket {
    uint4 lo;
    uint4 hi;
};

template <unsigned Lanes>
using OutputPacket =
        std::conditional_t<Lanes == kWarpThreads, uint2, CtaPacket>;

__device__ __forceinline__ void storePacket(CtaPacket* dst, uint4 lo, uint4 hi)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && CUDART_VERSION >= 12090
    // One lane writes one complete aligned sector.
    asm volatile("st.global.wb.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :
                 : "l"(__cvta_generic_to_global(dst)),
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
    __stwb(&dst->lo, lo);
    __stwb(&dst->hi, hi);
#endif
}

__device__ constexpr bool canShiftAlphabetRows(unsigned entries)
{
    // Tiny alphabets already have multi-selector rows. For the others,
    // fit three byte positions and the invalid tags in the shared table.
    return entries >= 16 && entries <= kAlphabetMax / 3;
}

struct PacketAlphabet {
    const uint32_t* table;
    uint32_t& seen;

    __device__ __forceinline__ uint8_t operator[](unsigned index) const
    {
        const uint32_t value = table[index];
        seen |= value;
        return static_cast<uint8_t>(value);
    }
};

template <unsigned Bits>
__device__ __forceinline__ uint32_t
decodeFour(uint32_t window, PacketAlphabet alphabet)
{
    constexpr unsigned kEntries = 1u << Bits;
    constexpr unsigned kMask    = kEntries - 1;
    const auto* table           = alphabet.table;
    if constexpr (Bits == 1) {
        // Four 1-bit selectors index a whole output word.
        return table[2 + (window & 15u)];
    }
    if constexpr (Bits == 2 || Bits == 3) {
        constexpr unsigned kPairMask = kEntries * kEntries - 1;
        const uint32_t a             = table[kEntries + (window & kPairMask)];
        const uint32_t b =
                table[kEntries + ((window >> (2 * Bits)) & kPairMask)];
        alphabet.seen |= a | b;
        return (a & 0xffffu) | (b << 16);
    }
    const uint32_t a = table[window & kMask];
    const uint32_t d = table[(window >> (3 * Bits)) & kMask];
    if constexpr (canShiftAlphabetRows(kEntries)) {
        const uint32_t b = table[kEntries + ((window >> Bits) & kMask)];
        const uint32_t c =
                table[2 * kEntries + ((window >> (2 * Bits)) & kMask)];
        const uint32_t partial = a | b | c;
        alphabet.seen |= partial | d;
        return (partial & ~kInvalidIndex) | (d << 24);
    }
    const uint32_t b = table[(window >> Bits) & kMask];
    const uint32_t c = table[(window >> (2 * Bits)) & kMask];
    alphabet.seen |= a | b | c | d;
    return (a & 0xff) | (b << 8) | (c << 16) | (d << 24);
}

template <unsigned Group, unsigned Bits, size_t Words>
__device__ __forceinline__ uint32_t
decodeGroup(const uint32_t (&packed)[Words], PacketAlphabet alphabet)
{
    constexpr unsigned kBit   = Group * 4 * Bits;
    constexpr unsigned kWord  = kBit / 32;
    constexpr unsigned kShift = kBit % 32;
    if constexpr (kShift + 4 * Bits > 32) {
        return decodeFour<Bits>(
                __funnelshift_r(packed[kWord], packed[kWord + 1], kShift),
                alphabet);
    }
    return decodeFour<Bits>(packed[kWord] >> kShift, alphabet);
}

// Half-open range of output elements covered by complete packets.
struct PacketOutputRange {
    unsigned begin;
    unsigned end;
};

// The low bit of the byte stride, capped at a word, is the alignment
// preserved as one lane advances to the next packet.
__device__ constexpr unsigned packetAlignment(unsigned bytes)
{
    const unsigned alignment = bytes & -bytes;
    return alignment < kWordBytes ? alignment : kWordBytes;
}

template <unsigned Bits, unsigned Lanes, bool Aligned>
__device__ __forceinline__ PacketOutputRange decodePacketLoop(
        const FlatpackRange& run,
        PacketAlphabet alphabet,
        unsigned head)
{
    using Packet                          = OutputPacket<Lanes>;
    constexpr unsigned kPacketElts        = sizeof(Packet);
    constexpr unsigned kPackedPacketBytes = kPacketElts * Bits / 8;
    constexpr unsigned kWindowWords       = (kPacketElts * Bits + 31) / 32;
    constexpr bool kVectorInput =
            Aligned && kPackedPacketBytes == sizeof(Packet);
    constexpr unsigned kStepAlignment = packetAlignment(kPackedPacketBytes);
    constexpr bool kWholeWords        = Aligned && kStepAlignment == kWordBytes;
    // An aligned packet starts at a byte offset divisible by kStepAlignment,
    // so no more than a word minus that alignment precedes its first bit.
    constexpr unsigned kLoadWords  = Aligned
             ? (kPackedPacketBytes + kWordBytes - kStepAlignment + kWordBytes
               - 1) / kWordBytes
             : (kPacketElts * Bits + 31 + 31) / 32;
    constexpr unsigned kLoadBytes  = kLoadWords * kWordBytes;
    constexpr unsigned kWordMask   = kWordBytes - 1;
    const auto packedAddress       = reinterpret_cast<uintptr_t>(run.packed_d);
    const unsigned skew            = packedAddress & kWordMask;
    const auto alignedBase         = packedAddress - skew;
    const unsigned lane            = threadIdx.x % Lanes;
    const unsigned numElts         = static_cast<unsigned>(run.numElts);
    const unsigned numPackets      = (numElts - head) / kPacketElts;
    const unsigned firstPacketByte = skew + head * Bits / 8;
    // The packed extent can span the rest of a large run after this tile.
    // Clamp it to the bytes this tile could read before narrowing to 32 bits.
    const unsigned readableBytes = static_cast<unsigned>(min(
            run.packedBytes, size_t{ (numElts * Bits + 7) / 8 + kLoadBytes }));
    // The actual load rounds down to a word boundary. Its unrounded
    // exclusive end must stay below the word after the readable extent.
    const unsigned loadEndLimit =
            ((skew + readableBytes) & ~kWordMask) + kWordBytes;
    const unsigned packetByteSpan = loadEndLimit > firstPacketByte + kLoadBytes
            ? loadEndLimit - (firstPacketByte + kLoadBytes)
            : 0;
    const unsigned endPacket =
            min(numPackets,
                (packetByteSpan + kPackedPacketBytes - 1) / kPackedPacketBytes);
    const unsigned firstPacket =
            !kWholeWords && skew != 0 && firstPacketByte < kWordBytes
            ? min(endPacket,
                  (kWordBytes - firstPacketByte + kPackedPacketBytes - 1)
                          / kPackedPacketBytes)
            : 0;
    auto* dst = reinterpret_cast<Packet*>(run.dst_d + head);
    for (unsigned p = firstPacket + lane; p < endPacket; p += Lanes) {
        const unsigned byte = firstPacketByte + p * kPackedPacketBytes;
        uint32_t raw[kLoadWords];
        if constexpr (kVectorInput && Lanes == kWarpThreads) {
            const auto v =
                    __ldg(reinterpret_cast<const Packet*>(alignedBase + byte));
            raw[0] = v.x;
            raw[1] = v.y;
        } else if constexpr (kVectorInput) {
            const auto* vectors =
                    reinterpret_cast<const uint4*>(alignedBase + byte);
            const auto a = __ldg(vectors);
            const auto b = __ldg(vectors + 1);
            raw[0]       = a.x;
            raw[1]       = a.y;
            raw[2]       = a.z;
            raw[3]       = a.w;
            raw[4]       = b.x;
            raw[5]       = b.y;
            raw[6]       = b.z;
            raw[7]       = b.w;
        } else {
            const auto* packed = reinterpret_cast<const uint32_t*>(
                    alignedBase + (kWholeWords ? byte : byte & ~kWordMask));
#pragma unroll
            for (unsigned j = 0; j < kLoadWords; ++j) {
                raw[j] = __ldg(packed + j);
            }
        }
        uint32_t windows[kWindowWords];
        const unsigned shift =
                (byte & kWordMask) * 8 + (Aligned ? 0 : head * Bits % 8);
#pragma unroll
        for (unsigned j = 0; j < kWindowWords; ++j) {
            if constexpr (kWholeWords) {
                windows[j] = raw[j];
            } else {
                const uint32_t hi = j + 1 < kLoadWords ? raw[j + 1] : 0u;
                windows[j]        = __funnelshift_r(raw[j], hi, shift);
            }
        }
        if constexpr (Bits == 1) {
            constexpr uint32_t kMask = UINT32_MAX >> (32 - kPacketElts);
            if (run.alphabetSize == 1 && (windows[0] & kMask) != 0) {
                alphabet.seen |= kInvalidIndex;
            }
        }
        if constexpr (Lanes == kWarpThreads) {
            __stwb(dst + p,
                   make_uint2(
                           decodeGroup<0, Bits>(windows, alphabet),
                           decodeGroup<1, Bits>(windows, alphabet)));
        } else {
            storePacket(
                    dst + p,
                    make_uint4(
                            decodeGroup<0, Bits>(windows, alphabet),
                            decodeGroup<1, Bits>(windows, alphabet),
                            decodeGroup<2, Bits>(windows, alphabet),
                            decodeGroup<3, Bits>(windows, alphabet)),
                    make_uint4(
                            decodeGroup<4, Bits>(windows, alphabet),
                            decodeGroup<5, Bits>(windows, alphabet),
                            decodeGroup<6, Bits>(windows, alphabet),
                            decodeGroup<7, Bits>(windows, alphabet)));
        }
    }
    return { head + firstPacket * kPacketElts, head + endPacket * kPacketElts };
}

template <unsigned Bits, unsigned Lanes>
__device__ __forceinline__ PacketOutputRange
decodePackets(const FlatpackRange& run, PacketAlphabet alphabet)
{
    using Packet                          = OutputPacket<Lanes>;
    constexpr unsigned kPackedPacketBytes = sizeof(Packet) * Bits / 8;
    constexpr unsigned kAlignment         = kPackedPacketBytes == sizeof(Packet)
                    ? alignof(Packet)
                    : packetAlignment(kPackedPacketBytes);
    // Route planning bounds the decoded range to one tile or a small run.
    const unsigned head = static_cast<unsigned>(
            min(-reinterpret_cast<uintptr_t>(run.dst_d) & (sizeof(Packet) - 1),
                run.numElts));
    const auto packetAddress =
            reinterpret_cast<uintptr_t>(run.packed_d) + head * Bits / 8;
    if (head * Bits % 8 == 0 && packetAddress % kAlignment == 0) {
        return decodePacketLoop<Bits, Lanes, true>(run, alphabet, head);
    }
    return decodePacketLoop<Bits, Lanes, false>(run, alphabet, head);
}

template <unsigned Lanes>
__device__ __forceinline__ void decodeRun(
        const FlatpackRange& run,
        uint32_t* sharedAlphabet,
        FailureOutputs failure)
{
    const unsigned lane     = threadIdx.x % Lanes;
    const bool validTrailer = detail::hasValidFlatpackTrailer(run);
    if (!validTrailer && lane == 0) {
        detail::reportFlatpackFailure(run, failure);
    }
    if (run.numElts == 0) {
        return;
    }
    const unsigned entries = 1u << run.bitsPerIndex;
    uint32_t seen          = 0;
    const PacketAlphabet lookup{ sharedAlphabet, seen };
    if (validTrailer) {
        // One shared bank per entry within each 32-symbol interval.
        // The high bit identifies invalid selectors without another lookup.
        for (unsigned i = lane; i < entries; i += Lanes) {
            const uint32_t value =
                    i < run.alphabetSize ? run.alphabet_d[i] : kInvalidIndex;
            sharedAlphabet[i] = value;
            if (canShiftAlphabetRows(entries)) {
                const uint32_t tag              = value & kInvalidIndex;
                sharedAlphabet[entries + i]     = ((value & 0xffu) << 8) | tag;
                sharedAlphabet[2 * entries + i] = ((value & 0xffu) << 16) | tag;
            }
        }
        if (run.bitsPerIndex == 1 && lane < 16) {
            const uint32_t a = run.alphabet_d[0];
            const uint32_t b = run.alphabetSize == 2 ? run.alphabet_d[1] : 0;
            uint32_t word    = 0;
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                word |= ((lane & (1u << i)) != 0 ? b : a) << (8 * i);
            }
            sharedAlphabet[entries + lane] = word;
        } else if (run.bitsPerIndex == 2 || run.bitsPerIndex == 3) {
            for (unsigned i = lane; i < entries * entries; i += Lanes) {
                const unsigned low  = i & (entries - 1);
                const unsigned high = i >> run.bitsPerIndex;
                const uint32_t a = low < run.alphabetSize ? run.alphabet_d[low]
                                                          : kInvalidIndex;
                const uint32_t b = high < run.alphabetSize
                        ? run.alphabet_d[high]
                        : kInvalidIndex;
                sharedAlphabet[entries + i] =
                        a | ((b & 0xffu) << 8) | (b & kInvalidIndex);
            }
        }
        if constexpr (Lanes == kWarpThreads) {
            __syncwarp();
        } else {
            __syncthreads();
        }
        PacketOutputRange interior{};
        switch (run.bitsPerIndex) {
            case 1:
                interior = decodePackets<1, Lanes>(run, lookup);
                break;
            case 2:
                interior = decodePackets<2, Lanes>(run, lookup);
                break;
            case 3:
                interior = decodePackets<3, Lanes>(run, lookup);
                break;
            case 4:
                interior = decodePackets<4, Lanes>(run, lookup);
                break;
            case 5:
                interior = decodePackets<5, Lanes>(run, lookup);
                break;
            case 6:
                interior = decodePackets<6, Lanes>(run, lookup);
                break;
            case 7:
                interior = decodePackets<7, Lanes>(run, lookup);
                break;
            case 8:
                interior = decodePackets<8, Lanes>(run, lookup);
                break;
        }
        const unsigned edgeElts = interior.begin
                + static_cast<unsigned>(run.numElts) - interior.end;
        for (unsigned edge = lane; edge < edgeElts; edge += Lanes) {
            const unsigned i = edge < interior.begin
                    ? edge
                    : interior.end + edge - interior.begin;
            run.dst_d[i] =
                    detail::decodeFlatpackByte(run, lookup, i, entries - 1);
        }
        if ((seen & kInvalidIndex) != 0) {
            detail::reportFlatpackFailure(run, failure);
        }
    } else {
        detail::decodeFlatpackRemainder<Lanes>(
                run,
                detail::flatpackWordOutput(run),
                lookup,
                entries - 1,
                false,
                0);
    }
}

constexpr unsigned kWarpRuns       = detail::kFlatpackTinyRunsPerBlock;
constexpr unsigned kGroupedThreads = kWarpRuns * kWarpThreads;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000
// Keep the register budget small enough to fill SM100 with independent
// warps when launching two per CTA.
constexpr unsigned kGroupedMinCtas = 2048 / kGroupedThreads;
#else
constexpr unsigned kGroupedMinCtas = 1024 / kGroupedThreads;
#endif

struct GlobalAlphabet {
    const uint8_t* bytes;
    uint32_t size;
    bool& invalid;

    __device__ uint8_t operator[](uint32_t index) const
    {
        invalid |= index >= size;
        return index < size ? bytes[index] : uint8_t{ 0 };
    }
};

__device__ __forceinline__ void decodeTinyRun(
        const FlatpackRange& run,
        FailureOutputs failure)
{
    const bool validTrailer = detail::hasValidFlatpackTrailer(run);
    bool invalid            = false;
    if (run.numElts != 0) {
        detail::decodeFlatpackRemainder<kWarpThreads>(
                run,
                detail::flatpackWordOutput(run),
                GlobalAlphabet{ run.alphabet_d, run.alphabetSize, invalid },
                (1u << run.bitsPerIndex) - 1,
                validTrailer,
                0);
    }
    if (invalid || (!validTrailer && threadIdx.x == 0)) {
        detail::reportFlatpackFailure(run, failure);
    }
}

__global__
__launch_bounds__(kGroupedThreads, kGroupedMinCtas) void decodeFlatpackWarps(
        const FlatpackRange* descriptors,
        uint32_t numDescriptors,
        FailureOutputs failure)
{
    extern __shared__ uint32_t alphabet[];
    const unsigned slot  = threadIdx.x / kWarpThreads;
    const unsigned warps = blockDim.x / kWarpThreads;
    const size_t stride  = size_t{ gridDim.x } * warps;
    for (size_t i = size_t{ blockIdx.x } * warps + slot; i < numDescriptors;
         i += stride) {
        const auto run = descriptors[i];
        // For a sparse wave, one bounded word per lane avoids staging.
        if (warps == 1
            && run.numElts <= kWarpThreads * detail::kFlatpackGroupElts) {
            decodeTinyRun(run, failure);
        } else {
            decodeRun<kWarpThreads>(
                    run, alphabet + slot * kAlphabetMax, failure);
        }
        if (i + stride < numDescriptors) {
            // Finish readers of this warp's table before its next run.
            __syncwarp();
        }
    }
}

__global__
__launch_bounds__(kCtaThreads, detail::kFlatpackMinCtas) void decodeFlatpackCtas(
        const FlatpackRange* descriptors,
        FailureOutputs failure)
{
    __shared__ uint32_t alphabet[kAlphabetMax];
    auto run = descriptors[blockIdx.x];
    if (gridDim.y > 1) {
        run = detail::flatpackCtaSlice(run);
        if (run.numElts == 0) {
            return;
        }
    }
    decodeRun<kCtaThreads>(run, alphabet, failure);
}

} // namespace

void detail::launchFlatpackRuns(
        const FlatpackRange* descriptors_d,
        uint32_t numDescriptors,
        dim3 grid,
        cudaStream_t stream,
        FlatpackRoute route,
        FailureOutputs failure)
{
    if (route == FlatpackRoute::Warp) {
        const unsigned warps =
                numDescriptors < kFlatpackMinGroupedWarpRuns ? 1 : kWarpRuns;
        ZL_CUDA_CHECK(launchKernel(
                decodeFlatpackWarps,
                grid,
                warps * kWarpThreads,
                warps * kAlphabetMax * sizeof(uint32_t),
                stream,
                descriptors_d,
                numDescriptors,
                failure));
        return;
    }
    ZL_CUDA_CHECK(launchKernel(
            decodeFlatpackCtas,
            grid,
            kCtaThreads,
            0,
            stream,
            descriptors_d,
            failure));
}

} // namespace openzl::gpu
