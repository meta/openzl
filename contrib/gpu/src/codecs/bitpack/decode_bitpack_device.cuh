// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace openzl::gpu::detail {

// Each lane supplies one loaded word; all lanes extract their own field.
__device__ __forceinline__ uint32_t unpackWarpField(
        uint32_t word,
        unsigned firstWord,
        unsigned shift,
        uint32_t mask,
        bool mayCross)
{
    constexpr unsigned kAllLanes = 0xffffffffu;
    const uint32_t lo            = __shfl_sync(kAllLanes, word, firstWord);
    uint32_t value;
    if (mayCross) {
        // If this wraps, the field ends in lo and the mask discards hi.
        const uint32_t hi = __shfl_sync(kAllLanes, word, (firstWord + 1) % 32);
        value             = __funnelshift_r(lo, hi, shift);
    } else {
        value = lo >> shift;
    }
    return value & mask;
}

// Expand four packed fields into four output bytes in a register.
template <unsigned Bits>
__device__ __forceinline__ uint32_t expandByteFields(uint32_t packed)
{
    static_assert(Bits > 0 && Bits <= 8);
    constexpr uint32_t kField = (1u << Bits) - 1;
    if constexpr (2 * Bits <= 8) {
        // Split the two pairs into halfwords, then spread each pair.
        constexpr unsigned kPairBits  = 2 * Bits;
        constexpr uint32_t kPair      = (1u << kPairBits) - 1;
        constexpr uint32_t kEvenBytes = kField * 0x00010001u;
        const uint32_t pairs          = (packed & kPair)
                | ((packed << (16 - kPairBits)) & (kPair << 16));
        const uint32_t shifted = pairs << (8 - Bits);
        if constexpr (kPairBits == 8) {
            return (pairs & kEvenBytes) | (shifted & (kEvenBytes << 8));
        } else {
            return (pairs | shifted) & (kField * 0x01010101u);
        }
    } else {
        uint32_t result = 0;
#pragma unroll
        for (unsigned byte = 0; byte < 4; ++byte) {
            result |= (packed << (byte * (8 - Bits))) & (kField << (byte * 8));
        }
        return result;
    }
}

template <unsigned Bits, unsigned OutputWord, size_t Words>
__device__ __forceinline__ uint32_t
unpackByteWord(const uint32_t (&words)[Words])
{
    constexpr unsigned kFieldBits = 4 * Bits;
    constexpr unsigned kStart     = OutputWord * kFieldBits;
    constexpr unsigned kWord      = kStart / 32;
    constexpr unsigned kShift     = kStart % 32;
    static_assert(kStart + kFieldBits <= Words * 32);
    if constexpr (kShift + kFieldBits > 32) {
        return expandByteFields<Bits>(
                __funnelshift_r(words[kWord], words[kWord + 1], kShift));
    } else {
        return expandByteFields<Bits>(words[kWord] >> kShift);
    }
}

// The caller loads a bounded window with the first field at bit zero.
template <unsigned Bits, unsigned FirstWord = 0, size_t Words>
__device__ __forceinline__ uint4
unpackBytePacket(const uint32_t (&words)[Words])
{
    return make_uint4(
            unpackByteWord<Bits, FirstWord>(words),
            unpackByteWord<Bits, FirstWord + 1>(words),
            unpackByteWord<Bits, FirstWord + 2>(words),
            unpackByteWord<Bits, FirstWord + 3>(words));
}

} // namespace openzl::gpu::detail
