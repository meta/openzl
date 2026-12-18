// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_bf16.hpp"

namespace openzl::gpu {

/// Bytes of one f16 element's sign and fraction in the signFrac stream.
constexpr size_t kF16SignFracBytes = 2;

// Pure single-element f16 decode matching core's
// FLTDECON_float16_deconstruct_decode bit-for-bit on all 16-bit signFrac and
// 8-bit exponent values, including non-zero upper bits. signFrac holds one
// element's 16-bit little-endian word: sign in bit 0, fraction in bits 1..10.
ZL_GPU_HOST_DEVICE_INLINE uint16_t
decodeF16Elt(uint8_t exponent, uint16_t signFrac)
{
    const uint16_t frac = static_cast<uint16_t>(signFrac >> 1);
    const uint16_t sign = static_cast<uint16_t>(signFrac << 15);
    const uint16_t expnt =
            static_cast<uint16_t>(static_cast<uint16_t>(exponent) << 10);
    return static_cast<uint16_t>(sign | expnt | frac);
}

// Reads the 16-bit signFrac of one element at p, little-endian.
ZL_GPU_HOST_DEVICE_INLINE uint16_t readF16SignFrac(const uint8_t* p)
{
    return static_cast<uint16_t>(
            static_cast<uint16_t>(p[0])
            | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8));
}

} // namespace openzl::gpu
