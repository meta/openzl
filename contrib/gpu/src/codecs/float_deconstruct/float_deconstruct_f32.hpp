// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_bf16.hpp"

namespace openzl::gpu {

/// Bytes of one f32 element's sign and fraction in the signFrac stream.
constexpr size_t kF32SignFracBytes = 3;

// Pure single-element f32 decode matching core's
// FLTDECON_float32_deconstruct_decode bit-for-bit. signFrac holds one
// element's 24 bits read little-endian: sign in bit 0, fraction in bits 1..23.
ZL_GPU_HOST_DEVICE_INLINE uint32_t
decodeF32Elt(uint8_t exponent, uint32_t signFrac)
{
    return (static_cast<uint32_t>(exponent) << 23) | (signFrac << 31)
            | (signFrac >> 1);
}

// Reads the 24-bit signFrac of one element at p, little-endian.
ZL_GPU_HOST_DEVICE_INLINE uint32_t readF32SignFrac(const uint8_t* p)
{
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8)
            | (static_cast<uint32_t>(p[2]) << 16);
}

} // namespace openzl::gpu
