// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_element_range.hpp"

namespace openzl::gpu {

/// Bytes of one f32 element's sign and fraction in the signFrac stream.
constexpr size_t kF32SignFracBytes = 3;

// The arrays of one f32 float_deconstruct codec run, or of one slice of it.
// dst must be 4-byte aligned. The f32 kernel uses vector loads and stores when
// exponent and signFrac are 4-byte aligned and dst is 16-byte aligned, and
// element loads and stores otherwise.
using F32DeconElementRange =
        FloatDeconElementRangeOf<uint32_t, kF32SignFracBytes>;

// Canonical single element decode. signFrac holds one element's 24 bits, read
// little-endian as core writes them: the sign in bit 0, the fraction above it.
ZL_GPU_HOST_DEVICE_INLINE uint32_t
decodeF32Elt(uint8_t exponent, uint32_t signFrac)
{
    return ((uint32_t)exponent << 23) | (signFrac << 31) | (signFrac >> 1);
}

// Reads the 24-bit signFrac of one element at p, little-endian.
ZL_GPU_HOST_DEVICE_INLINE uint32_t readF32SignFrac(const uint8_t* p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
}

} // namespace openzl::gpu
