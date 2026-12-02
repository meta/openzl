// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_element_range.hpp"

namespace openzl::gpu {

// The arrays of one bf16 float_deconstruct codec run, or of one slice of it.
// dst must be 2-byte aligned. The bf16 kernel uses vector loads and stores when
// exponent and signFrac are 4-byte aligned and dst is 8-byte aligned, and
// element loads and stores otherwise.
using Bf16DeconElementRange = FloatDeconElementRangeOf<uint16_t, 1>;

// Canonical single element decode
ZL_GPU_HOST_DEVICE_INLINE uint16_t
decodeBf16Elt(uint8_t exponent, uint8_t signFrac)
{
    const uint16_t sign  = (uint16_t)(signFrac << 15);
    const uint16_t expnt = (uint16_t)(exponent << 7);
    const uint16_t frac  = (uint16_t)(signFrac >> 1);
    return sign | expnt | frac;
}

} // namespace openzl::gpu
