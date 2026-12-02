// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstdint>

// Tags for the element types that decoded streams hold. A kernel template
// takes one as its parameter, as in FloatDeconstructKernel<BFloat16>, and each
// codec specializes its own traits for the tags it supports. The tags hold
// only what every codec agrees on, so they need no CUDA headers.

namespace openzl::gpu {

/// bfloat16: 1 sign bit, 8 exponent bits, 7 fraction bits.
struct BFloat16 {
    using Bits                         = uint16_t;
    static constexpr const char* kName = "bf16";
};

/// IEEE 754 binary32.
struct Float32 {
    using Bits                         = uint32_t;
    static constexpr const char* kName = "f32";
};

} // namespace openzl::gpu
