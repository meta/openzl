// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

// Kept free of CUDA headers so host code shares the range descriptor and pure
// element decode with the CUDA kernels.
#if defined(__CUDACC__)
#    define ZL_GPU_HOST_DEVICE_INLINE __host__ __device__ __forceinline__
#else
#    define ZL_GPU_HOST_DEVICE_INLINE inline
#endif

namespace openzl::gpu {

// Arrays of one bf16 float_deconstruct run. All pointers are device pointers.
// dst must be 2-byte aligned.
struct Bf16DeconElementRange {
    const uint8_t* exponent;
    const uint8_t* signFrac;
    uint16_t* dst;
    size_t nbElts;
};

// Pure single-element bf16 decode matching core's
// FLTDECON_bfloat16_deconstruct_decode bit-for-bit.
ZL_GPU_HOST_DEVICE_INLINE uint16_t
decodeBf16Elt(uint8_t exponent, uint8_t signFrac)
{
    const uint16_t frac  = (uint16_t)(signFrac >> 1);
    const uint16_t sign  = (uint16_t)((uint16_t)signFrac << 15);
    const uint16_t expnt = (uint16_t)((uint16_t)exponent << 7);
    return (uint16_t)(sign | expnt | frac);
}

} // namespace openzl::gpu
