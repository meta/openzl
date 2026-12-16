// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

// Device loads and stores of one little-endian value of 1, 2, 4, or 8 bytes,
// for element-wise kernels whose element width is a run parameter.

#include <cstdint>

#include <cuda_runtime.h>

namespace openzl::gpu {

/// The @p w-byte little-endian value at @p p, which a frame can store at any
/// offset.
__device__ __forceinline__ uint64_t loadWidth(const uint8_t* p, uint32_t w)
{
    if ((reinterpret_cast<uintptr_t>(p) & (w - 1)) != 0) {
        uint64_t v = 0;
        for (uint32_t k = 0; k < w; ++k) {
            v |= (uint64_t)p[k] << (8 * k);
        }
        return v;
    }
    switch (w) {
        case 1:
            return *p;
        case 2:
            return *reinterpret_cast<const uint16_t*>(p);
        case 4:
            return *reinterpret_cast<const uint32_t*>(p);
        default:
            return *reinterpret_cast<const uint64_t*>(p);
    }
}

/// Stores the low @p w bytes of @p v at @p p, which must be aligned to @p w.
__device__ __forceinline__ void storeWidth(uint8_t* p, uint32_t w, uint64_t v)
{
    switch (w) {
        case 1:
            *p = (uint8_t)v;
            break;
        case 2:
            *reinterpret_cast<uint16_t*>(p) = (uint16_t)v;
            break;
        case 4:
            *reinterpret_cast<uint32_t*>(p) = (uint32_t)v;
            break;
        default:
            *reinterpret_cast<uint64_t*>(p) = v;
            break;
    }
}

} // namespace openzl::gpu
