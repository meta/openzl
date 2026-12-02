// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

// Device bit operations, the GPU counterpart of OpenZL's shared/bits.h.

#include <cstdint>

#include <cuda_runtime.h>

namespace openzl::gpu {

/// The index of the highest set bit of @p v, which must not be 0.
__device__ __forceinline__ int highbit32(uint32_t v)
{
    return 31 - __clz(v);
}

} // namespace openzl::gpu
