// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

// Kept free of CUDA headers so that host code shares the range descriptors and
// element decode with the kernels.
#if defined(__CUDACC__)
#    define ZL_GPU_HOST_DEVICE_INLINE __host__ __device__ __forceinline__
#else
#    define ZL_GPU_HOST_DEVICE_INLINE inline
#endif

namespace openzl::gpu {

/**
 * The arrays of one float_deconstruct codec run of @p Word elements, or of one
 * slice of it, whose signFrac stream holds @p kSignFracBytes bytes for each
 * element. All pointers are device pointers, and dst must be aligned for
 * @p Word.
 */
template <typename Word, size_t kSignFracBytes>
struct FloatDeconElementRangeOf {
    using Element                          = Word;
    static constexpr size_t kSignFracWidth = kSignFracBytes;

    const uint8_t* exponent;
    const uint8_t* signFrac;
    Word* dst;
    size_t nbElts;

    // Peels the first min(n, nbElts) elements off as a new slice and advances
    // *this past them, advancing device pointers only (no data copy).
    FloatDeconElementRangeOf peel(size_t n)
    {
        n                              = n < nbElts ? n : nbElts;
        FloatDeconElementRangeOf slice = *this;
        slice.nbElts                   = n;
        exponent += n;
        signFrac += n * kSignFracBytes;
        dst += n;
        nbElts -= n;
        return slice;
    }
};

} // namespace openzl::gpu
