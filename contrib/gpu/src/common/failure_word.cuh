// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

// How a decode kernel reports bad data to the failure word of its call. The
// contract of the word is on `ZL_GPU_DCtx_decompress`, and each kernel gets
// the word from `DecodeKernel::launch`.

#include <cstdint>

#include <cuda_runtime.h>

#include "openzl/zl_errors.h"

namespace openzl::gpu {

/**
 * The failure word value that reports bad data with @p code in frame
 * @p frameIndex of a call: the code in the high 32 bits, and the frame index
 * in the low 32 bits. A @p code of `ZL_ErrorCode_no_error` becomes
 * `ZL_ErrorCode_GENERIC`, so a report is never 0.
 */
__host__ __device__ constexpr uint64_t failureWordValue(
        ZL_ErrorCode code,
        uint32_t frameIndex)
{
    const auto reported = static_cast<uint32_t>(
            code == ZL_ErrorCode_no_error ? ZL_ErrorCode_GENERIC : code);
    return (static_cast<uint64_t>(reported) << 32) | frameIndex;
}

// atomicCAS exists only in CUDA compilation, so host code can use
// failureWordValue alone.
#if defined(__CUDACC__)
/**
 * Reports bad data with @p code in frame @p frameIndex to @p failure, the
 * failure word of the call. One device-scope compare-and-swap sets the word
 * only if it holds 0. So the first report stays, also a report of an earlier
 * call that shares the word. Any thread can call this function any number of
 * times. The kernel does not read the word in other ways, and does not stop
 * when the word is set.
 */
__device__ inline void
reportDecodeFailure(uint64_t* failure, ZL_ErrorCode code, uint32_t frameIndex)
{
    atomicCAS(
            reinterpret_cast<unsigned long long*>(failure),
            0ULL,
            static_cast<unsigned long long>(
                    failureWordValue(code, frameIndex)));
}
#endif // defined(__CUDACC__)

} // namespace openzl::gpu
