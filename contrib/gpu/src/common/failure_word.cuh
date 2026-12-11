// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

// How a CUDA decode kernel reports bad data to the failure outputs of its call.
// The contract is on `ZL_GPU_DCtx_decompress`, and each kernel gets the outputs
// from `DecodeKernel::launch`.

#include <cstdint>

#include <cuda_runtime.h>

#if defined(__CUDACC__)
#    include <cuda/atomic>
#endif

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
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

#if defined(__CUDACC__)
/**
 * Reports bad data with @p code in frame @p frameIndex to @p failure. One
 * device-scope compare-and-swap sets the word only if it holds 0, so the first
 * report stays, also a report of an earlier call that shares the word. A
 * second compare-and-swap sets the frame's entry to the code only if it holds
 * 0. Any thread can call this function any number of times. The kernel does not
 * read the word or the statuses in other ways, and does not stop when they are
 * set.
 */
__device__ inline void reportDecodeFailure(
        const FailureOutputs& failure,
        ZL_ErrorCode code,
        uint32_t frameIndex)
{
    const uint64_t value = failureWordValue(code, frameIndex);
    uint64_t clearWord   = 0;
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(*failure.word_d)
            .compare_exchange_strong(
                    clearWord, value, cuda::memory_order_relaxed);
    uint32_t clearStatus = 0;
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
            failure.frameStatuses_d[frameIndex])
            .compare_exchange_strong(
                    clearStatus,
                    static_cast<uint32_t>(value >> 32),
                    cuda::memory_order_relaxed);
}
#endif // defined(__CUDACC__)

} // namespace openzl::gpu
