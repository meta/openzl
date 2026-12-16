// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

// How a CUDA decode kernel reports bad data to the failure outputs of its call.
// The contract is on `ZL_GPU_DCtx_decompress`, and each kernel gets the outputs
// from `DecodeKernel::launch`.

#include <cstdint>

#include <cuda_runtime.h>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/failure_report.hpp"
#include "openzl/zl_errors.h"

namespace openzl::gpu {

#if defined(__CUDACC__)
/**
 * Lowers the 64-bit word at @p p, an address in global memory, to @p value
 * with one relaxed reduction at device scope. A generic atomic minimum would
 * also emit, at each call site, a path for shared memory that emulates the
 * minimum with a compare-and-swap loop.
 */
__device__ inline void minimumInGlobalMemory(uint64_t* p, uint64_t value)
{
    asm volatile(
            "{\n\t.reg .u64 g;\n\tcvta.to.global.u64 g, %0;\n\t"
            "red.relaxed.gpu.global.min.u64 [g], %1;\n\t}"
            :
            : "l"(p), "l"(value)
            : "memory");
}

/**
 * Reports bad data with @p code in frame @p frameIndex to @p failure, from the
 * run of rank @p rank (see @c CodecRunInfo::reportRank). Any thread can call
 * this function any number of times. The kernel does not read the word or the
 * statuses, and does not stop when it reports.
 *
 * The report is one atomic minimum on the frame's word of the call's report
 * state, and the end of the call writes the statuses and the word from that
 * state (see @c common/failure_report.hpp). So the frame's entry ends with the
 * code of the frame's report of the lowest rank, the lower code among reports
 * of one rank, and the failure word ends with the code of the lowest frame
 * that failed, unless the word holds a report of an earlier call that shares
 * it. Neither depends on the order of the reports. One atomic keeps the code
 * of the kernels that report small, so their registers and their speed stay
 * the same.
 */
__device__ inline void reportDecodeFailure(
        const FailureOutputs& failure,
        ZL_ErrorCode code,
        uint32_t frameIndex,
        uint64_t rank)
{
    minimumInGlobalMemory(
            failure.reports_d + failure_report::kFirstReportWord + frameIndex,
            failure_report::reportOf(rank, failure_report::reportedCode(code)));
}
#endif // defined(__CUDACC__)

} // namespace openzl::gpu
