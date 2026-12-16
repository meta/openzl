// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime_api.h>

namespace openzl::gpu {

/**
 * Enqueues the initial statuses of a call on @p stream: entry i of
 * @p frameStatuses_d gets @p frameStatuses_h[i], or 0 without a host array.
 * Without report state (@p reports_d null), @p failure_d gets
 * @p planningFailure if it is not 0 and the word holds 0. With it, the call's
 * report state is cleared and keeps @p planningFailure, and the end of the
 * call writes the word (see @c common/failure_report.hpp). When every frame
 * planned, only the report state is cleared, because the end of the call
 * writes every status.
 */
cudaError_t initializeCudaDecodeStatuses(
        uint32_t* frameStatuses_d,
        const uint32_t* frameStatuses_h,
        size_t frameCount,
        uint64_t* failure_d,
        uint64_t planningFailure,
        uint64_t* reports_d,
        cudaStream_t stream);

/**
 * Enqueues on @p stream the last step of a call with report state
 * @p reports_d: entry i of @p frameStatuses_d gets the code of frame i's
 * report, or 0 if it has none and every frame planned, and @p failure_d, if it
 * holds 0, gets the lowest frame that failed in planning or in a kernel (see
 * @c common/failure_report.hpp).
 */
cudaError_t finishCudaDecodeStatuses(
        uint32_t* frameStatuses_d,
        size_t frameCount,
        uint64_t* failure_d,
        const uint64_t* reports_d,
        cudaStream_t stream);

} // namespace openzl::gpu
