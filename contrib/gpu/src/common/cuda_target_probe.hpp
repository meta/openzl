// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cuda_runtime_api.h>

#include <optional>

#include "contrib/gpu/src/common/cuda_target.hpp"

namespace openzl::gpu {
namespace {

/**
 * Queries hardware compute capability and CUDA runtime version for @p ordinal,
 * returning the CUDA status code directly.
 *
 * Rejects negative ordinals and ordinals >= @c cudaGetDeviceCount() with
 * @c cudaErrorInvalidDevice before calling @c cudaDeviceGetAttribute, so an
 * out-of-range ordinal never overwrites a distinct pending caller CUDA error.
 * Inspects direct return codes from CUDA queries so a pre-existing pending
 * caller error does not block the query and is never cleared. On query failure,
 * clears the thread's error slot only when no caller error was pending
 * beforehand. Internal linkage prevents symbol interposition across separately
 * linked static CUDA runtimes.
 */
inline cudaError_t queryCudaTargetStatus(
        int ordinal,
        CudaTarget& target) noexcept
{
    if (ordinal < 0) {
        return cudaErrorInvalidDevice;
    }
    const cudaError_t pending = cudaPeekAtLastError();
    int deviceCount           = 0;
    cudaError_t err           = cudaGetDeviceCount(&deviceCount);
    if (err != cudaSuccess) {
        if (pending == cudaSuccess && cudaPeekAtLastError() != cudaSuccess) {
            (void)cudaGetLastError();
        }
        return err;
    }
    if (ordinal >= deviceCount) {
        return cudaErrorInvalidDevice;
    }
    int major   = 0;
    int minor   = 0;
    int runtime = 0;
    err         = cudaDeviceGetAttribute(
            &major, cudaDevAttrComputeCapabilityMajor, ordinal);
    if (err == cudaSuccess) {
        err = cudaDeviceGetAttribute(
                &minor, cudaDevAttrComputeCapabilityMinor, ordinal);
    }
    if (err == cudaSuccess) {
        err = cudaRuntimeGetVersion(&runtime);
    }
    if (err != cudaSuccess) {
        if (pending == cudaSuccess && cudaPeekAtLastError() != cudaSuccess) {
            (void)cudaGetLastError();
        }
        return err;
    }
    target = CudaTarget{ major, minor, runtime };
    return cudaSuccess;
}

/**
 * Probes hardware compute capability and CUDA runtime version for @p ordinal.
 *
 * Delegates to @c queryCudaTargetStatus: a pre-existing pending caller CUDA
 * error does not block the query and is never cleared, and query failures clear
 * only this call's own error. Internal linkage prevents symbol interposition
 * across separately linked static CUDA runtimes.
 */
inline std::optional<CudaTarget> probeCudaTarget(int ordinal) noexcept
{
    CudaTarget target{};
    if (queryCudaTargetStatus(ordinal, target) != cudaSuccess) {
        return std::nullopt;
    }
    return target;
}

/**
 * Probes hardware compute capability and CUDA runtime version for the calling
 * thread's current CUDA device.
 *
 * Calls @c cudaGetDevice directly and delegates to @c probeCudaTarget: a
 * pre-existing pending caller CUDA error does not block the query and is never
 * cleared, and query failures clear only this call's own error. Internal
 * linkage prevents symbol interposition across separately linked static CUDA
 * runtimes.
 */
inline std::optional<CudaTarget> probeCurrentCudaTarget() noexcept
{
    const cudaError_t pending = cudaPeekAtLastError();
    int ordinal               = 0;
    if (cudaGetDevice(&ordinal) != cudaSuccess) {
        if (pending == cudaSuccess && cudaPeekAtLastError() != cudaSuccess) {
            (void)cudaGetLastError();
        }
        return std::nullopt;
    }
    return probeCudaTarget(ordinal);
}

} // namespace
} // namespace openzl::gpu
