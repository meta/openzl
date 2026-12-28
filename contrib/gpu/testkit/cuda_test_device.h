// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cuda_runtime.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "contrib/gpu/src/common/result.hpp"
#include "contrib/gpu/src/device/backend.hpp"
#include "contrib/gpu/src/device/cuda_backend.hpp"
#include "openzl/zl_errors.h"

namespace openzl::gpu::testkit {

/**
 * Creates an immutable CUDA @c Device for the caller's current CUDA ordinal.
 *
 * Throws @c std::runtime_error instead of returning null if querying the
 * current CUDA device or constructing the device fails.
 */
inline std::unique_ptr<Device> makeCurrentCudaTestDevice()
{
    int ordinal              = 0;
    const cudaError_t devErr = cudaGetDevice(&ordinal);
    if (devErr != cudaSuccess) {
        throw std::runtime_error(
                std::string("cudaGetDevice failed: ")
                + cudaGetErrorString(devErr));
    }
    Result<std::unique_ptr<Device>> created = makeCudaDevice(ordinal);
    if (created.isError()) {
        throw std::runtime_error(
                std::string("makeCudaDevice failed: ")
                + ZL_ErrorCode_toString(ZL_errorCode(created.report())));
    }
    return std::move(created).value();
}

/**
 * Binds @p native (default @c nullptr) on @p device, throwing
 * @c std::runtime_error if stream binding fails.
 */
inline Stream bindCudaTestStream(
        const Device& device,
        cudaStream_t native = nullptr)
{
    const Result<Stream> bound = device.bindStream(native);
    if (bound.isError()) {
        throw std::runtime_error(
                std::string("Device::bindStream failed: ")
                + ZL_ErrorCode_toString(ZL_errorCode(bound.report())));
    }
    return bound.value();
}

} // namespace openzl::gpu::testkit
