// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <cuda_runtime_api.h>

#include <cstddef>
#include <memory>
#include <new>
#include <utility>

#include "contrib/gpu/src/common/cuda_error_guard.hpp"
#include "contrib/gpu/src/common/result.hpp"
#include "contrib/gpu/src/decompress/gpu_decompress.hpp"
#include "contrib/gpu/src/decompress/gpu_decompress_cuda.h"
#include "contrib/gpu/src/device/backend.hpp"
#include "contrib/gpu/src/device/cuda_backend.hpp"
#include "openzl/common/errors_internal.h"
#include "openzl/zl_errors.h"

extern "C" ZL_Report ZL_GPU_Device_createCuda(ZL_GPU_Device** out, int ordinal)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_NULL(out, parameter_invalid, "Output device pointer is NULL");
    *out = nullptr;
    openzl::gpu::Result<std::unique_ptr<openzl::gpu::Device>> device =
            openzl::gpu::makeCudaDevice(ordinal);
    ZL_ERR_IF_ERR(device.report());
    auto* const handle =
            new (std::nothrow) ZL_GPU_Device_s{ std::move(device).value() };
    ZL_ERR_IF_NULL(handle, allocation, "Failed to allocate ZL_GPU_Device");
    *out = handle;
    return ZL_returnSuccess();
}

namespace {

/// Calls @p decode with a new context referencing a temporary CUDA device for
/// the calling thread's current CUDA GPU.
template <typename Decode>
ZL_Report withCurrentDeviceDCtx(Decode&& decode)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const cudaError_t pending = openzl::gpu::capturePendingCudaError();
    int ordinal               = 0;
    const cudaError_t devRes  = cudaGetDevice(&ordinal);
    if (devRes != cudaSuccess) {
        openzl::gpu::clearOwnCudaError(pending);
        ZL_ERR(GENERIC, "cudaGetDevice failed: %s", cudaGetErrorString(devRes));
    }
    openzl::gpu::Result<std::unique_ptr<openzl::gpu::Device>> device =
            openzl::gpu::makeCudaDevice(ordinal);
    ZL_ERR_IF_ERR(device.report());
    ZL_GPU_DCtx dctx;
    ZL_ERR_IF_ERR(dctx.dctx.refDevice(*device.value()));
    return decode(&dctx);
}

} // namespace

extern "C" ZL_Report ZL_CUDA_decompress(
        void* const* dsts_d,
        const size_t* dstCapacities,
        size_t* dstSizes,
        const ZL_GPU_Frame* frames,
        size_t numFrames,
        const ZL_GPU_DecodeStatus* status,
        cudaStream_t stream)
{
    return withCurrentDeviceDCtx([&](ZL_GPU_DCtx* dctx) {
        return ZL_GPU_DCtx_decompress(
                dctx,
                dsts_d,
                dstCapacities,
                dstSizes,
                frames,
                numFrames,
                status,
                stream);
    });
}
