// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <cstddef>
#include <memory>
#include <new>
#include <utility>

#include "contrib/gpu/src/decompress/gpu_decompress.hpp"
#include "contrib/gpu/src/decompress/gpu_decompress_cuda.h"
#include "contrib/gpu/src/device/cuda_device.hpp"
#include "contrib/gpu/src/device/device.hpp"
#include "openzl/common/errors_internal.h"

extern "C" ZL_GPU_Device* ZL_GPU_Device_createCuda(void)
{
    std::unique_ptr<openzl::gpu::Device> device =
            openzl::gpu::makeCurrentCudaDevice();
    if (device == nullptr) {
        return nullptr;
    }
    return new (std::nothrow) ZL_GPU_Device_s{ std::move(device) };
}

namespace {

/// Calls @p decode with a new context that references a device for the
/// current CUDA device.
template <typename Decode>
ZL_Report withCurrentDeviceDCtx(Decode&& decode)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const std::unique_ptr<openzl::gpu::Device> device =
            openzl::gpu::makeCurrentCudaDevice();
    if (device == nullptr) {
        ZL_ERR(allocation, "GPU decompression allocation failed");
    }
    ZL_GPU_DCtx dctx;
    dctx.dctx.refDevice(*device);
    return decode(&dctx);
}

} // namespace

extern "C" ZL_Report ZL_CUDA_decompress(
        void* dst_d,
        size_t dstCapacity,
        const void* src_d,
        size_t srcSize,
        cudaStream_t stream)
{
    return withCurrentDeviceDCtx([&](ZL_GPU_DCtx* dctx) {
        return ZL_GPU_DCtx_decompress(
                dctx, dst_d, dstCapacity, src_d, srcSize, stream);
    });
}

extern "C" ZL_Report ZL_CUDA_decompressFrames(
        void* const* dsts_d,
        const size_t* dstCapacities,
        size_t* dstSizes,
        const ZL_GPU_Frame* frames,
        size_t numFrames,
        cudaStream_t stream)
{
    return withCurrentDeviceDCtx([&](ZL_GPU_DCtx* dctx) {
        return ZL_GPU_DCtx_decompressFrames(
                dctx,
                dsts_d,
                dstCapacities,
                dstSizes,
                frames,
                numFrames,
                stream);
    });
}
