// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/decompress/tests/decompress_on_gpu.h"

#include <algorithm>
#include <cstddef>

#include <cuda_runtime.h>

#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/decompress/gpu_decompress_cuda.h"

namespace openzl::gpu::testkit {
namespace {

/// Waits for the decode, sets @p code, and copies the output to the host.
std::string finishDecode(
        ZL_Report result,
        const DevicePtr<std::byte>& dst_d,
        ZL_ErrorCode& code)
{
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    code = ZL_errorCode(result);
    if (ZL_isError(result)) {
        return {};
    }
    std::string dst_h(ZL_validResult(result), '\0');
    ZL_CUDA_CHECK(cudaMemcpy(
            dst_h.data(), dst_d.get(), dst_h.size(), cudaMemcpyDeviceToHost));
    return dst_h;
}

/**
 * Copies @p frame to device memory, decodes it with @p decompress into a
 * device buffer of @p dstCapacity bytes, and returns the decoded bytes.
 */
template <typename Decompress>
std::string decompressDeviceFrame(
        const std::string& frame,
        size_t dstCapacity,
        ZL_ErrorCode& code,
        Decompress&& decompress)
{
    const DevicePtr<std::byte> src_d = deviceAlloc<std::byte>(frame.size());
    ZL_CUDA_CHECK(cudaMemcpy(
            src_d.get(), frame.data(), frame.size(), cudaMemcpyHostToDevice));
    // An empty output still gets a valid address.
    const DevicePtr<std::byte> dst_d =
            deviceAlloc<std::byte>(std::max<size_t>(dstCapacity, 1));
    const ZL_Report result =
            decompress(dst_d.get(), dstCapacity, src_d.get(), frame.size());
    return finishDecode(result, dst_d, code);
}

} // namespace

std::string decompressOnGpu(
        const std::string& frame,
        size_t dstCapacity,
        ZL_ErrorCode& code)
{
    return decompressDeviceFrame(
            frame,
            dstCapacity,
            code,
            [](void* dst_d, size_t capacity, const void* src_d, size_t size) {
                return ZL_CUDA_decompress(
                        dst_d, capacity, src_d, size, nullptr);
            });
}

std::string decompressOnGpuWithDCtx(
        ZL_GPU_DCtx* dctx,
        const std::string& frame,
        size_t dstCapacity,
        ZL_ErrorCode& code)
{
    return decompressDeviceFrame(
            frame,
            dstCapacity,
            code,
            [dctx](void* dst_d,
                   size_t capacity,
                   const void* src_d,
                   size_t size) {
                return ZL_GPU_DCtx_decompress(
                        dctx, dst_d, capacity, src_d, size, nullptr);
            });
}

std::string decompressHostFrameOnGpu(
        const std::string& frame,
        size_t dstCapacity,
        ZL_ErrorCode& code)
{
    const DevicePtr<std::byte> dst_d =
            deviceAlloc<std::byte>(std::max<size_t>(dstCapacity, 1));
    void* const dsts_d[] = { dst_d.get() };
    const ZL_GPU_Frame source{
        .src_d   = nullptr,
        .src_h   = frame.data(),
        .srcSize = frame.size(),
    };
    const ZL_Report result = ZL_CUDA_decompressFrames(
            dsts_d, &dstCapacity, nullptr, &source, 1, nullptr);
    return finishDecode(result, dst_d, code);
}

} // namespace openzl::gpu::testkit
