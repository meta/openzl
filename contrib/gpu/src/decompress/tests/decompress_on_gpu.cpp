// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/decompress/tests/decompress_on_gpu.h"

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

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
    const std::string& src           = frame;
    const DevicePtr<std::byte> src_d = deviceAlloc<std::byte>(src.size());
    ZL_CUDA_CHECK(cudaMemcpy(
            src_d.get(), src.data(), src.size(), cudaMemcpyHostToDevice));
    // An empty output still gets a valid address.
    const DevicePtr<std::byte> dst_d =
            deviceAlloc<std::byte>(std::max<size_t>(dstCapacity, 1));
    const ZL_Report result =
            decompress(dst_d.get(), dstCapacity, src_d.get(), src.size());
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
                const ZL_GPU_Frame source{ .src_d   = src_d,
                                           .src_h   = nullptr,
                                           .srcSize = size };
                return ZL_CUDA_decompress(
                        &dst_d, &capacity, nullptr, &source, 1, nullptr);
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
                const ZL_GPU_Frame source{ .src_d   = src_d,
                                           .src_h   = nullptr,
                                           .srcSize = size };
                return ZL_GPU_DCtx_decompress(
                        dctx, &dst_d, &capacity, nullptr, &source, 1, nullptr);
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
    const ZL_Report result = ZL_CUDA_decompress(
            dsts_d, &dstCapacity, nullptr, &source, 1, nullptr);
    return finishDecode(result, dst_d, code);
}

std::vector<std::string> decompressFramesOnGpu(
        const std::vector<std::string>& frames,
        const std::vector<size_t>& dstCapacities,
        ZL_ErrorCode& code)
{
    std::vector<DevicePtr<std::byte>> srcs;
    std::vector<DevicePtr<std::byte>> dsts;
    std::vector<ZL_GPU_Frame> sources;
    std::vector<void*> dsts_d;
    for (size_t i = 0; i < frames.size(); ++i) {
        const std::string& src = frames[i];
        srcs.push_back(deviceAlloc<std::byte>(src.size()));
        ZL_CUDA_CHECK(cudaMemcpy(
                srcs.back().get(),
                src.data(),
                src.size(),
                cudaMemcpyHostToDevice));
        dsts.push_back(
                deviceAlloc<std::byte>(std::max<size_t>(dstCapacities[i], 1)));
        sources.push_back(
                { .src_d   = srcs.back().get(),
                  .src_h   = nullptr,
                  .srcSize = src.size() });
        dsts_d.push_back(dsts.back().get());
    }
    std::vector<size_t> dstSizes(frames.size());
    const ZL_Report result = ZL_CUDA_decompress(
            dsts_d.data(),
            dstCapacities.data(),
            dstSizes.data(),
            sources.data(),
            frames.size(),
            nullptr);
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    code = ZL_errorCode(result);
    if (ZL_isError(result)) {
        return {};
    }
    std::vector<std::string> decoded;
    for (size_t i = 0; i < frames.size(); ++i) {
        std::string dst_h(dstSizes[i], '\0');
        ZL_CUDA_CHECK(cudaMemcpy(
                dst_h.data(),
                dsts[i].get(),
                dst_h.size(),
                cudaMemcpyDeviceToHost));
        decoded.push_back(std::move(dst_h));
    }
    return decoded;
}

} // namespace openzl::gpu::testkit
