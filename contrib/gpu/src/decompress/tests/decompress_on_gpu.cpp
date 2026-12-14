// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/decompress/tests/decompress_on_gpu.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/decompress/gpu_decompress_cuda.h"

namespace openzl::gpu::testkit {
namespace {

/// A failure word in device memory that holds 0 before any later work starts.
DevicePtr<uint64_t> clearedFailureWord()
{
    DevicePtr<uint64_t> failure_d = deviceAlloc<uint64_t>(1);
    ZL_CUDA_CHECK(cudaMemset(failure_d.get(), 0, sizeof(uint64_t)));
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    return failure_d;
}

/**
 * Waits for the decode and sets @p code, as a caller that reads the result
 * does: the error of @p result, else the code of the first frame in
 * @p statuses that the call rejected, else the code in the failure word at
 * @p failure_d, else no error.
 *
 * @returns Whether the decode succeeded.
 */
bool finishDecode(
        ZL_Report result,
        const std::vector<uint32_t>& statuses,
        const DevicePtr<uint64_t>& failure_d,
        ZL_ErrorCode& code)
{
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    code = ZL_errorCode(result);
    if (ZL_isError(result)) {
        return false;
    }
    for (const uint32_t status : statuses) {
        if (status != 0) {
            code = static_cast<ZL_ErrorCode>(status);
            return false;
        }
    }
    uint64_t failure = 0;
    ZL_CUDA_CHECK(cudaMemcpy(
            &failure,
            failure_d.get(),
            sizeof(failure),
            cudaMemcpyDeviceToHost));
    if (!ZL_GPU_failureIsSet(failure)) {
        return true;
    }
    // A kernel never writes code 0, but a set word must still fail the decode.
    const ZL_ErrorCode failureCode = ZL_GPU_failureCode(failure);
    code = failureCode == ZL_ErrorCode_no_error ? ZL_ErrorCode_GENERIC
                                                : failureCode;
    return false;
}

/**
 * Waits for the decode, sets @p code as @c finishDecode does, and copies the
 * @p dstSize bytes of the output to the host.
 */
std::string finishDecode(
        ZL_Report result,
        uint32_t status,
        const DevicePtr<std::byte>& dst_d,
        size_t dstSize,
        const DevicePtr<uint64_t>& failure_d,
        ZL_ErrorCode& code)
{
    if (!finishDecode(result, { status }, failure_d, code)) {
        return {};
    }
    std::string dst_h(dstSize, '\0');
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
    const DevicePtr<uint64_t> failure_d  = clearedFailureWord();
    const DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(1);
    uint32_t frameStatus                 = 0;
    size_t dstSize                       = 0;
    ZL_GPU_DecodeStatus status{ .failure_d       = failure_d.get(),
                                .frameStatuses_d = statuses_d.get(),
                                .cpuFallback_h   = &frameStatus };
    const ZL_Report result = decompress(
            dst_d.get(),
            dstCapacity,
            &dstSize,
            src_d.get(),
            src.size(),
            &status);
    return finishDecode(result, frameStatus, dst_d, dstSize, failure_d, code);
}

} // namespace

std::string decompressOnGpu(
        const std::string& frame,
        size_t dstCapacity,
        ZL_ErrorCode& code)
{
    const CudaStream stream;
    return decompressDeviceFrame(
            frame,
            dstCapacity,
            code,
            [&stream](
                    void* dst_d,
                    size_t capacity,
                    size_t* dstSize,
                    const void* src_d,
                    size_t size,
                    ZL_GPU_DecodeStatus* status) {
                const ZL_GPU_Frame source{ .src_d   = src_d,
                                           .src_h   = nullptr,
                                           .srcSize = size };
                return ZL_CUDA_decompress(
                        &dst_d,
                        &capacity,
                        dstSize,
                        &source,
                        1,
                        status,
                        stream.get());
            });
}

std::string decompressOnGpuWithDCtx(
        ZL_GPU_DCtx* dctx,
        void* stream,
        const std::string& frame,
        size_t dstCapacity,
        ZL_ErrorCode& code)
{
    return decompressDeviceFrame(
            frame,
            dstCapacity,
            code,
            [dctx, stream](
                    void* dst_d,
                    size_t capacity,
                    size_t* dstSize,
                    const void* src_d,
                    size_t size,
                    ZL_GPU_DecodeStatus* status) {
                const ZL_GPU_Frame source{ .src_d   = src_d,
                                           .src_h   = nullptr,
                                           .srcSize = size };
                return ZL_GPU_DCtx_decompress(
                        dctx,
                        &dst_d,
                        &capacity,
                        dstSize,
                        &source,
                        1,
                        status,
                        stream);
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
    const DevicePtr<uint64_t> failure_d  = clearedFailureWord();
    const DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(1);
    uint32_t frameStatus                 = 0;
    size_t dstSize                       = 0;
    ZL_GPU_DecodeStatus status{ .failure_d       = failure_d.get(),
                                .frameStatuses_d = statuses_d.get(),
                                .cpuFallback_h   = &frameStatus };
    const CudaStream stream;
    const ZL_Report result = ZL_CUDA_decompress(
            dsts_d, &dstCapacity, &dstSize, &source, 1, &status, stream.get());
    return finishDecode(result, frameStatus, dst_d, dstSize, failure_d, code);
}

namespace {

/**
 * Decodes @p sources with one ZL_CUDA_decompress call, frame i into a
 * device buffer of @p dstCapacities[i] bytes, and returns the decoded bytes
 * of each frame. Sets @p code to the error code, and returns nothing on an
 * error.
 */
std::vector<std::string> decodeFrames(
        const std::vector<ZL_GPU_Frame>& sources,
        const std::vector<size_t>& dstCapacities,
        ZL_ErrorCode& code)
{
    std::vector<DevicePtr<std::byte>> dsts;
    std::vector<void*> dsts_d;
    for (const size_t capacity : dstCapacities) {
        dsts.push_back(deviceAlloc<std::byte>(std::max<size_t>(capacity, 1)));
        dsts_d.push_back(dsts.back().get());
    }
    std::vector<size_t> dstSizes(sources.size());
    std::vector<uint32_t> statuses(sources.size());
    const DevicePtr<uint64_t> failure_d = clearedFailureWord();
    const DevicePtr<uint32_t> statuses_d =
            deviceAlloc<uint32_t>(sources.size());
    ZL_GPU_DecodeStatus status{ .failure_d       = failure_d.get(),
                                .frameStatuses_d = statuses_d.get(),
                                .cpuFallback_h   = statuses.data() };
    const CudaStream stream;
    const ZL_Report result = ZL_CUDA_decompress(
            dsts_d.data(),
            dstCapacities.data(),
            dstSizes.data(),
            sources.data(),
            sources.size(),
            &status,
            stream.get());
    if (!finishDecode(result, statuses, failure_d, code)) {
        return {};
    }
    std::vector<std::string> decoded;
    for (size_t i = 0; i < sources.size(); ++i) {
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

} // namespace

std::vector<std::string> decompressFramesOnGpu(
        const std::vector<std::string>& frames,
        const std::vector<size_t>& dstCapacities,
        ZL_ErrorCode& code)
{
    std::vector<DevicePtr<std::byte>> srcs;
    std::vector<ZL_GPU_Frame> sources;
    for (const std::string& frame : frames) {
        const std::string& src = frame;
        srcs.push_back(deviceAlloc<std::byte>(src.size()));
        ZL_CUDA_CHECK(cudaMemcpy(
                srcs.back().get(),
                src.data(),
                src.size(),
                cudaMemcpyHostToDevice));
        sources.push_back(
                { .src_d   = srcs.back().get(),
                  .src_h   = nullptr,
                  .srcSize = src.size() });
    }
    return decodeFrames(sources, dstCapacities, code);
}

std::vector<std::string> decompressHostFramesOnGpu(
        const std::vector<std::string_view>& frames,
        const std::vector<size_t>& dstCapacities,
        ZL_ErrorCode& code)
{
    std::vector<ZL_GPU_Frame> sources;
    for (const std::string_view frame : frames) {
        sources.push_back(
                { .src_d   = nullptr,
                  .src_h   = frame.data(),
                  .srcSize = frame.size() });
    }
    return decodeFrames(sources, dstCapacities, code);
}

} // namespace openzl::gpu::testkit
