// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/zstd/zstd_decode_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "contrib/gpu/src/codecs/zstd/zstd_decode_kernels.cuh"
#include "openzl/common/errors_internal.h"

namespace openzl::gpu {
namespace {

constexpr size_t roundUp(size_t v, size_t a)
{
    return (v + a - 1) / a * a;
}

size_t descriptorBytes(size_t numFrames)
{
    return roundUp(numFrames * sizeof(ZstdFrame), kZstdScratchAlignment);
}

size_t maxDstSizeOf(poly::span<const ZstdFrame> frames_h)
{
    size_t m = 0;
    for (const ZstdFrame& f : frames_h) {
        m = std::max(m, f.dstSize);
    }
    return m;
}

ZstdScratchBudget budgetOf(
        poly::span<const ZstdFrame> frames_h,
        uint64_t jumpMinBytes)
{
    ZstdScratchBudget budget;
    for (const ZstdFrame& f : frames_h) {
        budget += zstdFrameScratchBudget(f.dstSize, jumpMinBytes);
    }
    return budget;
}

} // namespace

size_t zstdDecodeDeviceScratchBytes(
        size_t numFrames,
        const ZstdScratchBudget& budget)
{
    return zstd::decodeScratchBytes(numFrames, budget);
}

size_t zstdDecodeScratchBytes(
        poly::span<const ZstdFrame> frames_h,
        uint64_t jumpMinBytes)
{
    return descriptorBytes(frames_h.size())
            + zstdDecodeDeviceScratchBytes(
                    frames_h.size(), budgetOf(frames_h, jumpMinBytes));
}

ZstdScratchBudget zstdFrameScratchBudget(size_t dstSize, uint64_t jumpMinBytes)
{
    return zstd::frameScratchBudget(dstSize, jumpMinBytes);
}

ZL_Report decodeZstdFramesDeviceCuda(
        const ZstdFrame* frames_d,
        size_t numFrames,
        size_t maxDstSize,
        const ZstdScratchBudget& budget,
        ZstdFrameStatus* statuses_d,
        FailureOutputs failure,
        void* scratch_d,
        size_t scratchBytes,
        cudaStream_t stream,
        uint64_t jumpMinBytes)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (numFrames == 0) {
        return ZL_returnSuccess();
    }
    ZL_ERR_IF_GT(
            numFrames,
            std::numeric_limits<uint32_t>::max(),
            parameter_invalid,
            "zstd CUDA decode: too many frames (%zu)",
            numFrames);
    ZL_ERR_IF_NULL(frames_d, parameter_invalid);
    ZL_ERR_IF_NULL(statuses_d, parameter_invalid);
    ZL_ERR_IF(!hasValidFailureOutputs(failure), parameter_invalid);
    const size_t needed = zstdDecodeDeviceScratchBytes(numFrames, budget);
    ZL_ERR_IF_LT(
            scratchBytes,
            needed,
            internalBuffer_tooSmall,
            "zstd CUDA decode: scratch has %zu bytes, needs %zu",
            scratchBytes,
            needed);
    ZL_ERR_IF(
            needed != 0
                    && (scratch_d == nullptr
                        || reinterpret_cast<uintptr_t>(scratch_d)
                                        % kZstdScratchAlignment
                                != 0),
            parameter_invalid,
            "zstd CUDA decode: missing or misaligned scratch");
    const cudaError_t err = zstd::launchDecodeFrames(
            frames_d,
            static_cast<uint32_t>(numFrames),
            maxDstSize,
            budget,
            reinterpret_cast<uint32_t*>(statuses_d),
            failure,
            scratch_d,
            scratchBytes,
            stream,
            jumpMinBytes);
    ZL_ERR_IF_NE(
            err,
            cudaSuccess,
            transform_executionFailure,
            "zstd CUDA decode: %s",
            cudaGetErrorString(err));
    return ZL_returnSuccess();
}

ZL_Report decodeZstdFramesCuda(
        poly::span<const ZstdFrame> frames_h,
        ZstdFrameStatus* statuses_d,
        FailureOutputs failure,
        void* scratch_d,
        size_t scratchBytes,
        cudaStream_t stream,
        uint64_t jumpMinBytes)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (frames_h.empty()) {
        return ZL_returnSuccess();
    }
    ZL_ERR_IF_NULL(statuses_d, parameter_invalid);
    ZL_ERR_IF(!hasValidFailureOutputs(failure), parameter_invalid);
    ZL_ERR_IF_NULL(scratch_d, parameter_invalid);
    ZL_ERR_IF_NE(
            reinterpret_cast<uintptr_t>(scratch_d) % kZstdScratchAlignment,
            0,
            parameter_invalid,
            "zstd CUDA decode: misaligned scratch");
    const ZstdScratchBudget budget = budgetOf(frames_h, jumpMinBytes);
    const size_t needed            = descriptorBytes(frames_h.size())
            + zstdDecodeDeviceScratchBytes(frames_h.size(), budget);
    ZL_ERR_IF_LT(
            scratchBytes,
            needed,
            internalBuffer_tooSmall,
            "zstd CUDA decode: scratch has %zu bytes, needs %zu",
            scratchBytes,
            needed);

    auto* const frames_d   = static_cast<ZstdFrame*>(scratch_d);
    const size_t descBytes = descriptorBytes(frames_h.size());
    // A copy from pageable memory reads its source before it returns, but a
    // copy from pinned memory reads it only when the stream reaches the copy.
    // The pageable copy lets the caller reuse the descriptors on return.
    const std::vector<ZstdFrame> staged_h(frames_h.begin(), frames_h.end());
    const cudaError_t err = cudaMemcpyAsync(
            frames_d,
            staged_h.data(),
            staged_h.size() * sizeof(ZstdFrame),
            cudaMemcpyHostToDevice,
            stream);
    ZL_ERR_IF_NE(
            err,
            cudaSuccess,
            transform_executionFailure,
            "zstd CUDA decode: %s",
            cudaGetErrorString(err));
    return decodeZstdFramesDeviceCuda(
            frames_d,
            frames_h.size(),
            maxDstSizeOf(frames_h),
            budget,
            statuses_d,
            failure,
            static_cast<uint8_t*>(scratch_d) + descBytes,
            scratchBytes - descBytes,
            stream,
            jumpMinBytes);
}

} // namespace openzl::gpu
