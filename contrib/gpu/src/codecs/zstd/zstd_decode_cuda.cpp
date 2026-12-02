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

size_t maxDstSizeOf(poly::span<const ZstdFrame> frames)
{
    size_t m = 0;
    for (const ZstdFrame& f : frames) {
        m = std::max(m, f.dstSize);
    }
    return m;
}

} // namespace

size_t zstdDecodeDeviceScratchBytes(size_t numFrames, size_t maxDstSize)
{
    return zstd::decodeScratchBytes(numFrames, maxDstSize);
}

size_t zstdDecodeScratchBytes(poly::span<const ZstdFrame> frames)
{
    return zstdDecodeScratchBytes(frames.size(), maxDstSizeOf(frames));
}

size_t zstdDecodeScratchBytes(size_t numFrames, size_t maxDstSize)
{
    return descriptorBytes(numFrames)
            + zstdDecodeDeviceScratchBytes(numFrames, maxDstSize);
}

ZL_Report decodeZstdFramesDeviceCuda(
        const ZstdFrame* frames_d,
        size_t numFrames,
        size_t maxDstSize,
        ZstdFrameStatus* statuses_d,
        void* scratch_d,
        size_t scratchBytes,
        cudaStream_t stream)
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
    const size_t needed = zstdDecodeDeviceScratchBytes(numFrames, maxDstSize);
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
            reinterpret_cast<uint32_t*>(statuses_d),
            scratch_d,
            scratchBytes,
            stream);
    ZL_ERR_IF_NE(
            err,
            cudaSuccess,
            transform_executionFailure,
            "zstd CUDA decode: %s",
            cudaGetErrorString(err));
    return ZL_returnSuccess();
}

ZL_Report decodeZstdFramesCuda(
        poly::span<const ZstdFrame> frames,
        ZstdFrameStatus* statuses_d,
        void* scratch_d,
        size_t scratchBytes,
        cudaStream_t stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (frames.empty()) {
        return ZL_returnSuccess();
    }
    ZL_ERR_IF_NULL(statuses_d, parameter_invalid);
    ZL_ERR_IF_NULL(scratch_d, parameter_invalid);
    ZL_ERR_IF_NE(
            reinterpret_cast<uintptr_t>(scratch_d) % kZstdScratchAlignment,
            0,
            parameter_invalid,
            "zstd CUDA decode: misaligned scratch");
    const size_t maxDstSize = maxDstSizeOf(frames);
    const size_t needed     = zstdDecodeScratchBytes(frames.size(), maxDstSize);
    ZL_ERR_IF_LT(
            scratchBytes,
            needed,
            internalBuffer_tooSmall,
            "zstd CUDA decode: scratch has %zu bytes, needs %zu",
            scratchBytes,
            needed);

    auto* const frames_d   = static_cast<ZstdFrame*>(scratch_d);
    const size_t descBytes = descriptorBytes(frames.size());
    // A copy from pageable memory reads its source before it returns, but a
    // copy from pinned memory reads it only when the stream reaches the copy.
    // The pageable copy lets the caller reuse the descriptors on return.
    const std::vector<ZstdFrame> staged(frames.begin(), frames.end());
    const cudaError_t err = cudaMemcpyAsync(
            frames_d,
            staged.data(),
            staged.size() * sizeof(ZstdFrame),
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
            frames.size(),
            maxDstSize,
            statuses_d,
            static_cast<uint8_t*>(scratch_d) + descBytes,
            scratchBytes - descBytes,
            stream);
}

} // namespace openzl::gpu
