// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <stddef.h>

#include <cuda_runtime_api.h> // cudaStream_t

#include "contrib/gpu/src/decompress/gpu_decompress.h"
#include "openzl/zl_errors.h" // ZL_Report

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Creates a device that decompresses on the CUDA device that is current
 * on the calling thread when each decompression starts.
 *
 * The caller makes the right device current and passes streams that belong to
 * it. Creation does not access the CUDA runtime, and decompression never
 * changes the current device. The CUDA runtime and driver must be version 12.8
 * or newer.
 *
 * @return Pointer to new device, or NULL on error
 */
ZL_GPU_Device* ZL_GPU_Device_createCuda(void);

/**
 * Decompresses @p numFrames OpenZL frames with one plan. This is the CUDA
 * analogue of core `ZL_decompress`: the same as `ZL_GPU_DCtx_decompress` with
 * a new context and a device from `ZL_GPU_Device_createCuda`. Each frame can
 * be in CUDA device memory, in host memory, or in both. The decode runs on the
 * CUDA device that is current on the calling thread, is enqueued on @p stream,
 * and may still run when this function returns. The context frees its device
 * memory in the order of @p stream before this function returns, so it keeps
 * nothing for a later call.
 *
 * @param stream CUDA stream of the current device, or NULL for the default
 * stream. Unlike `ZL_GPU_DCtx_decompress`, this function accepts NULL,
 * `cudaStreamLegacy`, and `cudaStreamPerThread`.
 * @returns The decompressed size of every frame together, or an error, as
 * `ZL_GPU_DCtx_decompress` returns them.
 */
ZL_Report ZL_CUDA_decompress(
        void* const* dsts_d,
        const size_t* dstCapacities,
        size_t* dstSizes,
        const ZL_GPU_Frame* frames,
        size_t numFrames,
        cudaStream_t stream);

#ifdef __cplusplus
}
#endif
