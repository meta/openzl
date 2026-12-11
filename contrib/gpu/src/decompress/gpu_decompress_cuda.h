// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <stddef.h>
#include <stdint.h>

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
 * Each device allocates from private memory pools that it owns, one for each
 * CUDA device that it decompresses on. Its first allocation on a CUDA device
 * creates that pool. A pool keeps the memory of freed blocks for later
 * decompressions with the same device. To reuse that memory, keep the device.
 * `ZL_GPU_Device_free` does not wait for the work that earlier decompressions
 * enqueued. That work can still use memory from the pools. Each pool returns
 * its memory to the driver after that work completes. The devices do not use
 * or change the default memory pool of the process.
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
 * and may still run when this function returns. The context uses the built-in
 * per-call provider, which frees its device memory in the order of @p stream
 * before this function returns.
 *
 * Each call creates and frees its own device, and with it the device's memory
 * pool, so no memory is reused from one call to the next. To decode many
 * batches, keep one device from `ZL_GPU_Device_createCuda` and one context.
 *
 * @param frameStatuses_h Receives the outcome of each frame, as
 * `ZL_GPU_DCtx_decompress` describes it, or NULL.
 * @param failure_d The failure word of the call, in device memory of the
 * current device, as `ZL_GPU_DCtx_decompress` describes it.
 * @param stream CUDA stream of the current device, NULL for the default
 * stream, `cudaStreamLegacy`, or `cudaStreamPerThread`.
 * @returns The decompressed size of the planned frames together, or an error,
 * as `ZL_GPU_DCtx_decompress` returns them.
 */
ZL_Report ZL_CUDA_decompress(
        void* const* dsts_d,
        const size_t* dstCapacities,
        size_t* dstSizes,
        uint32_t* frameStatuses_h,
        uint64_t* failure_d,
        const ZL_GPU_Frame* frames,
        size_t numFrames,
        cudaStream_t stream);

#ifdef __cplusplus
}
#endif
