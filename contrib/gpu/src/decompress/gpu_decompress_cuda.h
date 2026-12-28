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
 * @brief Creates an immutable device handle for CUDA device @p ordinal.
 *
 * Creation queries hardware capabilities for @p ordinal once without calling
 * `cudaSetDevice` and selects the device's immutable codec kernels. Creation
 * inspects each CUDA query's return status directly and never consumes a
 * caller's pre-existing pending CUDA error. An unrelated recoverable pending
 * CUDA error on the calling thread remains in the CUDA error slot and does not
 * cause creation of a valid ordinal to fail. Invalid ordinals return
 * `parameter_invalid` even while a caller error is pending. If a CUDA query
 * fails on a thread with no pending error, creation clears its own CUDA error
 * before returning.
 *
 * At decompression time, the caller makes CUDA device @p ordinal current on the
 * calling thread and passes standard (non-captured) CUDA streams owned by that
 * device and current CUDA context. Decompression never changes the current CUDA
 * device. The caller must keep the active CUDA context (including any green
 * context) alive across `ZL_GPU_DCtx_prepareFrames`,
 * `ZL_GPU_DCtx_decompressPrepared`, and all enqueued work. Full decompressions
 * stage kernel descriptors from temporary host buffers and are not supported
 * inside CUDA graph capture. The CUDA runtime and driver must be version 12.8
 * or newer.
 *
 * All CUDA devices of the process share one private memory pool for each CUDA
 * device ordinal. The first allocation on a CUDA device creates its pool, and
 * the pool stays until the process exits. A pool keeps the memory of freed
 * blocks for later decompressions with every device handle, so its reserved
 * memory does not shrink until the process exits. `ZL_GPU_Device_free` does
 * not access the CUDA runtime and does not wait for the work that earlier
 * decompressions enqueued. That work can still use memory from the pools. The
 * devices do not use or change the default memory pool of the process.
 *
 * A frame with only a device copy stages the gather of its jump table in
 * pinned host memory that all CUDA devices of the process keep for each CUDA
 * context. The memory is pinned in the context of the call, and a reset of
 * the CUDA device or the destruction of that context unpins it. So while a
 * decompression runs, the caller must not reset its CUDA device or destroy
 * its CUDA context, and must not begin or end a capture of the call's stream.
 *
 * While another thread captures work in global mode
 * (`cudaStreamCaptureModeGlobal`), also on a separate non-blocking stream,
 * CUDA can reject the wait for the gather of a frame with only a device copy,
 * and an allocation or a free of the built-in device memory provider. A
 * rejected wait or allocation fails the call. A rejected free leaves its block
 * allocated in the pool. Each rejected CUDA call can invalidate that capture.
 *
 * @param out Required. Receives the new device handle on success, or NULL on
 * error.
 * @param ordinal Physical CUDA device ordinal (>= 0).
 * @returns Success, `parameter_invalid` if @p out is NULL or @p ordinal is not
 * a valid CUDA device ordinal, `allocation` on OOM, or `GENERIC` if CUDA
 * capability probing fails.
 */
ZL_Report ZL_GPU_Device_createCuda(ZL_GPU_Device** out, int ordinal);

/**
 * Decompresses @p numFrames OpenZL frames with one plan. This is the CUDA
 * analogue of core `ZL_decompress`: the same as `ZL_GPU_DCtx_decompress` with
 * a new context and a temporary device from `ZL_GPU_Device_createCuda` for the
 * calling thread's current CUDA device. Each frame can be in CUDA device
 * memory, in host memory, or in both. The decode runs on the CUDA device that
 * is current on the calling thread, is enqueued on @p stream, and may still
 * run when this function returns. The context uses the built-in per-call
 * provider, which frees its device memory in the order of @p stream before
 * this function returns.
 *
 * This function inspects each CUDA call's return status directly and never
 * consumes a caller's pre-existing pending CUDA error. An unrelated recoverable
 * pending CUDA error on the calling thread remains pending and does not fail a
 * valid decode. Pass a standard (non-captured) CUDA stream; recording full
 * decompressions into a CUDA graph is not supported.
 *
 * Each call creates and frees its own temporary device. The memory pool of the
 * CUDA device outlives that handle, so later calls reuse its memory. To decode
 * many batches without a new device and context for each one, keep one device
 * from `ZL_GPU_Device_createCuda` and one context.
 *
 * @param status The status outputs of the call, with device buffers of the
 * current device, as `ZL_GPU_DCtx_decompress` describes them.
 * @param stream Standard (non-captured) CUDA stream of the current device and
 * current CUDA context, NULL for the default stream, `cudaStreamLegacy`, or
 * `cudaStreamPerThread`.
 * @returns The number of frames that planning accepted, or an error, as
 * `ZL_GPU_DCtx_decompress` returns them.
 */
ZL_Report ZL_CUDA_decompress(
        void* const* dsts_d,
        const size_t* dstCapacities,
        size_t* dstSizes,
        const ZL_GPU_Frame* frames,
        size_t numFrames,
        const ZL_GPU_DecodeStatus* status,
        cudaStream_t stream);

#ifdef __cplusplus
}
#endif
