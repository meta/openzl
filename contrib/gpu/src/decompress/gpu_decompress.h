// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <stddef.h>

#include "contrib/gpu/src/common/gpu_executor.h"
#include "openzl/zl_errors.h" // ZL_Report

#ifdef __cplusplus
extern "C" {
#endif

/**
 * A device that GPU decompression runs on. Each runtime backend has its own
 * creator, such as `ZL_GPU_Device_createCuda`.
 *
 * A device is thread-safe: several contexts can reference one device and
 * decompress at the same time on different threads. Do not call one context
 * from two threads at the same time.
 */
typedef struct ZL_GPU_Device_s ZL_GPU_Device;

/**
 * @brief Frees a device.
 *
 * Does nothing if @p device is NULL.
 */
void ZL_GPU_Device_free(ZL_GPU_Device* device);

/** A GPU decompression context. */
typedef struct ZL_GPU_DCtx_s ZL_GPU_DCtx;

/**
 * @brief Creates a new GPU decompression context without a device.
 *
 * @return Pointer to new context, or NULL on error
 */
ZL_GPU_DCtx* ZL_GPU_DCtx_create(void);

/**
 * @brief Frees a GPU decompression context.
 *
 * It frees the device memory that the context keeps in the order of the
 * stream that allocated it, as `ZL_GPU_DCtx_decompress` describes. Does
 * nothing if @p dctx is NULL.
 */
void ZL_GPU_DCtx_free(ZL_GPU_DCtx* dctx);

/**
 * @brief Attach the device that decompresses for the context.
 *
 * The device is referenced (not owned) by the DCtx. The caller must ensure the
 * device outlives the DCtx. The context frees its device memory through the
 * device, so free the context before the device. If the context references
 * another device, it first frees the device memory that it keeps on that
 * device.
 */
void ZL_GPU_DCtx_refDevice(ZL_GPU_DCtx* dctx, ZL_GPU_Device* device);

/**
 * @brief Runs the independent host work of each decompression on @p executor.
 *
 * The context copies @p executor. The state behind its `opaque` must stay
 * valid until the context is freed or gets another executor. NULL runs all
 * host work on the calling thread, which is the default. The decompressed
 * bytes and the errors do not depend on the executor.
 */
void ZL_GPU_DCtx_refExecutor(
        ZL_GPU_DCtx* dctx,
        const ZL_GPU_Executor* executor);

/**
 * One compressed frame, in device memory, in host memory, or in both.
 *
 * At least one copy must be non-NULL, and two copies must hold the same bytes.
 * The decoder plans from the host copy when there is one, so it reads nothing
 * back from the device. It decodes from the device copy. Without one, it
 * copies the host copy to device memory of the context.
 *
 * Without a host copy, the decoder copies the whole frame to the host to plan
 * it, and waits once for all such frames of a call. This is temporary: a
 * later version plans such a frame from a jump table at the end of the frame,
 * and requires the table.
 */
typedef struct {
    /// Device copy of the frame, or NULL.
    const void* src_d;
    /// Host copy of the frame, pageable or pinned, or NULL.
    const void* src_h;
    /// Size of the frame, in bytes.
    size_t srcSize;
} ZL_GPU_Frame;

/**
 * Decompresses @p numFrames OpenZL frames on the device that @p dctx
 * references. This is the GPU analogue of core `ZL_DCtx_decompress`. Frame i
 * decodes into @p dsts_d[i], which holds @p dstCapacities[i] bytes. The arrays
 * are in host memory, and the output buffers are in device memory. The decode
 * is enqueued on @p stream and may still run when this function returns.
 *
 * Every copy of every frame must stay valid and unchanged until the work on
 * @p stream completes, also after an error. A frame whose header or chunk list
 * is not valid fails before an upload starts.
 *
 * The frames decode with one plan, so they share the host work and the
 * kernel launches of one decode. The frames without a device copy go back to
 * back to device memory, and frames that are back to back in host memory share
 * one copy.
 *
 * The context keeps one block of device memory for those frames and for the
 * workspace of the decode. A later call on the same stream reuses the block
 * without waiting. A call that needs more memory, or that runs on another
 * stream, frees the block in the order of the stream that allocated it, and
 * allocates a new block in the order of @p stream. So @p stream must stay
 * valid until a later call on another stream succeeds, until
 * `ZL_GPU_DCtx_refDevice` with another device, or until `ZL_GPU_DCtx_free`.
 * The context knows a stream by its handle, so the handle must name one
 * stream. On a CUDA device, NULL, `cudaStreamLegacy`, and `cudaStreamPerThread`
 * return `parameter_invalid`, because they name a different stream on each GPU
 * or thread. A stream that is being captured into a CUDA graph also returns
 * `parameter_invalid`, because the context would keep memory that exists only
 * while the graph runs.
 *
 * It decodes only frames with one serial output. Any other frame returns
 * `temporaryLibraryLimitation`.
 *
 * @note Only frame format version 21 and newer is supported.
 *
 * @param dstSizes Receives the decompressed size of each frame on success, or
 * NULL.
 * @param stream Native stream of the device's runtime, such as a
 * `cudaStream_t` that the caller created.
 * @returns The decompressed size of every frame together, or the first error.
 * It returns `parameter_invalid` if the context has no device, if
 * @p numFrames is 0, if @p dsts_d, @p dstCapacities, or @p frames is NULL, if
 * a frame has no copy, or if @p stream belongs to another device or does not
 * name one stream. If the runtime
 * cannot allocate a new block, the result is `allocation`, or
 * `temporaryLibraryLimitation` if the runtime cannot allocate at all.
 */
ZL_Report ZL_GPU_DCtx_decompress(
        ZL_GPU_DCtx* dctx,
        void* const* dsts_d,
        const size_t* dstCapacities,
        size_t* dstSizes,
        const ZL_GPU_Frame* frames,
        size_t numFrames,
        void* stream);

#ifdef __cplusplus
}
#endif
