// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <stddef.h>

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
 * Does nothing if @p dctx is NULL.
 */
void ZL_GPU_DCtx_free(ZL_GPU_DCtx* dctx);

/**
 * @brief Attach the device that decompresses for the context.
 *
 * The device is referenced (not owned) by the DCtx. The caller must ensure the
 * device outlives the DCtx.
 */
void ZL_GPU_DCtx_refDevice(ZL_GPU_DCtx* dctx, ZL_GPU_Device* device);

/**
 * Decompresses one OpenZL frame that is in device memory, on the device that
 * @p dctx references.
 *
 * This is the GPU analogue of core `ZL_DCtx_decompress`. It decodes exactly
 * one frame, which may contain several chunks, from @p src_d into @p dst_d.
 * Both buffers are device pointers. The decode is enqueued on @p stream and
 * may still run when this function returns.
 *
 * It decodes only a frame with one serial output. Any other frame returns
 * `temporaryLibraryLimitation`.
 *
 * @note Only frame format version 21 and newer is supported.
 *
 * @param dst_d Device buffer that receives the decompressed output.
 * @param dstCapacity Capacity of @p dst_d in bytes; at least the frame's
 * decompressed size.
 * @param src_d Device buffer holding the compressed frame.
 * @param srcSize Size of the compressed frame, in bytes.
 * @param stream Native stream of the device's runtime, such as a
 * `cudaStream_t`, or NULL for the runtime's default stream.
 * @returns A `ZL_Report`: the decompressed size on success, or an error. A
 * context without a device, or a NULL @p src_d, returns `parameter_invalid`.
 */
ZL_Report ZL_GPU_DCtx_decompress(
        ZL_GPU_DCtx* dctx,
        void* dst_d,
        size_t dstCapacity,
        const void* src_d,
        size_t srcSize,
        void* stream);

/**
 * One compressed frame, in device memory, in host memory, or in both.
 *
 * At least one copy must be non-NULL, and two copies must hold the same bytes.
 * The decoder plans from the host copy when there is one, so it reads nothing
 * back from the device. It decodes from the device copy. Without one, it
 * copies the host copy to device memory that it allocates in the order of the
 * stream.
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
 * Decompresses @p numFrames frames on the device that @p dctx references.
 * Frame i decodes into @p dsts_d[i], which holds @p dstCapacities[i] bytes.
 * The arrays are in host memory, and the output buffers are in device memory.
 * The decode is enqueued on @p stream, as for `ZL_GPU_DCtx_decompress`.
 *
 * Every copy of every frame must stay valid and unchanged until the work on
 * @p stream completes, also after an error. A frame whose header or chunk list
 * is not valid fails before an upload starts.
 *
 * The planner cannot combine frames yet, so more than one frame returns
 * `temporaryLibraryLimitation`. Each frame has the limits of
 * `ZL_GPU_DCtx_decompress`.
 *
 * @param dstSizes Receives the decompressed size of each frame on success, or
 * NULL.
 * @returns The decompressed size of every frame together, or the first error.
 * It returns `parameter_invalid` if @p numFrames is 0, if @p dsts_d,
 * @p dstCapacities, or @p frames is NULL, or if a frame has no copy. A frame
 * without a device copy needs @c srcSize bytes of device memory in the order
 * of @p stream. If the runtime cannot allocate them, the result is
 * `allocation`, or `temporaryLibraryLimitation` if the runtime cannot allocate
 * at all.
 */
ZL_Report ZL_GPU_DCtx_decompressFrames(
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
