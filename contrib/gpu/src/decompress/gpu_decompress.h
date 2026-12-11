// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include "contrib/gpu/src/common/gpu_executor.h"
#include "openzl/zl_common_types.h" // ZL_OpaquePtr
#include "openzl/zl_errors.h"       // ZL_Report
#include "openzl/zl_portability.h"  // ZL_NOEXCEPT_FUNC_PTR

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

/** A kind of memory that a decompression requests from its provider. */
typedef enum {
    /// Device memory of the device that the context references.
    ZL_GPU_MemoryKind_device = 0,
} ZL_GPU_MemoryKind;

/**
 * Functions that a C caller implements to give its decompressions their
 * memory, for example from the caller's own arena.
 *
 * A decompression calls `allocate` on the calling thread, before it enqueues
 * work that uses the memory. It does not call `allocate` for a kind of which
 * it needs 0 bytes. A provider must not depend on the number of `allocate`
 * calls in one decompression. After each `allocate` that returns a pointer,
 * the decompression calls `release` once, also after an error. If several
 * contexts on several threads use one provider at the same time, both
 * functions must be thread-safe.
 */
typedef struct {
    /**
     * The caller's state. Its `ptr` is passed back to `allocate` and
     * `release`. For ownership, see `ZL_GPU_MemoryProvider_create`.
     */
    ZL_OpaquePtr opaque;
    /**
     * Returns @p size bytes of memory of @p kind, aligned to @p alignment, a
     * power of two. The decompression enqueues work that uses the memory on
     * @p stream. Returns NULL if the provider cannot give the memory, which
     * makes the decompression return `allocation`. An address that is not
     * aligned also makes it return `allocation`, after it releases the
     * address.
     */
    void* (*allocate)(
            void* opaque,
            ZL_GPU_MemoryKind kind,
            size_t size,
            size_t alignment,
            void* stream)ZL_NOEXCEPT_FUNC_PTR;
    /**
     * Tells the provider that the decompression enqueues no more work that
     * uses @p ptr, which `allocate` returned for @p kind and @p stream. This
     * is not a free: the memory must stay valid until the work on @p stream
     * completes. If @p stream is being captured into a CUDA graph, the memory
     * must stay valid until every executable graph instantiated from the
     * capture is destroyed and all of its launches have completed.
     */
    void (*release)(
            void* opaque,
            ZL_GPU_MemoryKind kind,
            void* ptr,
            void* stream) ZL_NOEXCEPT_FUNC_PTR;
} ZL_GPU_MemoryProviderDesc;

/**
 * Gives a decompression its memory: the workspace of the decode, and the
 * frames without a device copy. A context references a provider (see
 * `ZL_GPU_DCtx_refMemoryProvider`), and keeps no device memory between calls.
 * The caller chooses the provider, so the caller decides whether the memory
 * outlives the call.
 *
 * A provider can serve several contexts.
 */
typedef struct ZL_GPU_MemoryProvider_s ZL_GPU_MemoryProvider;

/**
 * @brief Creates a provider that calls the functions of @p desc.
 *
 * The provider copies @p desc and takes ownership of `desc->opaque`, even if
 * this function fails. It calls `opaque.freeFn` exactly once: in
 * `ZL_GPU_MemoryProvider_free`, or before it returns NULL.
 *
 * @return Pointer to new provider, or NULL if @p desc, its `allocate`, or its
 * `release` is NULL, or on allocation failure.
 */
ZL_GPU_MemoryProvider* ZL_GPU_MemoryProvider_create(
        const ZL_GPU_MemoryProviderDesc* desc);

/**
 * @brief Creates a provider that allocates the memory of each call in the
 * order of the call's stream, and frees it in the same order when the call
 * releases it.
 *
 * No memory outlives its call. The provider keeps no state, so several threads
 * can use it at the same time. If the runtime cannot allocate at all, the
 * decompression returns `temporaryLibraryLimitation` instead of `allocation`.
 *
 * @return Pointer to new provider, or NULL on allocation failure.
 */
ZL_GPU_MemoryProvider* ZL_GPU_MemoryProvider_createPerCall(void);

/**
 * @brief Frees a provider.
 *
 * Does nothing if @p provider is NULL.
 */
void ZL_GPU_MemoryProvider_free(ZL_GPU_MemoryProvider* provider);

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
 * @brief Attach the provider that gives the device memory of each
 * decompression of the context.
 *
 * The DCtx references the provider but does not own it. The caller must ensure
 * the provider stays valid until the DCtx is freed or references another
 * provider. NULL selects the default: a built-in provider that behaves as a
 * provider from `ZL_GPU_MemoryProvider_createPerCall`.
 */
void ZL_GPU_DCtx_refMemoryProvider(
        ZL_GPU_DCtx* dctx,
        ZL_GPU_MemoryProvider* memory);

/**
 * One compressed frame, in device memory, in host memory, or in both.
 *
 * At least one copy must be non-NULL, and two copies must hold the same bytes.
 * The decoder plans from the host copy when there is one, so it reads nothing
 * back from the device. It decodes from the device copy. Without one, it
 * copies the host copy to device memory from the provider of the context.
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
 * @p stream completes, also after an error.
 *
 * The decoder groups the frames into planning tasks, plans them on the
 * context's executor when one is attached, and launches each task's decode in
 * task order on @p stream. The frames without a device copy go back to back to
 * device memory, and frames that are back to back in host memory share one
 * copy.
 *
 * The decode takes the device memory for those frames and for its workspace
 * from the provider that the context references, by default the built-in
 * per-call provider (see `ZL_GPU_DCtx_refMemoryProvider`). The context keeps
 * no device memory between calls. The caller chooses the provider, so the
 * caller decides whether the memory outlives the call.
 *
 * Each frame has one of three outcomes:
 * - Planned: the call enqueues the decode of frame i. A kernel that finds bad
 *   data in the frame reports it in @p failure_d. A planned frame is not a
 *   decoded frame: the caller must still check @p failure_d.
 * - Rejected: planning cannot decode frame i on the GPU, so the caller must
 *   decode it on the CPU. The CPU decides whether the frame is corrupt.
 *   Reasons include a frame format version below 21
 *   (`formatVersion_unsupported`), a frame header or chunk list that looks
 *   corrupt, a codec without a GPU kernel, and a frame with more than one
 *   output or with an output that is not serial
 *   (`temporaryLibraryLimitation`). The call never reads or writes
 *   @p dsts_d[i], and the frames that it plans still decode.
 * - Call error: the function returns an error, as described below. Then the
 *   entries of @p frameStatuses_h and @p dstSizes are unspecified.
 * If the call rejects every frame, it returns 0 and leaves no work on
 * @p stream.
 *
 * A planner or kernel of any GPU backend must find each frame that the CPU
 * must decode while the call plans, and reject the frame there. After
 * planning, a failure goes only to @p failure_d.
 *
 * If the caller knows the decompressed size of a planned frame, it must
 * compare @p dstSizes[i] with that size, and decode the frame on the CPU if
 * the sizes differ. A corrupt header can declare a smaller size, which passes
 * the capacity check.
 *
 * @param dstSizes Receives the decompressed size of each frame, or NULL. The
 * size of a rejected frame is 0.
 * @param frameStatuses_h An array of @p numFrames entries in host memory, or
 * NULL. Before it returns, the call sets entry i to 0 for a planned frame, or
 * to a `ZL_ErrorCode` that names why planning rejected frame i, for logs only.
 * That code is never the code of a call error: `parameter_invalid`,
 * `dstCapacity_tooSmall`, `allocation`, or `logicError`. The array exists so
 * that the caller can decode the rejected frames on the CPU. It is
 * transitional: a later version can remove it when the GPU decodes every
 * frame. The decoder does not read the array.
 * @param failure_d The failure word of the call: one `uint64_t` in device
 * memory of the context's device, aligned to 8 bytes. A kernel that finds bad
 * data in frame i sets the word to `((uint64_t)code << 32) | i`, where `code`
 * is a `ZL_ErrorCode` other than 0, such as `ZL_ErrorCode_corruption`. A
 * kernel sets the word only if the word holds 0, so the first failure stays.
 * The decoder never reads, clears, or waits for the word, and a set word does
 * not stop the kernels that follow. The caller must do these steps:
 * - Set the word to 0 on @p stream before this call. If @p stream is being
 *   captured into a graph, set the word to 0 inside the graph, or before each
 *   launch of the graph.
 * - Keep the word valid until the work of this call on @p stream completes,
 *   also after an error.
 * - Read the word only after that work completes. A reader on another stream
 *   must first wait for an event that is recorded on @p stream after this
 *   call.
 * - Fail the read if the word is not 0. Then the content of every output
 *   buffer of the call is unspecified.
 * A word of 0 does not prove that the frames are intact. The decoder does not
 * verify checksums on the GPU, and the kernels find only some corruption.
 * Several calls can share one word, for example one word for each query. Then
 * the frame index in the word is an index into @p frames of the first call
 * that failed.
 * @param stream Native stream of the device's runtime, such as a
 * `cudaStream_t`, or NULL for the runtime's default stream.
 * @returns The decompressed size of the planned frames together, or an error
 * of the whole call. It returns `parameter_invalid` if the context has no
 * device, if @p numFrames is 0 or more than `UINT32_MAX`, if @p dsts_d,
 * @p dstCapacities, @p failure_d, or @p frames is NULL, if
 * @p failure_d is not aligned to 8 bytes, if a frame has no copy, if the
 * buffer of a planned frame with a nonempty output is NULL or is not aligned
 * for the frame's output, or if @p stream belongs to another device. It returns
 * `dstCapacity_tooSmall` if the buffer of a planned frame holds less than the
 * frame's output. The call finds these errors before it enqueues work that it
 * does not wait for. If the provider cannot give the memory, the result is
 * `allocation`. For the exception of the per-call provider, see
 * `ZL_GPU_MemoryProvider_createPerCall`. An error of the device runtime, such
 * as a failed copy or launch, is also an error of the call.
 */
ZL_Report ZL_GPU_DCtx_decompress(
        ZL_GPU_DCtx* dctx,
        void* const* dsts_d,
        const size_t* dstCapacities,
        size_t* dstSizes,
        uint32_t* frameStatuses_h,
        uint64_t* failure_d,
        const ZL_GPU_Frame* frames,
        size_t numFrames,
        void* stream);

#ifdef __cplusplus
}
#endif
