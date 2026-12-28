// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include "contrib/gpu/src/common/gpu_executor.h"
#include "openzl/zl_common_types.h" // ZL_OpaquePtr
#include "openzl/zl_decompress.h"   // ZL_DParam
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
 * @brief Attach or detach the device that decompresses for the context.
 *
 * The device is referenced (not owned) by the DCtx. The caller must ensure the
 * device outlives the DCtx until it is detached or replaced. Passing NULL
 * detaches the device when no frames are prepared. Reattaching the same device
 * while frames are prepared succeeds without changing the plan. Changing or
 * detaching the device while frames are prepared fails with
 * `parameter_invalid` and keeps the attached device and prepared plan.
 *
 * @return Success, or `parameter_invalid` if @p dctx is NULL or if changing or
 * detaching the device while frames are prepared.
 */
ZL_Report ZL_GPU_DCtx_refDevice(ZL_GPU_DCtx* dctx, ZL_GPU_Device* device);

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
 * @brief Sets a decompression parameter of the context, as
 * `ZL_DCtx_setParameter` does for core's CPU decoder.
 *
 * The GPU decoder reads `ZL_DParam_checkCompressedChecksum` and
 * `ZL_DParam_checkContentChecksum`. Each check runs if its parameter is
 * `ZL_TernaryParam_enable` or 0, the default, so both run by default, as in
 * core. A check also needs a frame that stores its checksum. As in core, the
 * parameters return to their defaults after a call of
 * `ZL_GPU_DCtx_decompress` or `ZL_GPU_DCtx_decompressPrepared` that returns
 * success, unless `ZL_DParam_stickyParameters` is 1. A frame that fails in
 * planning or on the device does not keep the parameters; a call error does.
 * The context stores `ZL_DParam_enableCodecFusion`, which has no effect on the
 * GPU.
 *
 * @return Success, or an error for a parameter that core does not know.
 */
ZL_Report
ZL_GPU_DCtx_setParameter(ZL_GPU_DCtx* dctx, ZL_DParam param, int value);

/**
 * @brief Reads a parameter of the context, as `ZL_DCtx_getParameter` does.
 *
 * @return The value set for @p param, or 0 if it is unset or unknown.
 */
int ZL_GPU_DCtx_getParameter(const ZL_GPU_DCtx* dctx, ZL_DParam param);

/**
 * @brief Returns every parameter of the context to its default, as
 * `ZL_DCtx_resetParameters` does.
 */
ZL_Report ZL_GPU_DCtx_resetParameters(ZL_GPU_DCtx* dctx);

/**
 * One compressed frame, in device memory, in host memory, or in both.
 *
 * At least one copy must be non-NULL, and two copies must hold the same bytes.
 * The decoder plans from the host copy when there is one, so it reads nothing
 * back from the device. It decodes from the device copy. Without one, it
 * copies the host copy to device memory from the provider of the context. A
 * frame can end with a trailer, such as a jump table (see `gpu_jump_table.h`),
 * which the decoder removes.
 *
 * Without a host copy, the decoder plans the frame from the chunk directory of
 * its jump table. It copies to the host only the table, the start of the
 * frame (its header, and at least the bytes that core's header parser reads),
 * the formal header and the transform headers of each chunk, the first and
 * last bytes of each stored stream that a codec planner reads, and the
 * end-of-frame marker. It waits once for the tables and the headers of all
 * such frames of a call, once more for the frames whose headers do not fit
 * its first estimate, and once more for the stored stream bytes, if any frame
 * has some. A frame of one chunk can also have a table, from a writer that
 * gives it one. If the decoder cannot use the table, the frame goes to the CPU
 * decoder, and the other frames still decode. The code says why:
 * - `formatVersion_unsupported`: the trailer has an unknown version or
 *   nonzero reserved bytes.
 * - `temporaryLibraryLimitation`: every other reason, such as a frame without
 *   a table, a trailer that is not removable, a device that cannot gather, a
 *   table that does not match the frame, or a byte that planning reads and
 *   the decoder did not copy.
 *
 * The trailer never makes a frame broken: the CPU decoder decides whether the
 * frame is broken. Core does not know the trailer, so the caller passes the
 * CPU decoder the frame without it (see
 * `ZL_GPU_getFrameSizeWithoutJumpTable`).
 */
typedef struct {
    /// Device copy of the frame, or NULL.
    const void* src_d;
    /// Host copy of the frame, pageable or pinned, or NULL.
    const void* src_h;
    /// Size of the frame and its trailer, if it has one, in bytes.
    size_t srcSize;
} ZL_GPU_Frame;

/**
 * The status outputs of one decompression. The struct is in host memory, and
 * the decoder keeps no pointer to it after the call returns. The device
 * buffers must not overlap one another or any input or output buffer.
 */
typedef struct {
    /**
     * Required. The failure word of the call: one `uint64_t` in device memory
     * of the context's device, aligned to 8 bytes. A kernel that finds bad
     * data in frame i sets the word to `((uint64_t)code << 32) | i`, where
     * `code` is a `ZL_ErrorCode` other than 0, such as
     * `ZL_ErrorCode_corruption`. Planning reports a broken frame the same way
     * (see `ZL_GPU_DCtx_decompress`). If several frames of a call fail, the
     * word names the lowest frame index among them, with the code of that
     * frame's entry of `frameStatuses_d`. The order in which the kernels run
     * does not change the result. The call's work sets the word in stream
     * order, at the end of the call's work when the call launches a kernel,
     * and before the decode otherwise. A call changes the word only if the
     * word held 0 before the call, so when calls run in order on one stream
     * (or with an explicit stream dependency), the earlier call's report
     * stays; across unordered streams, the first call to finalize claims the
     * word.
     * `ZL_GPU_failureIsSet`, `ZL_GPU_failureCode`, and
     * `ZL_GPU_failureFrameIndex` decode a value of the word. The word only
     * reports: the decoder never reads, clears, or waits for it, and a set
     * word does not stop or cancel the kernels that follow. The caller must
     * do these steps:
     * - Set the word to 0 on the call's stream before the first call that
     *   uses it. If the stream is being captured into a graph, set the word
     *   to 0 inside the graph, or before each launch of the graph.
     * - Keep the word valid until the work of the call completes, also after
     *   an error.
     * - Read the word only after that work completes. A reader on another
     *   stream must first wait for an event that is recorded on the call's
     *   stream after the call.
     * Several calls can share one word, for example one word for each query.
     * Then the frame index in the word is an index into the frames of the
     * first call that failed.
     */
    uint64_t* failure_d;
    /**
     * Required. The frame status array of the call: one `uint32_t` per frame
     * in device memory of the context's device, aligned to 4 bytes. The call's
     * work writes the array in stream order: entry i is 0 for a planned frame,
     * or the code that rejected frame i, for a frame that needs the CPU and
     * for a broken frame. A kernel that finds bad data in a
     * planned frame sets the frame's entry to the code. If several reports
     * reach one frame, the entry keeps the report that core's CPU decoder
     * makes first: core decodes the chunks of a frame in order, and in each
     * chunk it checks the compressed checksum, runs the decoder of each node
     * in node order, and checks the content checksum. Among the reports of
     * one decoder run, the lowest code stays. The order in which the kernels
     * run does not change the result. Keep the array valid until the work of
     * the call completes, and read it only after that work completes.
     */
    uint32_t* frameStatuses_d;
    /**
     * Optional. One entry per frame in host memory, or NULL. Before it
     * returns, the call sets entry i to a nonzero `ZL_ErrorCode` if the caller
     * must decode frame i on the CPU, and to 0 otherwise: for a planned frame
     * and for a broken frame. The code names the reason, for logs only. It is
     * never `parameter_invalid`, `allocation`, or `logicError`, the codes of
     * call errors. The array exists so that the caller can find these frames
     * without a read from the device. It is transitional: a later version can
     * remove it when the GPU decodes every frame. The decoder does not read
     * the array.
     */
    uint32_t* cpuFallback_h;
} ZL_GPU_DecodeStatus;

/** Whether @p failure, a value of the failure word, reports a failure. */
static inline int ZL_GPU_failureIsSet(uint64_t failure)
{
    return failure != 0;
}

/** The code of the failure that @p failure reports, or 0 if it reports none. */
static inline ZL_ErrorCode ZL_GPU_failureCode(uint64_t failure)
{
    return (ZL_ErrorCode)(failure >> 32);
}

/**
 * The index of the failed frame in the call that set @p failure. It has no
 * meaning if @p failure reports no failure.
 */
static inline uint32_t ZL_GPU_failureFrameIndex(uint64_t failure)
{
    return (uint32_t)failure;
}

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
 * caller decides whether the memory outlives the call. A call that checks
 * checksums also takes device memory for the checks, even when every frame is
 * stored: the descriptor of each check, and for each check of more than
 * 64 KiB, about 64 bytes of scratch for each KiB that it checks.
 *
 * Each frame has one of four outcomes:
 * - Planned: the call enqueues the decode of frame i. A kernel that finds bad
 *   data in the frame reports it in the failure word and in the frame's entry
 *   of `frameStatuses_d`. If the frame stores checksums, the call also checks
 *   them on the device, as core's CPU decoder does by default: the checksum
 *   of each chunk's compressed bytes, on the bytes that the decode reads, and
 *   the checksum of each chunk's decoded output, after the decode writes it.
 *   `ZL_DParam_checkCompressedChecksum` and `ZL_DParam_checkContentChecksum`
 *   can turn each check off (see `ZL_GPU_DCtx_setParameter`). A mismatch
 *   reports `compressedChecksumWrong` or `contentChecksumWrong` in the same
 *   way, and the frame is broken. Core checks the compressed
 *   checksum of a chunk before it decodes the chunk, and the content checksum
 *   after it, so the frame keeps the report that core makes first: a wrong
 *   compressed checksum wins over every report of its chunk and of later
 *   chunks, and a codec report wins over the content mismatch of its chunk.
 *   A content mismatch with an intact compressed checksum can come from a GPU
 * decode bug: a caller that wants to recover such a frame can decode it again
 * on the CPU. A planned frame is not a decoded frame.
 * - Needs the CPU: the GPU path cannot decode frame i, but the CPU can.
 *   Reasons include a frame format version below 21
 *   (`formatVersion_unsupported`), a codec without a GPU kernel, a custom
 *   transform, a launch limit of a kernel, and a frame with more than one
 *   output or with an output that is not serial
 *   (`temporaryLibraryLimitation`). A frame with only a device copy also
 *   needs the CPU if the decoder cannot use its jump table (see
 *   `ZL_GPU_Frame`). Entry i of `frameStatuses_d` and of `cpuFallback_h`
 *   holds the code. The word is not set.
 * - Broken: every decoder rejects frame i with its buffer: its frame header,
 *   chunk list, or decode graph is corrupt (`header_unknown`, `corruption`,
 *   `srcSize_tooSmall`, `srcSize_tooLarge`, `nodeRegen_countIncorrect`,
 *   `internalBuffer_tooSmall`; core's `GENERIC` for such bytes, its
 *   `graph_invalid` for a graph that names no custom transform, and the
 *   `temporaryLibraryLimitation`, `outputs_tooNumerous`,
 *   `formatVersion_unsupported`, and `invalidTransform` of its parsers for
 *   limits that no decoder setting changes, such as an output of unknown
 *   size, more nodes than the format version allows, or a transform that the
 *   format version or the build does not have, become `corruption`; its
 *   `formatVersion_unsupported` for a magic number of no version that core
 *   supports becomes `header_unknown`), or its declared output does not fit
 *   in its buffer (`dstCapacity_tooSmall`), also an empty buffer with a NULL
 *   address. The call reports such a frame as a kernel reports bad data:
 *   entry i of `frameStatuses_d` holds the code, and the failure word gets it
 *   in stream order. Entry i of `cpuFallback_h` is 0,
 *   because the CPU cannot decode the frame either. If the call checks
 *   compressed checksums, the host then hashes chunks of a frame that the
 *   parser or a planner of its decode graph rejects, as core checks them
 *   before the failure. If the parser rejects a chunk, a wrong checksum of an
 *   earlier chunk gives `compressedChecksumWrong`. If a planner rejects a
 *   chunk, a wrong checksum of that chunk or an earlier chunk gives the same
 *   code. For a frame whose decode plans, `dstCapacity_tooSmall` stays also
 *   with a wrong checksum, because core checks the buffers at the start of a
 *   frame. A frame that the parser or a planner rejects reports that failure
 *   also if its buffer is too small, where core reports `dstCapacity_tooSmall`.
 *   The host hashes only the chunks that it holds whole. So a frame with only
 *   a device copy keeps the code of the parser or the planner, where core can
 *   report `compressedChecksumWrong` first, unless the bytes that its jump
 *   table lists hold the whole chunk.
 *   The code alone gives the outcome of a frame that the call does not plan:
 *   a code of this list means broken, and every other code means that the
 *   frame needs the CPU.
 * - Call error: the function returns an error, as described below. Then no
 *   output or status of the call is usable, and work can already be queued.
 * The call never reads or writes @p dsts_d[i] of a frame that it does not
 * plan, and the frames that it plans still decode. The status arrays only
 * report: they do not change which frames the call plans. If the call plans
 * no frame, it returns 0 and enqueues no decode.
 *
 * Planning sorts a frame conservatively: a frame is broken only if the CPU
 * decoder also rejects it with the same buffer. A planner or kernel of any
 * GPU backend must find each frame that needs the CPU while the call plans,
 * and reject the frame there. After planning, a failure goes only to the
 * failure word and the device statuses.
 *
 * A caller checks the result in this order:
 *
 *     ZL_Report r = ZL_GPU_DCtx_decompress(
 *             dctx, dsts_d, capacities, NULL, frames, n, &status, stream);
 *     if (ZL_isError(r)) {
 *         // Call error: no output or status is usable.
 *         return;
 *     }
 *     if (ZL_validResult(r) != n) {
 *         // Planning did not plan every frame: decode the frames that
 *         // cpuFallback_h names on the CPU.
 *     }
 *     // Wait for the stream, then copy *failure_d to the host as `word`.
 *     if (ZL_GPU_failureIsSet(word)) {
 *         // Planning or a kernel found a broken frame:
 *         // ZL_GPU_failureCode(word) and ZL_GPU_failureFrameIndex(word)
 *         // name the lowest frame that failed, and frameStatuses_d names
 *         // each failed frame.
 *     }
 *
 * A consumer on the GPU does not need the host wait. A kernel that the caller
 * enqueues later on the same @p stream sees the word and the statuses that
 * the call's work left, in stream order:
 *
 *     __global__ void consume(const uint64_t* failure,
 *                             const uint32_t* frameStatuses, ...)
 *     {
 *         // A set word is nonzero (see ZL_GPU_failureIsSet). The helpers
 *         // of this header are host functions.
 *         if (*failure != 0) {
 *             // Skip, or check frameStatuses[i] for each frame i that it
 *             // reads.
 *             return;
 *         }
 *         ...
 *     }
 *     consume<<<grid, block, 0, stream>>>(status.failure_d,
 *                                         status.frameStatuses_d, ...);
 *
 * The consumer still needs the result of the call: a frame that the call did
 * not plan has no output, and its entry holds the planning code.
 *
 * Use an output only after the work on @p stream completes without a runtime
 * error. Then the output of a planned frame is usable if its entry of
 * `frameStatuses_d` is 0. A word of 0 does not prove that the
 * frames are intact: a frame can store no checksum, the context's parameters
 * can turn the checks off, and the kernels find only some corruption. If the
 * caller knows the decompressed size of a planned frame, it must compare @p
 * dstSizes[i] with that size, and decode the frame on the CPU if the sizes
 * differ. A corrupt header can declare a smaller size, which passes the
 * capacity check.
 *
 * @param dstSizes Receives the decompressed size of each frame, or NULL. The
 * size of a rejected frame is 0. A size of 0 does not identify a rejected
 * frame, because a frame can decode to 0 bytes.
 * @param status Required. The status outputs of the call.
 * @param stream Native stream of the device's runtime, such as a
 * `cudaStream_t`, or NULL for the runtime's default stream.
 * @returns The number of frames that planning accepted, or an error of the
 * whole call. A result of @p numFrames means that the call planned every
 * frame. It returns `parameter_invalid` if the context has no device, if
 * @p numFrames is 0 or more than `UINT32_MAX`, if @p dsts_d, @p dstCapacities,
 * @p frames, @p status, its failure word, or its frame status array is NULL,
 * if the failure word is not aligned to 8 bytes or the array to 4 bytes, if
 * a frame has no copy, if the nonempty buffer of a frame with a nonempty output
 * is NULL or is not aligned for the frame's output, or if @p stream belongs to
 * another device. The call finds these errors before it enqueues work that it
 * does not wait for. If the provider cannot
 * give the memory, the result is `allocation`. If one kernel launch cannot
 * index the work of all planning tasks together, such as more than
 * `UINT32_MAX` slices, the result is also `allocation`; a smaller call
 * decodes the frames. For the exception of the
 * per-call provider, see `ZL_GPU_MemoryProvider_createPerCall`. An error of the
 * device runtime, such as a failed copy or launch, is also an error of the
 * call. The gather of the frames with only a device copy stages its bytes in
 * host memory, and also returns `allocation` if the runtime cannot get that
 * memory, such as more than the 4 GiB that the CUDA runtime stages for one
 * gather.
 */
ZL_Report ZL_GPU_DCtx_decompress(
        ZL_GPU_DCtx* dctx,
        void* const* dsts_d,
        const size_t* dstCapacities,
        size_t* dstSizes,
        const ZL_GPU_Frame* frames,
        size_t numFrames,
        const ZL_GPU_DecodeStatus* status,
        void* stream);

/**
 * Plans the decode of @p numFrames frames, as the first half of
 * `ZL_GPU_DCtx_decompress`, and reports the outcome and the decompressed size
 * of each frame, so the caller can size the outputs.
 *
 * The frames with only a device copy take the gather that `ZL_GPU_Frame`
 * describes, and the call waits for it on @p stream. The plan checks the
 * checksums that the context's parameters select now (see
 * `ZL_GPU_DCtx_setParameter`), also if they change before
 * `ZL_GPU_DCtx_decompressPrepared`. The context keeps the plan until
 * `ZL_GPU_DCtx_decompressPrepared` or the next call of this function. After a
 * successful call, every copy of every frame must stay valid and unchanged
 * until the work of `ZL_GPU_DCtx_decompressPrepared` completes, or until the
 * context drops the plan. After an error, every copy must stay valid and
 * unchanged until the work on @p stream completes: the call can fail to wait
 * for the gather, which then still reads the device copies.
 *
 * @param decompressedSizes Receives the decompressed size of each planned
 * frame, and 0 for a frame that the call does not plan, or NULL.
 * @param frameStatuses_h Receives 0 for each planned frame, and for each other
 * frame the code that rejected it, as `ZL_GPU_DCtx_decompress` describes the
 * codes of frames that need the CPU and of broken frames, or NULL.
 * @returns The number of frames that planning accepted, or an error of the
 * whole call, as `ZL_GPU_DCtx_decompress` returns them. On error, the context
 * keeps no plan.
 */
ZL_Report ZL_GPU_DCtx_prepareFrames(
        ZL_GPU_DCtx* dctx,
        size_t* decompressedSizes,
        uint32_t* frameStatuses_h,
        const ZL_GPU_Frame* frames,
        size_t numFrames,
        void* stream);

/**
 * Enqueues the decode that `ZL_GPU_DCtx_prepareFrames` planned, as the second
 * half of `ZL_GPU_DCtx_decompress`, with the same status outputs and the same
 * outcomes for each frame. If an output buffer is too small for its frame, or
 * if @p stream selects other kernels than the stream of
 * `ZL_GPU_DCtx_prepareFrames` (for example a stream of a GPU of another
 * architecture), it plans the frames again with the buffers, from the bytes
 * that `ZL_GPU_DCtx_prepareFrames` copied.
 *
 * An error that the call finds before it enqueues work, such as
 * `parameter_invalid`, an error of the new plan for a buffer that is too
 * small, or `allocation` from the provider, keeps the plan of
 * `ZL_GPU_DCtx_prepareFrames`, so a call with other buffers starts from it
 * again. Once the call submits its first operation to @p stream, it uses up
 * the plan, also if the runtime rejects that operation, because a step of
 * several operations can fail after the runtime queued the first ones, and
 * also if a later step fails. The call reads
 * `ZL_DParam_stickyParameters` when it runs, as `ZL_GPU_DCtx_decompress`
 * does.
 *
 * @param numFrames The number of prepared frames.
 * @returns The number of frames that planning accepted, or an error of the
 * whole call: `parameter_invalid` if no frames are prepared, if @p numFrames is
 * not the number of prepared frames, if the context references another device
 * than when it prepared them, or for the argument errors of
 * `ZL_GPU_DCtx_decompress`.
 */
ZL_Report ZL_GPU_DCtx_decompressPrepared(
        ZL_GPU_DCtx* dctx,
        void* const* dsts_d,
        const size_t* dstCapacities,
        size_t* dstSizes,
        size_t numFrames,
        const ZL_GPU_DecodeStatus* status,
        void* stream);

#ifdef __cplusplus
}
#endif
