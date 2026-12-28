// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "contrib/gpu/src/common/executor.hpp"
#include "contrib/gpu/src/common/result.hpp"
#include "contrib/gpu/src/decompress/gpu_decompress.h"
#include "contrib/gpu/src/device/backend.hpp"
#include "contrib/gpu/src/planning/decode_planner.hpp"
#include "openzl/cpp/DCtx.hpp"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/decompress/gdparams.h"
#include "openzl/zl_errors.h"

namespace openzl::gpu {

/**
 * One compressed chunk, as a range of its frame.
 *
 * It holds no address, so it describes the chunk in every copy of the frame.
 */
struct GPUChunk {
    /// Index of this chunk's frame in @c ParsedFrames::frames.
    size_t frameIdx;
    /// Offset of the chunk's formal header from the start of the frame.
    size_t chunkOffset;
    /// Total encoded chunk size, including headers and checksums.
    size_t chunkSize;
    /// Number of bytes in the formal chunk header.
    size_t chunkHeaderSize;
};

/** Bytes of a frame in host memory, at an offset into the frame. */
struct HostRange {
    /// Offset of @c bytes_h from the start of the frame.
    size_t offset;
    poly::span<const std::byte> bytes_h;
};

/**
 * One frame of a batch. Planning reads only @c ranges_h. The decode reads
 * @c src_d, or an upload of the frame's host copy when it has no device copy.
 */
struct ParsedFrame {
    /// Number of bytes in the frame header, which starts at offset 0.
    size_t frameHeaderSize;
    /// Number of bytes in the frame.
    size_t frameSize;
    /// The device copy of the frame, or null if the frame has none.
    const std::byte* src_d;
    /// The bytes of the frame in host memory that planning can read, sorted by
    /// offset and disjoint. The caller's host copy of the whole frame is one
    /// range at offset 0. A frame from its jump table
    /// (see @c appendFetchedFrame) holds the ranges that the fetch gathered.
    std::vector<HostRange> ranges_h;
    /// 0 for a frame that parsed, which has at least one chunk. Otherwise the
    /// @c ZL_ErrorCode that rejected the frame, which then has no header, no
    /// host ranges, and no chunks.
    uint32_t status = 0;
    /// Whether the frame header says that the last 4 bytes of each chunk hold
    /// the chunk's compressed checksum.
    bool hasCompressedChecksum = false;
    /// Whether the frame header says that each chunk holds the checksum of
    /// its decoded output, before the compressed checksum if there is one.
    bool hasContentChecksum = false;
    /// Whether the header size and the chunks come from the frame's jump
    /// table, and the host ranges from the fetch that the table guided (see
    /// @c fetchJumpTables). Planning checks the table against the frame's
    /// bytes. A table that does not match the frame, or host ranges that miss
    /// bytes that planning reads, reject the frame with
    /// @c temporaryLibraryLimitation, so the CPU decoder decides whether the
    /// frame is broken (see @c ZL_GPU_Frame).
    bool fromJumpTable = false;
    /// Number of bytes of trailer, such as a jump table, right after the
    /// frame in its host copy. A frame without a device copy uploads them with
    /// the frame, so frames that are back to back in host memory stay back to
    /// back on the device and share one copy. The decode reads only
    /// @c frameSize bytes.
    size_t trailerSize = 0;
};

/**
 * The frames of one decompression and their chunks. Planning and launch both
 * take frames in this form, and @c parseFrames appends to it. Parsing finds
 * each frame's header and chunks. It does not decode the chunks: planning
 * does.
 *
 * The host ranges point into the caller's frames or into @c owned_h. A move
 * keeps them valid. A copy would point into the original, so copying is
 * deleted.
 */
struct ParsedFrames {
    ParsedFrames()                               = default;
    ParsedFrames(const ParsedFrames&)            = delete;
    ParsedFrames& operator=(const ParsedFrames&) = delete;
    ParsedFrames(ParsedFrames&&)                 = default;
    ParsedFrames& operator=(ParsedFrames&&)      = default;
    ~ParsedFrames()                              = default;

    /// One entry per frame, in the order that @c GPUChunk::frameIdx indexes.
    std::vector<ParsedFrame> frames;
    std::vector<GPUChunk> chunks;
    /// Host copies that parsing made, which @c ParsedFrame::ranges_h point
    /// into.
    std::vector<std::vector<std::byte>> owned_h;
    /// Whether @c parseFrames decoded the header of every frame. Core gives no
    /// code when it fails to decode a header. Planning then returns
    /// @c allocation for a decoded header, and else the code of
    /// @c ZL_getHeaderSize, or @c allocation if that call succeeds.
    bool headersDecoded = false;
};

/** One chunk prepared for GPU decode planning. */
struct PreparedGPUChunk {
    GPUChunk chunk;
    /// Start of the chunk in the host range that holds it, or in the device
    /// copy when no single host range holds it. The plan records the stored
    /// streams of @c dctx as offsets from it. Planning never reads through it.
    const std::byte* chunkStart = nullptr;
    /// The core context that prepares the chunk. Planning lends the contexts
    /// that the pool holds to the chunks of the tasks that it prepares, and
    /// creates a context only when it reaches a chunk without one. A table
    /// that lists more chunks than the frame holds so creates contexts only
    /// for the chunks that planning reaches.
    std::optional<openzl::DCtx> dctx;
    /// Whether @c dctx is a context that the pool lent and that planning has
    /// not reached yet (see @c DCtxPool::giveBack).
    bool lentUnreached = false;
    /// Concatenated private transform headers of the chunk.
    std::vector<std::byte> transformHeaders_h;
    /// Planning bytes of the stored streams, for the codec planners that read
    /// them.
    std::vector<std::byte> planningBytesStorage_h;
    /// Views into @c planningBytesStorage_h, indexed by stream slot.
    std::vector<StreamPlanningBytes> streamPlanningBytes_h;
};

/**
 * Core decompression contexts (@c openzl::DCtx, not the GPU context
 * @c gpu::DCtx) that parsing and planning reuse from one decompression to the
 * next. A new context allocates and touches fresh memory, which costs more
 * than planning a small chunk. Core clears a context's chunk state at the
 * start of each chunk, so a context can serve any chunk of any frame.
 *
 * Planning creates a context only for a chunk that it reaches. A task that
 * fails before it reaches all of its chunks also returns the contexts lent to
 * the chunks that it did not reach. The pool keeps those only to refill
 * itself to its size when the call began lending, so a call leaves the pool
 * at the larger of that size and the contexts that the call reached, and
 * failed frames do not grow the pool from call to call.
 */
class DCtxPool {
   public:
    /// A context that the pool holds (with its parameters and operation errors
    /// reset), or a new one if it holds none.
    openzl::DCtx take();

    /// Records the number of contexts that the pool holds when a call starts
    /// to lend them, the number to which @c giveBack refills the pool with
    /// contexts that planning did not reach.
    void beginLending() noexcept
    {
        lendingStart_ = dctxs_.size();
    }

    /// Moves contexts that the pool holds into the chunks of @p chunks that
    /// hold none, in order, while the pool holds any. The contexts are not
    /// reset yet: planning resets each context when it reaches its chunk.
    void lend(poly::span<PreparedGPUChunk> chunks);

    /// Takes back the context of each of @p chunks, which must not be used
    /// after this call: every context that planning reached, and the contexts
    /// lent to chunks that planning did not reach while the pool holds fewer
    /// contexts than when the call began lending. It frees the others.
    void giveBack(poly::span<PreparedGPUChunk> chunks);

    /// Takes back @p dctxs, which must not be used after this call.
    void giveBack(poly::span<openzl::DCtx> dctxs);

    /// The number of contexts that the pool holds.
    size_t size() const noexcept
    {
        return dctxs_.size();
    }

   private:
    std::vector<openzl::DCtx> dctxs_;
    /// The size of the pool when the current call began lending.
    size_t lendingStart_ = 0;
};

/**
 * Gives a decompression its device memory: the C++ form of
 * @c ZL_GPU_MemoryProvider. @c acquire and @c release follow the contract of
 * @c allocate and @c release in @c ZL_GPU_MemoryProviderDesc.
 */
class DeviceMemoryProvider {
   public:
    virtual ~DeviceMemoryProvider() = default;

   protected:
    // A derived provider can be copied or moved; a reference to this base
    // cannot.
    DeviceMemoryProvider()                                       = default;
    DeviceMemoryProvider(const DeviceMemoryProvider&)            = default;
    DeviceMemoryProvider& operator=(const DeviceMemoryProvider&) = default;
    DeviceMemoryProvider(DeviceMemoryProvider&&)                 = default;
    DeviceMemoryProvider& operator=(DeviceMemoryProvider&&)      = default;

   public:
    /**
     * Sets @p block_d to @p size bytes of device memory, aligned to
     * @p alignment, for work that the caller then enqueues on @p stream.
     *
     * @returns Success, or an error such as @c allocation.
     */
    virtual ZL_Report acquire(
            const Stream& stream,
            size_t size,
            size_t alignment,
            std::byte*& block_d) = 0;

    /**
     * Tells the provider that the caller enqueued the last work that uses
     * @p block_d on @p stream.
     */
    virtual void release(const Stream& stream, std::byte* block_d) noexcept = 0;
};

/**
 * The C++ form of @c ZL_GPU_MemoryProvider_createPerCall. No block outlives
 * its call, so it works with every stream handle, such as CUDA's NULL.
 */
class PerCallDeviceMemoryProvider final : public DeviceMemoryProvider {
   public:
    /// @returns Success, or the error of @c Stream::allocate.
    ZL_Report acquire(
            const Stream& stream,
            size_t size,
            size_t alignment,
            std::byte*& block_d) override;

    void release(const Stream& stream, std::byte* block_d) noexcept override;
};

/**
 * Consecutive whole frames of a batch and their chunks. One task prepares them
 * and plans their decode, in order. The tasks of a batch run at the same time
 * on an executor.
 */
struct PlanningTask {
    size_t firstFrame = 0;
    size_t numFrames  = 0;
    size_t firstChunk = 0;
    size_t numChunks  = 0;

    bool operator==(const PlanningTask& other) const
    {
        return firstFrame == other.firstFrame && numFrames == other.numFrames
                && firstChunk == other.firstChunk
                && numChunks == other.numChunks;
    }
};

/**
 * The most chunks that a planning task takes, unless one frame has more.
 * Smaller tasks pay more fixed costs per chunk, and larger tasks lose CPU
 * cache locality and leave too few tasks to balance across threads.
 */
inline constexpr size_t kChunksPerPlanningTask = 64;

/**
 * Whether a frame status of @p code says that the frame is broken: the CPU
 * decoder rejects the frame too, with the same buffer. Every other nonzero
 * code says that the CPU must decode the frame. The code alone gives the kind
 * of a frame, also for a rejection by core's parsers.
 */
bool isBrokenFrameCode(uint32_t code);

/**
 * Splits @p frames into planning tasks, in frame order. A task takes whole
 * frames while it holds at most @c kChunksPerPlanningTask chunks, so a frame
 * with more chunks is a task of its own. The tasks do not depend on the
 * executor, so neither do the plans.
 *
 * @returns The tasks, or @c parameter_invalid if the chunks do not come in
 * increasing frame index or if a chunk names no frame.
 */
Result<std::vector<PlanningTask>> planningTasksOf(const ParsedFrames& frames);

/**
 * Reads the frame, formal chunk, and transform headers from the host ranges of
 * @p frames, and prepares one DCTX per chunk. Also reads the first and last
 * bytes of each stored stream that a codec planner reads, such as zstd's frame
 * header. It reads no device memory.
 *
 * Each DCTX takes its chunk's address from @c PreparedGPUChunk::chunkStart.
 * The plan records its stored streams as offsets from that address.
 *
 * For a frame from its jump table, it also checks the table against the
 * frame: the frame header size, each chunk's header size and size, and the
 * end-of-frame marker.
 *
 * @param pool Gives the DCTX of each chunk when planning reaches the chunk,
 * and takes every DCTX back on an error.
 * @param executor Prepares the planning tasks of @p frames at the same time
 * when it is parallel. The result and the error do not depend on it.
 * @returns One prepared chunk per entry of @c frames.chunks, in the same
 * order, or the error of the first task that fails. @c parameter_invalid if a
 * frame has no host range, if a host range has no address or is out of order or
 * outside its frame, if a header or chunk is outside its frame, if no single
 * host range holds a chunk of a frame without a device copy or other bytes
 * inside a frame that does not come from its jump table, or if chunks are not
 * in increasing frame index order. @c corruption if a frame ends before bytes
 * that planning reads. @c temporaryLibraryLimitation if a jump table does not
 * match its frame, or if the host ranges of a frame from its jump table miss
 * bytes that planning reads.
 * @throws std::bad_alloc or openzl::Exception if an allocation fails.
 */
Result<std::vector<PreparedGPUChunk>> prepareChunksForPlanning(
        const ParsedFrames& frames,
        DCtxPool& pool,
        const Executor& executor = Executor{});

/// The planner's view of @p chunk, valid while @p chunk is alive and unchanged.
PreparedGpuChunkView viewOf(PreparedGPUChunk& chunk);

/**
 * The checksums that a decompression verifies on the device, as core's
 * @c ZL_DParam_checkCompressedChecksum and @c ZL_DParam_checkContentChecksum
 * select them for its CPU decoder. A frame that stores no such checksum gets
 * no check.
 */
struct ChecksumChecks {
    /// Verify the checksum of each chunk's compressed bytes, in the device
    /// copy of the frame that the decode reads.
    bool compressed = true;
    /// Verify the checksum of each chunk's decoded output, after the decode
    /// writes it.
    bool content = true;
};

/**
 * Parses @p frame_h, one frame in host memory without a trailer, as
 * @c parseFrames parses a frame with a host copy: it decodes the frame header
 * and walks the chunk headers. The frame's host range points into
 * @p frame_h.
 *
 * @returns The frame and its chunks, or the error of the walk, before
 * @c parseFrames maps it to the status of the frame.
 * @throws std::bad_alloc or openzl::Exception if an allocation fails.
 */
Result<ParsedFrames> parseHostFrame(poly::span<const std::byte> frame_h);

/**
 * Parses each of @p frames and appends it to @p parsed, in order. Waits for
 * the device if a frame has only a device copy.
 *
 * A frame with a host copy is parsed in place, with no copy, and without the
 * trailer that it can end with. A frame whose trailer is not removable is
 * rejected for the CPU. A frame with only a device copy comes from its jump
 * table: @c fetchJumpTables copies the tables, the headers, and the
 * planning bytes of all such frames to the host, and this function waits for
 * each of its gathers. A frame with only a device copy and no usable table is
 * rejected, as @c ZL_GPU_Frame describes. Each frame keeps its device copy, if
 * it has one, so the decode does not upload it.
 *
 * A frame that does not parse does not fail the call: the call appends it
 * with its error code in @c ParsedFrame::status. Only a code that
 * @c ZL_GPU_DCtx_decompress names as the code of a call error fails the call.
 *
 * @param frames The frames, each with a host copy, a device copy, or both. Each
 * copy must stay valid while @p parsed refers to it.
 * @param stream Stream of the device that holds the device copies. Not used
 * when every frame has a host copy.
 * @returns Success, or an error of the whole call: @c parameter_invalid if
 * @p frames is empty, if a frame has no copy, or if a frame runs past the end
 * of the address space, the device's error if a frame has only a device copy
 * and the device cannot tell whether it can gather, the error of a gather, or
 * the error of a frame whose code is the code of a call error. After an error,
 * @p parsed can hold part of the frames, so the caller must discard it.
 * @throws std::bad_alloc or openzl::Exception if an allocation fails.
 *
 * @note Only frame format version 21 and newer is supported.
 */
ZL_Report parseFrames(
        const Stream& stream,
        poly::span<const ZL_GPU_Frame> frames,
        ParsedFrames& parsed);

/**
 * Same as the form without a pool, with core contexts from @p pool. Parses
 * the frames at the same time when @p executor is parallel, with one context
 * for each task. When no task throws, the result and the error do not depend
 * on @p executor.
 *
 * Core checks the compressed checksum of a chunk before it parses the next
 * chunk. So if @p checksums checks compressed checksums, and a frame fails
 * after some of its chunks parsed, the frame fails with
 * @c compressedChecksumWrong when one of those chunks has a wrong compressed
 * checksum, hashed on the host. Only this failure path hashes.
 */
ZL_Report parseFrames(
        const Stream& stream,
        poly::span<const ZL_GPU_Frame> frames,
        ParsedFrames& parsed,
        DCtxPool& pool,
        const Executor& executor        = Executor{},
        const ChecksumChecks& checksums = ChecksumChecks{});

/**
 * Decompresses the chunks of every frame of @p frames on @p stream. Frame i
 * decodes into @c dsts_d[i].
 *
 * It plans from host memory only, with one plan for each planning task (see
 * @c planningTasksOf). It takes one block from @p deviceMemory for the
 * workspaces and the frames without a device copy. The DCTX of each chunk
 * comes from @p pool and goes back to it, also after an error.
 *
 * Each frame is planned or rejected, as @c ZL_GPU_DCtx_decompress describes.
 * A frame that parsing rejected keeps the code in its @c ParsedFrame::status.
 * If a planning task fails with an error that is not a call error, each of
 * its frames plans alone, and the call rejects only the frames that fail
 * alone.
 *
 * @param dsts_d One device buffer per frame.
 * @param dstSizes Receives the decompressed size of each frame on success, 0
 * for a rejected frame, or is empty.
 * @param status The status outputs of this call, as
 * @c ZL_GPU_DCtx_decompress describes them.
 * @param frames Every copy of every frame must stay valid and unchanged until
 * the enqueued work has completed on @p stream, also after an error.
 * @param executor Prepares and plans the planning tasks at the same time when
 * it is parallel. When no task throws, the result, the error, and the frame
 * statuses do not depend on it: the error is the first call error of the
 * planning tasks in task order, or else the first call error of the frames that
 * plan alone, in frame order.
 * @param checksums The checksums that the decode verifies. A mismatch reports
 * its code for its frame, as a kernel reports bad data. The checks run as
 * batches of the decode: the compressed checks in its first wave, before the
 * codec batches of that wave, and the content check of a chunk in the wave
 * after the one that writes the chunk's output. Every check and codec run
 * carries its rank in core's decode order, so the frame keeps the report that
 * core makes first, regardless of batch execution order.
 * @returns The number of frames that planning accepted on success,
 * or an error of the whole call, as @c ZL_GPU_DCtx_decompress describes. An
 * empty batch, mismatched spans, or invalid status buffers return
 * @c parameter_invalid before any work is enqueued.
 * @throws std::bad_alloc or openzl::Exception if an allocation fails.
 */
ZL_Report decompressChunks(
        const Stream& stream,
        poly::span<const poly::span<std::byte>> dsts_d,
        poly::span<size_t> dstSizes,
        const ZL_GPU_DecodeStatus& status,
        const ParsedFrames& frames,
        DCtxPool& pool,
        DeviceMemoryProvider& deviceMemory,
        const Executor& executor        = Executor{},
        const ChecksumChecks& checksums = ChecksumChecks{});

/// A batch of frames that @c DCtx::prepareFrames parsed and planned.
struct PreparedFrames;

/**
 * A GPU decompression context: the C++ form of @c ZL_GPU_DCtx.
 *
 * The context decodes on the immutable @c Device that the caller attaches.
 * Unlike @c openzl::DCtx, it returns decode errors as @c ZL_Report values. An
 * allocation failure still throws, as @c decompress documents. It keeps core
 * contexts from one call to the next.
 *
 * Unlike core's @c ZL_DCtx, which keeps a stream arena by default, it keeps no
 * device memory, because GPU callers account for device memory in their own
 * arenas. Each call takes its device memory from the @c DeviceMemoryProvider
 * that the context references (see @c refMemoryProvider).
 *
 * Several contexts can reference one device at the same time on different
 * threads. Do not call one context from two threads at the same time.
 */
class DCtx {
   public:
    DCtx();
    DCtx(const DCtx&) = delete;
    DCtx(DCtx&&) noexcept;
    DCtx& operator=(const DCtx&) = delete;
    DCtx& operator=(DCtx&&) noexcept;
    ~DCtx();

    /**
     * Attaches @p device (referenced, not owned; must outlive this context).
     * Rejects switching to a different device while a prepared plan is pending
     * or a prepare or decode call is active on this context, leaving the
     * attached device and any prepared plan intact. Re-attaching the same
     * device succeeds.
     */
    ZL_Report refDevice(Device& device)
    {
        return refDevice(&device);
    }

    /**
     * Attaches @p device or detaches when @p device is null. Rejects changing
     * or detaching the device while a prepared plan is pending or a prepare or
     * decode call is active on this context, leaving the attached device and
     * any prepared plan intact. Re-attaching the same device succeeds.
     */
    ZL_Report refDevice(Device* device);

    /// Same as @c ZL_GPU_DCtx_refExecutor.
    void refExecutor(const ZL_GPU_Executor* executor)
    {
        executor_ = Executor{ executor };
    }

    /// Same as @c ZL_GPU_DCtx_refMemoryProvider.
    void refMemoryProvider(DeviceMemoryProvider* memory)
    {
        memory_ = memory;
    }

    /// Same as @c ZL_GPU_DCtx_setParameter.
    ZL_Report setParameter(DParam param, int value);

    /// Same as @c ZL_GPU_DCtx_getParameter.
    int getParameter(DParam param) const;

    /// Same as @c ZL_GPU_DCtx_resetParameters.
    void resetParameters() noexcept;

    /**
     * Same as @c ZL_GPU_DCtx_decompress, with an empty span for no sizes,
     * except that it throws std::bad_alloc or openzl::Exception if an
     * allocation fails.
     */
    ZL_Report decompress(
            poly::span<const poly::span<std::byte>> dsts_d,
            poly::span<size_t> dstSizes,
            const ZL_GPU_DecodeStatus& status,
            poly::span<const ZL_GPU_Frame> frames,
            void* stream);

    /**
     * Same as @c ZL_GPU_DCtx_prepareFrames, with an empty span for no sizes
     * and for no statuses.
     *
     * @throws std::bad_alloc or openzl::Exception if an allocation fails.
     */
    ZL_Report prepareFrames(
            poly::span<size_t> decompressedSizes,
            poly::span<uint32_t> frameStatuses_h,
            poly::span<const ZL_GPU_Frame> frames,
            void* stream);

    /**
     * Same as @c ZL_GPU_DCtx_decompressPrepared, with an empty span for no
     * sizes. A throw also uses up the plan once the call submitted work.
     *
     * @throws std::bad_alloc or openzl::Exception if an allocation fails.
     */
    ZL_Report decompressPrepared(
            poly::span<const poly::span<std::byte>> dsts_d,
            poly::span<size_t> dstSizes,
            const ZL_GPU_DecodeStatus& status,
            void* stream);

    /// The core contexts that the context keeps for its next planning.
    size_t pooledContexts() const
    {
        return dctxPool_.size();
    }

   private:
    /// The provider of @c memory_, or the built-in per-call provider.
    DeviceMemoryProvider& deviceMemory();
    /// Releases the plan of @c prepareFrames, if there is one.
    void dropPrepared();

    Device* device_ = nullptr;
    Executor executor_;
    DeviceMemoryProvider* memory_ = nullptr;
    PerCallDeviceMemoryProvider perCallMemory_;
    DCtxPool dctxPool_;
    /// The parameters that the caller set, with 0 for a default, as in
    /// core's @c ZL_DCtx.
    GDParams params_{};
    /// The batch that @c prepareFrames planned, until @c decompressPrepared.
    std::unique_ptr<PreparedFrames> prepared_;
    /// True while a prepare or decode call is active on this context.
    bool activeCall_ = false;
};

} // namespace openzl::gpu

struct ZL_GPU_Device_s {
    std::unique_ptr<openzl::gpu::Device> device;
};

struct ZL_GPU_DCtx_s {
    openzl::gpu::DCtx dctx;
};

struct ZL_GPU_MemoryProvider_s {
    std::unique_ptr<openzl::gpu::DeviceMemoryProvider> provider;
};
