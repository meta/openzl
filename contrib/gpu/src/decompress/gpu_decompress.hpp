// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

#include "contrib/gpu/src/common/executor.hpp"
#include "contrib/gpu/src/common/result.hpp"
#include "contrib/gpu/src/decompress/gpu_decompress.h"
#include "contrib/gpu/src/device/device.hpp"
#include "contrib/gpu/src/planning/decode_planner.hpp"
#include "openzl/cpp/DCtx.hpp"
#include "openzl/cpp/poly/Span.hpp"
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
    /// offset and disjoint. A host copy of the whole frame is one range at
    /// offset 0: the caller's host frame, or the full copy that
    /// @c parseFrames makes of a device frame. Temporary: a device frame will
    /// hold only the ranges that its jump table lists.
    std::vector<HostRange> ranges_h;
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
};

/** One chunk prepared for GPU decode planning. */
struct PreparedGPUChunk {
    GPUChunk chunk;
    /// Start of the chunk in the host range of its frame that holds it. The
    /// stored streams of @c dctx point into it.
    const std::byte* chunkStart = nullptr;
    openzl::DCtx dctx;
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
 * The pool keeps every context that it takes back, so it holds as many
 * contexts as the largest batch so far.
 */
class DCtxPool {
   public:
    /// A context that the pool holds (with its parameters and operation errors
    /// reset), or a new one if it holds none.
    openzl::DCtx take();

    /// Takes back the context of each of @p chunks, which must not be used
    /// after this call.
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
};

/**
 * Gives a decompression its device memory. The decompression asks once, on
 * the calling thread, after planning, and releases the memory after it
 * enqueues the last work that uses it.
 */
class DeviceMemoryProvider {
   public:
    virtual ~DeviceMemoryProvider() = default;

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
     * @p block_d on @p stream. This is not a free: the provider keeps the
     * memory valid until that work completes.
     */
    virtual void release(const Stream& stream, std::byte* block_d) noexcept = 0;
};

/**
 * The default @c DeviceMemoryProvider: one block of device memory that a GPU
 * decompression context keeps from one call to the next. Threads that each
 * allocate stream-ordered memory on every call wait on a lock in the CUDA
 * runtime.
 *
 * The block belongs to the stream that allocated it. An @c acquire on the
 * same stream reuses the block without waiting, because the stream runs the
 * new work after the old. Two streams are the same when they have the same
 * device and native handle, so @c acquire rejects a handle for which
 * @c Device::namesOneStream is false, such as CUDA's NULL. An @c acquire on
 * another stream frees the block in the order of the old stream, so the old
 * stream must stay valid until then, or until @c reset.
 *
 * On one stream, the block grows to the largest size and alignment that a call
 * needed so far, so calls that alternate between needs reuse it. It does not
 * shrink until @c reset.
 *
 * With @c Lifetime::oneCall, @c release frees the block in stream order, so no
 * block outlives its call and @c acquire accepts every handle.
 */
class DeviceMemoryBlock final : public DeviceMemoryProvider {
   public:
    enum class Lifetime {
        /// Keeps the block for the next call on the same stream.
        acrossCalls,
        /// Frees the block when the call releases it.
        oneCall,
    };

    DeviceMemoryBlock() = default;
    explicit DeviceMemoryBlock(Lifetime lifetime) noexcept
            : lifetime_{ lifetime }
    {
    }
    DeviceMemoryBlock(const DeviceMemoryBlock&)            = delete;
    DeviceMemoryBlock& operator=(const DeviceMemoryBlock&) = delete;
    DeviceMemoryBlock(DeviceMemoryBlock&& other) noexcept;
    DeviceMemoryBlock& operator=(DeviceMemoryBlock&& other) noexcept;
    ~DeviceMemoryBlock() override;

    /**
     * Checks that this block can serve work on @p stream.
     *
     * @returns Success, or @c parameter_invalid, with @c Lifetime::acrossCalls,
     * if @p stream's handle does not name one stream, or if @p stream is being
     * captured into a graph. A captured allocation gets memory only when the
     * graph runs, so a kept block must not hold one.
     */
    ZL_Report checkStream(const Stream& stream) const;

    /**
     * The block stays valid for work on @p stream until the next @c acquire or
     * @c reset, or with @c Lifetime::oneCall, until the stream completes the
     * work enqueued before @c release.
     *
     * @returns Success, the error of @c checkStream, or the error of
     * @c Stream::allocate, after which this object holds no block.
     */
    ZL_Report acquire(
            const Stream& stream,
            size_t size,
            size_t alignment,
            std::byte*& block_d) override;

    /// Keeps the block for the next call, or with @c Lifetime::oneCall, frees
    /// it in stream order.
    void release(const Stream&, std::byte*) noexcept override;

    /// Frees the block in the order of the stream that allocated it.
    void reset() noexcept;

   private:
    Lifetime lifetime_ = Lifetime::acrossCalls;
    /// The stream that allocated the block, set only while there is a block.
    std::optional<Stream> stream_;
    std::byte* block_d_ = nullptr;
    size_t size_        = 0;
    size_t alignment_   = 1;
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
 * The most chunks that a planning task takes, unless one frame has more. In a
 * benchmark with 16 threads, tasks of 64 to 128 one-chunk frames planned
 * fastest: smaller tasks pay more fixed costs per chunk, and larger tasks lose
 * the CPU cache and leave too few tasks to balance across threads.
 */
inline constexpr size_t kChunksPerPlanningTask = 64;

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
 * Each DCTX parses its chunk in the host range that holds it, so its stored
 * streams point into that range. The plan records them as offsets.
 *
 * @param pool Gives the DCTX of each chunk, and takes them back on an error.
 * @param executor Prepares the planning tasks of @p frames at the same time
 * when it is parallel. The result and the error do not depend on it.
 * @returns One prepared chunk per entry of @c frames.chunks, in the same
 * order, or the error of the first task that fails. @c parameter_invalid if a
 * frame has no host range, if a host range has no address or is out of order or
 * outside its frame, if a header or chunk is outside its frame, or if no single
 * host range holds a chunk. @c corruption if no host range holds bytes that
 * planning reads.
 * @throws std::bad_alloc or openzl::Exception if an allocation fails.
 */
Result<std::vector<PreparedGPUChunk>> prepareChunksForPlanning(
        const ParsedFrames& frames,
        DCtxPool& pool,
        const Executor& executor = Executor{});

/// The planner's view of @p chunk, valid while @p chunk is alive and unchanged.
PreparedGpuChunkView viewOf(PreparedGPUChunk& chunk);

/**
 * Parses each of @p frames and appends it to @p parsed, in order. Waits for
 * the device if a frame has only a device copy.
 *
 * A frame with a host copy is parsed in place, with no copy. A frame with only
 * a device copy comes to the host whole, together with the other such frames,
 * in one batch that this function waits for. Temporary: a jump table replaces
 * that full copy. Each frame keeps its device copy, if it has one, so the
 * decode does not upload it.
 *
 * @param frames The frames, each with a host copy, a device copy, or both. Each
 * copy must stay valid while @p parsed refers to it.
 * @param stream Stream of the device that holds the device copies. Not used
 * when every frame has a host copy.
 * @returns Success, or an error: @c parameter_invalid if @p frames is empty or
 * a frame has no copy, or the error of the first frame that does not parse.
 * After an error, @p parsed can hold part of the frames, so the caller must
 * discard it.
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
 * for each task. The result and the error do not depend on @p executor: the
 * error is the error of the first frame that does not parse.
 */
ZL_Report parseFrames(
        const Stream& stream,
        poly::span<const ZL_GPU_Frame> frames,
        ParsedFrames& parsed,
        DCtxPool& pool,
        const Executor& executor = Executor{});

/**
 * Decompresses the chunks of every frame of @p frames on @p stream. Frame i
 * decodes into @c dsts_d[i].
 *
 * It plans first, from host memory only, with one plan for each planning task
 * (see @c planningTasksOf) and the DCTX of each chunk from @p pool. It then
 * takes one block from @p deviceMemory for the workspaces and for the frames
 * without a device copy, copies those frames to the block, and launches the
 * decode of each task, in task order. The contexts go back to @p pool, also
 * after an error.
 *
 * @param dsts_d One device buffer per frame.
 * @param dstSizes Receives the decompressed size of each frame on success, or
 * is empty.
 * @param frames Every copy of every frame must stay valid and unchanged until
 * the enqueued work has completed on @p stream, also after an error.
 * @param executor Prepares and plans the planning tasks at the same time when
 * it is parallel. The result and the error do not depend on it: the error is
 * the error of the first task that fails.
 * @returns The decompressed size of every frame together on success, or an
 * error. An empty batch, or @p dsts_d or a non-empty @p dstSizes of another
 * length than the number of frames, returns @c parameter_invalid. A frame with
 * more than one output, or with an output that is not serial, returns
 * @c temporaryLibraryLimitation.
 * @throws std::bad_alloc or openzl::Exception if an allocation fails.
 */
ZL_Report decompressChunks(
        const Stream& stream,
        poly::span<const poly::span<std::byte>> dsts_d,
        poly::span<size_t> dstSizes,
        const ParsedFrames& frames,
        DCtxPool& pool,
        DeviceMemoryProvider& deviceMemory,
        const Executor& executor = Executor{});

/**
 * A GPU decompression context: the C++ form of @c ZL_GPU_DCtx.
 *
 * The context decodes on the device that the caller attaches. Unlike
 * @c openzl::DCtx, it returns decode errors as @c ZL_Report values. An
 * allocation failure still throws, as @c decompress documents. It keeps core
 * contexts and device memory from one call to the next.
 *
 * Several contexts can reference one device at the same time on different
 * threads. Do not call one context from two threads at the same time.
 */
class DCtx {
   public:
    DCtx() = default;
    /// @p lifetime is how long this context keeps its device memory.
    explicit DCtx(DeviceMemoryBlock::Lifetime lifetime) noexcept
            : deviceMemory_{ lifetime }
    {
    }
    DCtx(const DCtx&)            = delete;
    DCtx(DCtx&&)                 = default;
    DCtx& operator=(const DCtx&) = delete;
    DCtx& operator=(DCtx&&)      = default;
    ~DCtx()                      = default;

    /**
     * The device is referenced, not owned. It must outlive this context. This
     * context frees its device memory through the device, so destroy this
     * context before the device. Another device than the current one first
     * frees the device memory that this context keeps.
     */
    void refDevice(Device& device)
    {
        if (&device != device_) {
            deviceMemory_.reset();
        }
        device_ = &device;
    }

    /// Same as @c ZL_GPU_DCtx_refExecutor.
    void refExecutor(const ZL_GPU_Executor* executor)
    {
        executor_ = Executor{ executor };
    }

    /**
     * Same as @c ZL_GPU_DCtx_decompress.
     *
     * @param dsts_d The output buffer of each frame.
     * @param dstSizes Receives the decompressed size of each frame, or is
     * empty.
     * @throws std::bad_alloc or openzl::Exception if an allocation fails.
     */
    ZL_Report decompress(
            poly::span<const poly::span<std::byte>> dsts_d,
            poly::span<size_t> dstSizes,
            poly::span<const ZL_GPU_Frame> frames,
            void* stream);

   private:
    Device* device_ = nullptr;
    Executor executor_;
    DCtxPool dctxPool_;
    DeviceMemoryBlock deviceMemory_;
};

} // namespace openzl::gpu

struct ZL_GPU_Device_s {
    std::unique_ptr<openzl::gpu::Device> device;
};

struct ZL_GPU_DCtx_s {
    openzl::gpu::DCtx dctx;
};
