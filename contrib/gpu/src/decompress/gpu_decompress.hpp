// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <memory>
#include <vector>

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
 * One frame of a batch. Planning reads only @c ranges_h, and the decode reads
 * @c src_d.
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
    /// @c parseDeviceFrame makes. Temporary: a device frame will hold only the
    /// ranges that its jump table lists.
    std::vector<HostRange> ranges_h;
};

/**
 * The frames of a batch and their chunks. @c parseDeviceFrame and
 * @c parseHostFrame each append one frame. Parsing finds each frame's header
 * and chunks. It does not decode the chunks: planning does.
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
 * Reads the frame, formal chunk, and transform headers from the host ranges of
 * @p frames, and prepares one DCTX per chunk. Also reads the first and last
 * bytes of each stored stream that a codec planner reads, such as zstd's frame
 * header. It reads no device memory.
 *
 * Each DCTX parses its chunk in the host range that holds it, so its stored
 * streams point into that range. The plan records them as offsets.
 *
 * @returns One prepared chunk per entry of @c frames.chunks, in the same
 * order, or an error. @c parameter_invalid if a frame has no host range, if a
 * host range has no address or is out of order or outside its frame, if a
 * header or chunk is outside its frame, or if no single host range holds a
 * chunk. @c corruption if no host range holds bytes that planning reads.
 * @throws std::bad_alloc or openzl::Exception if an allocation fails.
 */
Result<std::vector<PreparedGPUChunk>> prepareChunksForPlanning(
        const ParsedFrames& frames);

/// The planner's view of @p chunk, valid while @p chunk is alive and unchanged.
PreparedGpuChunkView viewOf(PreparedGPUChunk& chunk);

/**
 * Enumerates the chunks in one host-readable frame. A temporary solution until
 * we have a jump table supported by ZL frame format footer.
 *
 * The frame gets the next frame index, @p src_h becomes its one host range,
 * and it has no device copy.
 *
 * @param src_h The complete frame in host memory. It must stay valid while
 * @p frames refers to it.
 * @param frames Receives the frame. Appended
 * on success and unchanged on error.
 * @returns The compressed frame size on success, or an error.
 * @throws std::bad_alloc or openzl::Exception if an allocation fails.
 *
 * @note Only frame format version 21 and newer is supported.
 */
ZL_Report parseHostFrame(
        poly::span<const std::byte> src_h,
        ParsedFrames& frames);

/**
 * Copies one device frame to host and enumerates its chunks. @p frames keeps
 * the copy as the frame's one host range, so planning does not copy the
 * headers again, and @p src_d as its device copy.
 *
 * @param stream Stream of the device whose memory holds @p src_d. The
 * device-to-host copy runs on it and is synchronized before this function
 * returns.
 * @param src_d Device allocation containing one complete compressed frame.
 * @param frames Receives the frame. Appended
 * on success and unchanged on error.
 * @returns The compressed frame size on success, or an error.
 * @throws std::bad_alloc or openzl::Exception if an allocation fails.
 */
ZL_Report parseDeviceFrame(
        const Stream& stream,
        poly::span<const std::byte> src_d,
        ParsedFrames& frames);

/**
 * Decompresses independently prepared chunks on @p stream.
 *
 * @param stream Stream of the device whose memory holds @p dst_d and
 * @c ParsedFrame::src_d. Decompression is enqueued on it.
 * @param dst_d Device allocation that receives decompressed output.
 * @param dstCapacity Capacity of @p dst_d in bytes.
 * @param frames The batch's frames. Planning reads their host ranges. Their
 * device copies must remain valid until the enqueued work has completed on
 * @p stream.
 * @returns The decompressed size on success, or an error. An empty batch, or
 * a frame without a device copy, returns @c parameter_invalid. The planner
 * cannot yet combine frames, so a batch with chunks of more than one frame
 * returns
 * @c temporaryLibraryLimitation. A frame with more than one output, or with
 * an output that is not serial, returns @c temporaryLibraryLimitation.
 * @throws std::bad_alloc or openzl::Exception if an allocation fails.
 */
ZL_Report decompressChunks(
        const Stream& stream,
        void* dst_d,
        size_t dstCapacity,
        const ParsedFrames& frames);

/**
 * A GPU decompression context: the C++ form of @c ZL_GPU_DCtx.
 *
 * The context decodes on the device that the caller attaches. Unlike
 * @c openzl::DCtx, it returns decode errors as @c ZL_Report values. An
 * allocation failure still throws, as @c decompressSerial documents.
 *
 * Several contexts can reference one device at the same time on different
 * threads. Do not call one context from two threads at the same time.
 */
class DCtx {
   public:
    DCtx()                       = default;
    DCtx(const DCtx&)            = delete;
    DCtx(DCtx&&)                 = default;
    DCtx& operator=(const DCtx&) = delete;
    DCtx& operator=(DCtx&&)      = default;
    ~DCtx()                      = default;

    /// The device is referenced, not owned. It must outlive this context.
    void refDevice(Device& device)
    {
        device_ = &device;
    }

    /**
     * Same as @c ZL_GPU_DCtx_decompress.
     * @throws std::bad_alloc or openzl::Exception if an allocation fails.
     */
    ZL_Report decompressSerial(
            poly::span<std::byte> dst_d,
            poly::span<const std::byte> src_d,
            void* stream);

    /**
     * Same as @c ZL_GPU_DCtx_decompressFrames.
     *
     * @param dsts_d The output buffer of each frame.
     * @param dstSizes Receives the decompressed size of each frame, or is
     * empty.
     * @throws std::bad_alloc or openzl::Exception if an allocation fails.
     */
    ZL_Report decompressFrames(
            poly::span<const poly::span<std::byte>> dsts_d,
            poly::span<size_t> dstSizes,
            poly::span<const ZL_GPU_Frame> frames,
            void* stream);

   private:
    Device* device_ = nullptr;
};

} // namespace openzl::gpu

struct ZL_GPU_Device_s {
    std::unique_ptr<openzl::gpu::Device> device;
};

struct ZL_GPU_DCtx_s {
    openzl::gpu::DCtx dctx;
};
