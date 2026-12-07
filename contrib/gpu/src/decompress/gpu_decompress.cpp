// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <utility>
#include <vector>

#include "contrib/gpu/src/allocation/decode_resources.hpp"
#include "contrib/gpu/src/decompress/gpu_decompress.hpp"
#include "contrib/gpu/src/device/device.hpp"
#include "contrib/gpu/src/execution/decode_executor.hpp"
#include "contrib/gpu/src/planning/decode_plan.hpp"
#include "contrib/gpu/src/planning/decode_planner.hpp"
#include "openzl/common/errors_internal.h"
#include "openzl/common/opaque.h"
#include "openzl/common/operation_context.h"
#include "openzl/cpp/DCtx.hpp"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/decompress/dctx2.h"
#include "openzl/shared/overflow.h"
#include "openzl/zl_data.h"
#include "openzl/zl_decompress.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {

namespace {

// openzl::FrameInfo reports a corrupt header by throwing, and this code must
// not throw.
using FrameInfoPtr =
        std::unique_ptr<ZL_FrameInfo, decltype(&ZL_FrameInfo_free)>;

} // namespace

namespace {

/**
 * Reads ranges of a batch's frames from their host ranges. It finds every range
 * in the same way, whatever produced the frame's host ranges.
 */
class FrameReader {
   public:
    explicit FrameReader(const ParsedFrames& frames) : frames_(frames) {}

    /// The host bytes at @p offset of frame @p frameIdx, of @p size bytes, or
    /// an empty span if the frame does not exist or no single host range of
    /// the frame holds all of them.
    poly::span<const std::byte>
    find(size_t frameIdx, size_t offset, size_t size) const
    {
        if (frameIdx >= frames_.frames.size()) {
            return {};
        }
        const std::vector<HostRange>& ranges_h =
                frames_.frames[frameIdx].ranges_h;
        // The last range that starts at or before offset.
        const auto after = std::upper_bound(
                ranges_h.begin(),
                ranges_h.end(),
                offset,
                [](size_t value, const HostRange& range) {
                    return value < range.offset;
                });
        if (after == ranges_h.begin()) {
            return {};
        }
        const HostRange& range = *(after - 1);
        const size_t skip      = offset - range.offset;
        if (skip > range.bytes_h.size() || size > range.bytes_h.size() - skip) {
            return {};
        }
        return range.bytes_h.subspan(skip, size);
    }

    /**
     * Reads the bytes at @p offset of frame @p frameIdx into @p dst_h.
     *
     * @returns Success, or @c corruption if no single host range of the frame
     * holds the bytes.
     */
    ZL_Report read(poly::span<std::byte> dst_h, size_t frameIdx, size_t offset)
            const
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        if (dst_h.empty()) {
            return ZL_returnSuccess();
        }
        const poly::span<const std::byte> src_h =
                find(frameIdx, offset, dst_h.size());
        ZL_ERR_IF(
                src_h.empty(),
                corruption,
                "No host range of the frame holds bytes that planning reads");
        std::memcpy(dst_h.data(), src_h.data(), dst_h.size());
        return ZL_returnSuccess();
    }

   private:
    const ParsedFrames& frames_;
};

/**
 * Checks that each frame has host ranges, that they have addresses, are sorted
 * and disjoint, and are inside the frame, and that every header and chunk is
 * inside its frame.
 */
ZL_Report checkBatch(const ParsedFrames& frames)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    for (const ParsedFrame& frame : frames.frames) {
        ZL_ERR_IF(
                frame.frameHeaderSize == 0
                        || frame.frameHeaderSize > frame.frameSize,
                parameter_invalid);
        ZL_ERR_IF(
                frame.ranges_h.empty(),
                parameter_invalid,
                "A frame has no host range");
        size_t end = 0;
        for (const HostRange& range : frame.ranges_h) {
            ZL_ERR_IF(
                    range.bytes_h.data() == nullptr,
                    parameter_invalid,
                    "A host range has no address");
            ZL_ERR_IF(
                    range.offset < end || range.bytes_h.size() > frame.frameSize
                            || range.offset
                                    > frame.frameSize - range.bytes_h.size(),
                    parameter_invalid,
                    "Host ranges must be sorted, disjoint, and inside their "
                    "frame");
            end = range.offset + range.bytes_h.size();
        }
    }
    for (const GPUChunk& chunk : frames.chunks) {
        ZL_ERR_IF_GE(chunk.frameIdx, frames.frames.size(), parameter_invalid);
        const size_t frameSize = frames.frames[chunk.frameIdx].frameSize;
        ZL_ERR_IF(
                chunk.chunkHeaderSize == 0
                        || chunk.chunkHeaderSize > chunk.chunkSize
                        || chunk.chunkSize > frameSize
                        || chunk.chunkOffset > frameSize - chunk.chunkSize,
                parameter_invalid,
                "A chunk is outside its frame");
    }
    return ZL_returnSuccess();
}

struct StagedHeaders {
    // frameHeaders_h and chunkHeaders_h point into storage_h. A move keeps the
    // vector's buffer, so the spans stay valid, but a copy would leave them
    // pointing into the source object. Only move construction is used, so
    // assignment stays deleted.
    StagedHeaders()                                = default;
    StagedHeaders(const StagedHeaders&)            = delete;
    StagedHeaders& operator=(const StagedHeaders&) = delete;
    StagedHeaders(StagedHeaders&&)                 = default;
    StagedHeaders& operator=(StagedHeaders&&)      = delete;
    ~StagedHeaders()                               = default;

    // TODO(maxmandina): Explore context-owned pinned staging if header-copy
    // latency becomes worth amortizing.
    std::vector<std::byte> storage_h;
    std::vector<poly::span<const std::byte>> frameHeaders_h;
    /// One formal chunk header per chunk, in chunk order.
    std::vector<poly::span<const std::byte>> chunkHeaders_h;
};

/// Reads every frame header and formal chunk header. @c checkBatch has
/// checked that each one is inside its frame.
Result<StagedHeaders> readHeaders(
        const FrameReader& reader,
        poly::span<const ParsedFrame> frames,
        poly::span<const GPUChunk> chunks)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);

    size_t stagingSize = 0;
    for (const ParsedFrame& frame : frames) {
        ZL_ERR_IF(
                ZL_overflowAddST(
                        stagingSize, frame.frameHeaderSize, &stagingSize),
                allocation);
    }
    for (const GPUChunk& chunk : chunks) {
        ZL_ERR_IF(
                ZL_overflowAddST(
                        stagingSize, chunk.chunkHeaderSize, &stagingSize),
                allocation);
    }

    StagedHeaders stagedHeaders;
    stagedHeaders.frameHeaders_h.reserve(frames.size());
    stagedHeaders.chunkHeaders_h.reserve(chunks.size());

    // Allocate the host buffer before starting copies or creating views into
    // it, so its address cannot move.
    ZL_ERR_IF_GT(stagingSize, stagedHeaders.storage_h.max_size(), allocation);
    stagedHeaders.storage_h.resize(stagingSize);
    const poly::span<std::byte> storage_h{ stagedHeaders.storage_h };

    size_t offset = 0;
    for (size_t f = 0; f < frames.size(); ++f) {
        const poly::span<std::byte> header_h =
                storage_h.subspan(offset, frames[f].frameHeaderSize);
        ZL_ERR_IF_ERR(reader.read(header_h, f, 0));
        stagedHeaders.frameHeaders_h.emplace_back(header_h);
        offset += header_h.size();
    }
    for (const GPUChunk& chunk : chunks) {
        const poly::span<std::byte> header_h =
                storage_h.subspan(offset, chunk.chunkHeaderSize);
        ZL_ERR_IF_ERR(reader.read(header_h, chunk.frameIdx, chunk.chunkOffset));
        stagedHeaders.chunkHeaders_h.emplace_back(header_h);
        offset += header_h.size();
    }
    return stagedHeaders;
}

/**
 * Prepares the context of @p prepared for its chunk, whose header is
 * @p chunkHeader_h, and sets @c PreparedGPUChunk::chunkStart.
 */
ZL_Report prepareDctx(
        PreparedGPUChunk& prepared,
        poly::span<const std::byte> chunkHeader_h,
        poly::span<const FrameInfoPtr> frameInfos,
        const FrameReader& reader)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const GPUChunk& chunk = prepared.chunk;
    ZL_DCtx* const dctx   = prepared.dctx.get();
    ZL_ERR_IF_ERR(ZL_DCtx_setParameter(
            dctx, ZL_DParam_enableCodecFusion, ZL_TernaryParam_disable));
    // checkBatch has checked every frame index.
    ZL_ERR_IF_ERR(
            DCTX_initFromFrameInfo(dctx, frameInfos[chunk.frameIdx].get()));
    const poly::span<const std::byte> chunk_h =
            reader.find(chunk.frameIdx, chunk.chunkOffset, chunk.chunkSize);
    ZL_ERR_IF(
            chunk_h.empty(),
            parameter_invalid,
            "Planning needs each chunk in one host range");
    ZL_ERR_IF_ERR(DCTX_prepareFrameChunkFromHeader(
            dctx,
            chunkHeader_h.data(),
            chunkHeader_h.size(),
            chunk_h.data(),
            chunk.chunkSize));
    prepared.chunkStart = chunk_h.data();
    return ZL_returnSuccess();
}

/**
 * Creates the context of each of @p chunks, from @p pool. On an error, the
 * contexts go back to @p pool.
 */
Result<std::vector<PreparedGPUChunk>> createDctxsForChunks(
        const StagedHeaders& stagedHeaders,
        const FrameReader& reader,
        poly::span<const GPUChunk> chunks,
        DCtxPool& pool)
{
    // No shared DCTX exists until each per-chunk context is created.
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);

    std::vector<FrameInfoPtr> frameInfos;
    frameInfos.reserve(stagedHeaders.frameHeaders_h.size());
    for (poly::span<const std::byte> frameHeader_h :
         stagedHeaders.frameHeaders_h) {
        FrameInfoPtr frameInfo{
            ZL_FrameInfo_create(frameHeader_h.data(), frameHeader_h.size()),
            ZL_FrameInfo_free,
        };
        ZL_ERR_IF_NULL(frameInfo.get(), corruption);
        frameInfos.push_back(std::move(frameInfo));
    }

    ZL_ERR_IF_NE(stagedHeaders.chunkHeaders_h.size(), chunks.size(), GENERIC);
    std::vector<PreparedGPUChunk> result;
    result.reserve(chunks.size());
    for (size_t i = 0; i < chunks.size(); ++i) {
        result.push_back({ .chunk = chunks[i], .dctx = pool.take() });
        ZL_Report const prepared = prepareDctx(
                result.back(),
                stagedHeaders.chunkHeaders_h.at(i),
                frameInfos,
                reader);
        if (ZL_isError(prepared)) {
            pool.giveBack(result);
            ZL_ERR_IF_ERR(prepared);
        }
    }

    return result;
}

/// Sizes @p prepared's planning-byte buffers and reads each prefix and suffix
/// of a stored stream that a planner reads.
ZL_Report readPlanningBytes(
        PreparedGPUChunk& prepared,
        const FrameReader& reader)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const std::vector<StoredPlanningBytes> found =
            findStoredPlanningBytes(*prepared.dctx.get(), prepared.chunkStart);
    if (found.empty()) {
        return ZL_returnSuccess();
    }
    size_t total = 0;
    for (const StoredPlanningBytes& stored : found) {
        for (const ByteRange range : { stored.prefix, stored.suffix }) {
            // Core points every stored stream into its chunk.
            ZL_ERR_IF(
                    range.offset > prepared.chunk.chunkSize
                            || range.size
                                    > prepared.chunk.chunkSize - range.offset,
                    logicError);
            total += range.size;
        }
    }
    // The spans below point into this buffer, so it must not grow later.
    prepared.planningBytesStorage_h.resize(total);
    prepared.streamPlanningBytes_h.assign(
            ZL_DCtx_getNumStreams(prepared.dctx.get()), {});
    size_t offset   = 0;
    const auto read = [&](ByteRange range,
                          poly::span<const std::byte>& bytes_h) {
        const poly::span<std::byte> dst_h{
            prepared.planningBytesStorage_h.data() + offset, range.size
        };
        offset += range.size;
        bytes_h = dst_h;
        return reader.read(
                dst_h,
                prepared.chunk.frameIdx,
                prepared.chunk.chunkOffset + range.offset);
    };
    for (const StoredPlanningBytes& stored : found) {
        StreamPlanningBytes& bytes =
                prepared.streamPlanningBytes_h.at(stored.slot);
        ZL_ERR_IF_ERR(read(stored.prefix, bytes.prefix_h));
        ZL_ERR_IF_ERR(read(stored.suffix, bytes.suffix_h));
    }
    return ZL_returnSuccess();
}

/// Reads every chunk's transform headers and planning bytes.
ZL_Report readTransformHeadersAndPlanningBytes(
        const FrameReader& reader,
        poly::span<PreparedGPUChunk> preparedChunks)
{
    ZL_DCtx* const dctx = preparedChunks.empty()
            ? nullptr
            : preparedChunks.front().dctx.get();
    ZL_RESULT_DECLARE_SCOPE_REPORT(dctx);

    for (PreparedGPUChunk& prepared : preparedChunks) {
        const DFH_Struct* const frameHeader =
                DCtx_getFrameHeader(prepared.dctx.get());
        ZL_ERR_IF_NULL(frameHeader, logicError);
        ZL_ERR_IF_GT(
                frameHeader->totalTHSize,
                prepared.chunk.chunkSize - prepared.chunk.chunkHeaderSize,
                srcSize_tooSmall);
        prepared.transformHeaders_h.resize(frameHeader->totalTHSize);
    }

    for (PreparedGPUChunk& prepared : preparedChunks) {
        ZL_ERR_IF_ERR(reader.read(
                prepared.transformHeaders_h,
                prepared.chunk.frameIdx,
                prepared.chunk.chunkOffset + prepared.chunk.chunkHeaderSize));
        ZL_ERR_IF_ERR(readPlanningBytes(prepared, reader));
    }
    return ZL_returnSuccess();
}

/**
 * The caller gives one buffer per frame, which receives the bytes of an output
 * but not its type. So GPU decoding supports only frames with one serial
 * output, and the caller decodes other frames on the CPU.
 */
ZL_Report requireOneSerialOutputPerFrame(const DecodePlan& plan)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    for (const PlannedFrame& frame : plan.frames) {
        // planDecode checked that every chunk of a frame has the frame's
        // outputs and output types.
        const size_t first = frame.chunks.begin;
        ZL_ERR_IF_NE(
                plan.numFinalOutputsOf(first),
                1,
                temporaryLibraryLimitation,
                "GPU decoding supports frames with one output only");
        ZL_ERR_IF_NE(
                plan.streams.at(plan.finalOutputOf(first, 0)).shape.type,
                ZL_Type_serial,
                temporaryLibraryLimitation,
                "GPU decoding supports serial outputs only");
    }
    return ZL_returnSuccess();
}

} // namespace

openzl::DCtx DCtxPool::take()
{
    if (dctxs_.empty()) {
        return openzl::DCtx{};
    }
    openzl::DCtx dctx = std::move(dctxs_.back());
    dctxs_.pop_back();
    ZL_OC_startOperation(
            ZL_GET_OPERATION_CONTEXT(dctx.get()), ZL_Operation_decompress);
    dctx.resetParameters();
    return dctx;
}

void DCtxPool::giveBack(poly::span<PreparedGPUChunk> chunks)
{
    dctxs_.reserve(dctxs_.size() + chunks.size());
    for (PreparedGPUChunk& chunk : chunks) {
        dctxs_.push_back(std::move(chunk.dctx));
    }
}

ZL_Report PerCallDeviceMemoryProvider::acquire(
        const Stream& stream,
        size_t size,
        size_t alignment,
        std::byte*& block_d)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    void* allocated_d = nullptr;
    ZL_ERR_IF_ERR(stream.allocate(size, alignment, allocated_d));
    block_d = static_cast<std::byte*>(allocated_d);
    return ZL_returnSuccess();
}

void PerCallDeviceMemoryProvider::release(
        const Stream& stream,
        std::byte* block_d) noexcept
{
    if (block_d != nullptr) {
        stream.deallocate(block_d);
    }
}

Result<std::vector<PreparedGPUChunk>> prepareChunksForPlanning(
        const ParsedFrames& frames,
        DCtxPool& pool)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_ERR(checkBatch(frames));
    FrameReader reader{ frames };
    Result<StagedHeaders> const stagedHeaders =
            readHeaders(reader, frames.frames, frames.chunks);
    if (stagedHeaders.isError()) {
        return stagedHeaders.report();
    }
    Result<std::vector<PreparedGPUChunk>> result = createDctxsForChunks(
            stagedHeaders.value(), reader, frames.chunks, pool);
    if (result.isError()) {
        return result.report();
    }
    ZL_Report const read =
            readTransformHeadersAndPlanningBytes(reader, result.value());
    if (ZL_isError(read)) {
        pool.giveBack(result.value());
        ZL_ERR_IF_ERR(read);
    }
    return result;
}

PreparedGpuChunkView viewOf(PreparedGPUChunk& chunk)
{
    return {
        .dctx                  = chunk.dctx.get(),
        .chunkStart            = chunk.chunkStart,
        .transformHeaders_h    = chunk.transformHeaders_h,
        .frameIndex            = chunk.chunk.frameIdx,
        .streamPlanningBytes_h = chunk.streamPlanningBytes_h,
    };
}

namespace {

/**
 * The plan for decompressing one @c ParsedFrames. It holds no device
 * address. @c decode points into the staged transform headers of @c chunks,
 * which a move keeps.
 */
struct DecompressPlan {
    std::vector<PreparedGPUChunk> chunks;
    PlannedDecode decode;
};

/// Plans the decode of @p chunks on @p device, for frames that GPU decoding
/// supports.
Result<PlannedDecode> planChunks(
        const Device& device,
        poly::span<PreparedGPUChunk> chunks)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    std::vector<PreparedGpuChunkView> views;
    views.reserve(chunks.size());
    for (PreparedGPUChunk& chunk : chunks) {
        views.push_back(viewOf(chunk));
    }
    Result<PlannedDecode> decode = planDecodeExecution(device, views);
    ZL_ERR_IF_ERR(decode.report());
    ZL_ERR_IF_ERR(requireOneSerialOutputPerFrame(decode.value().plan));
    return decode;
}

/// Plans the decompression of @p frames on @p device, from host memory only.
Result<DecompressPlan>
planDecompress(const Device& device, const ParsedFrames& frames, DCtxPool& pool)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    Result<std::vector<PreparedGPUChunk>> chunks =
            prepareChunksForPlanning(frames, pool);
    ZL_ERR_IF_ERR(chunks.report());
    DecompressPlan plan;
    plan.chunks                  = std::move(chunks).value();
    Result<PlannedDecode> decode = planChunks(device, plan.chunks);
    if (decode.isError()) {
        // temporaryLibraryLimitation is routine: the caller decodes on the
        // CPU, and the next call reuses the contexts.
        pool.giveBack(plan.chunks);
        ZL_ERR_IF_ERR(decode.report());
    }
    plan.decode = std::move(decode).value();
    return plan;
}

/**
 * The bytes of device memory that the frames of @p frames without a device
 * copy take back to back.
 *
 * @returns The size, or @c parameter_invalid if such a frame has no host copy
 * of the whole frame, or @c srcSize_tooLarge if the size does not fit in
 * @c size_t.
 */
ZL_Report uploadSizeOf(const ParsedFrames& frames)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t totalSize = 0;
    for (const ParsedFrame& frame : frames.frames) {
        if (frame.src_d != nullptr) {
            continue;
        }
        ZL_ERR_IF(
                frame.ranges_h.size() != 1 || frame.ranges_h[0].offset != 0
                        || frame.ranges_h[0].bytes_h.size() != frame.frameSize,
                parameter_invalid,
                "A frame without a device copy needs a host copy of the whole "
                "frame");
        ZL_ERR_IF(
                ZL_overflowAddST(totalSize, frame.frameSize, &totalSize),
                srcSize_tooLarge);
    }
    return ZL_returnValue(totalSize);
}

/**
 * Gives each frame of @p frames a device address: its device copy, or its
 * upload. The frames without a device copy go back to back to @p upload_d,
 * which holds @c uploadSizeOf(frames) bytes, on @p stream. It returns without
 * waiting for the copies.
 */
ZL_Report placeFramesOnDevice(
        const Stream& stream,
        const ParsedFrames& frames,
        std::byte* upload_d,
        std::vector<const std::byte*>& frames_d)
{
    std::vector<HostToDeviceCopy> frameCopies;
    std::vector<HostToDeviceCopy> sharedCopies;
    frames_d.reserve(frames.frames.size());
    for (const ParsedFrame& frame : frames.frames) {
        if (frame.src_d != nullptr) {
            frames_d.push_back(frame.src_d);
            continue;
        }
        // The first loop checked that the frame's one host range is all of it.
        const poly::span<const std::byte> frame_h = frame.ranges_h[0].bytes_h;
        frameCopies.push_back({ .dst_d = upload_d, .src_h = frame_h });
        frames_d.push_back(upload_d);
        upload_d += frame_h.size();
        // The uploads are back to back on the device, so frames that are back
        // to back in host memory share one copy.
        if (!sharedCopies.empty()) {
            HostToDeviceCopy& last = sharedCopies.back();
            if (last.src_h.data() + last.src_h.size() == frame_h.data()) {
                last.src_h = { last.src_h.data(),
                               last.src_h.size() + frame_h.size() };
                continue;
            }
        }
        sharedCopies.push_back(frameCopies.back());
    }
    // CUDA rejects one copy from a host range that is partly pinned and partly
    // pageable. So after any failure of a shared copy, each frame takes its
    // own copy, and the error of that attempt is the result.
    if (sharedCopies.size() < frameCopies.size()
        && !ZL_isError(stream.copyHostToDevice(sharedCopies))) {
        return ZL_returnSuccess();
    }
    return stream.copyHostToDevice(frameCopies);
}

/**
 * Calls @c DeviceMemoryProvider::release when it goes out of scope, so every
 * return after @c DeviceMemoryProvider::acquire releases the block.
 */
class ReleaseOnExit {
   public:
    ReleaseOnExit(
            DeviceMemoryProvider& provider,
            const Stream& stream,
            std::byte* block_d) noexcept
            : provider_{ provider }, stream_{ stream }, block_d_{ block_d }
    {
    }
    ReleaseOnExit(const ReleaseOnExit&)            = delete;
    ReleaseOnExit& operator=(const ReleaseOnExit&) = delete;
    ReleaseOnExit(ReleaseOnExit&&)                 = delete;
    ReleaseOnExit& operator=(ReleaseOnExit&&)      = delete;
    ~ReleaseOnExit()
    {
        provider_.release(stream_, block_d_);
    }

   private:
    DeviceMemoryProvider& provider_;
    const Stream& stream_;
    std::byte* block_d_;
};

/**
 * Places @p frames on the device, then launches @p plan so that frame i decodes
 * into @c dsts_d[i]. The workspace and then the uploads take one block from
 * @p deviceMemory.
 *
 * @param dstSizes Receives the decompressed size of each frame on success, and
 * 0 for a frame without chunks, or is empty.
 */
ZL_Report launchDecompress(
        const Stream& stream,
        const ParsedFrames& frames,
        const DecompressPlan& plan,
        poly::span<const poly::span<std::byte>> dsts_d,
        poly::span<size_t> dstSizes,
        DeviceMemoryProvider& deviceMemory)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const PlannedDecode& decode = plan.decode;
    ZL_TRY_LET_CONST(size_t, workspaceSize, workspaceSizeOf(decode.layout));
    ZL_TRY_LET_CONST(size_t, uploadSize, uploadSizeOf(frames));
    size_t blockSize = 0;
    ZL_ERR_IF(
            ZL_overflowAddST(workspaceSize, uploadSize, &blockSize),
            integerOverflow);
    std::byte* block_d = nullptr;
    std::optional<ReleaseOnExit> releaseBlock;
    if (blockSize != 0) {
        ZL_ERR_IF_ERR(deviceMemory.acquire(
                stream,
                blockSize,
                workspaceAlignmentOf(decode.layout),
                block_d));
        releaseBlock.emplace(deviceMemory, stream, block_d);
    }
    std::vector<const std::byte*> frames_d;
    ZL_ERR_IF_ERR(placeFramesOnDevice(
            stream, frames, block_d + workspaceSize, frames_d));
    std::vector<const void*> chunks_d;
    chunks_d.reserve(plan.chunks.size());
    for (const PreparedGPUChunk& chunk : plan.chunks) {
        // Planning rejects a chunk of a frame that does not exist.
        ZL_ERR_IF_GE(chunk.chunk.frameIdx, frames_d.size(), logicError);
        chunks_d.push_back(
                frames_d[chunk.chunk.frameIdx] + chunk.chunk.chunkOffset);
    }
    // Every frame has one final output, so its first final output is its only
    // one.
    std::vector<poly::span<std::byte>> outputs(decode.plan.numFinalOutputs());
    for (const PlannedFrame& frame : decode.plan.frames) {
        outputs.at(frame.firstFinalOutput) = dsts_d[frame.frameIndex];
    }
    const ZL_Report report = launchDecode(
            stream, decode, chunks_d, outputs, { block_d, workspaceSize });
    ZL_ERR_IF_ERR(report);
    if (!dstSizes.empty()) {
        std::fill(dstSizes.begin(), dstSizes.end(), size_t{ 0 });
        for (const PlannedFrame& frame : decode.plan.frames) {
            dstSizes[frame.frameIndex] =
                    decode.outputSizes.at(frame.firstFinalOutput);
        }
    }
    return report;
}

} // namespace

ZL_Report decompressChunks(
        const Stream& stream,
        poly::span<const poly::span<std::byte>> dsts_d,
        poly::span<size_t> dstSizes,
        const ParsedFrames& frames,
        DCtxPool& pool,
        DeviceMemoryProvider& deviceMemory)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const size_t numFrames = frames.frames.size();
    ZL_ERR_IF_NE(
            dsts_d.size(),
            numFrames,
            parameter_invalid,
            "decompressChunks: one output buffer per frame");
    ZL_ERR_IF(
            !dstSizes.empty() && dstSizes.size() != numFrames,
            parameter_invalid,
            "decompressChunks: one output size per frame");
    // An upload can still read its host copy after this function returns, so
    // a corrupt frame must fail in planning, before any upload starts.
    Result<DecompressPlan> plan = planDecompress(stream.device(), frames, pool);
    ZL_ERR_IF_ERR(plan.report());
    const ZL_Report launched = launchDecompress(
            stream, frames, plan.value(), dsts_d, dstSizes, deviceMemory);
    // The launched decode reads no host state of the plan.
    pool.giveBack(plan.value().chunks);
    return launched;
}

namespace {

/**
 * Returns the chunks of a frame whose header ends at @p frameHeaderSize. It
 * parses each chunk with @p dctx, which can have parsed other frames.
 */
Result<std::vector<GPUChunk>> parseChunkDirectory(
        openzl::DCtx& dctx,
        const ZL_FrameInfo* frameInfo,
        poly::span<const std::byte> src_h,
        size_t frameHeaderSize,
        size_t frameIdx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    // The GPU decoder checks no checksum on the host. The check belongs on
    // the device bytes that the kernels read (T297312590).
    ZL_ERR_IF_ERR(ZL_DCtx_setParameter(
            dctx.get(),
            ZL_DParam_checkCompressedChecksum,
            ZL_TernaryParam_disable));
    ZL_ERR_IF_ERR(DCTX_initFromFrameInfo(dctx.get(), frameInfo));

    std::vector<GPUChunk> parsedChunks;
    // look for first chunk after frame header ends
    size_t chunkOffset = frameHeaderSize;
    while (true) {
        ZL_ERR_IF_GE(chunkOffset, src_h.size(), srcSize_tooSmall);

        // end of frame
        if (src_h[chunkOffset] == std::byte{ 0 }) {
            ++chunkOffset;
            break;
        }

        ZL_TRY_LET_CONST(
                DCTX_FrameChunkInfo,
                chunkInfo,
                DCTX_prepareFrameChunk(
                        dctx.get(), src_h.data(), src_h.size(), chunkOffset));
        ZL_ERR_IF_EQ(chunkInfo.chunkSize, 0, corruption);
        ZL_ERR_IF_GT(
                chunkInfo.chunkSize,
                src_h.size() - chunkOffset,
                srcSize_tooSmall);

        parsedChunks.push_back(
                {
                        .frameIdx        = frameIdx,
                        .chunkOffset     = chunkOffset,
                        .chunkSize       = chunkInfo.chunkSize,
                        .chunkHeaderSize = chunkInfo.chunkHeaderSize,
                });
        chunkOffset += chunkInfo.chunkSize;
    }
    ZL_ERR_IF_NE(chunkOffset, src_h.size(), srcSize_tooLarge);
    return parsedChunks;
}

/**
 * Copies @p frames_d back to back into one host buffer, in one batch, and
 * waits for the copies.
 */
Result<std::vector<std::byte>> copyFramesToHost(
        const Stream& stream,
        poly::span<const poly::span<const std::byte>> frames_d)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t totalSize = 0;
    for (const poly::span<const std::byte> frame_d : frames_d) {
        ZL_ERR_IF(
                ZL_overflowAddST(totalSize, frame_d.size(), &totalSize),
                srcSize_tooLarge);
    }
    std::vector<std::byte> frames_h;
    ZL_ERR_IF_GT(totalSize, frames_h.max_size(), srcSize_tooLarge);
    frames_h.resize(totalSize);
    std::vector<DeviceToHostCopy> copies;
    copies.reserve(frames_d.size());
    size_t offset = 0;
    for (const poly::span<const std::byte> frame_d : frames_d) {
        copies.push_back(
                { .dst_h = poly::span<std::byte>{ frames_h.data() + offset,
                                                  frame_d.size() },
                  .src_d = frame_d.data() });
        offset += frame_d.size();
    }
    ZL_ERR_IF_ERR(stream.copyToHostAndSynchronize(copies));
    return frames_h;
}

/**
 * Parses one frame from its host bytes @p src_h with @p dctx, and appends it
 * to @p frames with its device copy @p src_d, which can be null. Appends
 * nothing when it returns an error.
 */
ZL_Report appendFrame(
        openzl::DCtx& dctx,
        const std::byte* src_d,
        poly::span<const std::byte> src_h,
        ParsedFrames& frames)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_TRY_LET_CONST(
            size_t,
            frameHeaderSize,
            ZL_getHeaderSize(src_h.data(), src_h.size()));

    FrameInfoPtr const frameInfo{
        ZL_FrameInfo_create(src_h.data(), src_h.size()),
        ZL_FrameInfo_free,
    };
    ZL_ERR_IF_NULL(frameInfo.get(), corruption);
    ZL_TRY_LET_CONST(
            size_t,
            formatVersion,
            ZL_FrameInfo_getFormatVersion(frameInfo.get()));
    ZL_ERR_IF_LT(
            formatVersion, ZL_CHUNK_VERSION_MIN, formatVersion_unsupported);

    Result<std::vector<GPUChunk>> const parsed = parseChunkDirectory(
            dctx,
            frameInfo.get(),
            src_h,
            frameHeaderSize,
            frames.frames.size());
    ZL_ERR_IF_ERR(parsed.report());
    const std::vector<GPUChunk>& parsedChunks = parsed.value();
    // The compressor writes at least one chunk, even for an empty input.
    ZL_ERR_IF(parsedChunks.empty(), corruption, "Frame has no chunks");

    frames.frames.push_back(
            { .frameHeaderSize = frameHeaderSize,
              .frameSize       = src_h.size(),
              .src_d           = src_d,
              .ranges_h        = { { .offset = 0, .bytes_h = src_h } } });
    frames.chunks.insert(
            frames.chunks.end(), parsedChunks.begin(), parsedChunks.end());
    return ZL_returnValue(src_h.size());
}

} // namespace

ZL_Report parseFrames(
        const Stream& stream,
        poly::span<const ZL_GPU_Frame> frames,
        ParsedFrames& parsed)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF(frames.empty(), parameter_invalid, "No frames to decompress");
    std::vector<poly::span<const std::byte>> deviceOnly_d;
    for (const ZL_GPU_Frame& frame : frames) {
        ZL_ERR_IF(
                frame.src_d == nullptr && frame.src_h == nullptr,
                parameter_invalid,
                "A frame has neither a device copy nor a host copy");
        if (frame.src_h == nullptr) {
            deviceOnly_d.emplace_back(
                    static_cast<const std::byte*>(frame.src_d), frame.srcSize);
        }
    }
    const std::byte* copy_h = nullptr;
    if (!deviceOnly_d.empty()) {
        Result<std::vector<std::byte>> copied =
                copyFramesToHost(stream, deviceOnly_d);
        ZL_ERR_IF_ERR(copied.report());
        // The buffer keeps its address when it moves into owned_h, so
        // the host copies that appendFrame records stay valid.
        parsed.owned_h.push_back(std::move(copied).value());
        copy_h = parsed.owned_h.back().data();
    }
    openzl::DCtx dctx;
    for (const ZL_GPU_Frame& frame : frames) {
        const std::byte* src_h = static_cast<const std::byte*>(frame.src_h);
        if (src_h == nullptr) {
            src_h = copy_h;
            copy_h += frame.srcSize;
        }
        ZL_ERR_IF_ERR(appendFrame(
                dctx,
                static_cast<const std::byte*>(frame.src_d),
                { src_h, frame.srcSize },
                parsed));
    }
    return ZL_returnSuccess();
}

DeviceMemoryProvider& DCtx::deviceMemory()
{
    if (memory_ == nullptr) {
        return perCallMemory_;
    }
    return *memory_;
}

ZL_Report DCtx::decompress(
        poly::span<const poly::span<std::byte>> dsts_d,
        poly::span<size_t> dstSizes,
        poly::span<const ZL_GPU_Frame> frames,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_NULL(device_, parameter_invalid, "The GPU DCtx has no device");
    std::optional<Stream> gpuStream;
    ZL_ERR_IF_ERR(device_->wrapStream(stream, gpuStream));
    ParsedFrames parsed;
    ZL_ERR_IF_ERR(parseFrames(*gpuStream, frames, parsed));
    return decompressChunks(
            *gpuStream, dsts_d, dstSizes, parsed, dctxPool_, deviceMemory());
}

namespace {

/// A @c DeviceMemoryProvider that calls the functions of a C caller, and owns
/// the opaque pointer of their description.
class CallbackDeviceMemoryProvider final : public DeviceMemoryProvider {
   public:
    explicit CallbackDeviceMemoryProvider(
            const ZL_GPU_MemoryProviderDesc& desc) noexcept
            : desc_{ desc }
    {
    }
    CallbackDeviceMemoryProvider(const CallbackDeviceMemoryProvider&) = delete;
    CallbackDeviceMemoryProvider& operator=(
            const CallbackDeviceMemoryProvider&)                 = delete;
    CallbackDeviceMemoryProvider(CallbackDeviceMemoryProvider&&) = delete;
    CallbackDeviceMemoryProvider& operator=(CallbackDeviceMemoryProvider&&) =
            delete;

    ~CallbackDeviceMemoryProvider() override
    {
        ZL_OpaquePtr_free(desc_.opaque);
    }

    ZL_Report acquire(
            const Stream& stream,
            size_t size,
            size_t alignment,
            std::byte*& block_d) override
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        ZL_ERR_IF(
                alignment == 0 || (alignment & (alignment - 1)) != 0,
                parameter_invalid,
                "The alignment %zu is not a power of two",
                alignment);
        if (size == 0) {
            block_d = nullptr;
            return ZL_returnSuccess();
        }
        void* const allocated_d = desc_.allocate(
                desc_.opaque.ptr,
                ZL_GPU_MemoryKind_device,
                size,
                alignment,
                stream.native());
        ZL_ERR_IF_NULL(
                allocated_d,
                allocation,
                "The caller's memory provider returned no memory");
        if ((reinterpret_cast<uintptr_t>(allocated_d) & (alignment - 1)) != 0) {
            desc_.release(
                    desc_.opaque.ptr,
                    ZL_GPU_MemoryKind_device,
                    allocated_d,
                    stream.native());
            ZL_ERR(allocation,
                   "The caller's memory provider returned an address that is "
                   "not aligned to %zu",
                   alignment);
        }
        block_d = static_cast<std::byte*>(allocated_d);
        return ZL_returnSuccess();
    }

    void release(const Stream& stream, std::byte* block_d) noexcept override
    {
        if (block_d != nullptr) {
            desc_.release(
                    desc_.opaque.ptr,
                    ZL_GPU_MemoryKind_device,
                    block_d,
                    stream.native());
        }
    }

   private:
    ZL_GPU_MemoryProviderDesc desc_;
};

} // namespace

} // namespace openzl::gpu

extern "C" void ZL_GPU_Device_free(ZL_GPU_Device* device)
{
    delete device;
}

extern "C" ZL_GPU_MemoryProvider* ZL_GPU_MemoryProvider_create(
        const ZL_GPU_MemoryProviderDesc* desc)
{
    if (desc == nullptr) {
        return nullptr;
    }
    if (desc->allocate == nullptr || desc->release == nullptr) {
        ZL_OpaquePtr_free(desc->opaque);
        return nullptr;
    }
    std::unique_ptr<openzl::gpu::DeviceMemoryProvider> provider{ new (
            std::nothrow) openzl::gpu::CallbackDeviceMemoryProvider{ *desc } };
    if (provider == nullptr) {
        ZL_OpaquePtr_free(desc->opaque);
        return nullptr;
    }
    return new (std::nothrow) ZL_GPU_MemoryProvider_s{ std::move(provider) };
}

extern "C" ZL_GPU_MemoryProvider* ZL_GPU_MemoryProvider_createPerCall(void)
{
    std::unique_ptr<openzl::gpu::DeviceMemoryProvider> provider{ new (
            std::nothrow) openzl::gpu::PerCallDeviceMemoryProvider{} };
    if (provider == nullptr) {
        return nullptr;
    }
    return new (std::nothrow) ZL_GPU_MemoryProvider_s{ std::move(provider) };
}

extern "C" void ZL_GPU_MemoryProvider_free(ZL_GPU_MemoryProvider* provider)
{
    delete provider;
}

extern "C" ZL_GPU_DCtx* ZL_GPU_DCtx_create(void)
{
    return new (std::nothrow) ZL_GPU_DCtx_s{};
}

extern "C" void ZL_GPU_DCtx_free(ZL_GPU_DCtx* dctx)
{
    delete dctx;
}

extern "C" void ZL_GPU_DCtx_refDevice(ZL_GPU_DCtx* dctx, ZL_GPU_Device* device)
{
    dctx->dctx.refDevice(*device->device);
}

extern "C" void ZL_GPU_DCtx_refExecutor(
        ZL_GPU_DCtx* dctx,
        const ZL_GPU_Executor* executor)
{
    dctx->dctx.refExecutor(executor);
}

extern "C" void ZL_GPU_DCtx_refMemoryProvider(
        ZL_GPU_DCtx* dctx,
        ZL_GPU_MemoryProvider* memory)
{
    dctx->dctx.refMemoryProvider(
            memory == nullptr ? nullptr : memory->provider.get());
}

extern "C" ZL_Report ZL_GPU_DCtx_decompress(
        ZL_GPU_DCtx* dctx,
        void* const* dsts_d,
        const size_t* dstCapacities,
        size_t* dstSizes,
        const ZL_GPU_Frame* frames,
        size_t numFrames,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF(
            numFrames == 0 || dsts_d == nullptr || dstCapacities == nullptr
                    || frames == nullptr,
            parameter_invalid);
    try {
        std::vector<openzl::poly::span<std::byte>> dstSpans_d(numFrames);
        for (size_t f = 0; f < numFrames; ++f) {
            dstSpans_d[f] = { static_cast<std::byte*>(dsts_d[f]),
                              dstCapacities[f] };
        }
        return dctx->dctx.decompress(
                dstSpans_d,
                dstSizes == nullptr
                        ? openzl::poly::span<size_t>{}
                        : openzl::poly::span<size_t>{ dstSizes, numFrames },
                { frames, numFrames },
                stream);
    } catch (const std::bad_alloc&) {
        ZL_ERR(allocation, "GPU decompression allocation failed");
    } catch (...) {
        ZL_ERR(GENERIC, "GPU decompression failed with an exception");
    }
}
