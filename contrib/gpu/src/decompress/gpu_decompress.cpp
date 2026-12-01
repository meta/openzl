// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <utility>
#include <vector>

#include "contrib/gpu/src/decompress/gpu_decompress.hpp"
#include "contrib/gpu/src/device/device.hpp"
#include "contrib/gpu/src/execution/decode_executor.hpp"
#include "contrib/gpu/src/planning/decode_plan.hpp"
#include "contrib/gpu/src/planning/decode_planner.hpp"
#include "openzl/common/errors_internal.h"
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

Result<std::vector<PreparedGPUChunk>> createDctxsForChunks(
        const StagedHeaders& stagedHeaders,
        const FrameReader& reader,
        poly::span<const GPUChunk> chunks)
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
        const GPUChunk& chunk = chunks[i];
        const poly::span<const std::byte> chunkHeader_h =
                stagedHeaders.chunkHeaders_h.at(i);
        openzl::DCtx dctx;

        ZL_ERR_IF_ERR(ZL_DCtx_setParameter(
                dctx.get(),
                ZL_DParam_enableCodecFusion,
                ZL_TernaryParam_disable));
        // checkBatch has checked every frame index.
        ZL_ERR_IF_ERR(DCTX_initFromFrameInfo(
                dctx.get(), frameInfos.at(chunk.frameIdx).get()));
        const poly::span<const std::byte> chunk_h =
                reader.find(chunk.frameIdx, chunk.chunkOffset, chunk.chunkSize);
        ZL_ERR_IF(
                chunk_h.empty(),
                parameter_invalid,
                "Planning needs each chunk in one host range");
        const std::byte* const chunkStart = chunk_h.data();
        ZL_ERR_IF_ERR(DCTX_prepareFrameChunkFromHeader(
                dctx.get(),
                chunkHeader_h.data(),
                chunkHeader_h.size(),
                chunkStart,
                chunk.chunkSize));

        result.push_back(
                {
                        .chunk      = chunk,
                        .chunkStart = chunkStart,
                        .dctx       = std::move(dctx),
                });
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
 * The caller's buffer receives the bytes of an output but not its type, so GPU
 * decoding does not support a typed output yet. The caller decodes such a frame
 * on the CPU.
 */
ZL_Report requireSerialOutputs(const DecodePlan& plan)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    for (size_t c = 0; c < plan.chunks.size(); ++c) {
        for (size_t o = 0; o < plan.numFinalOutputsOf(c); ++o) {
            ZL_ERR_IF_NE(
                    plan.streams.at(plan.finalOutputOf(c, o)).shape.type,
                    ZL_Type_serial,
                    temporaryLibraryLimitation,
                    "GPU decoding supports serial outputs only");
        }
    }
    return ZL_returnSuccess();
}

} // namespace

Result<std::vector<PreparedGPUChunk>> prepareChunksForPlanning(
        const ParsedFrames& frames)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_ERR(checkBatch(frames));
    FrameReader reader{ frames };
    Result<StagedHeaders> const stagedHeaders =
            readHeaders(reader, frames.frames, frames.chunks);
    if (stagedHeaders.isError()) {
        return stagedHeaders.report();
    }
    Result<std::vector<PreparedGPUChunk>> result =
            createDctxsForChunks(stagedHeaders.value(), reader, frames.chunks);
    if (result.isError()) {
        return result.report();
    }
    ZL_ERR_IF_ERR(readTransformHeadersAndPlanningBytes(reader, result.value()));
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

ZL_Report decompressChunks(
        const Stream& stream,
        void* dst_d,
        size_t dstCapacity,
        const ParsedFrames& frames)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    for (const ParsedFrame& frame : frames.frames) {
        ZL_ERR_IF_NULL(
                frame.src_d, parameter_invalid, "A frame has no device copy");
    }
    Result<std::vector<PreparedGPUChunk>> prepareResult =
            prepareChunksForPlanning(frames);
    if (prepareResult.isError()) {
        return prepareResult.report();
    }
    std::vector<PreparedGPUChunk> preparedChunks =
            std::move(prepareResult).value();
    std::vector<PreparedGpuChunkView> chunkViews;
    std::vector<const void*> chunks_d;
    chunkViews.reserve(preparedChunks.size());
    chunks_d.reserve(preparedChunks.size());
    for (PreparedGPUChunk& prepared : preparedChunks) {
        // Planning rejects a chunk of a frame that does not exist.
        ZL_ERR_IF_GE(prepared.chunk.frameIdx, frames.frames.size(), logicError);
        chunkViews.push_back(viewOf(prepared));
        chunks_d.push_back(
                frames.frames[prepared.chunk.frameIdx].src_d
                + prepared.chunk.chunkOffset);
    }
    Result<PlannedDecode> const decode =
            planDecodeExecution(stream.device(), chunkViews);
    ZL_ERR_IF_ERR(decode.report());
    ZL_ERR_IF_ERR(requireSerialOutputs(decode.value().plan));
    return enqueueDecode(stream, decode.value(), chunks_d, dst_d, dstCapacity);
}

namespace {

/** Returns the chunks of a frame whose header ends at @p frameHeaderSize. */
Result<std::vector<GPUChunk>> parseChunkDirectory(
        const ZL_FrameInfo* frameInfo,
        poly::span<const std::byte> src_h,
        size_t frameHeaderSize,
        size_t frameIdx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    openzl::DCtx dctx;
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

/// Appends one frame with host copy @p src_h and device copy @p src_d, which
/// can be null, as @c parseHostFrame documents.
ZL_Report appendFrame(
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
            frameInfo.get(), src_h, frameHeaderSize, frames.frames.size());
    ZL_ERR_IF_ERR(parsed.report());
    const std::vector<GPUChunk>& parsedChunks = parsed.value();
    // The compressor writes at least one chunk, even for an empty input.
    ZL_ERR_IF(parsedChunks.empty(), corruption, "Frame has no chunks");

    ZL_ERR_IF_EQ(frames.frames.size(), frames.frames.max_size(), allocation);
    ZL_ERR_IF_GT(
            parsedChunks.size(),
            frames.chunks.max_size() - frames.chunks.size(),
            allocation);
    // Allocate everything first, so an allocation failure changes nothing.
    std::vector<HostRange> ranges_h{ { .offset = 0, .bytes_h = src_h } };
    frames.frames.reserve(frames.frames.size() + 1);
    frames.chunks.reserve(frames.chunks.size() + parsedChunks.size());
    frames.frames.push_back(
            { .frameHeaderSize = frameHeaderSize,
              .frameSize       = src_h.size(),
              .src_d           = src_d,
              .ranges_h        = std::move(ranges_h) });
    frames.chunks.insert(
            frames.chunks.end(), parsedChunks.begin(), parsedChunks.end());
    return ZL_returnValue(src_h.size());
}

} // namespace

ZL_Report parseHostFrame(
        poly::span<const std::byte> src_h,
        ParsedFrames& frames)
{
    return appendFrame(nullptr, src_h, frames);
}

namespace {

// temporary until we can replace with jump table
ZL_Report parseDeviceFrameFromFullCopy(
        const Stream& stream,
        poly::span<const std::byte> src_d,
        ParsedFrames& frames)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    std::vector<std::byte> src_h;
    ZL_ERR_IF_GT(src_d.size(), src_h.max_size(), srcSize_tooLarge);
    src_h.resize(src_d.size());

    const DeviceToHostCopy copy{
        .dst_h = src_h,
        .src_d = src_d.data(),
    };
    ZL_ERR_IF_ERR(stream.copyToHostAndSynchronize(
            poly::span<const DeviceToHostCopy>{ &copy, 1 }));

    // The copy keeps its buffer when it moves into owned_h, so the host range
    // that appendFrame records stays valid. The reservation makes that move
    // unable to fail after the frame is recorded.
    frames.owned_h.reserve(frames.owned_h.size() + 1);
    ZL_Report const parsed = appendFrame(src_d.data(), src_h, frames);
    if (!ZL_isError(parsed)) {
        frames.owned_h.push_back(std::move(src_h));
    }
    return parsed;
}

} // namespace

ZL_Report parseDeviceFrame(
        const Stream& stream,
        poly::span<const std::byte> src_d,
        ParsedFrames& frames)
{
    // Not inline so we can replace with jump table later
    return parseDeviceFrameFromFullCopy(stream, src_d, frames);
}

namespace {

/// Frees each device allocation in the order of the stream, after the work
/// enqueued on it so far, including on an error path.
class StreamOrderedAllocations {
   public:
    explicit StreamOrderedAllocations(const Stream& stream) : stream_(stream) {}
    StreamOrderedAllocations(const StreamOrderedAllocations&) = delete;
    StreamOrderedAllocations& operator=(const StreamOrderedAllocations&) =
            delete;
    StreamOrderedAllocations(StreamOrderedAllocations&&)            = delete;
    StreamOrderedAllocations& operator=(StreamOrderedAllocations&&) = delete;
    ~StreamOrderedAllocations()
    {
        for (void* const ptr_d : ptrs_d_) {
            stream_.deallocate(ptr_d);
        }
    }

    ZL_Report allocate(size_t size, void*& ptr_d)
    {
        ptrs_d_.reserve(ptrs_d_.size() + 1);
        ZL_Report const result = stream_.allocate(size, 1, ptr_d);
        if (!ZL_isError(result)) {
            ptrs_d_.push_back(ptr_d);
        }
        return result;
    }

   private:
    const Stream& stream_;
    std::vector<void*> ptrs_d_;
};

} // namespace

ZL_Report DCtx::decompressSerial(
        poly::span<std::byte> dst_d,
        poly::span<const std::byte> src_d,
        void* stream)
{
    const ZL_GPU_Frame frame{
        .src_d   = src_d.data(),
        .src_h   = nullptr,
        .srcSize = src_d.size(),
    };
    return decompressFrames({ &dst_d, 1 }, {}, { &frame, 1 }, stream);
}

ZL_Report DCtx::decompressFrames(
        poly::span<const poly::span<std::byte>> dsts_d,
        poly::span<size_t> dstSizes,
        poly::span<const ZL_GPU_Frame> frames,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_NULL(device_, parameter_invalid, "The GPU DCtx has no device");
    ZL_ERR_IF(frames.empty(), parameter_invalid, "No frames to decompress");
    ZL_ERR_IF_NE(dsts_d.size(), frames.size(), parameter_invalid);
    ZL_ERR_IF(
            !dstSizes.empty() && dstSizes.size() != frames.size(),
            parameter_invalid);
    for (const ZL_GPU_Frame& frame : frames) {
        ZL_ERR_IF(
                frame.src_d == nullptr && frame.src_h == nullptr,
                parameter_invalid,
                "A frame has neither a device copy nor a host copy");
    }
    ZL_ERR_IF_GT(
            frames.size(),
            1,
            temporaryLibraryLimitation,
            "The planner cannot combine frames yet");
    std::optional<Stream> gpuStream;
    ZL_ERR_IF_ERR(device_->wrapStream(stream, gpuStream));

    // An upload can still read its host copy after this function returns, so
    // a corrupt frame must fail here, before any upload starts.
    ParsedFrames parsed;
    for (const ZL_GPU_Frame& frame : frames) {
        const ZL_Report result = frame.src_h != nullptr
                ? parseHostFrame(
                          { static_cast<const std::byte*>(frame.src_h),
                            frame.srcSize },
                          parsed)
                : parseDeviceFrame(
                          *gpuStream,
                          { static_cast<const std::byte*>(frame.src_d),
                            frame.srcSize },
                          parsed);
        if (ZL_isError(result)) {
            return result;
        }
    }

    // Declared before the decode, so the frees follow it on the stream.
    StreamOrderedAllocations uploads{ *gpuStream };
    for (size_t f = 0; f < frames.size(); ++f) {
        const ZL_GPU_Frame& frame = frames[f];
        if (frame.src_d != nullptr) {
            parsed.frames[f].src_d = static_cast<const std::byte*>(frame.src_d);
            continue;
        }
        // From pinned memory, the upload runs while decompressChunks plans.
        void* upload_d = nullptr;
        ZL_ERR_IF_ERR(uploads.allocate(frame.srcSize, upload_d));
        const HostToDeviceCopy copy{
            .dst_d = static_cast<std::byte*>(upload_d),
            .src_h = { static_cast<const std::byte*>(frame.src_h),
                       frame.srcSize },
        };
        ZL_ERR_IF_ERR(gpuStream->copyHostToDevice({ &copy, 1 }));
        parsed.frames[f].src_d = copy.dst_d;
    }
    ZL_Report const decoded = decompressChunks(
            *gpuStream, dsts_d[0].data(), dsts_d[0].size(), parsed);
    if (!ZL_isError(decoded) && !dstSizes.empty()) {
        dstSizes[0] = ZL_validResult(decoded);
    }
    return decoded;
}

} // namespace openzl::gpu

extern "C" void ZL_GPU_Device_free(ZL_GPU_Device* device)
{
    delete device;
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

extern "C" ZL_Report ZL_GPU_DCtx_decompressFrames(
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
        return dctx->dctx.decompressFrames(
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

extern "C" ZL_Report ZL_GPU_DCtx_decompress(
        ZL_GPU_DCtx* dctx,
        void* dst_d,
        size_t dstCapacity,
        const void* src_d,
        size_t srcSize,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    try {
        return dctx->dctx.decompressSerial(
                { static_cast<std::byte*>(dst_d), dstCapacity },
                { static_cast<const std::byte*>(src_d), srcSize },
                stream);
    } catch (const std::bad_alloc&) {
        ZL_ERR(allocation, "GPU decompression allocation failed");
    } catch (...) {
        ZL_ERR(GENERIC, "GPU decompression failed with an exception");
    }
}
