// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "contrib/gpu/src/codecs/zstd/tests/zstd_test_frames.h"
#include "contrib/gpu/src/decompress/gpu_decompress.h"
#include "contrib/gpu/src/decompress/gpu_decompress.hpp"
#include "contrib/gpu/testkit/frame_factory.h"
#include "contrib/gpu/testkit/frame_verifier.h"
#include "contrib/gpu/testkit/host_frame.h"
#include "contrib/gpu/testkit/host_memory_device.h"
#include "contrib/gpu/testkit/multichunk_frame.h"
#include "contrib/gpu/testkit/thread_pool_executor.h"
#include "openzl/common/errors_internal.h"
#include "openzl/common/operation_context.h"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/decompress/dctx2.h"
#include "openzl/openzl.hpp"
#include "openzl/zl_decompress.h"
#include "openzl/zl_version.h"

namespace openzl {
namespace tests {
namespace {

constexpr size_t kEltsPerChunk = 20000;

/** A test device backed by host memory; these tests run without a GPU. */
gpu::Device& hostDevice()
{
    static const std::unique_ptr<gpu::Device> device =
            gpu::testkit::makeHostMemoryDevice();
    return *device;
}

gpu::Stream hostStream()
{
    return hostDevice().defaultStream();
}

/// A device over host memory that counts its allocations, frees, and uploads,
/// and keeps the native stream of its last allocation and its last free. Each
/// block has exactly the alignment that the caller asks for, never more, so a
/// test sees every block that is not aligned enough for a later call.
class CountingDevice final : public gpu::Device {
   public:
    CountingDevice() : gpu::Device(gpu::DecodeKernelTable{}) {}

    size_t allocations         = 0;
    size_t frees               = 0;
    size_t uploads             = 0;
    void* lastAllocationStream = nullptr;
    void* lastFreeStream       = nullptr;
    /// A handle that names a different stream on each thread, as CUDA's NULL
    /// does.
    void* const severalStreams = reinterpret_cast<void*>(uintptr_t{ 0x30 });
    /// A stream that is being captured into a graph.
    void* const capturingStream = reinterpret_cast<void*>(uintptr_t{ 0x40 });

   protected:
    bool doNamesOneStream(void* native) const override
    {
        return native != severalStreams;
    }

    bool doIsCapturing(void* native) const override
    {
        return native == capturingStream;
    }

    ZL_Report doCopyToHostAndSynchronize(
            poly::span<const gpu::DeviceToHostCopy>,
            void*) override
    {
        return ZL_returnSuccess();
    }

    ZL_Report doAllocate(
            size_t size,
            size_t alignment,
            void* native,
            void*& ptr_d) override
    {
        ++allocations;
        lastAllocationStream = native;
        const size_t doubled = 2 * alignment;
        auto* const base     = static_cast<std::byte*>(std::aligned_alloc(
                doubled, (size + alignment + doubled - 1) / doubled * doubled));
        ptr_d                = base + alignment;
        bases_[ptr_d]        = base;
        return ZL_returnSuccess();
    }

    void doDeallocate(void* ptr_d, void* native) noexcept override
    {
        ++frees;
        lastFreeStream  = native;
        const auto base = bases_.find(ptr_d);
        std::free(base->second);
        bases_.erase(base);
    }

    ZL_Report doCopyDeviceToDevice(
            poly::span<const gpu::DeviceToDeviceCopy>,
            void*) override
    {
        return ZL_returnSuccess();
    }

    ZL_Report doCopyHostToDevice(
            poly::span<const gpu::HostToDeviceCopy> copies,
            void*) override
    {
        uploads += copies.size();
        return ZL_returnSuccess();
    }

   private:
    /// The start of each block's allocation, by the block's address.
    std::map<void*, std::byte*> bases_;
};

/// The default device memory provider, and the blocks that a decode acquires
/// from it and releases to it, in call order.
class RecordingProvider final : public gpu::DeviceMemoryProvider {
   public:
    std::vector<std::byte*> acquired_d;
    std::vector<std::byte*> released_d;

    ZL_Report acquire(
            const gpu::Stream& stream,
            size_t size,
            size_t alignment,
            std::byte*& block_d) override
    {
        const ZL_Report result =
                block_.acquire(stream, size, alignment, block_d);
        acquired_d.push_back(block_d);
        return result;
    }

    void release(const gpu::Stream& stream, std::byte* block_d) noexcept
            override
    {
        released_d.push_back(block_d);
        block_.release(stream, block_d);
    }

   private:
    gpu::DeviceMemoryBlock block_;
};

std::string makeTwoChunkFrameWithMultiCodecChunk()
{
    std::vector<int32_t> values(2 * kEltsPerChunk);
    for (size_t i = 0; i < kEltsPerChunk; ++i) {
        values[i]                 = static_cast<int32_t>(i % 8);
        values[kEltsPerChunk + i] = static_cast<int32_t>(i) * 3;
    }

    const Input input =
            Input::refNumeric<int32_t>(values.data(), values.size());
    Compressor compressor;
    const GraphID bitpack      = graphs::Bitpack{}();
    const GraphID deltaToStore = ZL_Compressor_registerStaticGraph_fromNode1o(
            compressor.get(), nodes::DeltaInt::node, graphs::Store{}());
    return gpu::testkit::makeMultiChunkFrame(
            compressor,
            {
                    gpu::testkit::ChunkSpec{ kEltsPerChunk, bitpack },
                    gpu::testkit::ChunkSpec{ kEltsPerChunk, deltaToStore },
            },
            input);
}

std::string makeLegacyFrame()
{
    const std::string input(1000, 'x');
    Compressor compressor;
    compressor.selectStartingGraph(graphs::Store{}());

    CCtx cctx;
    cctx.refCompressor(compressor);
    cctx.setParameter(CParam::FormatVersion, ZL_CHUNK_VERSION_MIN - 1);
    return cctx.compressOne(Input::refSerial(input));
}

poly::span<const std::byte> bytes(const std::string& frame)
{
    return {
        reinterpret_cast<const std::byte*>(frame.data()),
        frame.size(),
    };
}

TEST(GPUDecompressTest, ViewOfGivesThePlannerEveryFieldOfTheChunk)
{
    // The planner rejects chunks of more than one frame by frameIndex. This
    // fails if a view leaves out the chunk's frame, or points at other data.
    gpu::PreparedGPUChunk chunk{
        .chunk              = { .frameIdx = 2 },
        .transformHeaders_h = std::vector<std::byte>(3),
    };
    chunk.streamPlanningBytes_h.resize(2);

    const gpu::PreparedGpuChunkView view = gpu::viewOf(chunk);

    EXPECT_EQ(view.dctx, chunk.dctx.get());
    EXPECT_EQ(view.transformHeaders_h.data(), chunk.transformHeaders_h.data());
    EXPECT_EQ(view.transformHeaders_h.size(), 3);
    EXPECT_EQ(view.frameIndex, 2);
    EXPECT_EQ(
            view.streamPlanningBytes_h.data(),
            chunk.streamPlanningBytes_h.data());
    EXPECT_EQ(view.streamPlanningBytes_h.size(), 2);
}

TEST(GPUDecompressTest, StagesNoPlanningBytesWithoutACodecThatReadsThem)
{
    // A stored stream needs no planning bytes when no codec planner reads it.
    // This fails if preparation copies bytes that no planner asked for.
    const std::string input(5000, 'x');
    Compressor compressor;
    compressor.selectStartingGraph(graphs::Store{}());
    CCtx cctx;
    cctx.refCompressor(compressor);
    cctx.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const std::string frame = cctx.compressOne(Input::refSerial(input));
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed)));

    gpu::DCtxPool pool;
    gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepared =
            gpu::prepareChunksForPlanning(parsed, pool);

    ASSERT_FALSE(prepared.isError());
    ASSERT_EQ(prepared.value().size(), 1);
    EXPECT_TRUE(prepared.value()[0].planningBytesStorage_h.empty());
    EXPECT_TRUE(prepared.value()[0].streamPlanningBytes_h.empty());
}

TEST(GPUDecompressTest, ParseFramesEnumeratesEveryChunk)
{
    // This test verifies that one frame produces an ordered descriptor for
    // every chunk; it fails if enumeration skips a chunk or miscomputes a
    // chunk offset, frame-header association, or chunk boundary. The second
    // chunk uses two codecs so its formal header exercises multiple decoder
    // nodes.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    const std::vector<std::vector<uint32_t>> codecsPerChunk =
            gpu::testkit::standardCodecsPerChunk(frame);
    ASSERT_EQ(codecsPerChunk.size(), 2);
    EXPECT_EQ(codecsPerChunk[0].size(), 1);
    EXPECT_EQ(codecsPerChunk[1].size(), 2);
    gpu::ParsedFrames parsed;

    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed)));
    ASSERT_EQ(parsed.chunks.size(), 2);
    ASSERT_EQ(parsed.frames.size(), 1);

    ZL_Report const headerResult = ZL_getHeaderSize(frame.data(), frame.size());
    ASSERT_FALSE(ZL_isError(headerResult));
    size_t const frameHeaderSize = ZL_validResult(headerResult);
    EXPECT_EQ(parsed.frames[0].frameHeaderSize, frameHeaderSize);
    EXPECT_EQ(parsed.frames[0].frameSize, frame.size());

    size_t chunkOffset = frameHeaderSize;
    for (const gpu::GPUChunk& chunk : parsed.chunks) {
        EXPECT_EQ(chunk.frameIdx, 0);
        EXPECT_EQ(chunk.chunkOffset, chunkOffset);
        EXPECT_GT(chunk.chunkHeaderSize, 0);
        EXPECT_LE(chunk.chunkHeaderSize, chunk.chunkSize);
        chunkOffset += chunk.chunkSize;
    }
    ASSERT_EQ(chunkOffset + 1, frame.size());
    EXPECT_EQ(frame[chunkOffset], '\0');
}

TEST(GPUDecompressTest, ParseFramesAppendsToExistingBatch)
{
    // This test verifies that frames can be parsed into one batch across
    // repeated calls; it fails if a later frame replaces earlier descriptors
    // or its chunks reference the wrong frame index.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    gpu::ParsedFrames parsed;

    ZL_Report const firstResult =
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed);
    ASSERT_FALSE(ZL_isError(firstResult));
    ZL_Report const secondResult =
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed);
    ASSERT_FALSE(ZL_isError(secondResult));

    ASSERT_EQ(parsed.frames.size(), 2);
    ASSERT_EQ(parsed.chunks.size(), 4);
    EXPECT_EQ(parsed.chunks[0].frameIdx, 0);
    EXPECT_EQ(parsed.chunks[1].frameIdx, 0);
    EXPECT_EQ(parsed.chunks[2].frameIdx, 1);
    EXPECT_EQ(parsed.chunks[3].frameIdx, 1);

    ZL_Report const headerResult = ZL_getHeaderSize(frame.data(), frame.size());
    ASSERT_FALSE(ZL_isError(headerResult));
    size_t const frameHeaderSize = ZL_validResult(headerResult);
    EXPECT_EQ(parsed.chunks[0].chunkOffset, frameHeaderSize);
    EXPECT_EQ(parsed.chunks[2].chunkOffset, frameHeaderSize);
}

TEST(GPUDecompressTest, ParseFramesRecordsTheCallersBytes)
{
    // A host frame needs no second copy. This fails if the frame's host range
    // is not all of the caller's bytes, or if the frame gets a device copy.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    gpu::ParsedFrames parsed;

    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed)));

    ASSERT_EQ(parsed.frames.size(), 1);
    const gpu::ParsedFrame& parsedFrame = parsed.frames[0];
    ASSERT_EQ(parsedFrame.ranges_h.size(), 1);
    EXPECT_EQ(parsedFrame.ranges_h[0].offset, 0);
    EXPECT_EQ(parsedFrame.ranges_h[0].bytes_h.data(), bytes(frame).data());
    EXPECT_EQ(parsedFrame.ranges_h[0].bytes_h.size(), frame.size());
    EXPECT_EQ(parsedFrame.src_d, nullptr);
    EXPECT_TRUE(parsed.owned_h.empty());
}

TEST(GPUDecompressTest, ParseFramesKeepsTheHostCopyOfADeviceFrame)
{
    // Planning reads only host copies, and the decode reads the device copy.
    // This fails if the copy is dropped, if it does not hold the frame's
    // bytes, or if the frame loses its device copy.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    const ZL_GPU_Frame source{
        .src_d   = frame.data(),
        .src_h   = nullptr,
        .srcSize = frame.size(),
    };
    gpu::ParsedFrames parsed;

    ASSERT_FALSE(
            ZL_isError(gpu::parseFrames(hostStream(), { &source, 1 }, parsed)));
    gpu::ParsedFrames moved = std::move(parsed);

    ASSERT_EQ(moved.frames.size(), 1);
    const gpu::ParsedFrame& parsedFrame = moved.frames[0];
    EXPECT_EQ(parsedFrame.src_d, bytes(frame).data());
    ASSERT_EQ(parsedFrame.ranges_h.size(), 1);
    ASSERT_EQ(moved.owned_h.size(), 1);
    const poly::span<const std::byte> copy_h = parsedFrame.ranges_h[0].bytes_h;
    EXPECT_EQ(copy_h.data(), moved.owned_h[0].data());
    EXPECT_EQ(
            std::vector<std::byte>(copy_h.begin(), copy_h.end()),
            std::vector<std::byte>(bytes(frame).begin(), bytes(frame).end()));
}

TEST(GPUDecompressTest, PlansZstdFromTheStagedFrameHeader)
{
    // The zstd output size is in the zstd frame header inside the stored
    // input. This fails if preparation does not stage those bytes, or the
    // planner does not read them.
    const std::string values = gpu::test::makeCompressibleBytes(50000, 5);
    const std::string frame  = gpu::test::makeZstdFrame(values);
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed)));
    gpu::DCtxPool pool;
    gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepared =
            gpu::prepareChunksForPlanning(parsed, pool);
    ASSERT_FALSE(prepared.isError());
    std::vector<gpu::PreparedGpuChunkView> views;
    for (gpu::PreparedGPUChunk& chunk : prepared.value()) {
        views.push_back(gpu::viewOf(chunk));
    }

    gpu::Result<gpu::DecodePlan> const plan = gpu::planDecode(views);

    ASSERT_FALSE(plan.isError());
    const gpu::DecodePlan& decodePlan = plan.value();
    EXPECT_EQ(
            decodePlan.streams.at(decodePlan.finalOutputOf(0, 0))
                    .storageSize.dataBytes,
            values.size());
}

TEST(GPUDecompressTest, DecompressChunksRejectsUnknownFrameHeader)
{
    // This test verifies that every chunk names a supplied frame; it fails if
    // an out-of-range index reaches staging.
    const std::byte sentinel{};
    gpu::ParsedFrames frames;
    frames.frames.push_back(
            { .frameHeaderSize = 1,
              .frameSize       = 1,
              .src_d           = nullptr,
              .ranges_h = { { .offset = 0, .bytes_h = { &sentinel, 1 } } } });
    frames.chunks.push_back(
            {
                    .frameIdx        = 1,
                    .chunkOffset     = 0,
                    .chunkSize       = 1,
                    .chunkHeaderSize = 1,
            });
    const std::vector<poly::span<std::byte>> outputs(1);
    std::vector<size_t> sizes(1);
    gpu::DCtxPool pool;
    gpu::DeviceMemoryBlock deviceMemory;

    ZL_Report const result = gpu::decompressChunks(
            hostStream(), outputs, sizes, frames, pool, deviceMemory);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
}

TEST(GPUDecompressTest, DCtxRejectsImpossibleSourceSize)
{
    // This test verifies that a source size no host allocation can represent
    // produces an error report; it fails if the input is accepted or terminates
    // the process.
    gpu::DCtx dctx;
    dctx.refDevice(hostDevice());

    const std::byte sentinel{};
    const ZL_GPU_Frame source{
        .src_d   = &sentinel,
        .src_h   = nullptr,
        .srcSize = std::numeric_limits<size_t>::max(),
    };
    poly::span<std::byte> dst_d;
    ZL_Report const result =
            dctx.decompress({ &dst_d, 1 }, {}, { &source, 1 }, nullptr);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_srcSize_tooLarge);
}

TEST(GPUDecompressTest, PreparesFromTheHostCopyOfEachFrame)
{
    // The device copy holds only zeros, so preparation succeeds only if it
    // reads the host copy. This fails if any header or planning read uses the
    // device frame, or if the contexts point into it.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    const poly::span<const std::byte> frame_h = bytes(frame);
    const std::vector<std::byte> zeros(frame.size());
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), frame_h, parsed)));
    parsed.frames[0].src_d = zeros.data();

    gpu::DCtxPool pool;
    const gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepared =
            gpu::prepareChunksForPlanning(parsed, pool);

    ASSERT_FALSE(prepared.isError());
    ASSERT_EQ(prepared.value().size(), parsed.chunks.size());
    for (size_t i = 0; i < parsed.chunks.size(); ++i) {
        EXPECT_EQ(
                prepared.value()[i].chunkStart,
                frame_h.data() + parsed.chunks[i].chunkOffset);
    }
}

TEST(GPUDecompressTest, PrepareChunksRejectsOverlappingHostRanges)
{
    // This fails if a frame's host ranges can overlap, so that two ranges give
    // different bytes for one offset.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    const poly::span<const std::byte> frame_h = bytes(frame);
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), frame_h, parsed)));
    parsed.frames[0].ranges_h.push_back(
            { .offset = 1, .bytes_h = frame_h.subspan(1, 1) });

    gpu::DCtxPool pool;
    const gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepared =
            gpu::prepareChunksForPlanning(parsed, pool);

    ASSERT_TRUE(prepared.isError());
    EXPECT_EQ(ZL_errorCode(prepared.report()), ZL_ErrorCode_parameter_invalid);
}

TEST(GPUDecompressTest, PrepareChunksReportsAReadThatNoHostRangeHolds)
{
    // The frame's only host range leaves out the first byte of the frame
    // header. This fails if planning reads outside the frame's host ranges
    // instead of reporting corruption.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    const poly::span<const std::byte> frame_h = bytes(frame);
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), frame_h, parsed)));
    parsed.frames[0].ranges_h = {
        { .offset = 1, .bytes_h = frame_h.subspan(1) },
    };

    gpu::DCtxPool pool;
    const gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepared =
            gpu::prepareChunksForPlanning(parsed, pool);

    ASSERT_TRUE(prepared.isError());
    EXPECT_EQ(ZL_errorCode(prepared.report()), ZL_ErrorCode_corruption);
}

TEST(GPUDecompressTest, PlansFrameOnHostDevice)
{
    // Chunk 0 uses Bitpack, which has no GPU planner, so decoding stops at
    // planning. This test runs without a GPU, so it fails if any step before
    // planning calls the CUDA runtime instead of the device it receives.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    const ZL_GPU_Frame source{
        .src_d   = frame.data(),
        .src_h   = nullptr,
        .srcSize = frame.size(),
    };
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(
            ZL_isError(gpu::parseFrames(hostStream(), { &source, 1 }, parsed)));
    const poly::span<std::byte> output;
    size_t size = 0;
    gpu::DCtxPool pool;
    gpu::DeviceMemoryBlock deviceMemory;

    ZL_Report const result = gpu::decompressChunks(
            hostStream(),
            { &output, 1 },
            { &size, 1 },
            parsed,
            pool,
            deviceMemory);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_temporaryLibraryLimitation);
}

TEST(GPUDecompressTest, DCtxCopiesAStoredFrameOnItsDevice)
{
    // No codec runs, so the host device decodes the whole frame. This fails if
    // the context does not decode on the device that the caller attached.
    std::string values(70000, '\0');
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<char>(i * 7);
    }
    Compressor compressor;
    const std::string frame = gpu::testkit::makeFrameWithGraph(
            compressor,
            graphs::Store{}(),
            Input::refSerial(values.data(), values.size()));
    std::string decoded(values.size(), '\0');
    gpu::DCtx dctx;
    dctx.refDevice(hostDevice());

    const ZL_GPU_Frame source{
        .src_d   = frame.data(),
        .src_h   = nullptr,
        .srcSize = frame.size(),
    };
    poly::span<std::byte> dst_d{ reinterpret_cast<std::byte*>(decoded.data()),
                                 decoded.size() };

    ZL_Report const result =
            dctx.decompress({ &dst_d, 1 }, {}, { &source, 1 }, nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), values.size());
    EXPECT_EQ(decoded, values);
}

/// A frame that stores @p values without a codec, so the host device can
/// decode it.
std::string makeStoredFrame(const std::string& values)
{
    Compressor compressor;
    return gpu::testkit::makeFrameWithGraph(
            compressor,
            graphs::Store{}(),
            Input::refSerial(values.data(), values.size()));
}

std::string patternOf(size_t size, size_t multiplier)
{
    std::string values(size, '\0');
    for (size_t i = 0; i < size; ++i) {
        values[i] = static_cast<char>(i * multiplier);
    }
    return values;
}

TEST(GPUDecompressTest, DCtxDecodesAFrameThatHasOnlyAHostCopy)
{
    // This fails if a frame without a device copy is not copied to the device
    // that decodes it.
    const std::string values = patternOf(70000, 7);
    const std::string frame  = makeStoredFrame(values);
    std::string decoded(values.size(), '\0');
    poly::span<std::byte> dst_d{ reinterpret_cast<std::byte*>(decoded.data()),
                                 decoded.size() };
    const ZL_GPU_Frame source{
        .src_d   = nullptr,
        .src_h   = frame.data(),
        .srcSize = frame.size(),
    };
    gpu::DCtx dctx;
    dctx.refDevice(hostDevice());
    size_t dstSize = 0;

    ZL_Report const result = dctx.decompress(
            { &dst_d, 1 }, { &dstSize, 1 }, { &source, 1 }, nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(dstSize, values.size());
    EXPECT_EQ(decoded, values);
}

TEST(GPUDecompressTest, DCtxPlansFromTheHostCopyAndDecodesTheDeviceCopy)
{
    // The device copy has a zeroed header and another payload. So planning
    // fails unless it reads the host copy, and the output shows which copy the
    // decode read.
    const std::string values  = patternOf(70000, 7);
    const std::string changed = patternOf(70000, 11);
    const std::string frame   = makeStoredFrame(values);
    const size_t payload      = frame.find(values);
    ASSERT_NE(payload, std::string::npos);
    std::string deviceCopy(frame.size(), '\0');
    deviceCopy.replace(payload, changed.size(), changed);
    std::string decoded(values.size(), '\0');
    poly::span<std::byte> dst_d{ reinterpret_cast<std::byte*>(decoded.data()),
                                 decoded.size() };
    const ZL_GPU_Frame source{
        .src_d   = deviceCopy.data(),
        .src_h   = frame.data(),
        .srcSize = frame.size(),
    };
    gpu::DCtx dctx;
    dctx.refDevice(hostDevice());

    ZL_Report const result =
            dctx.decompress({ &dst_d, 1 }, {}, { &source, 1 }, nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(decoded, changed);
}

TEST(GPUDecompressTest, DCtxRejectsACorruptHostFrameBeforeAnyUpload)
{
    // An upload can still read the host copy after the call returns, so a
    // corrupt frame must fail before one starts.
    const std::string frame(64, '\0');
    const ZL_GPU_Frame source{
        .src_d   = nullptr,
        .src_h   = frame.data(),
        .srcSize = frame.size(),
    };
    poly::span<std::byte> dst_d{};
    CountingDevice device;
    gpu::DCtx dctx;
    dctx.refDevice(device);

    ZL_Report const result =
            dctx.decompress({ &dst_d, 1 }, {}, { &source, 1 }, nullptr);

    EXPECT_TRUE(ZL_isError(result));
    EXPECT_EQ(device.allocations, 0u);
    EXPECT_EQ(device.uploads, 0u);
}

TEST(GPUDecompressTest, DCtxRejectsAHandleThatNamesSeveralStreamsBeforeParsing)
{
    // The context keeps its device memory, so it cannot use this handle.
    // Parsing can copy a frame on the stream and wait for it. This fails if
    // the context parses the frame first, so that the corrupt frame decides
    // the error.
    const std::string frame(64, '\0');
    const ZL_GPU_Frame source{
        .src_d   = nullptr,
        .src_h   = frame.data(),
        .srcSize = frame.size(),
    };
    poly::span<std::byte> dst_d{};
    CountingDevice device;
    gpu::DCtx dctx;
    dctx.refDevice(device);

    ZL_Report const result = dctx.decompress(
            { &dst_d, 1 }, {}, { &source, 1 }, device.severalStreams);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(device.allocations, 0u);
}

TEST(GPUDecompressTest, DCtxUploadsAdjacentHostFramesInOneCopy)
{
    // The first two frames are back to back in host memory, and the third is
    // apart. This fails if the adjacent frames take one upload each.
    const std::string first      = makeStoredFrame(std::string(3000, 'a'));
    const std::string second     = makeStoredFrame(std::string(2000, 'b'));
    const std::string third      = makeStoredFrame(std::string(1000, 'c'));
    const std::string adjacent   = first + second;
    const ZL_GPU_Frame sources[] = {
        { .src_d = nullptr, .src_h = adjacent.data(), .srcSize = first.size() },
        { .src_d   = nullptr,
          .src_h   = adjacent.data() + first.size(),
          .srcSize = second.size() },
        { .src_d = nullptr, .src_h = third.data(), .srcSize = third.size() },
    };
    std::vector<std::byte> outputs(6000);
    const poly::span<std::byte> dsts_d[] = {
        { outputs.data(), 3000 },
        { outputs.data() + 3000, 2000 },
        { outputs.data() + 5000, 1000 },
    };
    CountingDevice device;
    gpu::DCtx dctx;
    dctx.refDevice(device);

    ZL_Report const result = dctx.decompress(dsts_d, {}, sources, nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(device.uploads, 2u);
}

TEST(GPUDecompressTest, DCtxRejectsAFrameWithoutACopy)
{
    // This fails if a frame with neither copy reaches staging.
    const ZL_GPU_Frame source{ .src_d   = nullptr,
                               .src_h   = nullptr,
                               .srcSize = 8 };
    poly::span<std::byte> dst_d{};
    gpu::DCtx dctx;
    dctx.refDevice(hostDevice());

    ZL_Report const result =
            dctx.decompress({ &dst_d, 1 }, {}, { &source, 1 }, nullptr);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
}

TEST(GPUDecompressTest, DCtxDecodesEachFrameIntoItsOwnOutput)
{
    // The two stored frames have different sizes. This fails if a frame decodes
    // into another frame's output, or if a size goes to the wrong frame.
    const std::vector<std::string> values{ std::string(70000, 'a'),
                                           std::string(30000, 'b') };
    const std::vector<std::string> frames{ makeStoredFrame(values[0]),
                                           makeStoredFrame(values[1]) };
    std::vector<std::string> decoded{ std::string(values[0].size(), '\0'),
                                      std::string(values[1].size(), '\0') };
    const poly::span<std::byte> dsts_d[] = {
        { reinterpret_cast<std::byte*>(decoded[0].data()), decoded[0].size() },
        { reinterpret_cast<std::byte*>(decoded[1].data()), decoded[1].size() },
    };
    const ZL_GPU_Frame sources[] = {
        { .src_d   = frames[0].data(),
          .src_h   = nullptr,
          .srcSize = frames[0].size() },
        { .src_d   = frames[1].data(),
          .src_h   = nullptr,
          .srcSize = frames[1].size() },
    };
    std::vector<size_t> sizes(2);
    gpu::DCtx dctx;
    dctx.refDevice(hostDevice());

    ZL_Report const result = dctx.decompress(dsts_d, sizes, sources, nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(
            sizes, (std::vector<size_t>{ values[0].size(), values[1].size() }));
    EXPECT_EQ(decoded, values);
}

TEST(GPUDecompressTest, DCtxPoolTakesBackEachContextOfABatch)
{
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed)));
    gpu::DCtxPool pool;
    gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepared =
            gpu::prepareChunksForPlanning(parsed, pool);
    ASSERT_FALSE(prepared.isError());
    std::set<const ZL_DCtx*> used;
    for (const gpu::PreparedGPUChunk& chunk : prepared.value()) {
        used.insert(chunk.dctx.get());
    }
    ASSERT_EQ(used.size(), 2);

    pool.giveBack(prepared.value());

    const openzl::DCtx first  = pool.take();
    const openzl::DCtx second = pool.take();
    EXPECT_EQ((std::set<const ZL_DCtx*>{ first.get(), second.get() }), used);
}

TEST(GPUDecompressTest, DCtxPoolResetsErrorsAndParametersWhenReusingAContext)
{
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed)));
    gpu::DCtxPool pool;
    gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepared =
            gpu::prepareChunksForPlanning(parsed, pool);
    ASSERT_FALSE(prepared.isError());
    std::vector<gpu::PreparedGpuChunkView> views;
    views.reserve(prepared.value().size());
    for (gpu::PreparedGPUChunk& chunk : prepared.value()) {
        views.push_back(gpu::viewOf(chunk));
    }
    const gpu::Result<gpu::DecodePlan> planned = gpu::planDecode(views);
    ASSERT_TRUE(planned.isError());
    EXPECT_EQ(
            ZL_errorCode(planned.report()),
            ZL_ErrorCode_temporaryLibraryLimitation);
    size_t errorsBefore = 0;
    for (gpu::PreparedGPUChunk& chunk : prepared.value()) {
        errorsBefore +=
                ZL_OC_numErrors(ZL_GET_OPERATION_CONTEXT(chunk.dctx.get()));
        EXPECT_EQ(
                ZL_DCtx_getParameter(
                        chunk.dctx.get(), ZL_DParam_enableCodecFusion),
                ZL_TernaryParam_disable);
    }
    ASSERT_GT(errorsBefore, 0);

    pool.giveBack(prepared.value());

    for (size_t i = 0; i < views.size(); ++i) {
        openzl::DCtx reused = pool.take();
        EXPECT_EQ(ZL_OC_numErrors(ZL_GET_OPERATION_CONTEXT(reused.get())), 0);
        EXPECT_EQ(
                ZL_DCtx_getParameter(reused.get(), ZL_DParam_enableCodecFusion),
                0);
    }
}

TEST(GPUDecompressTest, DCtxPoolTakesBackTheContextsOfACallThatFailsToPlan)
{
    // Chunk 0 uses Bitpack, which has no GPU planner, so planning returns
    // temporaryLibraryLimitation, and the caller decodes on the CPU. This
    // fails if the contexts of the failed call do not go back to the pool.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed)));
    gpu::DCtxPool pool;
    gpu::DeviceMemoryBlock deviceMemory;
    const poly::span<std::byte> output;
    size_t size = 0;

    ZL_Report const result = gpu::decompressChunks(
            hostStream(),
            { &output, 1 },
            { &size, 1 },
            parsed,
            pool,
            deviceMemory);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_temporaryLibraryLimitation);
    EXPECT_EQ(pool.size(), 2);
}

TEST(GPUDecompressTest, DCtxDecodesWithContextsThatAnEarlierCallUsed)
{
    // The second call plans with the core contexts that the first call used.
    // This fails if a reused context keeps state from its earlier chunk.
    const std::vector<std::string> values{ std::string(70000, 'a'),
                                           patternOf(30000, 5) };
    gpu::DCtx dctx;
    dctx.refDevice(hostDevice());

    for (const std::string& value : values) {
        const std::string frame = makeStoredFrame(value);
        std::string decoded(value.size(), '\0');
        const poly::span<std::byte> dst_d{
            reinterpret_cast<std::byte*>(decoded.data()), decoded.size()
        };
        const ZL_GPU_Frame source{ .src_d   = frame.data(),
                                   .src_h   = frame.data(),
                                   .srcSize = frame.size() };

        ZL_Report const result =
                dctx.decompress({ &dst_d, 1 }, {}, { &source, 1 }, nullptr);

        ASSERT_FALSE(ZL_isError(result))
                << ZL_ErrorCode_toString(ZL_errorCode(result));
        EXPECT_EQ(decoded, value);
    }
}

TEST(GPUDecompressTest,
     DeviceMemoryBlockAllocatesOnlyWhenACallNeedsMoreThanItHolds)
{
    // This fails if the block allocates for a call that it can serve, or
    // serves a call that needs more than it holds.
    CountingDevice device;
    const gpu::Stream stream = device.defaultStream();
    gpu::DeviceMemoryBlock deviceMemory;
    std::byte* first_d  = nullptr;
    std::byte* second_d = nullptr;
    std::byte* third_d  = nullptr;

    ASSERT_FALSE(ZL_isError(deviceMemory.acquire(stream, 100, 1, first_d)));
    ASSERT_FALSE(ZL_isError(deviceMemory.acquire(stream, 50, 1, second_d)));
    ASSERT_FALSE(ZL_isError(deviceMemory.acquire(stream, 200, 1, third_d)));

    EXPECT_EQ(second_d, first_d);
    EXPECT_EQ(device.allocations, 2u);
    EXPECT_EQ(device.frees, 1u);
}

TEST(GPUDecompressTest, DeviceMemoryBlockKeepsEveryEarlierNeedInANewBlock)
{
    // Calls can alternate between a large block with a small alignment and a
    // small block with a large alignment. This fails if a new block drops the
    // size or the alignment of an earlier call, so that each call allocates.
    CountingDevice device;
    const gpu::Stream stream = device.defaultStream();
    gpu::DeviceMemoryBlock deviceMemory;
    std::byte* block_d = nullptr;
    // The device aligns this block to exactly 1 byte.
    ASSERT_FALSE(ZL_isError(deviceMemory.acquire(stream, 1000, 1, block_d)));

    for (int call = 0; call < 2; ++call) {
        ASSERT_FALSE(ZL_isError(deviceMemory.acquire(stream, 10, 2, block_d)));
        ASSERT_FALSE(
                ZL_isError(deviceMemory.acquire(stream, 1000, 1, block_d)));
    }

    EXPECT_EQ(device.allocations, 2u);
}

TEST(GPUDecompressTest,
     DeviceMemoryBlockFreesItsBlockOnTheStreamThatAllocatedIt)
{
    // Only the stream that allocated a block orders the work that used it.
    // This fails if a call on another stream reuses the block, or frees it on
    // the new stream.
    void* const firstNative  = reinterpret_cast<void*>(uintptr_t{ 0x10 });
    void* const secondNative = reinterpret_cast<void*>(uintptr_t{ 0x20 });
    CountingDevice device;
    std::optional<gpu::Stream> first;
    std::optional<gpu::Stream> second;
    ASSERT_FALSE(ZL_isError(device.wrapStream(firstNative, first)));
    ASSERT_FALSE(ZL_isError(device.wrapStream(secondNative, second)));
    std::byte* block_d = nullptr;
    {
        gpu::DeviceMemoryBlock deviceMemory;

        ASSERT_FALSE(ZL_isError(deviceMemory.acquire(*first, 100, 1, block_d)));
        ASSERT_FALSE(
                ZL_isError(deviceMemory.acquire(*second, 100, 1, block_d)));

        EXPECT_EQ(device.allocations, 2u);
        EXPECT_EQ(device.lastAllocationStream, secondNative);
        EXPECT_EQ(device.frees, 1u);
        EXPECT_EQ(device.lastFreeStream, firstNative);
    }
    EXPECT_EQ(device.frees, 2u);
    EXPECT_EQ(device.lastFreeStream, secondNative);
}

TEST(GPUDecompressTest, DeviceMemoryBlockRejectsAHandleThatNamesSeveralStreams)
{
    // A block that outlives a call knows its stream by the handle. With a
    // handle that names a different stream on each thread, a call could reuse
    // the block while another stream still uses it. This fails if the block
    // accepts such a handle, or allocates for it.
    CountingDevice device;
    std::optional<gpu::Stream> stream;
    ASSERT_FALSE(ZL_isError(device.wrapStream(device.severalStreams, stream)));
    gpu::DeviceMemoryBlock deviceMemory;
    std::byte* block_d = nullptr;

    ZL_Report const result = deviceMemory.acquire(*stream, 100, 1, block_d);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(device.allocations, 0u);
}

TEST(GPUDecompressTest, DeviceMemoryBlockForOneCallFreesItsBlockOnRelease)
{
    // A block for one call never meets the stream of a later call, so it
    // accepts any handle. This fails if it rejects the handle, or keeps its
    // block after the release.
    CountingDevice device;
    std::optional<gpu::Stream> stream;
    ASSERT_FALSE(ZL_isError(device.wrapStream(device.severalStreams, stream)));
    gpu::DeviceMemoryBlock deviceMemory{
        gpu::DeviceMemoryBlock::Lifetime::oneCall
    };
    std::byte* block_d = nullptr;

    ASSERT_FALSE(ZL_isError(deviceMemory.acquire(*stream, 100, 1, block_d)));
    deviceMemory.release(*stream, block_d);

    EXPECT_EQ(device.allocations, 1u);
    EXPECT_EQ(device.frees, 1u);
    EXPECT_EQ(device.lastFreeStream, device.severalStreams);
}

TEST(GPUDecompressTest, DeviceMemoryBlockRejectsAStreamThatIsBeingCaptured)
{
    // During capture, an allocation gets memory only when the graph runs. A
    // kept block would give that address to a later call that the graph does
    // not order. This fails if the block accepts such a stream, or allocates
    // for it.
    CountingDevice device;
    std::optional<gpu::Stream> stream;
    ASSERT_FALSE(ZL_isError(device.wrapStream(device.capturingStream, stream)));
    gpu::DeviceMemoryBlock deviceMemory;
    std::byte* block_d = nullptr;

    ZL_Report const result = deviceMemory.acquire(*stream, 100, 1, block_d);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(device.allocations, 0u);
}

TEST(GPUDecompressTest, DeviceMemoryBlockForOneCallAcceptsAStreamThatIsCaptured)
{
    // A block for one call allocates and frees inside the call, so a capture
    // records both. This fails if it rejects the stream.
    CountingDevice device;
    std::optional<gpu::Stream> stream;
    ASSERT_FALSE(ZL_isError(device.wrapStream(device.capturingStream, stream)));
    gpu::DeviceMemoryBlock deviceMemory{
        gpu::DeviceMemoryBlock::Lifetime::oneCall
    };
    std::byte* block_d = nullptr;

    ASSERT_FALSE(ZL_isError(deviceMemory.acquire(*stream, 100, 1, block_d)));
    deviceMemory.release(*stream, block_d);

    EXPECT_EQ(device.frees, 1u);
}

TEST(GPUDecompressTest, DeviceMemoryBlockRejectsAnAlignmentThatIsNotAPowerOfTwo)
{
    // The second call can reuse the block, which skips the check in
    // Stream::allocate. This fails if either call accepts an alignment of 0
    // or 3.
    CountingDevice device;
    const gpu::Stream stream = device.defaultStream();
    gpu::DeviceMemoryBlock deviceMemory;
    std::byte* block_d = nullptr;

    EXPECT_EQ(
            ZL_errorCode(deviceMemory.acquire(stream, 100, 3, block_d)),
            ZL_ErrorCode_parameter_invalid);
    ASSERT_FALSE(ZL_isError(deviceMemory.acquire(stream, 100, 256, block_d)));
    EXPECT_EQ(
            ZL_errorCode(deviceMemory.acquire(stream, 10, 0, block_d)),
            ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(
            ZL_errorCode(deviceMemory.acquire(stream, 10, 3, block_d)),
            ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(device.allocations, 1u);
}

TEST(GPUDecompressTest, DecompressChunksReleasesTheBlockAlsoAfterAnError)
{
    // The second call finds that its output is too small after it acquires
    // the block. This fails if a call does not release the block that it
    // acquired, or releases another address.
    const std::string frame = makeStoredFrame(std::string(3000, 'a'));
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed)));
    std::vector<std::byte> output(3000);
    const poly::span<std::byte> fits{ output.data(), output.size() };
    const poly::span<std::byte> tooSmall{ output.data(), output.size() - 1 };
    gpu::DCtxPool pool;
    RecordingProvider deviceMemory;

    ZL_Report const decoded = gpu::decompressChunks(
            hostStream(), { &fits, 1 }, {}, parsed, pool, deviceMemory);
    ZL_Report const failed = gpu::decompressChunks(
            hostStream(), { &tooSmall, 1 }, {}, parsed, pool, deviceMemory);

    EXPECT_FALSE(ZL_isError(decoded))
            << ZL_ErrorCode_toString(ZL_errorCode(decoded));
    EXPECT_EQ(ZL_errorCode(failed), ZL_ErrorCode_dstCapacity_tooSmall);
    EXPECT_EQ(deviceMemory.acquired_d.size(), 2u);
    EXPECT_EQ(deviceMemory.released_d, deviceMemory.acquired_d);
}

TEST(GPUDecompressTest, DCtxKeepsItsDeviceMemoryForTheNextCallOnTheSameStream)
{
    // Each call uploads the host frame. This fails if the second call
    // allocates device memory instead of reusing the first call's.
    const std::string frame = makeStoredFrame(std::string(3000, 'a'));
    const ZL_GPU_Frame source{ .src_d   = nullptr,
                               .src_h   = frame.data(),
                               .srcSize = frame.size() };
    std::vector<std::byte> output(3000);
    const poly::span<std::byte> dst_d{ output.data(), output.size() };
    CountingDevice device;
    gpu::DCtx dctx;
    dctx.refDevice(device);

    for (int call = 0; call < 2; ++call) {
        ZL_Report const result =
                dctx.decompress({ &dst_d, 1 }, {}, { &source, 1 }, nullptr);
        ASSERT_FALSE(ZL_isError(result))
                << ZL_ErrorCode_toString(ZL_errorCode(result));
    }

    EXPECT_EQ(device.allocations, 1u);
    EXPECT_EQ(device.frees, 0u);
}

TEST(GPUDecompressTest, DCtxFreesItsDeviceMemoryWhenItTakesAnotherDevice)
{
    // The memory of the first call belongs to the first device. This fails if
    // the context keeps it after it moves to the second device.
    const std::string frame = makeStoredFrame(std::string(3000, 'a'));
    const ZL_GPU_Frame source{ .src_d   = nullptr,
                               .src_h   = frame.data(),
                               .srcSize = frame.size() };
    std::vector<std::byte> output(3000);
    const poly::span<std::byte> dst_d{ output.data(), output.size() };
    CountingDevice firstDevice;
    CountingDevice secondDevice;
    gpu::DCtx dctx;
    dctx.refDevice(firstDevice);
    ZL_Report const result =
            dctx.decompress({ &dst_d, 1 }, {}, { &source, 1 }, nullptr);
    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));

    dctx.refDevice(secondDevice);

    EXPECT_EQ(firstDevice.allocations, 1u);
    EXPECT_EQ(firstDevice.frees, 1u);
}

TEST(GPUDecompressTest, DCtxDecodesTwoHostFramesAndTwoDeviceFramesWithOnePlan)
{
    // The device frames and the host frames alternate, and each frame has its
    // own size and bytes. The device frames come to the host in one copy. This
    // fails if a frame reads another frame's part of that copy, or if a frame
    // decodes into another frame's output.
    const std::vector<std::string> values{
        patternOf(70000, 3),
        patternOf(30000, 5),
        patternOf(50000, 7),
        patternOf(10000, 11),
    };
    std::vector<std::string> frames;
    std::vector<std::string> decoded;
    std::vector<poly::span<std::byte>> dsts_d;
    for (const std::string& frameValues : values) {
        frames.push_back(makeStoredFrame(frameValues));
        decoded.emplace_back(frameValues.size(), '\0');
    }
    dsts_d.reserve(decoded.size());
    for (std::string& output : decoded) {
        dsts_d.emplace_back(
                reinterpret_cast<std::byte*>(output.data()), output.size());
    }
    const ZL_GPU_Frame sources[] = {
        { .src_d   = frames[0].data(),
          .src_h   = nullptr,
          .srcSize = frames[0].size() },
        gpu::testkit::hostFrame(bytes(frames[1])),
        { .src_d   = frames[2].data(),
          .src_h   = nullptr,
          .srcSize = frames[2].size() },
        gpu::testkit::hostFrame(bytes(frames[3])),
    };
    std::vector<size_t> sizes(values.size());
    gpu::DCtx dctx;
    dctx.refDevice(hostDevice());

    ZL_Report const result = dctx.decompress(dsts_d, sizes, sources, nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(
            sizes,
            (std::vector<size_t>{ values[0].size(),
                                  values[1].size(),
                                  values[2].size(),
                                  values[3].size() }));
    EXPECT_EQ(decoded, values);
}

TEST(GPUDecompressTest, CApiDecodesADeviceFrameAndAHostFrameWithOnePlan)
{
    // This fails if the C API rejects a batch, mixes up the frames' copies, or
    // drops the size of a frame.
    const std::string firstValues  = patternOf(100, 3);
    const std::string secondValues = patternOf(300, 5);
    const std::string first        = makeStoredFrame(firstValues);
    const std::string second       = makeStoredFrame(secondValues);
    const ZL_GPU_Frame sources[]   = {
        { .src_d = first.data(), .src_h = nullptr, .srcSize = first.size() },
        { .src_d = nullptr, .src_h = second.data(), .srcSize = second.size() },
    };
    std::string firstDecoded(firstValues.size(), '\0');
    std::string secondDecoded(secondValues.size(), '\0');
    void* const dsts_d[] = { firstDecoded.data(), secondDecoded.data() };
    const size_t dstCapacities[] = { firstDecoded.size(),
                                     secondDecoded.size() };
    size_t dstSizes[2]           = {};
    ZL_GPU_DCtx* const dctx      = ZL_GPU_DCtx_create();
    ASSERT_NE(dctx, nullptr);
    ZL_GPU_Device_s device{ gpu::testkit::makeHostMemoryDevice() };
    ZL_GPU_DCtx_refDevice(dctx, &device);

    ZL_Report const result = ZL_GPU_DCtx_decompress(
            dctx, dsts_d, dstCapacities, dstSizes, sources, 2, nullptr);
    ZL_Report const empty = ZL_GPU_DCtx_decompress(
            dctx, dsts_d, dstCapacities, nullptr, sources, 0, nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), firstValues.size() + secondValues.size());
    EXPECT_EQ(dstSizes[0], firstValues.size());
    EXPECT_EQ(dstSizes[1], secondValues.size());
    EXPECT_EQ(firstDecoded, firstValues);
    EXPECT_EQ(secondDecoded, secondValues);
    EXPECT_EQ(ZL_errorCode(empty), ZL_ErrorCode_parameter_invalid);
    ZL_GPU_DCtx_free(dctx);
}

TEST(GPUDecompressTest, DCtxDecodesOnTheCallersExecutor)
{
    // The executor parses the 100 frames, then plans, binds, and frees their
    // two planning tasks at the same time, twice. This fails if a frame is
    // parsed or prepared from another frame's bytes, or if a task sends a
    // frame to another frame's output.
    std::vector<std::string> values;
    std::vector<std::string> frames;
    std::vector<ZL_GPU_Frame> sources;
    for (size_t i = 0; i < 100; ++i) {
        values.push_back(patternOf(100 * (i + 1), 3 + 2 * i));
        frames.push_back(makeStoredFrame(values.back()));
    }
    for (const std::string& frame : frames) {
        sources.push_back(
                { .src_d   = nullptr,
                  .src_h   = frame.data(),
                  .srcSize = frame.size() });
    }
    const gpu::testkit::ThreadPoolExecutor pool{ 4 };
    ZL_GPU_DCtx* const dctx = ZL_GPU_DCtx_create();
    ASSERT_NE(dctx, nullptr);
    ZL_GPU_Device_s device{ gpu::testkit::makeHostMemoryDevice() };
    ZL_GPU_DCtx_refDevice(dctx, &device);
    ZL_GPU_DCtx_refExecutor(dctx, pool.executor());

    for (int call = 0; call < 2; ++call) {
        std::vector<std::string> decoded;
        std::vector<void*> dsts_d;
        std::vector<size_t> dstCapacities;
        for (const std::string& value : values) {
            decoded.emplace_back(value.size(), '\0');
        }
        for (std::string& output : decoded) {
            dsts_d.push_back(output.data());
            dstCapacities.push_back(output.size());
        }

        ZL_Report const result = ZL_GPU_DCtx_decompress(
                dctx,
                dsts_d.data(),
                dstCapacities.data(),
                nullptr,
                sources.data(),
                sources.size(),
                nullptr);

        ASSERT_FALSE(ZL_isError(result))
                << ZL_ErrorCode_toString(ZL_errorCode(result));
        EXPECT_EQ(decoded, values);
    }
    ZL_GPU_DCtx_free(dctx);
}

TEST(GPUDecompressTest, PlanningTasksTakeWholeFramesUpToTheChunkLimit)
{
    // This fails if a task splits a frame, goes past the limit with a frame
    // that could start a new task, or starts a task without chunks.
    const std::vector<size_t> chunksPerFrame{ 20, 20, 24, 1, 100, 0, 3 };
    gpu::ParsedFrames frames;
    for (size_t f = 0; f < chunksPerFrame.size(); ++f) {
        frames.frames.emplace_back();
        for (size_t c = 0; c < chunksPerFrame[f]; ++c) {
            frames.chunks.push_back({ .frameIdx = f });
        }
    }
    const std::vector<gpu::PlanningTask> expected{
        { .firstFrame = 0, .numFrames = 3, .firstChunk = 0, .numChunks = 64 },
        { .firstFrame = 3, .numFrames = 1, .firstChunk = 64, .numChunks = 1 },
        { .firstFrame = 4, .numFrames = 2, .firstChunk = 65, .numChunks = 100 },
        { .firstFrame = 6, .numFrames = 1, .firstChunk = 165, .numChunks = 3 },
    };

    gpu::Result<std::vector<gpu::PlanningTask>> const tasks =
            gpu::planningTasksOf(frames);

    ASSERT_FALSE(tasks.isError());
    EXPECT_EQ(tasks.value(), expected);
}

TEST(GPUDecompressTest, PlanningTasksRejectChunksOutOfFrameOrder)
{
    // A task holds consecutive chunks, so this fails if two chunks of one
    // frame that are apart go to different tasks.
    gpu::ParsedFrames frames;
    frames.frames.resize(2);
    frames.chunks = { { .frameIdx = 0 }, { .frameIdx = 1 }, { .frameIdx = 0 } };

    gpu::Result<std::vector<gpu::PlanningTask>> const tasks =
            gpu::planningTasksOf(frames);

    EXPECT_EQ(ZL_errorCode(tasks.report()), ZL_ErrorCode_parameter_invalid);
}

TEST(GPUDecompressTest, DecompressChunksReturnsTheErrorOfTheFirstTaskThatFails)
{
    // Frame 10, in the first planning task, has a chunk that the device
    // cannot plan. No host range holds all of the chunk of frame 100, in the
    // second task, so that task fails sooner. This fails if the error depends
    // on the executor, or comes from a later task.
    std::vector<std::string> frames;
    for (size_t f = 0; f < 128; ++f) {
        frames.push_back(
                f == 10 ? makeTwoChunkFrameWithMultiCodecChunk()
                        : makeStoredFrame(patternOf(100, 3)));
    }
    std::vector<ZL_GPU_Frame> sources;
    for (const std::string& frame : frames) {
        sources.push_back(
                { .src_d   = nullptr,
                  .src_h   = frame.data(),
                  .srcSize = frame.size() });
    }
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(gpu::parseFrames(hostStream(), sources, parsed)));
    const auto chunk = std::find_if(
            parsed.chunks.begin(),
            parsed.chunks.end(),
            [](const gpu::GPUChunk& c) { return c.frameIdx == 100; });
    ASSERT_NE(chunk, parsed.chunks.end());
    const size_t split = chunk->chunkOffset + chunk->chunkSize - 1;
    const poly::span<const std::byte> frame_h =
            parsed.frames[100].ranges_h.at(0).bytes_h;
    parsed.frames[100].ranges_h = {
        { .offset = 0, .bytes_h = frame_h.subspan(0, split) },
        { .offset = split, .bytes_h = frame_h.subspan(split) },
    };
    const std::vector<poly::span<std::byte>> dsts_d(frames.size());
    const gpu::testkit::ThreadPoolExecutor threads{ 4 };

    for (const gpu::Executor& executor :
         { gpu::Executor{}, gpu::Executor{ threads.executor() } }) {
        gpu::DCtxPool pool;
        gpu::DeviceMemoryBlock deviceMemory;

        ZL_Report const result = gpu::decompressChunks(
                hostStream(), dsts_d, {}, parsed, pool, deviceMemory, executor);

        EXPECT_EQ(
                ZL_errorCode(result), ZL_ErrorCode_temporaryLibraryLimitation);
    }
}

TEST(GPUDecompressTest, DCtxDecodesEachPlanningTaskIntoTheOutputsOfItsFrames)
{
    // 200 one-chunk frames of different sizes make four planning tasks. This
    // fails if a task decodes a frame into another frame's output, or reports
    // another frame's size.
    std::vector<std::string> values;
    std::vector<std::string> frames;
    for (size_t f = 0; f < 200; ++f) {
        values.push_back(patternOf(100 + f, 3 + 2 * f));
        frames.push_back(makeStoredFrame(values.back()));
    }
    std::vector<ZL_GPU_Frame> sources;
    for (const std::string& frame : frames) {
        sources.push_back(
                { .src_d   = nullptr,
                  .src_h   = frame.data(),
                  .srcSize = frame.size() });
    }
    std::vector<std::string> decoded;
    std::vector<size_t> expectedSizes;
    size_t totalSize = 0;
    for (const std::string& value : values) {
        decoded.emplace_back(value.size(), '\0');
        expectedSizes.push_back(value.size());
        totalSize += value.size();
    }
    std::vector<poly::span<std::byte>> dsts_d;
    for (std::string& output : decoded) {
        dsts_d.push_back(
                { reinterpret_cast<std::byte*>(output.data()), output.size() });
    }
    std::vector<size_t> sizes(values.size());
    gpu::DCtx dctx;
    dctx.refDevice(hostDevice());

    ZL_Report const result = dctx.decompress(dsts_d, sizes, sources, nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), totalSize);
    EXPECT_EQ(decoded, values);
    EXPECT_EQ(sizes, expectedSizes);
}

TEST(GPUDecompressTest, DCtxTakesOneBlockAndOneUploadForAllPlanningTasks)
{
    // 200 adjacent host frames make four planning tasks. This fails if each
    // task takes its own device memory or uploads its own frames.
    const std::string frame = makeStoredFrame(patternOf(100, 3));
    std::string frames_h;
    for (size_t f = 0; f < 200; ++f) {
        frames_h += frame;
    }
    std::vector<ZL_GPU_Frame> sources;
    std::vector<std::byte> output(200 * 100);
    std::vector<poly::span<std::byte>> dsts_d;
    for (size_t f = 0; f < 200; ++f) {
        sources.push_back(
                { .src_d   = nullptr,
                  .src_h   = frames_h.data() + f * frame.size(),
                  .srcSize = frame.size() });
        dsts_d.push_back(poly::span<std::byte>{ output }.subspan(100 * f, 100));
    }
    CountingDevice device;
    gpu::DCtx dctx;
    dctx.refDevice(device);

    ZL_Report const result = dctx.decompress(dsts_d, {}, sources, nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(device.allocations, 1u);
    EXPECT_EQ(device.uploads, 1u);
}

TEST(GPUDecompressTest, DCtxWithoutADeviceRejectsTheFrame)
{
    // This fails if a context decodes before the caller attaches a device.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    ZL_GPU_DCtx* const dctx = ZL_GPU_DCtx_create();
    ASSERT_NE(dctx, nullptr);

    const ZL_GPU_Frame source{
        .src_d   = frame.data(),
        .src_h   = nullptr,
        .srcSize = frame.size(),
    };
    void* const dst_d        = nullptr;
    const size_t dstCapacity = 0;

    ZL_Report const result = ZL_GPU_DCtx_decompress(
            dctx, &dst_d, &dstCapacity, nullptr, &source, 1, nullptr);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
    ZL_GPU_DCtx_free(dctx);
}

TEST(GPUDecompressTest, ParseFramesNumbersFramesInOrder)
{
    // The chunks of each frame name that frame's header, in frame order, and
    // each frame's host copy holds that frame's bytes.
    const std::string first     = makeTwoChunkFrameWithMultiCodecChunk();
    const std::string second    = makeTwoChunkFrameWithMultiCodecChunk();
    const ZL_GPU_Frame frames[] = {
        gpu::testkit::hostFrame(bytes(first)),
        gpu::testkit::hostFrame(bytes(second)),
    };
    gpu::ParsedFrames parsed;

    ASSERT_FALSE(ZL_isError(gpu::parseFrames(hostStream(), frames, parsed)));
    ASSERT_EQ(parsed.frames.size(), 2);
    const auto textOf = [](const gpu::ParsedFrame& frame) {
        const poly::span<const std::byte> bytes = frame.ranges_h.at(0).bytes_h;
        return std::string(
                reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    EXPECT_EQ(textOf(parsed.frames[0]), first);
    EXPECT_EQ(textOf(parsed.frames[1]), second);
    ASSERT_EQ(parsed.chunks.size(), 4);
    const std::vector<size_t> frameOf{
        parsed.chunks[0].frameIdx,
        parsed.chunks[1].frameIdx,
        parsed.chunks[2].frameIdx,
        parsed.chunks[3].frameIdx,
    };
    EXPECT_EQ(frameOf, (std::vector<size_t>{ 0, 0, 1, 1 }));
}

TEST(GPUDecompressTest, DecompressChunksNeedsOneOutputPerFrame)
{
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed)));
    const poly::span<std::byte> outputs[2] = {};
    size_t sizes[2]                        = {};
    gpu::DCtxPool pool;
    gpu::DeviceMemoryBlock deviceMemory;

    const ZL_Report result = gpu::decompressChunks(
            hostStream(), outputs, sizes, parsed, pool, deviceMemory);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
}

TEST(GPUDecompressTest, ParseFramesRejectsLegacyFormat)
{
    // This test verifies the documented v21 format floor; it fails if a legacy
    // frame reaches chunk enumeration even though it has no separate chunks.
    const std::string frame = makeLegacyFrame();
    gpu::ParsedFrames parsed;

    ZL_Report const result =
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_formatVersion_unsupported);
}

TEST(GPUDecompressTest, ParseFramesRejectsFrameWithoutChunks)
{
    // This test verifies that a frame with no chunks is rejected; it fails if
    // a frame whose header declares output becomes an empty batch that
    // decodes nothing and reports success.
    const std::string fullFrame = makeTwoChunkFrameWithMultiCodecChunk();
    ZL_Report const headerResult =
            ZL_getHeaderSize(fullFrame.data(), fullFrame.size());
    ASSERT_FALSE(ZL_isError(headerResult));
    std::string frame = fullFrame.substr(0, ZL_validResult(headerResult));
    frame.push_back('\0');
    gpu::ParsedFrames parsed;

    ZL_Report const result =
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_corruption);
}

TEST(GPUDecompressTest, ParseFramesRejectsTrailingBytes)
{
    // This test verifies that a frame's bytes hold exactly one frame; it fails
    // if trailing bytes are accepted.
    std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    frame.push_back('\x7f');
    gpu::ParsedFrames parsed;

    ZL_Report const result =
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_srcSize_tooLarge);
}

TEST(GPUDecompressTest, ParseFramesRejectsMissingEndMarker)
{
    // This test verifies that a frame must include its terminating marker; it
    // fails if a truncated frame is reported as successfully enumerated.
    std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    ASSERT_EQ(frame.back(), '\0');
    frame.pop_back();
    gpu::ParsedFrames parsed;

    ZL_Report const result =
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_srcSize_tooSmall);
}

TEST(GPUDecompressTest, ParseFramesDropsChunkParserErrorInfo)
{
    // The chunk parser keeps an error's info in its DCTX, which parseFrames
    // frees before it returns. This fails if the returned error still points
    // into that DCTX.
    std::string frame            = makeTwoChunkFrameWithMultiCodecChunk();
    ZL_Report const headerResult = ZL_getHeaderSize(frame.data(), frame.size());
    ASSERT_FALSE(ZL_isError(headerResult));
    frame.resize(ZL_validResult(headerResult) + 2);
    gpu::ParsedFrames parsed;

    ZL_Report const result =
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed);

    ASSERT_TRUE(ZL_isError(result));
    EXPECT_EQ(ZL_E_dy(ZL_RES_error(result)), nullptr);
}

TEST(GPUDecompressTest, ParseFramesSkipsTheCompressedChecksum)
{
    // The GPU decoder leaves the compressed checksum to a check on the
    // device bytes (T297312590), so parsing accepts a wrong checksum.
    std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed)));
    // The compressed checksum is the last 4 bytes of a chunk.
    const size_t checksumByte =
            parsed.chunks[0].chunkOffset + parsed.chunks[0].chunkSize - 1;
    frame[checksumByte] = static_cast<char>(frame[checksumByte] ^ 1);
    std::vector<int32_t> decoded(2 * kEltsPerChunk);
    ZL_OutputInfo info{};
    DCtx cpuDctx;
    const ZL_Report cpuResult = ZL_DCtx_decompressTyped(
            cpuDctx.get(),
            &info,
            decoded.data(),
            decoded.size() * sizeof(int32_t),
            frame.data(),
            frame.size());
    ASSERT_TRUE(ZL_isError(cpuResult));
    ASSERT_EQ(ZL_errorCode(cpuResult), ZL_ErrorCode_compressedChecksumWrong);
    gpu::ParsedFrames reparsed;

    ZL_Report const result =
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), reparsed);

    ASSERT_FALSE(ZL_isError(result));
    EXPECT_EQ(reparsed.chunks.size(), 2);
}

TEST(GPUDecompressTest, PrepareChunksRejectsImpossibleStagingSize)
{
    // This fails if a header size that no host buffer can hold throws instead
    // of returning an error.
    const std::byte sentinel{};
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    gpu::ParsedFrames frames;
    frames.frames.push_back(
            { .frameHeaderSize = kMax,
              .frameSize       = kMax,
              .src_d           = nullptr,
              .ranges_h        = {
                      { .offset = 0, .bytes_h = { &sentinel, kMax } } } });

    gpu::DCtxPool pool;
    const gpu::Result<std::vector<gpu::PreparedGPUChunk>> result =
            gpu::prepareChunksForPlanning(frames, pool);

    ASSERT_TRUE(result.isError());
    EXPECT_EQ(ZL_errorCode(result.report()), ZL_ErrorCode_allocation);
}

} // namespace
} // namespace tests
} // namespace openzl
