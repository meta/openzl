// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "contrib/gpu/src/decompress/gpu_decompress.h"
#include "contrib/gpu/src/decompress/gpu_decompress.hpp"
#include "contrib/gpu/testkit/frame_factory.h"
#include "contrib/gpu/testkit/frame_verifier.h"
#include "contrib/gpu/testkit/host_memory_device.h"
#include "contrib/gpu/testkit/multichunk_frame.h"
#include "openzl/common/errors_internal.h"
#include "openzl/cpp/poly/Span.hpp"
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

/// A device over host memory that counts its allocations and uploads.
class CountingDevice final : public gpu::Device {
   public:
    CountingDevice() : gpu::Device(gpu::DecodeKernelTable{}) {}

    size_t allocations = 0;
    size_t uploads     = 0;

   protected:
    ZL_Report doCopyToHostAndSynchronize(
            poly::span<const gpu::DeviceToHostCopy>,
            void*) override
    {
        return ZL_returnSuccess();
    }

    ZL_Report doAllocate(size_t size, size_t, void*, void*& ptr_d) override
    {
        ++allocations;
        ptr_d = std::malloc(size);
        return ZL_returnSuccess();
    }

    void doDeallocate(void* ptr_d, void*) noexcept override
    {
        std::free(ptr_d);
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
            gpu::parseDeviceFrame(hostStream(), bytes(frame), parsed)));

    gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepared =
            gpu::prepareChunksForPlanning(parsed);

    ASSERT_FALSE(prepared.isError());
    ASSERT_EQ(prepared.value().size(), 1);
    EXPECT_TRUE(prepared.value()[0].planningBytesStorage_h.empty());
    EXPECT_TRUE(prepared.value()[0].streamPlanningBytes_h.empty());
}

TEST(GPUDecompressTest, ParseHostFrameEnumeratesEveryChunk)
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

    ZL_Report const result = gpu::parseHostFrame(bytes(frame), parsed);
    ASSERT_FALSE(ZL_isError(result));
    EXPECT_EQ(ZL_validResult(result), frame.size());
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

TEST(GPUDecompressTest, ParseHostFrameAppendsToExistingBatch)
{
    // This test verifies that frames can be parsed into one batch across
    // repeated calls; it fails if a later frame replaces earlier descriptors
    // or its chunks reference the wrong frame index.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    gpu::ParsedFrames parsed;

    ZL_Report const firstResult = gpu::parseHostFrame(bytes(frame), parsed);
    ASSERT_FALSE(ZL_isError(firstResult));
    ZL_Report const secondResult = gpu::parseHostFrame(bytes(frame), parsed);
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

TEST(GPUDecompressTest, ParseHostFrameRecordsTheCallersBytes)
{
    // A host frame needs no second copy. This fails if the frame's host range
    // is not all of the caller's bytes, or if the frame gets a device copy.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    gpu::ParsedFrames parsed;

    ASSERT_FALSE(ZL_isError(gpu::parseHostFrame(bytes(frame), parsed)));

    ASSERT_EQ(parsed.frames.size(), 1);
    const gpu::ParsedFrame& parsedFrame = parsed.frames[0];
    ASSERT_EQ(parsedFrame.ranges_h.size(), 1);
    EXPECT_EQ(parsedFrame.ranges_h[0].offset, 0);
    EXPECT_EQ(parsedFrame.ranges_h[0].bytes_h.data(), bytes(frame).data());
    EXPECT_EQ(parsedFrame.ranges_h[0].bytes_h.size(), frame.size());
    EXPECT_EQ(parsedFrame.src_d, nullptr);
    EXPECT_TRUE(parsed.owned_h.empty());
}

TEST(GPUDecompressTest, ParseDeviceFrameKeepsItsHostCopy)
{
    // Planning reads the host copy instead of copying the headers again, and
    // the decode reads the device copy. This fails if the copy is dropped, if
    // it does not hold the frame's bytes, or if the frame loses its device
    // copy.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    gpu::ParsedFrames parsed;

    ASSERT_FALSE(ZL_isError(
            gpu::parseDeviceFrame(hostStream(), bytes(frame), parsed)));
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

TEST(GPUDecompressTest, DecompressChunksRejectsUnknownFrameHeader)
{
    // This test verifies that every chunk names a supplied frame; it fails if
    // an out-of-range index reaches staging.
    const std::byte sentinel{};
    gpu::ParsedFrames frames;
    frames.frames.push_back(
            { .frameHeaderSize = 1,
              .frameSize       = 1,
              .src_d           = &sentinel,
              .ranges_h = { { .offset = 0, .bytes_h = { &sentinel, 1 } } } });
    frames.chunks.push_back(
            {
                    .frameIdx        = 1,
                    .chunkOffset     = 0,
                    .chunkSize       = 1,
                    .chunkHeaderSize = 1,
            });

    ZL_Report const result =
            gpu::decompressChunks(hostStream(), nullptr, 0, frames);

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
    ZL_Report const result = dctx.decompressSerial(
            {}, { &sentinel, std::numeric_limits<size_t>::max() }, nullptr);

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
    ASSERT_FALSE(ZL_isError(gpu::parseHostFrame(frame_h, parsed)));
    parsed.frames[0].src_d = zeros.data();

    const gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepared =
            gpu::prepareChunksForPlanning(parsed);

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
    ASSERT_FALSE(ZL_isError(gpu::parseHostFrame(frame_h, parsed)));
    parsed.frames[0].ranges_h.push_back(
            { .offset = 1, .bytes_h = frame_h.subspan(1, 1) });

    const gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepared =
            gpu::prepareChunksForPlanning(parsed);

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
    ASSERT_FALSE(ZL_isError(gpu::parseHostFrame(frame_h, parsed)));
    parsed.frames[0].ranges_h = {
        { .offset = 1, .bytes_h = frame_h.subspan(1) },
    };

    const gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepared =
            gpu::prepareChunksForPlanning(parsed);

    ASSERT_TRUE(prepared.isError());
    EXPECT_EQ(ZL_errorCode(prepared.report()), ZL_ErrorCode_corruption);
}

TEST(GPUDecompressTest, PlansFrameOnHostDevice)
{
    // Chunk 0 uses Bitpack, which has no GPU planner, so decoding stops at
    // planning. This test runs without a GPU, so it fails if any step before
    // planning calls the CUDA runtime instead of the device it receives.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::parseDeviceFrame(hostStream(), bytes(frame), parsed)));

    ZL_Report const result =
            gpu::decompressChunks(hostStream(), nullptr, 0, parsed);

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

    ZL_Report const result = dctx.decompressSerial(
            { reinterpret_cast<std::byte*>(decoded.data()), decoded.size() },
            bytes(frame),
            nullptr);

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

    ZL_Report const result = dctx.decompressFrames(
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
            dctx.decompressFrames({ &dst_d, 1 }, {}, { &source, 1 }, nullptr);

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
            dctx.decompressFrames({ &dst_d, 1 }, {}, { &source, 1 }, nullptr);

    EXPECT_TRUE(ZL_isError(result));
    EXPECT_EQ(device.allocations, 0u);
    EXPECT_EQ(device.uploads, 0u);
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
            dctx.decompressFrames({ &dst_d, 1 }, {}, { &source, 1 }, nullptr);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
}

TEST(GPUDecompressTest, DCtxRejectsSeveralFramesUntilThePlannerCombinesThem)
{
    // This fails if two frames reach a planner that would mix their outputs.
    const std::string frame = makeStoredFrame(patternOf(100, 3));
    const ZL_GPU_Frame source{
        .src_d   = frame.data(),
        .src_h   = nullptr,
        .srcSize = frame.size(),
    };
    const ZL_GPU_Frame sources[] = { source, source };
    std::string first(100, '\0');
    std::string second(100, '\0');
    void* const dsts_d[]         = { first.data(), second.data() };
    const size_t dstCapacities[] = { first.size(), second.size() };
    ZL_GPU_DCtx* const dctx      = ZL_GPU_DCtx_create();
    ASSERT_NE(dctx, nullptr);
    ZL_GPU_Device_s device{ gpu::testkit::makeHostMemoryDevice() };
    ZL_GPU_DCtx_refDevice(dctx, &device);

    ZL_Report const result = ZL_GPU_DCtx_decompressFrames(
            dctx, dsts_d, dstCapacities, nullptr, sources, 2, nullptr);
    ZL_Report const empty = ZL_GPU_DCtx_decompressFrames(
            dctx, dsts_d, dstCapacities, nullptr, sources, 0, nullptr);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_temporaryLibraryLimitation);
    EXPECT_EQ(ZL_errorCode(empty), ZL_ErrorCode_parameter_invalid);
    ZL_GPU_DCtx_free(dctx);
}

TEST(GPUDecompressTest, DCtxWithoutADeviceRejectsTheFrame)
{
    // This fails if a context decodes before the caller attaches a device.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    ZL_GPU_DCtx* const dctx = ZL_GPU_DCtx_create();
    ASSERT_NE(dctx, nullptr);

    ZL_Report const result = ZL_GPU_DCtx_decompress(
            dctx, nullptr, 0, frame.data(), frame.size(), nullptr);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
    ZL_GPU_DCtx_free(dctx);
}

TEST(GPUDecompressTest, ParseHostFrameRejectsLegacyFormat)
{
    // This test verifies the documented v21 format floor; it fails if a legacy
    // frame reaches chunk enumeration even though it has no separate chunks.
    const std::string frame = makeLegacyFrame();
    gpu::ParsedFrames parsed;

    ZL_Report const result = gpu::parseHostFrame(bytes(frame), parsed);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_formatVersion_unsupported);
    EXPECT_TRUE(parsed.chunks.empty());
    EXPECT_TRUE(parsed.frames.empty());
}

TEST(GPUDecompressTest, ParseHostFrameRejectsFrameWithoutChunks)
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

    ZL_Report const result = gpu::parseHostFrame(bytes(frame), parsed);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_corruption);
    EXPECT_TRUE(parsed.chunks.empty());
    EXPECT_TRUE(parsed.frames.empty());
}

TEST(GPUDecompressTest, ParseHostFrameRejectsTrailingBytes)
{
    // This test verifies that enumeration consumes exactly one frame and only
    // appends to its outputs on success; it fails if trailing bytes are
    // accepted or either output is partially modified on error.
    std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    frame.push_back('\x7f');
    const gpu::GPUChunk expectedChunk{
        .frameIdx        = 7,
        .chunkOffset     = 13,
        .chunkSize       = 11,
        .chunkHeaderSize = 3,
    };
    gpu::ParsedFrames parsed;
    parsed.chunks.push_back(expectedChunk);
    parsed.frames.push_back(
            { .frameHeaderSize = 5, .frameSize = 24, .src_d = nullptr });

    ZL_Report const result = gpu::parseHostFrame(bytes(frame), parsed);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_srcSize_tooLarge);
    ASSERT_EQ(parsed.chunks.size(), 1);
    EXPECT_EQ(parsed.chunks[0].frameIdx, expectedChunk.frameIdx);
    EXPECT_EQ(parsed.chunks[0].chunkOffset, expectedChunk.chunkOffset);
    EXPECT_EQ(parsed.chunks[0].chunkSize, expectedChunk.chunkSize);
    EXPECT_EQ(parsed.chunks[0].chunkHeaderSize, expectedChunk.chunkHeaderSize);
    ASSERT_EQ(parsed.frames.size(), 1);
    EXPECT_EQ(parsed.frames[0].frameHeaderSize, 5);
    EXPECT_EQ(parsed.frames[0].frameSize, 24);
}

TEST(GPUDecompressTest, ParseHostFrameRejectsMissingEndMarker)
{
    // This test verifies that a frame must include its terminating marker; it
    // fails if a truncated frame is reported as successfully enumerated.
    std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    ASSERT_EQ(frame.back(), '\0');
    frame.pop_back();
    gpu::ParsedFrames parsed;

    ZL_Report const result = gpu::parseHostFrame(bytes(frame), parsed);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_srcSize_tooSmall);
    EXPECT_TRUE(parsed.chunks.empty());
    EXPECT_TRUE(parsed.frames.empty());
}

TEST(GPUDecompressTest, ParseHostFrameDropsChunkParserErrorInfo)
{
    // The chunk parser keeps an error's info in its DCTX, which
    // parseHostFrame frees before it returns. This fails if the
    // returned error still points into that DCTX.
    std::string frame            = makeTwoChunkFrameWithMultiCodecChunk();
    ZL_Report const headerResult = ZL_getHeaderSize(frame.data(), frame.size());
    ASSERT_FALSE(ZL_isError(headerResult));
    frame.resize(ZL_validResult(headerResult) + 2);
    gpu::ParsedFrames parsed;

    ZL_Report const result = gpu::parseHostFrame(bytes(frame), parsed);

    ASSERT_TRUE(ZL_isError(result));
    EXPECT_EQ(ZL_E_dy(ZL_RES_error(result)), nullptr);
}

TEST(GPUDecompressTest, ParseHostFrameSkipsTheCompressedChecksum)
{
    // The GPU decoder leaves the compressed checksum to a check on the
    // device bytes (T297312590), so parsing accepts a wrong checksum.
    std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(gpu::parseHostFrame(bytes(frame), parsed)));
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

    ZL_Report const result = gpu::parseHostFrame(bytes(frame), reparsed);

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

    const gpu::Result<std::vector<gpu::PreparedGPUChunk>> result =
            gpu::prepareChunksForPlanning(frames);

    ASSERT_TRUE(result.isError());
    EXPECT_EQ(ZL_errorCode(result.report()), ZL_ErrorCode_allocation);
}

} // namespace
} // namespace tests
} // namespace openzl
