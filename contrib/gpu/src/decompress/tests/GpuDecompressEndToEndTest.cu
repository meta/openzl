// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <cuda_runtime.h>
#include <unistd.h>

#include "contrib/gpu/src/codecs/float_deconstruct/tests/bf16_test_frames.h"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/decompress/gpu_decompress_cuda.h"
#include "contrib/gpu/src/decompress/tests/decompress_on_gpu.h"
#include "contrib/gpu/testkit/frame_factory.h"
#include "contrib/gpu/testkit/multichunk_frame.h"
#include "openzl/openzl.hpp"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

template <typename T>
std::string bytesOf(const std::vector<T>& values)
{
    return { reinterpret_cast<const char*>(values.data()),
             values.size() * sizeof(T) };
}

TEST(GpuDecompressEndToEndTest, DecodesBf16FloatDeconstructInTwoChunks)
{
    // Both chunks decode in one batch. This fails if a codec run reads the
    // wrong frame bytes or writes outside its chunk's part of the output.
    const std::vector<uint16_t> values = test::makeBf16Values(150000, 11);
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID bf16 = compressor.buildStaticGraph(
            nodes::BFloat16Deconstruct::node,
            { graphs::Store{}(), graphs::Store{}() });
    // GPU decoding supports only a serial output, so the frame converts serial
    // bytes to 16-bit numbers first.
    const GraphID graph     = nodes::ConvertSerialToNumLE16{}(compressor, bf16);
    const std::string frame = testkit::makeMultiChunkFrame(
            compressor,
            {
                    testkit::ChunkSpec{ 50000 * sizeof(uint16_t), graph },
                    testkit::ChunkSpec{ 100000 * sizeof(uint16_t), graph },
            },
            Input::refSerial(values.data(), values.size() * sizeof(uint16_t)));
    ZL_ErrorCode code = ZL_ErrorCode_no_error;

    const std::string decoded = testkit::decompressOnGpu(
            frame, values.size() * sizeof(uint16_t), code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_EQ(decoded, bytesOf(values));
}

TEST(GpuDecompressEndToEndTest, RejectsANumericOutput)
{
    // The output buffer has no type, so GPU decoding does not support a typed
    // output yet. This fails if either entry point decodes the frame, or if
    // the error is not the library limitation that tells the caller to decode
    // on the CPU.
    std::vector<uint32_t> values(20000);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<uint32_t>(i * 3);
    }
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const std::string frame = testkit::makeFrameWithGraph(
            compressor,
            graphs::Store{}(),
            Input::refNumeric<uint32_t>(values.data(), values.size()));
    const size_t size       = values.size() * sizeof(uint32_t);
    ZL_ErrorCode deviceCode = ZL_ErrorCode_no_error;
    ZL_ErrorCode hostCode   = ZL_ErrorCode_no_error;

    (void)testkit::decompressOnGpu(frame, size, deviceCode);
    (void)testkit::decompressHostFrameOnGpu(frame, size, hostCode);

    EXPECT_EQ(deviceCode, ZL_ErrorCode_temporaryLibraryLimitation)
            << ZL_ErrorCode_toString(deviceCode);
    EXPECT_EQ(hostCode, ZL_ErrorCode_temporaryLibraryLimitation)
            << ZL_ErrorCode_toString(hostCode);
}

TEST(GpuDecompressEndToEndTest, CopiesAStoredFrame)
{
    // No codec runs. This fails if the terminal copy of a stored output does
    // not reach the caller's buffer.
    std::string values(70000, '\0');
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<char>(i * 7);
    }
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const std::string frame = testkit::makeFrameWithGraph(
            compressor,
            graphs::Store{}(),
            Input::refSerial(values.data(), values.size()));
    ZL_ErrorCode code = ZL_ErrorCode_no_error;

    const std::string decoded =
            testkit::decompressOnGpu(frame, values.size(), code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_EQ(decoded, values);
}

TEST(GpuDecompressEndToEndTest, ReportsACodecWithoutAGpuKernel)
{
    // The planner sizes float32 float_deconstruct, but no CUDA kernel decodes
    // it. This fails if the decode starts anyway or reports success.
    std::vector<float> values(20000);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(i) * 0.5F;
    }
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const std::string frame = testkit::makeFrameNodeToStore(
            compressor,
            nodes::Float32Deconstruct::node,
            Input::refNumeric<float>(values.data(), values.size()));
    ZL_ErrorCode code = ZL_ErrorCode_no_error;

    (void)testkit::decompressOnGpu(frame, values.size() * sizeof(float), code);

    EXPECT_EQ(code, ZL_ErrorCode_temporaryLibraryLimitation);
}

TEST(GpuDecompressEndToEndTest, DecodesHostFramesLikeDeviceFrames)
{
    // Planning reads the frame, chunk, and transform headers from the host
    // frame. This fails if a staged read takes the wrong offset of the host
    // frame.
    const std::vector<uint16_t> values = test::makeBf16Values(300000, 23);
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID bf16 = nodes::ConvertSerialToNumLE16{}(
            compressor,
            compressor.buildStaticGraph(
                    nodes::BFloat16Deconstruct::node,
                    { graphs::Store{}(), graphs::Store{}() }));
    const Input input =
            Input::refSerial(values.data(), values.size() * sizeof(uint16_t));
    const std::vector<std::string> frames{
        testkit::makeMultiChunkFrame(
                compressor,
                {
                        testkit::ChunkSpec{ 100000 * sizeof(uint16_t), bf16 },
                        testkit::ChunkSpec{ 200000 * sizeof(uint16_t), bf16 },
                },
                input),
        testkit::makeFrameWithGraph(compressor, graphs::Store{}(), input),
    };
    const size_t size = values.size() * sizeof(uint16_t);
    for (size_t i = 0; i < frames.size(); ++i) {
        ZL_ErrorCode deviceCode = ZL_ErrorCode_no_error;
        ZL_ErrorCode hostCode   = ZL_ErrorCode_no_error;

        const std::string fromDevice =
                testkit::decompressOnGpu(frames[i], size, deviceCode);
        const std::string fromHost =
                testkit::decompressHostFrameOnGpu(frames[i], size, hostCode);

        ASSERT_EQ(hostCode, ZL_ErrorCode_no_error)
                << "frame " << i << ": " << ZL_ErrorCode_toString(hostCode);
        ASSERT_EQ(deviceCode, ZL_ErrorCode_no_error) << "frame " << i;
        EXPECT_EQ(fromHost, fromDevice) << "frame " << i;
    }
}

TEST(GpuDecompressEndToEndTest, FramesRejectAFrameWithoutACopy)
{
    const DevicePtr<std::byte> dst_d = deviceAlloc<std::byte>(16);
    void* const dsts_d[]             = { dst_d.get() };
    const size_t capacity            = 16;
    const ZL_GPU_Frame frame{ .src_d   = nullptr,
                              .src_h   = nullptr,
                              .srcSize = 16 };
    const DevicePtr<uint64_t> failure_d = deviceAlloc<uint64_t>(1);
    uint32_t status                     = 0;
    const CudaStream stream;

    const ZL_Report result = ZL_CUDA_decompress(
            dsts_d,
            &capacity,
            nullptr,
            &status,
            failure_d.get(),
            &frame,
            1,
            stream.get());

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
}

TEST(GpuDecompressEndToEndTest, DecodesTwoFramesWithOneDCtx)
{
    // One context decodes two frames on a device from
    // ZL_GPU_Device_createCuda. This fails if the first decode leaves state in
    // the context that breaks the second.
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const auto pattern = [](size_t size, size_t multiplier) {
        std::string bytes(size, '\0');
        for (size_t i = 0; i < size; ++i) {
            bytes[i] = static_cast<char>(i * multiplier);
        }
        return bytes;
    };
    const std::vector<std::string> inputs{ pattern(70000, 7),
                                           pattern(30000, 5) };
    const CudaStream stream;
    ZL_GPU_Device* const device = ZL_GPU_Device_createCuda();
    ASSERT_NE(device, nullptr);
    ZL_GPU_DCtx* const dctx = ZL_GPU_DCtx_create();
    ASSERT_NE(dctx, nullptr);
    ZL_GPU_DCtx_refDevice(dctx, device);

    for (const std::string& input : inputs) {
        const std::string frame = testkit::makeFrameWithGraph(
                compressor,
                graphs::Store{}(),
                Input::refSerial(input.data(), input.size()));
        ZL_ErrorCode code = ZL_ErrorCode_no_error;

        const std::string decoded = testkit::decompressOnGpuWithDCtx(
                dctx, stream.get(), frame, input.size(), code);

        ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
        EXPECT_EQ(decoded, input);
    }
    ZL_GPU_DCtx_free(dctx);
    ZL_GPU_Device_free(device);
}

/// A stored frame of @p input, as host bytes.
std::string storedFrameOf(const std::string& input)
{
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    return testkit::makeFrameWithGraph(
            compressor,
            graphs::Store{}(),
            Input::refSerial(input.data(), input.size()));
}

/// The @p size bytes at @p src_d, copied to the host after the device is idle.
std::string deviceBytes(const void* src_d, size_t size)
{
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    std::string bytes(size, '\0');
    ZL_CUDA_CHECK(
            cudaMemcpy(bytes.data(), src_d, size, cudaMemcpyDeviceToHost));
    return bytes;
}

/// @p size bytes in a pattern that varies with @p seed and the byte offset.
std::string patternBytes(size_t size, size_t seed)
{
    std::string bytes(size, '\0');
    for (size_t i = 0; i < size; ++i) {
        bytes[i] = static_cast<char>((i * 7 + seed) % 251);
    }
    return bytes;
}

TEST(GpuDecompressEndToEndTest, DecodeLeavesTheFailureWordAsTheCallerSetIt)
{
    // The bf16 frame runs a decode kernel. Only a kernel that finds bad data
    // sets the word, and the decoder never clears it, so several calls can
    // share one word. This fails if a decode of good data sets the word, or if
    // the decoder clears a word that holds an earlier failure.
    const std::vector<uint16_t> values = test::makeBf16Values(5000, 3);
    const std::string input            = bytesOf(values);
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID bf16 = compressor.buildStaticGraph(
            nodes::BFloat16Deconstruct::node,
            { graphs::Store{}(), graphs::Store{}() });
    const std::string frame = testkit::makeFrameWithGraph(
            compressor,
            nodes::ConvertSerialToNumLE16{}(compressor, bf16),
            Input::refSerial(input.data(), input.size()));
    const ZL_GPU_Frame source{ .src_d   = nullptr,
                               .src_h   = frame.data(),
                               .srcSize = frame.size() };
    const DevicePtr<std::byte> dst_d    = deviceAlloc<std::byte>(input.size());
    void* const dsts_d[]                = { dst_d.get() };
    const size_t capacity               = input.size();
    const DevicePtr<uint64_t> failure_d = deviceAlloc<uint64_t>(1);
    const CudaStream stream;
    const uint64_t earlierFailure =
            (uint64_t{ ZL_ErrorCode_corruption } << 32) | 5;

    for (const uint64_t before : { uint64_t{ 0 }, earlierFailure }) {
        ZL_CUDA_CHECK(
                cudaMemsetAsync(dst_d.get(), 0, input.size(), stream.get()));
        ZL_CUDA_CHECK(cudaMemcpyAsync(
                failure_d.get(),
                &before,
                sizeof(before),
                cudaMemcpyHostToDevice,
                stream.get()));
        uint32_t status        = 0;
        const ZL_Report result = ZL_CUDA_decompress(
                dsts_d,
                &capacity,
                nullptr,
                &status,
                failure_d.get(),
                &source,
                1,
                stream.get());
        ASSERT_FALSE(ZL_isError(result))
                << ZL_ErrorCode_toString(ZL_errorCode(result));
        uint64_t after = 0;
        ZL_CUDA_CHECK(cudaMemcpyAsync(
                &after,
                failure_d.get(),
                sizeof(after),
                cudaMemcpyDeviceToHost,
                stream.get()));
        ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));

        EXPECT_EQ(after, before);
        EXPECT_EQ(deviceBytes(dst_d.get(), input.size()), input);
    }
}

TEST(GpuDecompressEndToEndTest, OneCallAcceptsTheNullStream)
{
    const std::string input = patternBytes(3000, 1);
    const std::string frame = storedFrameOf(input);
    const ZL_GPU_Frame source{ .src_d   = nullptr,
                               .src_h   = frame.data(),
                               .srcSize = frame.size() };
    const DevicePtr<std::byte> dst_d    = deviceAlloc<std::byte>(input.size());
    void* const dsts_d[]                = { dst_d.get() };
    const size_t capacity               = input.size();
    const DevicePtr<uint64_t> failure_d = deviceAlloc<uint64_t>(1);
    ZL_CUDA_CHECK(cudaMemset(failure_d.get(), 0, sizeof(uint64_t)));
    uint32_t status = 0;

    const ZL_Report result = ZL_CUDA_decompress(
            dsts_d,
            &capacity,
            nullptr,
            &status,
            failure_d.get(),
            &source,
            1,
            nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(deviceBytes(dst_d.get(), input.size()), input);
}

/**
 * Decodes the frame of @p frame_h, which has only a host copy, into @p dst_d,
 * which holds @p capacity bytes, with ZL_GPU_DCtx_decompress, the failure word
 * @p failure_d, @p stream, and a new context on a device from
 * ZL_GPU_Device_createCuda that references @p memory.
 */
ZL_Report decodeHostFrameWithDCtx(
        const std::string_view frame_h,
        void* dst_d,
        size_t capacity,
        uint64_t* failure_d,
        ZL_GPU_MemoryProvider* memory,
        cudaStream_t stream)
{
    const ZL_GPU_Frame source{ .src_d   = nullptr,
                               .src_h   = frame_h.data(),
                               .srcSize = frame_h.size() };
    const std::unique_ptr<ZL_GPU_Device, decltype(&ZL_GPU_Device_free)> device{
        ZL_GPU_Device_createCuda(), &ZL_GPU_Device_free
    };
    const std::unique_ptr<ZL_GPU_DCtx, decltype(&ZL_GPU_DCtx_free)> dctx{
        ZL_GPU_DCtx_create(), &ZL_GPU_DCtx_free
    };
    if (device == nullptr || dctx == nullptr) {
        ADD_FAILURE() << "Cannot create the device or the context";
        return ZL_returnError(ZL_ErrorCode_allocation);
    }
    ZL_GPU_DCtx_refDevice(dctx.get(), device.get());
    ZL_GPU_DCtx_refMemoryProvider(dctx.get(), memory);
    uint32_t status = 0;
    return ZL_GPU_DCtx_decompress(
            dctx.get(),
            &dst_d,
            &capacity,
            nullptr,
            &status,
            failure_d,
            &source,
            1,
            stream);
}

TEST(GpuDecompressEndToEndTest, PerCallProviderAcceptsTheNullStream)
{
    const std::string input             = patternBytes(3000, 2);
    const std::string frame             = storedFrameOf(input);
    const DevicePtr<std::byte> dst_d    = deviceAlloc<std::byte>(input.size());
    ZL_GPU_MemoryProvider* const memory = ZL_GPU_MemoryProvider_createPerCall();
    ASSERT_NE(memory, nullptr);
    ZL_CUDA_CHECK(cudaMemset(dst_d.get(), 0, input.size()));
    const DevicePtr<uint64_t> failure_d = deviceAlloc<uint64_t>(1);
    ZL_CUDA_CHECK(cudaMemset(failure_d.get(), 0, sizeof(uint64_t)));

    const ZL_Report result = decodeHostFrameWithDCtx(
            frame, dst_d.get(), input.size(), failure_d.get(), memory, nullptr);
    ZL_GPU_MemoryProvider_free(memory);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(deviceBytes(dst_d.get(), input.size()), input);
    uint64_t failure = 0;
    ZL_CUDA_CHECK(cudaMemcpy(
            &failure,
            failure_d.get(),
            sizeof(failure),
            cudaMemcpyDeviceToHost));
    EXPECT_EQ(failure, 0u);
}

/// Frames of three kinds, with different codecs and output sizes, and the
/// bytes that each one decodes to.
struct MixedFrames {
    std::vector<std::string> frames;
    std::vector<std::string> expected;
};

MixedFrames makeMixedFrames()
{
    MixedFrames mixed;
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    // bf16 float_deconstruct in two chunks, behind a conversion from serial.
    const std::vector<uint16_t> bf16 = test::makeBf16Values(150000, 11);
    const GraphID deconstruct        = nodes::ConvertSerialToNumLE16{}(
            compressor,
            compressor.buildStaticGraph(
                    nodes::BFloat16Deconstruct::node,
                    { graphs::Store{}(), graphs::Store{}() }));
    mixed.frames.push_back(
            testkit::makeMultiChunkFrame(
                    compressor,
                    {
                            testkit::ChunkSpec{ 50000 * sizeof(uint16_t),
                                                deconstruct },
                            testkit::ChunkSpec{ 100000 * sizeof(uint16_t),
                                                deconstruct },
                    },
                    Input::refSerial(
                            bf16.data(), bf16.size() * sizeof(uint16_t))));
    mixed.expected.emplace_back(
            reinterpret_cast<const char*>(bf16.data()),
            bf16.size() * sizeof(uint16_t));
    // Stored 32-bit values in two chunks, which the executor copies.
    std::vector<uint32_t> ints(60000);
    for (size_t i = 0; i < ints.size(); ++i) {
        ints[i] = static_cast<uint32_t>(i * 2654435761u);
    }
    const GraphID storedInts =
            nodes::ConvertSerialToNumLE32{}(compressor, graphs::Store{}());
    mixed.frames.push_back(
            testkit::makeMultiChunkFrame(
                    compressor,
                    {
                            testkit::ChunkSpec{ 20000 * sizeof(uint32_t),
                                                storedInts },
                            testkit::ChunkSpec{ 40000 * sizeof(uint32_t),
                                                storedInts },
                    },
                    Input::refSerial(
                            ints.data(), ints.size() * sizeof(uint32_t))));
    mixed.expected.emplace_back(
            reinterpret_cast<const char*>(ints.data()),
            ints.size() * sizeof(uint32_t));
    // Stored bytes, which the executor copies.
    const std::string stored = patternBytes(70000, 29);
    mixed.frames.push_back(
            testkit::makeFrameWithGraph(
                    compressor,
                    graphs::Store{}(),
                    Input::refSerial(stored.data(), stored.size())));
    mixed.expected.push_back(stored);
    return mixed;
}

std::vector<size_t> sizesOf(const std::vector<std::string>& values)
{
    std::vector<size_t> sizes;
    for (const std::string& value : values) {
        sizes.push_back(value.size());
    }
    return sizes;
}

TEST(GpuDecompressEndToEndTest, DecodesSeveralFramesInOneCall)
{
    // The frames share one plan and one decode. This fails if a frame decodes
    // into another frame's buffer, or if the chunks of two frames mix.
    const MixedFrames mixed = makeMixedFrames();
    ZL_ErrorCode code       = ZL_ErrorCode_no_error;

    const std::vector<std::string> decoded = testkit::decompressFramesOnGpu(
            mixed.frames, sizesOf(mixed.expected), code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_TRUE(decoded == mixed.expected);
}

TEST(GpuDecompressEndToEndTest, DecodesOneFrameManyTimesInOneCall)
{
    // Twelve copies of one frame make one batch of 24 float_deconstruct runs.
    const MixedFrames mixed = makeMixedFrames();
    const std::vector<std::string> frames(12, mixed.frames.front());
    const std::vector<std::string> expected(12, mixed.expected.front());
    ZL_ErrorCode code = ZL_ErrorCode_no_error;

    const std::vector<std::string> decoded =
            testkit::decompressFramesOnGpu(frames, sizesOf(expected), code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_TRUE(decoded == expected);
}

TEST(GpuDecompressEndToEndTest, DecodesThePlanningTasksOfOneCallInMergedBatches)
{
    // 150 one-chunk frames make three planning tasks, whose float_deconstruct
    // batches run as one kernel call. This fails if a task's slices read from
    // another frame or write to another frame's output.
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID graph = nodes::ConvertSerialToNumLE16{}(
            compressor,
            compressor.buildStaticGraph(
                    nodes::BFloat16Deconstruct::node,
                    { graphs::Store{}(), graphs::Store{}() }));
    std::vector<std::string> frames;
    std::vector<std::string> expected;
    for (size_t f = 0; f < 150; ++f) {
        expected.push_back(bytesOf(
                test::makeBf16Values(2000 + f, static_cast<unsigned>(f))));
        frames.push_back(
                testkit::makeFrameWithGraph(
                        compressor,
                        graph,
                        Input::refSerial(
                                expected.back().data(),
                                expected.back().size())));
    }
    ZL_ErrorCode code = ZL_ErrorCode_no_error;

    const std::vector<std::string> decoded =
            testkit::decompressFramesOnGpu(frames, sizesOf(expected), code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_TRUE(decoded == expected);
}

TEST(GpuDecompressEndToEndTest, FramesRejectAnOutputThatIsTooSmall)
{
    const MixedFrames mixed      = makeMixedFrames();
    std::vector<size_t> capacity = sizesOf(mixed.expected);
    capacity.back() -= 1;
    ZL_ErrorCode code = ZL_ErrorCode_no_error;

    testkit::decompressFramesOnGpu(mixed.frames, capacity, code);

    EXPECT_EQ(code, ZL_ErrorCode_dstCapacity_tooSmall);
}

TEST(GpuDecompressEndToEndTest, FramesReportACorruptFrame)
{
    // The last frame loses its last byte, the end of its chunk list.
    MixedFrames mixed = makeMixedFrames();
    mixed.frames.back().pop_back();
    ZL_ErrorCode code = ZL_ErrorCode_no_error;

    testkit::decompressFramesOnGpu(mixed.frames, sizesOf(mixed.expected), code);

    EXPECT_NE(code, ZL_ErrorCode_no_error);
}

/// A stored frame of @p input at format version 20, which GPU decoding
/// rejects.
std::string legacyFrameOf(const std::string& input)
{
    Compressor compressor;
    return testkit::makeFrameWithGraph(
            compressor,
            graphs::Store{}(),
            Input::refSerial(input.data(), input.size()),
            ZL_CHUNK_VERSION_MIN - 1);
}

TEST(GpuDecompressEndToEndTest, RejectsFramesAndDecodesTheOthers)
{
    // Three frames fail: one with a format version below 21, one that loses
    // the end of its chunk list, and one with a codec that has no GPU kernel,
    // which fails in the planning task of the other frames. The call must
    // reject only those three, decode the other frames byte for byte, and
    // never write the buffers of the rejected frames.
    struct Case {
        std::string frame;
        size_t capacity;
        uint32_t status;
        /// The decoded bytes, or empty for a rejected frame.
        std::string expected;
    };
    const MixedFrames mixed = makeMixedFrames();
    std::string truncated   = storedFrameOf(patternBytes(500, 3));
    truncated.pop_back();
    std::vector<float> floats(20000);
    for (size_t i = 0; i < floats.size(); ++i) {
        floats[i] = static_cast<float>(i) * 0.5F;
    }
    Compressor compressor;
    const std::string noKernel = testkit::makeFrameNodeToStore(
            compressor,
            nodes::Float32Deconstruct::node,
            Input::refNumeric<float>(floats.data(), floats.size()));
    const std::vector<Case> cases{
        { mixed.frames[0], mixed.expected[0].size(), 0, mixed.expected[0] },
        { legacyFrameOf(patternBytes(800, 5)),
          800,
          ZL_ErrorCode_formatVersion_unsupported,
          {} },
        { mixed.frames[1], mixed.expected[1].size(), 0, mixed.expected[1] },
        { truncated, 500, ZL_ErrorCode_srcSize_tooSmall, {} },
        { noKernel,
          floats.size() * sizeof(float),
          ZL_ErrorCode_temporaryLibraryLimitation,
          {} },
        { mixed.frames[2], mixed.expected[2].size(), 0, mixed.expected[2] },
    };
    const CudaStream stream;
    std::vector<ZL_GPU_Frame> sources;
    std::vector<size_t> capacities;
    std::vector<DevicePtr<std::byte>> dsts;
    std::vector<void*> dsts_d;
    for (const Case& c : cases) {
        sources.push_back(
                { .src_d   = nullptr,
                  .src_h   = c.frame.data(),
                  .srcSize = c.frame.size() });
        capacities.push_back(c.capacity);
        dsts.push_back(deviceAlloc<std::byte>(c.capacity));
        ZL_CUDA_CHECK(cudaMemsetAsync(
                dsts.back().get(), 0x5a, c.capacity, stream.get()));
        dsts_d.push_back(dsts.back().get());
    }
    std::vector<size_t> dstSizes(cases.size(), 7);
    std::vector<uint32_t> statuses(cases.size(), 9);
    const DevicePtr<uint64_t> failure_d = deviceAlloc<uint64_t>(1);
    ZL_CUDA_CHECK(cudaMemsetAsync(
            failure_d.get(), 0, sizeof(uint64_t), stream.get()));

    const ZL_Report result = ZL_CUDA_decompress(
            dsts_d.data(),
            capacities.data(),
            dstSizes.data(),
            statuses.data(),
            failure_d.get(),
            sources.data(),
            sources.size(),
            stream.get());

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(
            deviceBytes(failure_d.get(), sizeof(uint64_t)),
            std::string(sizeof(uint64_t), '\0'));
    for (size_t f = 0; f < cases.size(); ++f) {
        const Case& c = cases[f];
        EXPECT_EQ(statuses[f], c.status) << "frame " << f;
        EXPECT_EQ(dstSizes[f], c.expected.size()) << "frame " << f;
        EXPECT_EQ(
                deviceBytes(dsts_d[f], c.capacity),
                c.status == 0 ? c.expected : std::string(c.capacity, '\x5a'))
                << "frame " << f;
    }
}

TEST(GpuDecompressEndToEndTest, FramesRejectNoFramesAndNullArrays)
{
    // Each call breaks one argument rule of ZL_CUDA_decompress, so it must
    // fail. This fails if the call accepts no frames, null buffers, or null
    // capacities.
    const DevicePtr<std::byte> buffer_d = deviceAlloc<std::byte>(16);
    void* const dst_d                   = buffer_d.get();
    const size_t size                   = 16;
    const ZL_GPU_Frame frame{
        .src_d   = buffer_d.get(),
        .src_h   = nullptr,
        .srcSize = size,
    };
    const DevicePtr<uint64_t> failure_d = deviceAlloc<uint64_t>(1);
    uint32_t status                     = 0;
    const CudaStream stream;

    const ZL_Report noFrames = ZL_CUDA_decompress(
            &dst_d,
            &size,
            nullptr,
            &status,
            failure_d.get(),
            &frame,
            0,
            stream.get());
    const ZL_Report nullDsts = ZL_CUDA_decompress(
            nullptr,
            &size,
            nullptr,
            &status,
            failure_d.get(),
            &frame,
            1,
            stream.get());
    const ZL_Report nullCapacities = ZL_CUDA_decompress(
            &dst_d,
            nullptr,
            nullptr,
            &status,
            failure_d.get(),
            &frame,
            1,
            stream.get());

    EXPECT_EQ(ZL_errorCode(noFrames), ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(ZL_errorCode(nullDsts), ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(ZL_errorCode(nullCapacities), ZL_ErrorCode_parameter_invalid);
}

TEST(GpuDecompressEndToEndTest, DecodesSeveralHostFramesInOneCall)
{
    // Each frame is in its own host string, so each one needs its own copy.
    const MixedFrames mixed = makeMixedFrames();
    const std::vector<std::string_view> frames(
            mixed.frames.begin(), mixed.frames.end());
    ZL_ErrorCode code = ZL_ErrorCode_no_error;

    const std::vector<std::string> decoded = testkit::decompressHostFramesOnGpu(
            frames, sizesOf(mixed.expected), code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_TRUE(decoded == mixed.expected);
}

TEST(GpuDecompressEndToEndTest, DecodesHostFramesThatShareOneBuffer)
{
    // The frames are back to back in one host buffer, so one copy moves them
    // all. This fails if a frame lands at the wrong device offset.
    const MixedFrames mixed = makeMixedFrames();
    std::string buffer;
    for (const std::string& frame : mixed.frames) {
        buffer += frame;
    }
    std::vector<std::string_view> frames;
    size_t offset = 0;
    for (const std::string& frame : mixed.frames) {
        frames.push_back(std::string_view(buffer).substr(offset, frame.size()));
        offset += frame.size();
    }
    ZL_ErrorCode code = ZL_ErrorCode_no_error;

    const std::vector<std::string> decoded = testkit::decompressHostFramesOnGpu(
            frames, sizesOf(mixed.expected), code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_TRUE(decoded == mixed.expected);
}

TEST(GpuDecompressEndToEndTest, DecodesHostFramesThatArePartlyPinned)
{
    // The first frame ends at a page boundary, and only its page is pinned.
    // CUDA rejects one copy of both frames, so each frame needs its own copy.
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const std::string bytes = patternBytes(1000, 31);
    const std::string frame = testkit::makeFrameWithGraph(
            compressor,
            graphs::Store{}(),
            Input::refSerial(bytes.data(), bytes.size()));
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    ASSERT_LT(frame.size(), page);
    const std::unique_ptr<char, decltype(&std::free)> buffer{
        static_cast<char*>(std::aligned_alloc(page, 2 * page)), &std::free
    };
    ASSERT_NE(buffer, nullptr);
    char* const first = buffer.get() + page - frame.size();
    std::memcpy(first, frame.data(), frame.size());
    std::memcpy(buffer.get() + page, frame.data(), frame.size());
    ZL_CUDA_CHECK(
            cudaHostRegister(buffer.get(), page, cudaHostRegisterDefault));
    // Unregisters the page before `buffer` frees it, also when a check throws.
    const auto unregister = [](char* page_h) {
        (void)cudaHostUnregister(page_h);
    };
    std::unique_ptr<char, decltype(unregister)> registered{ buffer.get(),
                                                            unregister };
    const DevicePtr<char> probe_d = deviceAlloc<char>(2 * frame.size());
    const cudaError_t merged      = cudaMemcpy(
            probe_d.get(), first, 2 * frame.size(), cudaMemcpyHostToDevice);
    (void)cudaGetLastError();
    ZL_ErrorCode code = ZL_ErrorCode_no_error;

    const std::vector<std::string> decoded = testkit::decompressHostFramesOnGpu(
            { std::string_view(first, frame.size()),
              std::string_view(buffer.get() + page, frame.size()) },
            { bytes.size(), bytes.size() },
            code);

    const cudaError_t lastError = cudaGetLastError();
    ZL_CUDA_CHECK(cudaHostUnregister(registered.release()));
    EXPECT_NE(merged, cudaSuccess);
    // The shared copy of both frames fails, and the per-frame copies succeed.
    // The decode must leave no CUDA error pending.
    EXPECT_EQ(lastError, cudaSuccess);
    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_EQ(decoded, (std::vector<std::string>{ bytes, bytes }));
}

} // namespace
} // namespace openzl::gpu
