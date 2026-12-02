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

#include "contrib/gpu/src/codecs/float_deconstruct/tests/float_deconstruct_test_frames.h"
#include "contrib/gpu/src/codecs/zstd/tests/zstd_test_frames.h"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/decompress/gpu_decompress_cuda.h"
#include "contrib/gpu/src/decompress/tests/decompress_on_gpu.h"
#include "contrib/gpu/testkit/frame_factory.h"
#include "contrib/gpu/testkit/multichunk_frame.h"
#include "openzl/cpp/codecs/Zstd.hpp"
#include "openzl/openzl.hpp"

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

TEST(GpuDecompressEndToEndTest, DecodesF32FloatDeconstructInTwoChunks)
{
    // The f32 kernel decodes both chunks in one batch. This fails if the f32
    // runs do not reach the f32 kernel, or decode to wrong bytes.
    const std::vector<uint32_t> values = test::makeF32Values(150000, 13);
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID f32 = compressor.buildStaticGraph(
            nodes::Float32Deconstruct::node,
            { graphs::Store{}(), graphs::Store{}() });
    const GraphID graph     = nodes::ConvertSerialToNumLE32{}(compressor, f32);
    const std::string frame = testkit::makeMultiChunkFrame(
            compressor,
            {
                    testkit::ChunkSpec{ 50000 * sizeof(uint32_t), graph },
                    testkit::ChunkSpec{ 100000 * sizeof(uint32_t), graph },
            },
            Input::refSerial(values.data(), values.size() * sizeof(uint32_t)));
    ZL_ErrorCode code = ZL_ErrorCode_no_error;

    const std::string decoded = testkit::decompressOnGpu(
            frame, values.size() * sizeof(uint32_t), code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_EQ(decoded, bytesOf(values));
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

TEST(GpuDecompressEndToEndTest, DecodesAZstdFrame)
{
    // This fails if the zstd output size is not planned from the staged frame
    // header, or the frame does not reach the decoder intact.
    const std::string values = test::makeCompressibleBytes(1 << 20, 21);
    ZL_ErrorCode code        = ZL_ErrorCode_no_error;

    const std::string decoded = testkit::decompressOnGpu(
            test::makeZstdFrame(values), values.size(), code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_EQ(decoded, values);
}

TEST(GpuDecompressEndToEndTest, DecodesZstdChunksInOneBatch)
{
    // Each chunk has its own zstd frame. This fails if a chunk's output lands
    // anywhere but after the previous chunk's output.
    const std::string values = test::makeCompressibleBytes(600000, 22);
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID zstd      = graphs::Zstd{ 3 }(compressor);
    const std::string frame = testkit::makeMultiChunkFrame(
            compressor,
            {
                    testkit::ChunkSpec{ 200000, zstd },
                    testkit::ChunkSpec{ 400000, zstd },
            },
            Input::refSerial(values.data(), values.size()));
    ZL_ErrorCode code = ZL_ErrorCode_no_error;

    const std::string decoded =
            testkit::decompressOnGpu(frame, values.size(), code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_EQ(decoded, values);
}

TEST(GpuDecompressEndToEndTest, DecodesBf16FloatDeconstructBehindZstd)
{
    // zstd decodes both float_deconstruct streams into the workspace, then
    // float_deconstruct reads them. This fails if a wave reads its inputs
    // before the previous wave writes them.
    const std::vector<uint16_t> values = test::makeBf16Values(300001, 23);
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID zstd  = graphs::Zstd{ 3 }(compressor);
    const GraphID graph = nodes::ConvertSerialToNumLE16{}(
            compressor,
            compressor.buildStaticGraph(
                    nodes::BFloat16Deconstruct::node, { zstd, zstd }));
    const std::string frame = testkit::makeFrameWithGraph(
            compressor,
            graph,
            Input::refSerial(values.data(), values.size() * sizeof(uint16_t)));
    ZL_ErrorCode code = ZL_ErrorCode_no_error;

    const std::string decoded = testkit::decompressOnGpu(
            frame, values.size() * sizeof(uint16_t), code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_EQ(decoded, bytesOf(values));
}

TEST(GpuDecompressEndToEndTest, ReportsACodecWithoutAGpuKernel)
{
    // The planner sizes fp16 float_deconstruct, but no CUDA kernel decodes it.
    // This fails if the decode starts anyway or reports success.
    const std::vector<uint16_t> values = test::makeBf16Values(20000, 12);
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID fp16 = compressor.buildStaticGraph(
            nodes::Float16Deconstruct::node,
            { graphs::Store{}(), graphs::Store{}() });
    // A serial output keeps the missing kernel as the only reason to fail.
    const std::string frame = testkit::makeFrameWithGraph(
            compressor,
            nodes::ConvertSerialToNumLE16{}(compressor, fp16),
            Input::refSerial(values.data(), values.size() * sizeof(uint16_t)));
    ZL_ErrorCode code = ZL_ErrorCode_no_error;

    (void)testkit::decompressOnGpu(
            frame, values.size() * sizeof(uint16_t), code);

    EXPECT_EQ(code, ZL_ErrorCode_temporaryLibraryLimitation);
}

TEST(GpuDecompressEndToEndTest, DecodesHostFramesLikeDeviceFrames)
{
    // Planning reads the frame, chunk, and transform headers from the host
    // frame, and zstd's planning bytes. This fails if a staged read takes the
    // wrong offset of the host frame.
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
    const std::string bytes = test::makeCompressibleBytes(600000, 23);
    const GraphID zstd      = graphs::Zstd{ 3 }(compressor);
    const std::vector<std::string> frames{
        testkit::makeMultiChunkFrame(
                compressor,
                {
                        testkit::ChunkSpec{ 100000 * sizeof(uint16_t), bf16 },
                        testkit::ChunkSpec{ 200000 * sizeof(uint16_t), bf16 },
                },
                input),
        testkit::makeFrameWithGraph(compressor, graphs::Store{}(), input),
        testkit::makeMultiChunkFrame(
                compressor,
                {
                        testkit::ChunkSpec{ 200000, zstd },
                        testkit::ChunkSpec{ 400000, zstd },
                },
                Input::refSerial(bytes.data(), bytes.size())),
    };
    const size_t valuesSize = values.size() * sizeof(uint16_t);
    const size_t sizes[]    = { valuesSize, valuesSize, bytes.size() };
    for (size_t i = 0; i < frames.size(); ++i) {
        ZL_ErrorCode deviceCode = ZL_ErrorCode_no_error;
        ZL_ErrorCode hostCode   = ZL_ErrorCode_no_error;

        const std::string fromDevice =
                testkit::decompressOnGpu(frames[i], sizes[i], deviceCode);
        const std::string fromHost = testkit::decompressHostFrameOnGpu(
                frames[i], sizes[i], hostCode);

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
    const CudaStream stream;

    const ZL_Report result = ZL_CUDA_decompress(
            dsts_d, &capacity, nullptr, &frame, 1, stream.get());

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
    // The context keeps device memory in the order of this stream until it is
    // freed.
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

TEST(GpuDecompressEndToEndTest, OneCallAcceptsTheNullStream)
{
    // ZL_CUDA_decompress frees its device memory before it returns, so it
    // never compares a stream handle with a later call's. This fails if it
    // rejects the NULL stream that its header allows.
    const std::string input(3000, 'a');
    const std::string frame = storedFrameOf(input);
    const ZL_GPU_Frame source{ .src_d   = nullptr,
                               .src_h   = frame.data(),
                               .srcSize = frame.size() };
    const DevicePtr<std::byte> dst_d = deviceAlloc<std::byte>(input.size());
    void* const dsts_d[]             = { dst_d.get() };
    const size_t capacity            = input.size();

    const ZL_Report result =
            ZL_CUDA_decompress(dsts_d, &capacity, nullptr, &source, 1, nullptr);
    ZL_CUDA_CHECK(cudaDeviceSynchronize());

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    std::string decoded(input.size(), '\0');
    ZL_CUDA_CHECK(cudaMemcpy(
            decoded.data(),
            dst_d.get(),
            decoded.size(),
            cudaMemcpyDeviceToHost));
    EXPECT_EQ(decoded, input);
}

TEST(GpuDecompressEndToEndTest, DCtxRejectsTheNullStream)
{
    // A context keeps its device memory for the next call with the same
    // stream handle, and NULL names a different stream on each GPU or thread.
    // This fails if ZL_GPU_DCtx_decompress accepts NULL.
    const std::string input(3000, 'a');
    const std::string frame = storedFrameOf(input);
    const ZL_GPU_Frame source{ .src_d   = nullptr,
                               .src_h   = frame.data(),
                               .srcSize = frame.size() };
    const DevicePtr<std::byte> dst_d = deviceAlloc<std::byte>(input.size());
    void* const dsts_d[]             = { dst_d.get() };
    const size_t capacity            = input.size();
    ZL_GPU_Device* const device      = ZL_GPU_Device_createCuda();
    ASSERT_NE(device, nullptr);
    ZL_GPU_DCtx* const dctx = ZL_GPU_DCtx_create();
    ASSERT_NE(dctx, nullptr);
    ZL_GPU_DCtx_refDevice(dctx, device);

    const ZL_Report result = ZL_GPU_DCtx_decompress(
            dctx, dsts_d, &capacity, nullptr, &source, 1, nullptr);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
    ZL_GPU_DCtx_free(dctx);
    ZL_GPU_Device_free(device);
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

TEST(GpuDecompressEndToEndTest, DCtxKeepsItsBlockAcrossCallsAndStreams)
{
    // Host frames upload into the context's block, so every call uses it. The
    // first three calls go back to back on one stream without a wait, and the
    // third needs a larger block. The fourth call runs on a second stream, and
    // the context is freed before the streams finish. This fails if a call
    // overwrites a block that an earlier decode still reads, or if the block
    // is freed before the work that uses it.
    const std::vector<std::string> inputs{ patternBytes(3000, 1),
                                           patternBytes(3000, 2),
                                           patternBytes(70000, 3),
                                           patternBytes(5000, 4) };
    std::vector<std::string> frames;
    std::vector<DevicePtr<std::byte>> outputs;
    for (const std::string& input : inputs) {
        frames.push_back(storedFrameOf(input));
        outputs.push_back(deviceAlloc<std::byte>(input.size()));
    }
    const CudaStream first;
    const CudaStream second;
    ZL_GPU_Device* const device = ZL_GPU_Device_createCuda();
    ASSERT_NE(device, nullptr);
    ZL_GPU_DCtx* const dctx = ZL_GPU_DCtx_create();
    ASSERT_NE(dctx, nullptr);
    ZL_GPU_DCtx_refDevice(dctx, device);

    for (size_t i = 0; i < inputs.size(); ++i) {
        const ZL_GPU_Frame source{ .src_d   = nullptr,
                                   .src_h   = frames[i].data(),
                                   .srcSize = frames[i].size() };
        void* const dsts_d[]   = { outputs[i].get() };
        const size_t capacity  = inputs[i].size();
        const ZL_Report result = ZL_GPU_DCtx_decompress(
                dctx,
                dsts_d,
                &capacity,
                nullptr,
                &source,
                1,
                i < 3 ? first.get() : second.get());
        ASSERT_FALSE(ZL_isError(result))
                << i << ": " << ZL_ErrorCode_toString(ZL_errorCode(result));
    }
    ZL_GPU_DCtx_free(dctx);
    ZL_CUDA_CHECK(cudaDeviceSynchronize());

    for (size_t i = 0; i < inputs.size(); ++i) {
        std::string decoded(inputs[i].size(), '\0');
        ZL_CUDA_CHECK(cudaMemcpy(
                decoded.data(),
                outputs[i].get(),
                decoded.size(),
                cudaMemcpyDeviceToHost));
        EXPECT_EQ(decoded, inputs[i]) << i;
    }
    ZL_GPU_Device_free(device);
}

/// Frames of four kinds, with different codecs and output sizes, and the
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
    // zstd in two chunks, which needs planning bytes.
    const std::string bytes = test::makeCompressibleBytes(600000, 23);
    const GraphID zstd      = graphs::Zstd{ 3 }(compressor);
    mixed.frames.push_back(
            testkit::makeMultiChunkFrame(
                    compressor,
                    {
                            testkit::ChunkSpec{ 200000, zstd },
                            testkit::ChunkSpec{ 400000, zstd },
                    },
                    Input::refSerial(bytes.data(), bytes.size())));
    mixed.expected.push_back(bytes);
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
    // batches run as one kernel call. This fails if a merged batch decodes a
    // run of one task with the addresses of another task.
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

TEST(GpuDecompressEndToEndTest, FramesRejectNoFramesAndNullArrays)
{
    const DevicePtr<std::byte> buffer_d = deviceAlloc<std::byte>(16);
    void* const dst_d                   = buffer_d.get();
    const size_t size                   = 16;
    const ZL_GPU_Frame frame{
        .src_d   = buffer_d.get(),
        .src_h   = nullptr,
        .srcSize = size,
    };
    const CudaStream stream;

    const ZL_Report noFrames =
            ZL_CUDA_decompress(&dst_d, &size, nullptr, &frame, 0, stream.get());
    const ZL_Report nullDsts = ZL_CUDA_decompress(
            nullptr, &size, nullptr, &frame, 1, stream.get());

    EXPECT_EQ(ZL_errorCode(noFrames), ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(ZL_errorCode(nullDsts), ZL_ErrorCode_parameter_invalid);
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
