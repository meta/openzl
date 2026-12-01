// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/float_deconstruct/tests/bf16_test_frames.h"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/decompress/gpu_decompress_cuda.h"
#include "contrib/gpu/src/decompress/tests/decompress_on_gpu.h"
#include "contrib/gpu/testkit/frame_factory.h"
#include "contrib/gpu/testkit/multichunk_frame.h"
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

    const ZL_Report result = ZL_CUDA_decompressFrames(
            dsts_d, &capacity, nullptr, &frame, 1, nullptr);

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
                dctx, frame, input.size(), code);

        ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
        EXPECT_EQ(decoded, input);
    }
    ZL_GPU_DCtx_free(dctx);
    ZL_GPU_Device_free(device);
}

} // namespace
} // namespace openzl::gpu
