// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/decompress/gpu_decompress.hpp"
#include "contrib/gpu/src/device/cuda_device.hpp"
#include "contrib/gpu/testkit/host_frame.h"
#include "contrib/gpu/testkit/multichunk_frame.h"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/openzl.hpp"

namespace openzl {
namespace tests {
namespace {

constexpr size_t kEltsPerChunk = 20000;

std::string makeTwoChunkFrame()
{
    std::vector<int32_t> values(2 * kEltsPerChunk);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<int32_t>(i % 8);
    }

    const Input input =
            Input::refNumeric<int32_t>(values.data(), values.size());
    Compressor compressor;
    const GraphID bitpack = graphs::Bitpack{}();
    return gpu::testkit::makeMultiChunkFrame(
            compressor,
            {
                    gpu::testkit::ChunkSpec{ kEltsPerChunk, bitpack },
                    gpu::testkit::ChunkSpec{ kEltsPerChunk, bitpack },
            },
            input);
}

poly::span<const std::byte> bytes(const std::string& frame)
{
    return {
        reinterpret_cast<const std::byte*>(frame.data()),
        frame.size(),
    };
}

TEST(GPUDecompressFullCopyTest, MatchesDirectHostEnumeration)
{
    // This test verifies that parseFrames copies a complete device frame to
    // host before parsing it; it fails if D2H staging changes chunk count,
    // sizes, frame associations, or chunk offsets, or drops the device copy.
    const std::string frame = makeTwoChunkFrame();
    gpu::DevicePtr<std::byte> deviceFrame_d =
            gpu::deviceAlloc<std::byte>(frame.size());
    ZL_CUDA_CHECK(cudaMemcpy(
            deviceFrame_d.get(),
            frame.data(),
            frame.size(),
            cudaMemcpyHostToDevice));

    const std::unique_ptr<gpu::Device> device = gpu::makeCurrentCudaDevice();
    ASSERT_NE(device, nullptr);
    gpu::ParsedFrames expected;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(
                    device->defaultStream(), bytes(frame), expected)));

    gpu::ParsedFrames actual;
    const ZL_GPU_Frame source{
        .src_d   = deviceFrame_d.get(),
        .src_h   = nullptr,
        .srcSize = frame.size(),
    };
    ASSERT_FALSE(ZL_isError(
            gpu::parseFrames(device->defaultStream(), { &source, 1 }, actual)));
    ASSERT_EQ(actual.frames.size(), 1);
    ASSERT_EQ(expected.frames.size(), 1);
    EXPECT_EQ(actual.frames[0].src_d, deviceFrame_d.get());
    EXPECT_EQ(
            actual.frames[0].frameHeaderSize,
            expected.frames[0].frameHeaderSize);
    EXPECT_EQ(actual.frames[0].frameSize, expected.frames[0].frameSize);
    ASSERT_EQ(actual.chunks.size(), expected.chunks.size());
    for (size_t i = 0; i < actual.chunks.size(); ++i) {
        EXPECT_EQ(actual.chunks[i].frameIdx, expected.chunks[i].frameIdx);
        EXPECT_EQ(actual.chunks[i].chunkOffset, expected.chunks[i].chunkOffset);
        EXPECT_EQ(actual.chunks[i].chunkSize, expected.chunks[i].chunkSize);
        EXPECT_EQ(
                actual.chunks[i].chunkHeaderSize,
                expected.chunks[i].chunkHeaderSize);
    }
    ASSERT_EQ(actual.frames[0].ranges_h.size(), 1);
    const poly::span<const std::byte> copy_h =
            actual.frames[0].ranges_h[0].bytes_h;
    EXPECT_EQ(
            std::vector<std::byte>(copy_h.begin(), copy_h.end()),
            std::vector<std::byte>(bytes(frame).begin(), bytes(frame).end()));
}

} // namespace
} // namespace tests
} // namespace openzl
