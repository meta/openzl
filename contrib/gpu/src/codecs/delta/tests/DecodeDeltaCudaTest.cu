// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "contrib/gpu/src/codecs/delta/decode_delta_cuda.hpp"
#include "contrib/gpu/src/codecs/delta/tests/delta_test_frames.hpp"
#include "contrib/gpu/src/common/cuda_raii.cuh"

namespace openzl::gpu {
namespace {

constexpr PublicTransformInfo kDelta{ trt_standard,
                                      ZL_StandardTransformID_delta_int };
constexpr size_t kGuardBytes = 32;
constexpr uint8_t kCanary    = 0x55;

class DeviceRun {
   public:
    DeviceRun(
            const test::DeltaTestRun& encoded,
            size_t srcOffset,
            size_t dstOffset)
            : encoded_(encoded),
              srcOffset_(srcOffset),
              outputStart_(kGuardBytes + dstOffset),
              output_(deviceAlloc<uint8_t>(outputSize())),
              inputInfo_{ { ZL_Type_numeric,
                            encoded.encoded.size() / encoded.width,
                            encoded.width },
                          { encoded.encoded.size(), 0 } },
              outputInfo_{ { ZL_Type_numeric,
                             encoded.original.size() / encoded.width,
                             encoded.width },
                           { encoded.original.size(), 0 } }
    {
        if (!encoded.encoded.empty()) {
            // No tail padding and no initialized prefix. Sanitizers can
            // catch aligned loads that cross either end of this payload.
            input_ = deviceAlloc<uint8_t>(srcOffset + encoded.encoded.size());
            auto* src = input_.get() + srcOffset;
            ZL_CUDA_CHECK(cudaMemcpy(
                    src,
                    encoded.encoded.data(),
                    encoded.encoded.size(),
                    cudaMemcpyHostToDevice));
            boundInput_.data_d = src;
        }
        if (!encoded.original.empty()) {
            boundOutput_.data_d = output_.get() + outputStart_;
        }
    }

    BoundCodecRun bind() const
    {
        return {
            { kDelta,
              encoded_.version,
              encoded_.header,
              { &inputInfo_, 1 },
              { &outputInfo_, 1 } },
            { &boundInput_, 1 },
            { &boundOutput_, 1 },
        };
    }

    void resetOutput(cudaStream_t stream) const
    {
        ZL_CUDA_CHECK(
                cudaMemsetAsync(output_.get(), kCanary, outputSize(), stream));
    }

    void expectOriginal() const
    {
        SCOPED_TRACE(
                testing::Message()
                << "version=" << encoded_.version << " width=" << encoded_.width
                << " count=" << encoded_.original.size() / encoded_.width
                << " src offset=" << srcOffset_
                << " dst offset=" << outputStart_ - kGuardBytes);
        std::vector<uint8_t> actual(outputSize());
        ZL_CUDA_CHECK(cudaMemcpy(
                actual.data(),
                output_.get(),
                actual.size(),
                cudaMemcpyDeviceToHost));
        const auto decoded  = actual.cbegin() + outputStart_;
        const auto end      = decoded + encoded_.original.size();
        const auto isCanary = [](uint8_t byte) { return byte == kCanary; };
        EXPECT_TRUE(std::all_of(actual.cbegin(), decoded, isCanary))
                << "write before output";
        EXPECT_TRUE(std::all_of(end, actual.cend(), isCanary))
                << "write after output";
        const auto diff = std::mismatch(
                encoded_.original.cbegin(), encoded_.original.cend(), decoded);
        EXPECT_EQ(diff.first, encoded_.original.cend())
                << "first differing byte: "
                << diff.first - encoded_.original.cbegin();
    }

   private:
    size_t outputSize() const
    {
        return outputStart_ + encoded_.original.size() + kGuardBytes;
    }

    const test::DeltaTestRun& encoded_;
    size_t srcOffset_;
    size_t outputStart_;
    DevicePtr<uint8_t> input_;
    DevicePtr<uint8_t> output_;
    InputStreamInfo inputInfo_;
    OutputStreamInfo outputInfo_;
    BoundInputStream boundInput_;
    BoundOutputStream boundOutput_;
};

const DecodeKernel& deltaKernel()
{
    return deltaCudaKernels().front();
}

struct BoundBatch {
    explicit BoundBatch(poly::span<const DeviceRun> device)
    {
        for (const auto& run : device) {
            runs.push_back(run.bind());
            info.push_back(runs.back().info);
        }
    }

    std::vector<BoundCodecRun> runs;
    std::vector<CodecRunInfo> info;
};

void expectBatchRoundTrip(poly::span<const DeviceRun> device)
{
    const auto& kernel = deltaKernel();
    const BoundBatch batch(device);
    for (const auto& info : batch.info) {
        ASSERT_TRUE(kernel.accepts(info));
    }
    const CudaStream stream;
    ScratchSize scratch;
    const auto planned = kernel.scratchSize(batch.info, scratch);
    ASSERT_FALSE(ZL_isError(planned))
            << ZL_ErrorCode_toString(ZL_errorCode(planned));
    const auto memory = deviceAlloc<std::byte>(scratch.bytes);
    for (const auto& run : device) {
        run.resetOutput(stream.get());
    }
    const auto report = kernel.decode(
            batch.runs, memory.get(), scratch.bytes, stream.get());
    ASSERT_FALSE(ZL_isError(report))
            << ZL_ErrorCode_toString(ZL_errorCode(report));
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    for (const auto& run : device) {
        run.expectOriginal();
    }
}

TEST(DecodeDeltaCudaTest, RoundTripsCpuEncodedWidthsAndVersions)
{
    struct Shape {
        size_t count;
        size_t srcOffset;
        size_t dstOffset;
    };
    constexpr Shape kShapes[] = {
        { 0, 0, 0 },   { 1, 0, 1 },   { 2, 1, 0 },   { 128, 0, 0 },
        { 129, 1, 1 }, { 130, 1, 0 }, { 257, 0, 1 }, { 258, 0, 0 },
    };
    std::vector<test::DeltaTestRun> data;
    for (const auto version : test::kDeltaTestVersions) {
        for (const auto width : test::kDeltaTestWidths) {
            for (const auto shape : kShapes) {
                data.push_back({ .version = version, .width = width });
                ASSERT_NO_FATAL_FAILURE(
                        test::encodeDeltaTestRun(data.back(), shape.count));
            }
        }
    }
    std::vector<DeviceRun> device;
    device.reserve(data.size());
    for (size_t i = 0; i < data.size(); ++i) {
        const auto shape = kShapes[i % std::size(kShapes)];
        device.emplace_back(data[i], shape.srcOffset, shape.dstOffset);
    }
    expectBatchRoundTrip(device);
}

} // namespace
} // namespace openzl::gpu
