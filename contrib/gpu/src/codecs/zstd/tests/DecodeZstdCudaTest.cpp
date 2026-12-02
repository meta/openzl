// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "contrib/gpu/src/codecs/zstd/decode_zstd_cuda.hpp"
#include "contrib/gpu/src/codecs/zstd/plan_zstd_output.hpp"
#include "contrib/gpu/src/codecs/zstd/tests/zstd_test_frames.h"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/device/cuda_device.hpp"
#include "contrib/gpu/testkit/launch_runs.h"
#include "openzl/common/errors_internal.h"
#include "openzl/common/wire_format.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

/// One zstd run whose input and output live in device memory.
struct DeviceZstdRun {
    DeviceZstdRun(const std::string& values, unsigned level)
            : stream_h(test::encodeZstdStream(values, static_cast<int>(level))),
              expected(values),
              src_d(deviceAlloc<uint8_t>(stream_h.size())),
              dst_d(deviceAlloc<uint8_t>(values.size()))
    {
        ZL_CUDA_CHECK(cudaMemcpy(
                src_d.get(),
                stream_h.data(),
                stream_h.size(),
                cudaMemcpyHostToDevice));
        inputInfo = {
            .shape            = { .type     = ZL_Type_serial,
                                  .numElts  = stream_h.size(),
                                  .eltWidth = 1 },
            .availableStorage = { .dataBytes = stream_h.size() },
            .planningPrefix_h = { reinterpret_cast<const std::byte*>(
                                          stream_h.data()),
                                  std::min(
                                          stream_h.size(),
                                          zstdPlanningBytes()) },
        };
        outputInfo = {
            .shape       = { .type     = ZL_Type_serial,
                             .numElts  = values.size(),
                             .eltWidth = 1 },
            .storageSize = { .dataBytes = values.size() },
        };
        input  = { .data_d = src_d.get() };
        output = { .data_d = dst_d.get() };
        run    = {
               .info    = { .transform          = { trt_standard,
                                                    ZL_StandardTransformID_zstd },
                            .frameFormatVersion = ZL_MAX_FORMAT_VERSION,
                            .inputs             = { &inputInfo, 1 },
                            .outputs            = { &outputInfo, 1 } },
               .inputs  = { &input, 1 },
               .outputs = { &output, 1 },
        };
    }

    std::string decoded() const
    {
        std::string bytes(expected.size(), '\0');
        ZL_CUDA_CHECK(cudaMemcpy(
                bytes.data(),
                output.data_d,
                bytes.size(),
                cudaMemcpyDeviceToHost));
        return bytes;
    }

    std::vector<uint8_t> stream_h;
    std::string expected;
    DevicePtr<uint8_t> src_d;
    DevicePtr<uint8_t> dst_d;
    InputStreamInfo inputInfo{};
    OutputStreamInfo outputInfo{};
    BoundInputStream input{};
    BoundOutputStream output{};
    BoundCodecRun run{};
};

/**
 * Decodes @p runs as one batch with @p kernel on the default stream of the
 * current device, and waits.
 */
ZL_Report decodeBatch(
        const DecodeKernel& kernel,
        poly::span<const BoundCodecRun> runs)
{
    const std::unique_ptr<Device> device = makeCurrentCudaDevice();
    ZL_Report const result =
            testkit::launchRuns(device->defaultStream(), kernel, runs);
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    return result;
}

/// Decodes an uneven batch of real frames with @p kernel and checks every byte.
void expectDecodesUnevenBatch(const DecodeKernel& kernel)
{
    std::vector<std::unique_ptr<DeviceZstdRun>> runs;
    const size_t sizes[]    = { 300000, 1, 70000, 1234567 };
    const unsigned levels[] = { 3, 1, 19, 5 };
    std::vector<BoundCodecRun> batch;
    for (size_t i = 0; i < std::size(sizes); ++i) {
        runs.push_back(
                std::make_unique<DeviceZstdRun>(
                        test::makeCompressibleBytes(
                                sizes[i], static_cast<unsigned>(i)),
                        levels[i]));
        ASSERT_TRUE(kernel.accepts(runs.back()->run.info)) << "run " << i;
        batch.push_back(runs.back()->run);
    }

    ZL_Report const result = decodeBatch(kernel, batch);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    for (size_t i = 0; i < runs.size(); ++i) {
        EXPECT_EQ(runs[i]->decoded(), runs[i]->expected) << "run " << i;
    }
}

TEST(DecodeZstdCudaTest, CudaComesFirstAndDecodesAnUnevenBatch)
{
    // This fails if the CUDA decoder is not preferred, or a frame of the
    // batch decodes to the wrong bytes.
    ASSERT_FALSE(zstdCudaKernels().empty());
    EXPECT_EQ(std::string{ zstdCudaKernels().front().name }, "zstd.cuda");
    expectDecodesUnevenBatch(zstdCudaKernels().front());
}

} // namespace
} // namespace openzl::gpu
