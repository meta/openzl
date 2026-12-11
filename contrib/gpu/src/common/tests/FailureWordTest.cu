// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_launch.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/common/failure_word.cuh"
#include "contrib/gpu/src/decompress/gpu_decompress.h"
#include "contrib/gpu/src/device/cuda_device.hpp"
#include "contrib/gpu/src/device/device.hpp"
#include "openzl/common/errors_internal.h"

namespace openzl::gpu {
namespace {

__global__ void
reportFailure(FailureOutputs failure, ZL_ErrorCode code, uint32_t frameIndex)
{
    reportDecodeFailure(failure, code, frameIndex);
}

/// Enqueues reports of @p code in frame @p frameIndex to @p failure.
void enqueueReport(
        FailureOutputs failure,
        ZL_ErrorCode code,
        uint32_t frameIndex,
        cudaStream_t stream,
        unsigned numThreads = 1)
{
    ZL_CUDA_CHECK(launchKernel(
            reportFailure,
            dim3(1),
            dim3(numThreads),
            0,
            stream,
            failure,
            code,
            frameIndex));
}

/// A failure word in device memory that holds 0 before any later work starts.
DevicePtr<uint64_t> clearedFailureWord()
{
    DevicePtr<uint64_t> failure_d = deviceAlloc<uint64_t>(1);
    ZL_CUDA_CHECK(cudaMemset(failure_d.get(), 0, sizeof(uint64_t)));
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    return failure_d;
}

/// The value of the failure word at @p failure_d, after the device is idle.
uint64_t failureWordOf(const DevicePtr<uint64_t>& failure_d)
{
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    uint64_t failure = 0;
    ZL_CUDA_CHECK(cudaMemcpy(
            &failure,
            failure_d.get(),
            sizeof(failure),
            cudaMemcpyDeviceToHost));
    return failure;
}

/// A frame status array of @p numFrames entries in device memory that hold 0
/// before any later work starts.
DevicePtr<uint32_t> clearedFrameStatuses(size_t numFrames)
{
    DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(numFrames);
    ZL_CUDA_CHECK(
            cudaMemset(statuses_d.get(), 0, numFrames * sizeof(uint32_t)));
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    return statuses_d;
}

/**
 * Reports @p code in frame @p frameIndex to the word at @p failure_d, with a
 * frame status array that the test does not read. Waits for the report, so
 * the array can be freed.
 */
void reportToWord(uint64_t* failure_d, ZL_ErrorCode code, uint32_t frameIndex)
{
    const DevicePtr<uint32_t> statuses_d = clearedFrameStatuses(frameIndex + 1);
    enqueueReport(
            FailureOutputs{ .word_d          = failure_d,
                            .frameStatuses_d = statuses_d.get() },
            code,
            frameIndex,
            0);
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
}

/// The @p numFrames entries at @p statuses_d, after the device is idle.
std::vector<uint32_t> frameStatusesOf(
        const DevicePtr<uint32_t>& statuses_d,
        size_t numFrames)
{
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint32_t> statuses(numFrames);
    ZL_CUDA_CHECK(cudaMemcpy(
            statuses.data(),
            statuses_d.get(),
            numFrames * sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
    return statuses;
}

TEST(FailureWordTest, PacksTheCodeAboveTheFrameIndex)
{
    // Callers decode the word that a kernel writes with the helpers of
    // gpu_decompress.h, which treat 0 as no failure. This fails if the kernel
    // and the helpers disagree on the layout, or if a report of code 0 leaves
    // the word at 0.
    const DevicePtr<uint64_t> corrupt_d = clearedFailureWord();
    const DevicePtr<uint64_t> noCode_d  = clearedFailureWord();

    reportToWord(corrupt_d.get(), ZL_ErrorCode_corruption, 0x0001ABCDu);
    reportToWord(noCode_d.get(), ZL_ErrorCode_no_error, 3);

    const uint64_t corrupt = failureWordOf(corrupt_d);
    const uint64_t noCode  = failureWordOf(noCode_d);
    EXPECT_FALSE(ZL_GPU_failureIsSet(0));
    EXPECT_TRUE(ZL_GPU_failureIsSet(corrupt));
    EXPECT_EQ(ZL_GPU_failureCode(corrupt), ZL_ErrorCode_corruption);
    EXPECT_EQ(ZL_GPU_failureFrameIndex(corrupt), 0x0001ABCDu);
    EXPECT_TRUE(ZL_GPU_failureIsSet(noCode));
    EXPECT_EQ(ZL_GPU_failureCode(noCode), ZL_ErrorCode_GENERIC);
    EXPECT_EQ(ZL_GPU_failureFrameIndex(noCode), 3u);
}

TEST(FailureWordTest, KeepsTheFirstReport)
{
    // A later failure can come from data that an earlier failure corrupted,
    // so only the first report names the cause. The later report is the
    // larger value, so a helper that keeps the largest report also fails.
    const DevicePtr<uint64_t> failure_d = clearedFailureWord();

    reportToWord(failure_d.get(), ZL_ErrorCode_GENERIC, 1);
    reportToWord(failure_d.get(), ZL_ErrorCode_corruption, 2);

    EXPECT_EQ(
            failureWordOf(failure_d),
            (uint64_t{ ZL_ErrorCode_GENERIC } << 32) | 1);
}

TEST(FailureWordTest, KeepsTheFirstReportOfEachFrame)
{
    // An earlier call set the shared word, two frames fail, and several
    // threads report each of them. This fails if a report replaces the word
    // of the earlier call, if a set word blocks the frame statuses, or if a
    // later report replaces the first status of a frame, also with a larger
    // code.
    constexpr size_t kNumFrames          = 6;
    const DevicePtr<uint64_t> failure_d  = clearedFailureWord();
    const DevicePtr<uint32_t> statuses_d = clearedFrameStatuses(kNumFrames);
    const FailureOutputs failure{ .word_d          = failure_d.get(),
                                  .frameStatuses_d = statuses_d.get() };
    reportToWord(failure_d.get(), ZL_ErrorCode_GENERIC, 9);

    enqueueReport(failure, ZL_ErrorCode_srcSize_tooSmall, 1, 0, 64);
    enqueueReport(failure, ZL_ErrorCode_GENERIC, 4, 0, 64);
    enqueueReport(failure, ZL_ErrorCode_corruption, 1, 0, 64);

    EXPECT_EQ(
            frameStatusesOf(statuses_d, kNumFrames),
            (std::vector<uint32_t>{ 0,
                                    ZL_ErrorCode_srcSize_tooSmall,
                                    0,
                                    0,
                                    ZL_ErrorCode_GENERIC,
                                    0 }));
    EXPECT_EQ(
            failureWordOf(failure_d),
            failureWordValue(ZL_ErrorCode_GENERIC, 9));
}

ZL_Report launchReportOfFrame4(
        const BatchChoices&,
        poly::span<const std::byte>,
        void*,
        size_t,
        FailureOutputs failure,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const cudaError_t launched = launchKernel(
            reportFailure,
            dim3(1),
            dim3(1),
            0,
            static_cast<cudaStream_t>(stream),
            failure,
            ZL_ErrorCode_corruption,
            uint32_t{ 4 });
    ZL_ERR_IF(
            launched != cudaSuccess,
            transform_executionFailure,
            "%s",
            cudaGetErrorString(launched));
    return ZL_returnSuccess();
}

TEST(FailureWordTest, CudaDeviceGivesTheKernelTheCallersFailureOutputs)
{
    // A kernel reaches the word and the frame status array only through the
    // launch of its batch. This fails if the CUDA device passes another word
    // or another array to the kernel.
    const DecodeKernel kernel{ .name   = "report.test",
                               .launch = launchReportOfFrame4 };
    const std::unique_ptr<Device> device = makeCurrentCudaDevice();
    ASSERT_NE(device, nullptr);
    const DevicePtr<uint64_t> failure_d  = clearedFailureWord();
    const DevicePtr<uint32_t> statuses_d = clearedFrameStatuses(5);
    const std::byte descriptor{};

    const ZL_Report result = device->defaultStream().launchBatch(
            kernel,
            BatchChoices{ .descriptorSize = 1 },
            poly::span<const std::byte>{ &descriptor, 1 },
            nullptr,
            0,
            FailureOutputs{ .word_d          = failure_d.get(),
                            .frameStatuses_d = statuses_d.get() });

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(
            failureWordOf(failure_d),
            (uint64_t{ ZL_ErrorCode_corruption } << 32) | 4);
    EXPECT_EQ(
            frameStatusesOf(statuses_d, 5),
            (std::vector<uint32_t>{ 0, 0, 0, 0, ZL_ErrorCode_corruption }));
}

} // namespace
} // namespace openzl::gpu
