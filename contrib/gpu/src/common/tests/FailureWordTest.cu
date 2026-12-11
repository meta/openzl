// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>

#include <cuda_runtime.h>

#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_launch.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/common/failure_word.cuh"
#include "contrib/gpu/src/device/cuda_device.hpp"
#include "contrib/gpu/src/device/device.hpp"
#include "openzl/common/errors_internal.h"

namespace openzl::gpu {
namespace {

__global__ void
reportOnce(uint64_t* failure, ZL_ErrorCode code, uint32_t frameIndex)
{
    reportDecodeFailure(failure, code, frameIndex);
}

/// Enqueues a report of @p code in frame @p frameIndex to @p failure_d.
void enqueueReport(
        uint64_t* failure_d,
        ZL_ErrorCode code,
        uint32_t frameIndex,
        cudaStream_t stream)
{
    ZL_CUDA_CHECK(launchKernel(
            reportOnce,
            dim3(1),
            dim3(1),
            0,
            stream,
            failure_d,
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

TEST(FailureWordTest, PacksTheCodeAboveTheFrameIndex)
{
    // Callers decode the word as `code << 32 | frameIndex`, and treat 0 as no
    // failure, so a code of 0 must still give a word that is not 0.
    const DevicePtr<uint64_t> corrupt_d = clearedFailureWord();
    const DevicePtr<uint64_t> noCode_d  = clearedFailureWord();

    enqueueReport(corrupt_d.get(), ZL_ErrorCode_corruption, 0x89ABCDEFu, 0);
    enqueueReport(noCode_d.get(), ZL_ErrorCode_no_error, 3, 0);

    EXPECT_EQ(
            failureWordOf(corrupt_d),
            (uint64_t{ ZL_ErrorCode_corruption } << 32) | 0x89ABCDEFu);
    EXPECT_EQ(
            failureWordOf(noCode_d),
            (uint64_t{ ZL_ErrorCode_GENERIC } << 32) | 3);
}

TEST(FailureWordTest, KeepsTheFirstReport)
{
    // A later failure can come from data that an earlier failure corrupted,
    // so only the first report names the cause. The later report is the
    // larger value, so a helper that keeps the largest report also fails.
    const DevicePtr<uint64_t> failure_d = clearedFailureWord();

    enqueueReport(failure_d.get(), ZL_ErrorCode_GENERIC, 1, 0);
    enqueueReport(failure_d.get(), ZL_ErrorCode_corruption, 2, 0);

    EXPECT_EQ(
            failureWordOf(failure_d),
            (uint64_t{ ZL_ErrorCode_GENERIC } << 32) | 1);
}

ZL_Report launchReportOfFrame4(
        const BatchChoices&,
        poly::span<const std::byte>,
        void*,
        size_t,
        uint64_t* failure_d,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const cudaError_t launched = launchKernel(
            reportOnce,
            dim3(1),
            dim3(1),
            0,
            static_cast<cudaStream_t>(stream),
            failure_d,
            ZL_ErrorCode_corruption,
            uint32_t{ 4 });
    ZL_ERR_IF(
            launched != cudaSuccess,
            transform_executionFailure,
            "%s",
            cudaGetErrorString(launched));
    return ZL_returnSuccess();
}

TEST(FailureWordTest, CudaDeviceGivesTheKernelTheCallersWord)
{
    // A kernel reaches the word only through the launch of its batch. This
    // fails if the CUDA device passes another word to the kernel.
    const DecodeKernel kernel{ .name   = "report.test",
                               .launch = launchReportOfFrame4 };
    const std::unique_ptr<Device> device = makeCurrentCudaDevice();
    ASSERT_NE(device, nullptr);
    const DevicePtr<uint64_t> failure_d = clearedFailureWord();
    const std::byte descriptor{};

    const ZL_Report result = device->defaultStream().launchBatch(
            kernel,
            BatchChoices{ .descriptorSize = 1 },
            poly::span<const std::byte>{ &descriptor, 1 },
            nullptr,
            0,
            failure_d.get());

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(
            failureWordOf(failure_d),
            (uint64_t{ ZL_ErrorCode_corruption } << 32) | 4);
}

} // namespace
} // namespace openzl::gpu
