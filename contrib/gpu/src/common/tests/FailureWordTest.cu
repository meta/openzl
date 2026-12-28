// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <algorithm>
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
#include "contrib/gpu/src/device/backend.hpp"
#include "contrib/gpu/src/device/cuda_backend.hpp"
#include "contrib/gpu/testkit/cuda_test_device.h"
#include "openzl/common/errors_internal.h"

namespace openzl::gpu {
namespace {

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

/// One report: its frame, code, and rank.
struct Report {
    uint32_t frame;
    uint32_t code;
    uint64_t rank;
};

/// Thread i of the grid makes report i % @p numReports of @p reports.
__global__ void
reportAll(FailureOutputs failure, const Report* reports, uint32_t numReports)
{
    const uint32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const Report report   = reports[thread % numReports];
    reportDecodeFailure(
            failure,
            static_cast<ZL_ErrorCode>(report.code),
            report.frame,
            report.rank);
}

/// Sets the word at @p word_d to @p value, as an earlier call can leave it.
void setWord(uint64_t* word_d, uint64_t value)
{
    ZL_CUDA_CHECK(
            cudaMemcpy(word_d, &value, sizeof(value), cudaMemcpyHostToDevice));
}

/**
 * The failure outputs of a call of @p numFrames frames, with report state,
 * after @c Stream::initializeDecodeStatuses of the CUDA device with
 * @p planningFailure. Every frame planned.
 */
struct RankedOutputs {
    RankedOutputs(Device& device, size_t numFrames, uint64_t planningFailure)
            : device(device),
              numFrames(numFrames),
              word_d(clearedFailureWord()),
              statuses_d(clearedFrameStatuses(numFrames)),
              reports_d(deviceAlloc<uint64_t>(reportsWordsOf(numFrames)))
    {
        const ZL_Report init = device.unboundStream().initializeDecodeStatuses(
                outputs(), {}, numFrames, planningFailure);
        EXPECT_FALSE(ZL_isError(init));
    }

    FailureOutputs outputs() const
    {
        return { .word_d          = word_d.get(),
                 .frameStatuses_d = statuses_d.get(),
                 .reports_d       = reports_d.get() };
    }

    /// Makes each of @p reports many times, with @p numThreads threads in an
    /// order that the device chooses, ends the call with
    /// @c Stream::finishDecodeStatuses, and waits for it.
    void report(const std::vector<Report>& reports, unsigned numThreads) const
    {
        const DevicePtr<Report> all_d = deviceAlloc<Report>(reports.size());
        ZL_CUDA_CHECK(cudaMemcpy(
                all_d.get(),
                reports.data(),
                reports.size() * sizeof(Report),
                cudaMemcpyHostToDevice));
        ZL_CUDA_CHECK(launchKernel(
                reportAll,
                dim3((numThreads + 255) / 256),
                dim3(256),
                0,
                static_cast<cudaStream_t>(device.unboundStream().native()),
                outputs(),
                static_cast<const Report*>(all_d.get()),
                static_cast<uint32_t>(reports.size())));
        finish();
    }

    /// Ends the call with @c Stream::finishDecodeStatuses and waits for it.
    void finish() const
    {
        EXPECT_FALSE(ZL_isError(device.unboundStream().finishDecodeStatuses(
                outputs(), numFrames)));
        ZL_CUDA_CHECK(cudaDeviceSynchronize());
    }

    Device& device;
    size_t numFrames;
    DevicePtr<uint64_t> word_d;
    DevicePtr<uint32_t> statuses_d;
    DevicePtr<uint64_t> reports_d;
};

TEST(FailureWordTest, PacksTheCodeAboveTheFrameIndex)
{
    // Callers decode the word that a call leaves with the helpers of
    // gpu_decompress.h, which treat 0 as no failure. This fails if the
    // reports and the helpers disagree on the layout, or if a report of code
    // 0 leaves the word at 0.
    const std::unique_ptr<Device> device = testkit::makeCurrentCudaTestDevice();
    ASSERT_NE(device, nullptr);
    const RankedOutputs corrupt{ *device, 0x0001ABCEu, 0 };
    const RankedOutputs noCode{ *device, 4, 0 };

    corrupt.report({ { 0x0001ABCDu, ZL_ErrorCode_corruption, 0 } }, 1);
    noCode.report({ { 3, ZL_ErrorCode_no_error, 0 } }, 1);

    const uint64_t corruptWord = failureWordOf(corrupt.word_d);
    const uint64_t noCodeWord  = failureWordOf(noCode.word_d);
    EXPECT_FALSE(ZL_GPU_failureIsSet(0));
    EXPECT_TRUE(ZL_GPU_failureIsSet(corruptWord));
    EXPECT_EQ(ZL_GPU_failureCode(corruptWord), ZL_ErrorCode_corruption);
    EXPECT_EQ(ZL_GPU_failureFrameIndex(corruptWord), 0x0001ABCDu);
    EXPECT_TRUE(ZL_GPU_failureIsSet(noCodeWord));
    EXPECT_EQ(ZL_GPU_failureCode(noCodeWord), ZL_ErrorCode_GENERIC);
    EXPECT_EQ(ZL_GPU_failureFrameIndex(noCodeWord), 3u);
    EXPECT_EQ(
            frameStatusesOf(noCode.statuses_d, 4),
            (std::vector<uint32_t>{ 0, 0, 0, ZL_ErrorCode_GENERIC }));
}

TEST(FailureWordTest, KeepsTheReportOfTheLowestRankInAnyOrder)
{
    // Core's CPU decoder finds the report of the lowest rank first, so a
    // frame keeps it, whatever order the device runs the reports in. Among
    // reports of one rank, the lower code stays. Many threads make each
    // report, and the second round reverses the order. This fails if the
    // first or the last report stays, or if a higher rank wins with a lower
    // code.
    const std::unique_ptr<Device> device = testkit::makeCurrentCudaTestDevice();
    ASSERT_NE(device, nullptr);
    std::vector<Report> reports = {
        { 0, ZL_ErrorCode_corruption, reportRankOf(1, 3) },
        { 0, ZL_ErrorCode_contentChecksumWrong, reportRankOf(0, 7) },
        { 0, ZL_ErrorCode_srcSize_tooSmall, reportRankOf(0, 9) },
        { 1, ZL_ErrorCode_corruption, reportRankOf(0, 2) },
        { 1, ZL_ErrorCode_srcSize_tooSmall, reportRankOf(0, 2) },
    };
    for (int round = 0; round < 2; ++round) {
        const RankedOutputs outputs{ *device, 2, 0 };

        outputs.report(reports, 1 << 16);

        EXPECT_EQ(
                frameStatusesOf(outputs.statuses_d, 2),
                (std::vector<uint32_t>{ ZL_ErrorCode_contentChecksumWrong,
                                        ZL_ErrorCode_srcSize_tooSmall }))
                << "round " << round;
        EXPECT_EQ(
                failureWordOf(outputs.word_d),
                failureWordValue(ZL_ErrorCode_contentChecksumWrong, 0))
                << "round " << round;
        std::reverse(reports.begin(), reports.end());
    }
}

TEST(FailureWordTest, WordNamesTheLowestFrameThatFailed)
{
    // Every run of a call must name the same frame, so the word names the
    // lowest frame that failed, with the code that the frame keeps. The
    // planning failure of frame 4 is in the word first. This fails if the
    // first report stays, if a higher frame replaces a lower one, or if the
    // word keeps a code that its frame does not keep.
    const std::unique_ptr<Device> device = testkit::makeCurrentCudaTestDevice();
    ASSERT_NE(device, nullptr);
    const RankedOutputs outputs{ *device,
                                 8,
                                 failureWordValue(ZL_ErrorCode_corruption, 4) };

    outputs.report(
            { { 6, ZL_ErrorCode_corruption, reportRankOf(0, 1) },
              { 2, ZL_ErrorCode_corruption, reportRankOf(3, 1) },
              { 5, ZL_ErrorCode_srcSize_tooSmall, reportRankOf(0, 0) },
              { 2, ZL_ErrorCode_compressedChecksumWrong, reportRankOf(1, 0) } },
            1 << 16);

    EXPECT_EQ(
            failureWordOf(outputs.word_d),
            failureWordValue(ZL_ErrorCode_compressedChecksumWrong, 2));
}

TEST(FailureWordTest, KeepsAPlanningFailureOfALowerFrame)
{
    // A planning failure takes part in the same rule: a kernel report of a
    // higher frame leaves it, and a call without a kernel report leaves the
    // word and the statuses as initialization set them. This fails if the
    // end of a call replaces the planning failure with a higher frame, or
    // writes the statuses or the word without a report.
    const std::unique_ptr<Device> device = testkit::makeCurrentCudaTestDevice();
    ASSERT_NE(device, nullptr);
    const uint64_t planningFailure =
            failureWordValue(ZL_ErrorCode_corruption, 1);
    const RankedOutputs reported{ *device, 4, planningFailure };
    const RankedOutputs silent{ *device, 4, planningFailure };

    reported.report({ { 3, ZL_ErrorCode_srcSize_tooSmall, 0 } }, 32);
    silent.finish();

    EXPECT_EQ(failureWordOf(reported.word_d), planningFailure);
    EXPECT_EQ(
            frameStatusesOf(reported.statuses_d, 4),
            (std::vector<uint32_t>{ 0, 0, 0, ZL_ErrorCode_srcSize_tooSmall }));
    EXPECT_EQ(failureWordOf(silent.word_d), planningFailure);
    EXPECT_EQ(
            frameStatusesOf(silent.statuses_d, 4),
            (std::vector<uint32_t>{ 0, 0, 0, 0 }));
}

TEST(FailureWordTest, WritesEveryStatusWhenEveryFramePlanned)
{
    // When every frame plans, initialization clears only the report state,
    // and the end of the call writes every status. This fails if an entry
    // keeps a value that the caller left in the array, or if a frame without
    // a report gets another frame's code.
    const std::unique_ptr<Device> device = testkit::makeCurrentCudaTestDevice();
    ASSERT_NE(device, nullptr);
    const RankedOutputs outputs{ *device, 4, 0 };
    ZL_CUDA_CHECK(
            cudaMemset(outputs.statuses_d.get(), 7, 4 * sizeof(uint32_t)));

    outputs.report({ { 2, ZL_ErrorCode_corruption, 0 } }, 32);

    EXPECT_EQ(
            frameStatusesOf(outputs.statuses_d, 4),
            (std::vector<uint32_t>{ 0, 0, ZL_ErrorCode_corruption, 0 }));
}

TEST(FailureWordTest, RankedReportsKeepTheWordOfAnEarlierCall)
{
    // Calls can share a word, and then the word names a frame of the first
    // call that failed. This fails if a call replaces a word that holds a
    // report of an earlier call, also with a lower frame, or if that word
    // blocks the frame statuses.
    const std::unique_ptr<Device> device = testkit::makeCurrentCudaTestDevice();
    ASSERT_NE(device, nullptr);
    const RankedOutputs outputs{ *device, 4, 0 };
    setWord(outputs.word_d.get(), failureWordValue(ZL_ErrorCode_GENERIC, 9));

    outputs.report({ { 1, ZL_ErrorCode_corruption, reportRankOf(0, 1) } }, 256);

    EXPECT_EQ(
            failureWordOf(outputs.word_d),
            failureWordValue(ZL_ErrorCode_GENERIC, 9));
    EXPECT_EQ(
            frameStatusesOf(outputs.statuses_d, 4),
            (std::vector<uint32_t>{ 0, ZL_ErrorCode_corruption, 0, 0 }));
}

__global__ void reportFrame4(FailureOutputs failure)
{
    reportDecodeFailure(failure, ZL_ErrorCode_corruption, 4, 0);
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
            reportFrame4,
            dim3(1),
            dim3(1),
            0,
            static_cast<cudaStream_t>(stream),
            failure);
    ZL_ERR_IF(
            launched != cudaSuccess,
            transform_executionFailure,
            "%s",
            cudaGetErrorString(launched));
    return ZL_returnSuccess();
}

TEST(FailureWordTest, CudaDeviceGivesTheKernelTheCallersFailureOutputs)
{
    // A kernel reaches the failure outputs only through the launch of its
    // batch. This fails if the CUDA device passes other outputs to the
    // kernel.
    const DecodeKernel kernel{ .name   = "report.test",
                               .launch = launchReportOfFrame4 };
    const std::unique_ptr<Device> device = testkit::makeCurrentCudaTestDevice();
    ASSERT_NE(device, nullptr);
    const RankedOutputs outputs{ *device, 5, 0 };
    const std::byte descriptor{};

    const ZL_Report result = device->unboundStream().launchBatch(
            kernel,
            BatchChoices{ .descriptorSize = 1 },
            poly::span<const std::byte>{ &descriptor, 1 },
            nullptr,
            0,
            outputs.outputs());
    outputs.finish();

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(
            failureWordOf(outputs.word_d),
            failureWordValue(ZL_ErrorCode_corruption, 4));
    EXPECT_EQ(
            frameStatusesOf(outputs.statuses_d, 5),
            (std::vector<uint32_t>{ 0, 0, 0, 0, ZL_ErrorCode_corruption }));
}

} // namespace
} // namespace openzl::gpu
