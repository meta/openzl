// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/device/cuda_platform.hpp"
#include "contrib/gpu/src/device/platform.hpp"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/zl_errors.h"

namespace openzl::gpu {
namespace {

int currentDevice()
{
    int device = 0;
    ZL_CUDA_CHECK(cudaGetDevice(&device));
    return device;
}

TEST(CudaPlatformTest, BindsStreamsRejectsUnboundAndInvalidOrdinal)
{
    const std::unique_ptr<Platform> platform = makeCudaPlatform();
    ASSERT_NE(platform, nullptr);

    const int initial = currentDevice();
    const CudaStream stream;

    for (const DeviceId badTarget : { DeviceId{}, DeviceId{ -1 } }) {
        std::optional<ExecutionContextId> context =
                ExecutionContextId{ 7u, 9u };
        const ZL_Report res =
                platform->bindStream(badTarget, stream.get(), context);
        EXPECT_EQ(ZL_errorCode(res), ZL_ErrorCode_parameter_invalid);
        EXPECT_FALSE(context.has_value());
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }

    std::optional<ExecutionContextId> expectedContext;
    for (cudaStream_t native :
         std::array<cudaStream_t, 4>{ nullptr,
                                      stream.get(),
                                      cudaStreamLegacy,
                                      cudaStreamPerThread }) {
        std::optional<ExecutionContextId> context;
        EXPECT_FALSE(ZL_isError(
                platform->bindStream(DeviceId{ initial }, native, context)));
        ASSERT_TRUE(context.has_value());
        EXPECT_NE(context->primary, 0u);
        EXPECT_EQ(context->secondary, 0u);
        if (!expectedContext.has_value()) {
            expectedContext = context;
        } else {
            EXPECT_EQ(context, expectedContext);
        }
    }
    EXPECT_EQ(currentDevice(), initial);
}

TEST(CudaPlatformTest, RejectsInvalidAlignment)
{
    const std::unique_ptr<Platform> platform = makeCudaPlatform();
    ASSERT_NE(platform, nullptr);

    const CudaStream stream;
    int sentinel = 0;
    for (const std::pair<size_t, size_t>& req :
         std::array<std::pair<size_t, size_t>, 3>{
                 { { 64, 0 }, { 64, 3 }, { 0, 0 } } }) {
        void* ptr_d = &sentinel;
        const ZL_Report res =
                platform->allocate(req.first, req.second, stream.get(), ptr_d);
        EXPECT_EQ(ZL_errorCode(res), ZL_ErrorCode_parameter_invalid);
        EXPECT_EQ(ptr_d, &sentinel);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }
}

TEST(CudaPlatformTest,
     JoinReportsCleanupFailureAfterProcessingRemainingBranches)
{
    const std::unique_ptr<Platform> platform = makeCudaPlatform();
    ASSERT_NE(platform, nullptr);

    const CudaStream stream;
    const DevicePtr<std::byte> output_d = deviceAlloc<std::byte>(4);
    ZL_CUDA_CHECK(cudaMemsetAsync(output_d.get(), 0, 4, stream.get()));

    // Fork and join preserve a caller's pre-existing pending CUDA error.
    ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);
    std::vector<void*> pendingBranches;
    EXPECT_FALSE(ZL_isError(platform->fork(stream.get(), 1, pendingBranches)));
    EXPECT_EQ(cudaPeekAtLastError(), cudaErrorInvalidDevice);
    ASSERT_EQ(pendingBranches.size(), 1u);
    EXPECT_FALSE(ZL_isError(platform->join(
            stream.get(),
            poly::span<void* const>{ pendingBranches.data(),
                                     pendingBranches.size() })));
    EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidDevice);

    std::vector<void*> forked;
    ASSERT_FALSE(ZL_isError(platform->fork(stream.get(), 1, forked)));
    ASSERT_EQ(forked.size(), 1u);
    ZL_CUDA_CHECK(cudaMemsetAsync(
            output_d.get(), 0x5a, 4, static_cast<cudaStream_t>(forked[0])));

    // Passing the default stream (nullptr) as a branch on an explicit parent
    // stream succeeds on event wait but fails cudaStreamDestroy. join must
    // still process the following real branch, report GENERIC, and leave a
    // clean CUDA error slot when entered clean.
    const std::array<void*, 2> branches{ nullptr, forked[0] };
    const ZL_Report joined = platform->join(
            stream.get(),
            poly::span<void* const>{ branches.data(), branches.size() });
    EXPECT_EQ(ZL_errorCode(joined), ZL_ErrorCode_GENERIC);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);

    std::array<uint8_t, 4> actual{};
    ZL_CUDA_CHECK(cudaMemcpyAsync(
            actual.data(),
            output_d.get(),
            actual.size(),
            cudaMemcpyDeviceToHost,
            stream.get()));
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    EXPECT_EQ(actual, (std::array<uint8_t, 4>{ 0x5a, 0x5a, 0x5a, 0x5a }));

    // With a pre-existing pending CUDA error, a cleanup failure still reports
    // GENERIC without clearing the runtime's error slot back to cudaSuccess.
    ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);
    const std::array<void*, 1> badOnly{ nullptr };
    const ZL_Report dirtyJoin = platform->join(
            stream.get(),
            poly::span<void* const>{ badOnly.data(), badOnly.size() });
    EXPECT_EQ(ZL_errorCode(dirtyJoin), ZL_ErrorCode_GENERIC);
    EXPECT_NE(cudaGetLastError(), cudaSuccess);
}

} // namespace
} // namespace openzl::gpu
