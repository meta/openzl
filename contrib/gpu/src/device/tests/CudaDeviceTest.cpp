// Copyright (c) Meta Platforms, Inc. and affiliates.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <memory>
#include <optional>
#include <thread>
#include <vector>

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/tokenize/decode_tokenize.cuh"
#include "contrib/gpu/src/codecs/tokenize/decode_tokenize_cuda.hpp"
#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_cuda.hpp"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/common/cuda_target.hpp"
#include "contrib/gpu/src/common/cuda_target_probe.hpp"
#include "contrib/gpu/src/device/cuda_device.hpp"
#include "contrib/gpu/src/device/cuda_kernel_table.hpp"
#include "openzl/common/wire_format.h"

namespace openzl::gpu {
namespace {

struct PinnedFree {
    void operator()(std::byte* ptr_h) const noexcept
    {
        (void)cudaFreeHost(ptr_h);
    }
};

struct StreamDestroy {
    void operator()(cudaStream_t stream) const noexcept
    {
        (void)cudaStreamDestroy(stream);
    }
};

/// Keeps a stream busy, so work enqueued behind it has not run when the call
/// that enqueued it returns.
void CUDART_CB holdStream(void*)
{
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
}

int currentDevice()
{
    int device = 0;
    ZL_CUDA_CHECK(cudaGetDevice(&device));
    return device;
}

bool sameDecodeKernels(
        const std::vector<DecodeKernel>& a,
        const std::vector<DecodeKernel>& b)
{
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].accepts != b[i].accepts || a[i].measure != b[i].measure
            || a[i].choose != b[i].choose || a[i].describe != b[i].describe
            || a[i].launch != b[i].launch) {
            return false;
        }
    }
    return true;
}

TEST(CudaDeviceTest, MatchesMinArchBuildListConservatively)
{
    constexpr int kSm80Only[]   = { 800 };
    constexpr int kSm90Only[]   = { 900 };
    constexpr int kFatSm80100[] = { 800, 1000 };
    constexpr int kSm103Only[]  = { 1030 };

    // Missing architecture metadata conservatively returns false.
    EXPECT_FALSE(detail::cudaArchListSupportsMinArch(900, 9, 0));
    EXPECT_FALSE(detail::cudaArchListSupportsMinArch(1000, 10, 0));
    EXPECT_FALSE(detail::cudaArchListSupportsMinArch(1000, 10, 3));
    // Host C++ translation units do not define __CUDA_ARCH_LIST__.
    EXPECT_FALSE(cudaBuildSupportsMinArch(900, 9, 0));
    EXPECT_FALSE(cudaBuildSupportsMinArch(1000, 10, 0));

    // minArch = 900 qualifies SM 90+ architectures <= targetArch.
    EXPECT_FALSE(detail::cudaArchListSupportsMinArch(kSm80Only, 900, 9, 0));
    EXPECT_FALSE(detail::cudaArchListSupportsMinArch(kSm90Only, 900, 8, 0));
    EXPECT_TRUE(detail::cudaArchListSupportsMinArch(kSm90Only, 900, 9, 0));
    EXPECT_TRUE(detail::cudaArchListSupportsMinArch(kSm90Only, 900, 10, 0));
    EXPECT_FALSE(detail::cudaArchListSupportsMinArch(kFatSm80100, 900, 9, 0));
    EXPECT_TRUE(detail::cudaArchListSupportsMinArch(kFatSm80100, 900, 10, 0));

    // minArch = 1000 qualifies only SM 100+ architectures <= targetArch.
    EXPECT_FALSE(detail::cudaArchListSupportsMinArch(kSm80Only, 1000, 10, 0));
    EXPECT_FALSE(detail::cudaArchListSupportsMinArch(kSm90Only, 1000, 10, 0));
    EXPECT_FALSE(detail::cudaArchListSupportsMinArch(kFatSm80100, 1000, 8, 0));
    EXPECT_FALSE(detail::cudaArchListSupportsMinArch(kFatSm80100, 1000, 9, 0));
    EXPECT_TRUE(detail::cudaArchListSupportsMinArch(kFatSm80100, 1000, 10, 0));
    EXPECT_TRUE(detail::cudaArchListSupportsMinArch(kFatSm80100, 1000, 10, 3));
    EXPECT_FALSE(detail::cudaArchListSupportsMinArch(kSm103Only, 1000, 10, 0));
    EXPECT_TRUE(detail::cudaArchListSupportsMinArch(kSm103Only, 1000, 10, 3));

    // Non-positive minArch and invalid compute-capability digits return false.
    EXPECT_FALSE(detail::cudaArchListSupportsMinArch(kFatSm80100, 0, 10, 0));
    EXPECT_FALSE(detail::cudaArchListSupportsMinArch(kFatSm80100, -1, 10, 0));
    EXPECT_FALSE(
            detail::cudaArchListSupportsMinArch(kFatSm80100, -1000, 10, 0));
    EXPECT_FALSE(detail::cudaArchListSupportsMinArch(kFatSm80100, 1000, -1, 0));
    EXPECT_FALSE(
            detail::cudaArchListSupportsMinArch(kFatSm80100, 1000, 10, -1));
    EXPECT_FALSE(
            detail::cudaArchListSupportsMinArch(kFatSm80100, 1000, 10, 10));
    EXPECT_FALSE(
            detail::cudaArchListSupportsMinArch(kFatSm80100, 1000, 100000, 0));
}

TEST(CudaDeviceTest, SelectsTargetKernelsOnceAtDeviceCreation)
{
    constexpr auto kTranspose  = ZL_StandardTransformID_transpose_split;
    constexpr auto kTokFixed   = ZL_StandardTransformID_tokenize_fixed;
    constexpr auto kTokNumeric = ZL_StandardTransformID_tokenize_numeric;
    constexpr auto kZstd       = ZL_StandardTransformID_zstd;

    // Selector table honors target and options across mixed hardware specs.
    const CudaDeviceOptions serialOpts{ ZstdMatchResolution::serial };
    const DeviceKernelTable serialBaseline = cudaKernelTable(serialOpts);
    const DeviceKernelTable defaultBaseline =
            cudaKernelTable(CudaDeviceOptions{});
    ASSERT_FALSE(sameDecodeKernels(
            serialBaseline.decode[kZstd], defaultBaseline.decode[kZstd]));

    for (const CudaTarget& target : { CudaTarget{ 8, 0, 12080 },
                                      CudaTarget{ 9, 0, 13030 },
                                      CudaTarget{ 10, 0, 12080 },
                                      CudaTarget{ 10, 0, 12090 },
                                      CudaTarget{ 10, 0, 13000 },
                                      CudaTarget{ 10, 3, 13030 } }) {
        const DeviceKernelTable selected = cudaKernelTable(serialOpts, target);
        const auto expectedTranspose     = transposeSplitCudaKernels(target);
        const auto expectedTokenize      = tokenizeCudaKernels(target);
        EXPECT_TRUE(sameDecodeKernels(
                selected.decode[kTranspose],
                std::vector<DecodeKernel>(
                        expectedTranspose.begin(), expectedTranspose.end())));
        EXPECT_TRUE(sameDecodeKernels(
                selected.decode[kTokFixed],
                std::vector<DecodeKernel>(
                        expectedTokenize.begin(), expectedTokenize.end())));
        EXPECT_TRUE(sameDecodeKernels(
                selected.decode[kTokNumeric],
                std::vector<DecodeKernel>(
                        expectedTokenize.begin(), expectedTokenize.end())));
        EXPECT_TRUE(sameDecodeKernels(
                selected.decode[kZstd], serialBaseline.decode[kZstd]));
    }

    // Real immutable CudaDevice resolves its target table once at creation,
    // without switching currentDevice or mutating per wrapStream call.
    int count = 0;
    ZL_CUDA_CHECK(cudaGetDeviceCount(&count));
    ASSERT_GT(count, 0);
    std::vector<std::future<void>> workers;
    for (int ordinal = 0; ordinal < count; ++ordinal) {
        workers.push_back(std::async(std::launch::async, [ordinal] {
            SCOPED_TRACE(ordinal);
            ZL_CUDA_CHECK(cudaSetDevice(ordinal));
            const CudaStream explicitStream;
            const bool wideStores = transposeSplitWideStoresOnCurrentDevice();
            const bool sectorStores =
                    tokenizeSectorStoresPreferredOnCurrentDevice();
            int runtime = 0;
            cudaDeviceProp properties{};
            ZL_CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
            ZL_CUDA_CHECK(cudaGetDeviceProperties(&properties, ordinal));
            const DeviceKernelTable expected = cudaKernelTable(
                    CudaDeviceOptions{},
                    CudaTarget{ properties.major, properties.minor, runtime });
            const DeviceKernelTable portable =
                    cudaKernelTable(CudaDeviceOptions{});

            Result<std::unique_ptr<Device>> created = makeCudaDevice(ordinal);
            ASSERT_FALSE(created.isError())
                    << ZL_ErrorCode_toString(ZL_errorCode(created.report()));
            const std::unique_ptr<Device> device = std::move(created).value();
            ASSERT_NE(device, nullptr);
            const DeviceKernelTable& deviceTable = device->kernelTable();
            EXPECT_TRUE(sameDecodeKernels(
                    deviceTable.decode[kTranspose],
                    expected.decode[kTranspose]));
            EXPECT_TRUE(sameDecodeKernels(
                    deviceTable.decode[kTokFixed], expected.decode[kTokFixed]));
            EXPECT_TRUE(sameDecodeKernels(
                    deviceTable.decode[kTokNumeric],
                    expected.decode[kTokNumeric]));
            EXPECT_EQ(
                    deviceTable.decode[kTranspose].front().launch
                            != portable.decode[kTranspose].front().launch,
                    wideStores);
            EXPECT_EQ(
                    deviceTable.decode[kTokFixed].front().launch
                            != portable.decode[kTokFixed].front().launch,
                    sectorStores);
            EXPECT_EQ(
                    deviceTable.decode[kTokNumeric].front().launch
                            != portable.decode[kTokNumeric].front().launch,
                    sectorStores);
            EXPECT_EQ(&device->defaultStream().kernelTable(), &deviceTable);

            for (auto native :
                 std::array<cudaStream_t, 4>{ nullptr,
                                              explicitStream.get(),
                                              cudaStreamLegacy,
                                              cudaStreamPerThread }) {
                std::optional<Stream> stream;
                ASSERT_FALSE(ZL_isError(device->wrapStream(native, stream)));
                ASSERT_TRUE(stream.has_value());
                EXPECT_EQ(&stream->kernelTable(), &deviceTable);
                EXPECT_EQ(&stream->device(), device.get());
            }
            EXPECT_EQ(currentDevice(), ordinal);
        }));
    }
    for (auto& worker : workers) {
        worker.get();
    }
}

TEST(CudaDeviceTest, RejectsInvalidOrdinalAndEnforcesBoundOrdinalAtUse)
{
    int count = 0;
    ZL_CUDA_CHECK(cudaGetDeviceCount(&count));
    ASSERT_GT(count, 0);
    const int initial = currentDevice();

    // Invalid ordinals fail cleanly without leaking a CUDA runtime error.
    for (const int badOrdinal : { -1, count }) {
        const Result<std::unique_ptr<Device>> created =
                makeCudaDevice(badOrdinal);
        ASSERT_TRUE(created.isError());
        EXPECT_EQ(
                ZL_errorCode(created.report()), ZL_ErrorCode_parameter_invalid);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }
    EXPECT_EQ(currentDevice(), initial);

    // Invalid ordinal with a caller pending error preserves the caller error.
    ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);
    const Result<std::unique_ptr<Device>> badWhileDirty = makeCudaDevice(-1);
    ASSERT_TRUE(badWhileDirty.isError());
    EXPECT_EQ(
            ZL_errorCode(badWhileDirty.report()),
            ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidDevice);

    if (count < 2) {
        return;
    }

    const int other = (initial + 1) % count;
    // Creating a device for another ordinal does not change currentDevice().
    Result<std::unique_ptr<Device>> otherCreated = makeCudaDevice(other);
    ASSERT_FALSE(otherCreated.isError());
    const std::unique_ptr<Device> otherDevice = std::move(otherCreated).value();
    EXPECT_EQ(currentDevice(), initial);

    const CudaStream initialStream;
    // While initial is current, every stream wrap on otherDevice must fail.
    for (cudaStream_t native :
         std::array<cudaStream_t, 4>{ nullptr,
                                      initialStream.get(),
                                      cudaStreamLegacy,
                                      cudaStreamPerThread }) {
        std::optional<Stream> wrapped;
        const ZL_Report res = otherDevice->wrapStream(native, wrapped);
        EXPECT_EQ(ZL_errorCode(res), ZL_ErrorCode_parameter_invalid);
        EXPECT_FALSE(wrapped.has_value());
    }

    // Switch to other: other's streams succeed, initial's explicit stream
    // fails.
    ZL_CUDA_CHECK(cudaSetDevice(other));
    struct RestoreDevice {
        int ordinal;
        ~RestoreDevice()
        {
            (void)cudaSetDevice(ordinal);
        }
    } restore{ initial };
    const CudaStream otherStream;
    for (cudaStream_t native :
         std::array<cudaStream_t, 4>{ nullptr,
                                      otherStream.get(),
                                      cudaStreamLegacy,
                                      cudaStreamPerThread }) {
        std::optional<Stream> wrapped;
        EXPECT_FALSE(ZL_isError(otherDevice->wrapStream(native, wrapped)));
        EXPECT_TRUE(wrapped.has_value());
    }
    {
        std::optional<Stream> wrongStream;
        const ZL_Report res =
                otherDevice->wrapStream(initialStream.get(), wrongStream);
        EXPECT_EQ(ZL_errorCode(res), ZL_ErrorCode_parameter_invalid);
        EXPECT_FALSE(wrongStream.has_value());
    }
}

TEST(CudaDeviceTest, PreservesPendingCudaErrorOnSetupAndStreamWrap)
{
    const int ordinal = currentDevice();
    const CudaStream native;

    const std::optional<CudaTarget> expectedTarget = probeCudaTarget(ordinal);
    ASSERT_TRUE(expectedTarget.has_value());

    int count = 0;
    ZL_CUDA_CHECK(cudaGetDeviceCount(&count));
    ASSERT_GT(count, 0);

    // Hardware probes query directly and preserve a caller's pending error.
    ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);
    EXPECT_EQ(probeCudaTarget(ordinal), expectedTarget);
    EXPECT_EQ(probeCurrentCudaTarget(), expectedTarget);
    CudaTarget invalidTarget{};
    EXPECT_EQ(queryCudaTargetStatus(-1, invalidTarget), cudaErrorInvalidDevice);
    EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidDevice);

    // Out-of-range positive and negative ordinals must not overwrite a distinct
    // pending caller CUDA error (cudaErrorInvalidValue) with
    // cudaErrorInvalidDevice.
    cudaStream_t invalidStream = nullptr;
    ASSERT_EQ(
            cudaStreamCreateWithFlags(&invalidStream, ~0u),
            cudaErrorInvalidValue);
    ASSERT_EQ(cudaPeekAtLastError(), cudaErrorInvalidValue);
    EXPECT_EQ(
            queryCudaTargetStatus(count, invalidTarget),
            cudaErrorInvalidDevice);
    EXPECT_EQ(cudaPeekAtLastError(), cudaErrorInvalidValue);
    EXPECT_FALSE(probeCudaTarget(count).has_value());
    EXPECT_EQ(cudaPeekAtLastError(), cudaErrorInvalidValue);
    const Result<std::unique_ptr<Device>> oobCreated = makeCudaDevice(count);
    ASSERT_TRUE(oobCreated.isError());
    EXPECT_EQ(
            ZL_errorCode(oobCreated.report()), ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(cudaPeekAtLastError(), cudaErrorInvalidValue);
    EXPECT_EQ(queryCudaTargetStatus(-1, invalidTarget), cudaErrorInvalidDevice);
    EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidValue);

    // Out-of-range ordinals return cudaErrorInvalidDevice without dirtying a
    // clean error slot.
    EXPECT_EQ(queryCudaTargetStatus(-1, invalidTarget), cudaErrorInvalidDevice);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    EXPECT_EQ(
            queryCudaTargetStatus(count, invalidTarget),
            cudaErrorInvalidDevice);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);

    // Explicit device setup queries hardware attributes and runtime version
    // without changing currentDevice or clearing a caller's pending error.
    ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);
    ASSERT_EQ(cudaPeekAtLastError(), cudaErrorInvalidDevice);
    Result<std::unique_ptr<Device>> created = makeCudaDevice(ordinal);
    ASSERT_FALSE(created.isError())
            << ZL_ErrorCode_toString(ZL_errorCode(created.report()));
    EXPECT_EQ(cudaPeekAtLastError(), cudaErrorInvalidDevice);
    EXPECT_EQ(currentDevice(), ordinal);
    const std::unique_ptr<Device> device = std::move(created).value();

    // Wrapping default, special, and explicit streams on the bound ordinal
    // succeeds and preserves the caller's pending error.
    for (cudaStream_t handle :
         std::array<cudaStream_t, 4>{ nullptr,
                                      native.get(),
                                      cudaStreamLegacy,
                                      cudaStreamPerThread }) {
        std::optional<Stream> bound;
        EXPECT_FALSE(ZL_isError(device->wrapStream(handle, bound)));
        ASSERT_TRUE(bound.has_value());
        EXPECT_EQ(&bound->kernelTable(), &device->kernelTable());
        EXPECT_EQ(cudaPeekAtLastError(), cudaErrorInvalidDevice);
    }
    EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidDevice);
}

TEST(CudaDeviceTest, ForkPreservesBoundStreamKernelTableAndHonorsOptions)
{
    constexpr auto kZstd = ZL_StandardTransformID_zstd;
    const auto pointerJumpDevice =
            makeCurrentCudaDevice({ ZstdMatchResolution::pointerJump });
    const auto serialDevice =
            makeCurrentCudaDevice({ ZstdMatchResolution::serial });
    ASSERT_NE(pointerJumpDevice, nullptr);
    ASSERT_NE(serialDevice, nullptr);

    const CudaStream native;
    std::optional<Stream> pjStream;
    std::optional<Stream> serialStream;
    ASSERT_FALSE(
            ZL_isError(pointerJumpDevice->wrapStream(native.get(), pjStream)));
    ASSERT_FALSE(
            ZL_isError(serialDevice->wrapStream(native.get(), serialStream)));
    ASSERT_TRUE(pjStream.has_value());
    ASSERT_TRUE(serialStream.has_value());

    EXPECT_FALSE(sameDecodeKernels(
            pjStream->kernelTable().decode[kZstd],
            serialStream->kernelTable().decode[kZstd]));

    std::vector<Stream> branches;
    ASSERT_FALSE(ZL_isError(serialStream->fork(2, branches)));
    ASSERT_EQ(branches.size(), 2u);
    for (const Stream& branch : branches) {
        EXPECT_EQ(&branch.kernelTable(), &serialStream->kernelTable());
    }
    EXPECT_FALSE(ZL_isError(serialStream->join(branches)));

    // Wrapping the default stream preserves a caller's pending CUDA error.
    (void)cudaSetDevice(-1);
    ASSERT_EQ(cudaPeekAtLastError(), cudaErrorInvalidDevice);
    std::optional<Stream> defaultStream;
    EXPECT_FALSE(ZL_isError(serialDevice->wrapStream(nullptr, defaultStream)));
    EXPECT_TRUE(defaultStream.has_value());
    EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidDevice);
}

TEST(CudaDeviceTest, CopiesEveryNonEmptyRegion)
{
    // The destination is pinned and the stream is busy, so each copy runs
    // after the call enqueues it. This fails if a region is skipped or copied
    // from the wrong offset, or if the call returns before the copies finish.
    const std::vector<std::byte> expected{
        std::byte{ 1 }, std::byte{ 2 }, std::byte{ 3 }, std::byte{ 4 }
    };
    const DevicePtr<std::byte> source_d = deviceAlloc<std::byte>(4);
    ZL_CUDA_CHECK(cudaMemcpy(
            source_d.get(), expected.data(), 4, cudaMemcpyHostToDevice));
    std::byte* pinned_h = nullptr;
    ZL_CUDA_CHECK(cudaMallocHost(&pinned_h, 4));
    const std::unique_ptr<std::byte, PinnedFree> actual_h{ pinned_h };
    std::memset(actual_h.get(), 0, 4);
    const poly::span<std::byte> actual{ actual_h.get(), 4 };
    const std::vector<DeviceToHostCopy> copies{
        { .dst_h = actual.subspan(0, 1), .src_d = source_d.get() },
        { .dst_h = {}, .src_d = nullptr },
        { .dst_h = actual.subspan(1), .src_d = source_d.get() + 1 },
    };
    cudaStream_t native = nullptr;
    ZL_CUDA_CHECK(cudaStreamCreateWithFlags(&native, cudaStreamNonBlocking));
    const std::unique_ptr<CUstream_st, StreamDestroy> streamOwner{ native };
    const std::unique_ptr<Device> device = makeCurrentCudaDevice();
    ASSERT_NE(device, nullptr);
    std::optional<Stream> stream;
    ASSERT_FALSE(ZL_isError(device->wrapStream(native, stream)));
    ZL_CUDA_CHECK(cudaLaunchHostFunc(native, holdStream, nullptr));

    ZL_Report const result = stream->copyToHostAndSynchronize(copies);

    ASSERT_FALSE(ZL_isError(result));
    EXPECT_EQ(std::vector<std::byte>(actual.begin(), actual.end()), expected);
}

TEST(CudaDeviceTest, InitializesDecodeStatusesInStreamOrder)
{
    // Launch a captured initialization after its host seeds go out of scope.
    // The word is set by the captured planning failure, and a later call
    // keeps it. Calls in which every frame is planned zero the array without
    // the reset kernel. This fails if a reset misses, a seed is lost across
    // batches, a launch needs the original host storage, a planning failure
    // replaces a word that is already set, or a call with every frame planned
    // leaves a stale entry or changes the word.
    cudaStream_t native = nullptr;
    ZL_CUDA_CHECK(cudaStreamCreateWithFlags(&native, cudaStreamNonBlocking));
    const std::unique_ptr<CUstream_st, StreamDestroy> streamOwner{ native };
    const std::unique_ptr<Device> device = makeCurrentCudaDevice();
    ASSERT_NE(device, nullptr);
    std::optional<Stream> stream;
    ASSERT_FALSE(ZL_isError(device->wrapStream(native, stream)));

    // 1000 seeds fill two launches of 480 seeds and part of a third.
    std::vector<uint32_t> expected(2001, 0);
    for (size_t i = 1; i < expected.size(); i += 2) {
        expected[i] = 0x12340000u + static_cast<uint32_t>(i);
    }
    const DevicePtr<uint32_t> statuses_d =
            deviceAlloc<uint32_t>(expected.size());
    const DevicePtr<uint64_t> failure_d = deviceAlloc<uint64_t>(1);
    const FailureOutputs failure{ .word_d          = failure_d.get(),
                                  .frameStatuses_d = statuses_d.get() };
    constexpr uint64_t kFirstFailure  = (uint64_t{ 12 } << 32) | 7;
    constexpr uint64_t kSecondFailure = (uint64_t{ 3 } << 32) | 9;
    const size_t statusBytes          = expected.size() * sizeof(uint32_t);
    cudaGraph_t graph                 = nullptr;
    {
        const std::vector<uint32_t> seeds_h = expected;
        ZL_CUDA_CHECK(
                cudaStreamBeginCapture(native, cudaStreamCaptureModeGlobal));
        const ZL_Report initialized = stream->initializeDecodeStatuses(
                failure,
                { seeds_h.data(), seeds_h.size() },
                seeds_h.size(),
                kFirstFailure);
        ZL_CUDA_CHECK(cudaStreamEndCapture(native, &graph));
        ASSERT_FALSE(ZL_isError(initialized));
    }
    cudaGraphExec_t exec = nullptr;
    ZL_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    ZL_CUDA_CHECK(cudaGraphDestroy(graph));
    ZL_CUDA_CHECK(cudaMemsetAsync(statuses_d.get(), 0xff, statusBytes, native));
    ZL_CUDA_CHECK(
            cudaMemsetAsync(failure_d.get(), 0, sizeof(uint64_t), native));
    ZL_CUDA_CHECK(cudaGraphLaunch(exec, native));

    std::vector<uint32_t> actual(expected.size());
    ZL_CUDA_CHECK(cudaMemcpyAsync(
            actual.data(),
            statuses_d.get(),
            statusBytes,
            cudaMemcpyDeviceToHost,
            native));
    ZL_CUDA_CHECK(cudaStreamSynchronize(native));
    ZL_CUDA_CHECK(cudaGraphExecDestroy(exec));
    EXPECT_EQ(actual, expected);

    ASSERT_FALSE(ZL_isError(stream->initializeDecodeStatuses(
            failure, {}, expected.size(), kSecondFailure)));
    uint64_t word = 0;
    ZL_CUDA_CHECK(cudaMemcpyAsync(
            actual.data(),
            statuses_d.get(),
            statusBytes,
            cudaMemcpyDeviceToHost,
            native));
    ZL_CUDA_CHECK(cudaMemcpyAsync(
            &word,
            failure_d.get(),
            sizeof(word),
            cudaMemcpyDeviceToHost,
            native));
    ZL_CUDA_CHECK(cudaStreamSynchronize(native));
    EXPECT_EQ(actual, std::vector<uint32_t>(expected.size(), 0));
    EXPECT_EQ(word, kFirstFailure);

    const std::vector<uint32_t> allPlanned(expected.size(), 0);
    for (const poly::span<const uint32_t> seeds :
         { poly::span<const uint32_t>{},
           poly::span<const uint32_t>{ allPlanned.data(),
                                       allPlanned.size() } }) {
        ZL_CUDA_CHECK(
                cudaMemsetAsync(statuses_d.get(), 0xff, statusBytes, native));
        ASSERT_FALSE(ZL_isError(stream->initializeDecodeStatuses(
                failure, seeds, expected.size(), 0)));
        ZL_CUDA_CHECK(cudaMemcpyAsync(
                actual.data(),
                statuses_d.get(),
                statusBytes,
                cudaMemcpyDeviceToHost,
                native));
        ZL_CUDA_CHECK(cudaMemcpyAsync(
                &word,
                failure_d.get(),
                sizeof(word),
                cudaMemcpyDeviceToHost,
                native));
        ZL_CUDA_CHECK(cudaStreamSynchronize(native));
        EXPECT_EQ(actual, allPlanned) << seeds.size() << " seeds";
        EXPECT_EQ(word, kFirstFailure) << seeds.size() << " seeds";
    }
}

TEST(CudaDeviceTest, RejectsCodecsThatItDoesNotImplement)
{
    // No runtime implements custom transforms, and the CUDA device has no
    // constant decoder. This fails if the device chooses a kernel for a run
    // that it cannot decode, or changes the caller's current device.
    const int callerDevice               = currentDevice();
    const std::unique_ptr<Device> device = makeCurrentCudaDevice();
    ASSERT_NE(device, nullptr);
    for (const PublicTransformInfo transform :
         { PublicTransformInfo{ trt_custom, 0 },
           PublicTransformInfo{ trt_standard,
                                ZL_StandardTransformID_constant_serial } }) {
        CodecRunInfo run;
        run.transform = transform;
        std::vector<DecodeShard> shards;

        ZL_Report const result = device->chooseDecodeShards(
                poly::span<const CodecRunInfo>{ &run, 1 }, shards);

        EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_temporaryLibraryLimitation)
                << transform.trid;
    }
    EXPECT_EQ(currentDevice(), callerDevice);
}

ZL_Report failWithoutCudaCall(
        const BatchChoices&,
        poly::span<const std::byte>,
        void*,
        size_t,
        FailureOutputs,
        void*)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR(transform_executionFailure, "injected failure");
}

ZL_Report failWithDifferentCudaError(
        const BatchChoices&,
        poly::span<const std::byte>,
        void*,
        size_t,
        FailureOutputs,
        void*)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    cudaStream_t invalidStream = nullptr;
    const cudaError_t injected = cudaStreamCreateWithFlags(&invalidStream, ~0u);
    EXPECT_EQ(injected, cudaErrorInvalidValue);
    if (injected == cudaSuccess && invalidStream != nullptr) {
        (void)cudaStreamDestroy(invalidStream);
    }
    ZL_ERR(transform_executionFailure, "injected cuda failure");
}

TEST(CudaDeviceTest, KeepsAnErrorThatTheCallerLeftPending)
{
    // Neither a host-only launch failure nor a launch that triggers a second,
    // distinct CUDA error may clear the runtime's error slot back to
    // cudaSuccess when the caller already had a pending error. Only a build
    // linking one CUDA runtime observes cross-TU pending-error interference.
    const DecodeKernel failing{ .name   = "failing",
                                .launch = failWithoutCudaCall };
    const std::byte descriptor{};
    uint64_t failure                     = 0;
    uint32_t frameStatus                 = 0;
    uint64_t reports[3]                  = {};
    const std::unique_ptr<Device> device = makeCurrentCudaDevice();
    ASSERT_NE(device, nullptr);
    ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);

    ZL_Report const result = device->defaultStream().launchBatch(
            failing,
            BatchChoices{},
            poly::span<const std::byte>{ &descriptor, 1 },
            nullptr,
            0,
            { .word_d          = &failure,
              .frameStatuses_d = &frameStatus,
              .reports_d       = reports });

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_transform_executionFailure);
    EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidDevice);

    const DecodeKernel failingCuda{ .name   = "failing_cuda",
                                    .launch = failWithDifferentCudaError };
    ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);
    ZL_Report const second = device->defaultStream().launchBatch(
            failingCuda,
            BatchChoices{},
            poly::span<const std::byte>{ &descriptor, 1 },
            nullptr,
            0,
            { .word_d          = &failure,
              .frameStatuses_d = &frameStatus,
              .reports_d       = reports });
    EXPECT_EQ(ZL_errorCode(second), ZL_ErrorCode_transform_executionFailure);
    EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidValue);
}

/// Copies 4 bytes at @p source_d to host memory on @p native and waits.
std::vector<uint8_t> readFourBytes(
        const std::byte* source_d,
        cudaStream_t native)
{
    std::vector<uint8_t> bytes(4);
    ZL_CUDA_CHECK(cudaMemcpyAsync(
            bytes.data(), source_d, 4, cudaMemcpyDeviceToHost, native));
    ZL_CUDA_CHECK(cudaStreamSynchronize(native));
    return bytes;
}

TEST(CudaDeviceTest, BranchesStartAfterTheWorkOfTheirStream)
{
    // The stream is busy when the memset and the fork are enqueued. This fails
    // if a branch copies the buffer before the memset that came before the
    // fork.
    cudaStream_t native = nullptr;
    ZL_CUDA_CHECK(cudaStreamCreateWithFlags(&native, cudaStreamNonBlocking));
    const std::unique_ptr<CUstream_st, StreamDestroy> streamOwner{ native };
    const std::unique_ptr<Device> device = makeCurrentCudaDevice();
    ASSERT_NE(device, nullptr);
    std::optional<Stream> stream;
    ASSERT_FALSE(ZL_isError(device->wrapStream(native, stream)));
    const DevicePtr<std::byte> source_d = deviceAlloc<std::byte>(4);
    const DevicePtr<std::byte> copies_d = deviceAlloc<std::byte>(8);
    ZL_CUDA_CHECK(cudaMemsetAsync(source_d.get(), 0, 4, native));
    ZL_CUDA_CHECK(cudaMemsetAsync(copies_d.get(), 0, 8, native));
    ZL_CUDA_CHECK(cudaLaunchHostFunc(native, holdStream, nullptr));
    ZL_CUDA_CHECK(cudaMemsetAsync(source_d.get(), 7, 4, native));
    std::vector<Stream> branches;

    ASSERT_FALSE(ZL_isError(stream->fork(2, branches)));
    for (size_t i = 0; i < branches.size(); ++i) {
        ZL_CUDA_CHECK(cudaMemcpyAsync(
                copies_d.get() + 4 * i,
                source_d.get(),
                4,
                cudaMemcpyDeviceToDevice,
                static_cast<cudaStream_t>(branches[i].native())));
    }
    ASSERT_FALSE(ZL_isError(stream->join(branches)));

    EXPECT_EQ(
            readFourBytes(copies_d.get(), native), std::vector<uint8_t>(4, 7));
    EXPECT_EQ(
            readFourBytes(copies_d.get() + 4, native),
            std::vector<uint8_t>(4, 7));
}

TEST(CudaDeviceTest, StreamWaitsForEveryBranchAfterJoin)
{
    // The second branch is busy when its memset is enqueued. This fails if
    // work on the stream after the join runs before that memset.
    cudaStream_t native = nullptr;
    ZL_CUDA_CHECK(cudaStreamCreateWithFlags(&native, cudaStreamNonBlocking));
    const std::unique_ptr<CUstream_st, StreamDestroy> streamOwner{ native };
    const std::unique_ptr<Device> device = makeCurrentCudaDevice();
    ASSERT_NE(device, nullptr);
    std::optional<Stream> stream;
    ASSERT_FALSE(ZL_isError(device->wrapStream(native, stream)));
    const DevicePtr<std::byte> outputs_d = deviceAlloc<std::byte>(8);
    ZL_CUDA_CHECK(cudaMemsetAsync(outputs_d.get(), 0, 8, native));
    std::vector<Stream> branches;

    ASSERT_FALSE(ZL_isError(stream->fork(2, branches)));
    const auto first  = static_cast<cudaStream_t>(branches[0].native());
    const auto second = static_cast<cudaStream_t>(branches[1].native());
    ZL_CUDA_CHECK(cudaMemsetAsync(outputs_d.get(), 8, 4, first));
    ZL_CUDA_CHECK(cudaLaunchHostFunc(second, holdStream, nullptr));
    ZL_CUDA_CHECK(cudaMemsetAsync(outputs_d.get() + 4, 9, 4, second));
    ASSERT_FALSE(ZL_isError(stream->join(branches)));

    EXPECT_EQ(
            readFourBytes(outputs_d.get(), native), std::vector<uint8_t>(4, 8));
    EXPECT_EQ(
            readFourBytes(outputs_d.get() + 4, native),
            std::vector<uint8_t>(4, 9));
}

TEST(CudaDeviceTest, AllocatesCopiesAndFreesInStreamOrder)
{
    // Every operation is enqueued while the stream is busy, and both frees
    // are enqueued before the only wait. This fails if an allocation is
    // misaligned, if a device-to-device copy moves the wrong bytes, if a copy
    // of 0 bytes reaches the runtime, or if an operation leaves stream order.
    constexpr size_t kSize      = 4096;
    constexpr size_t kAlignment = 16;
    std::byte* pinned_h         = nullptr;
    ZL_CUDA_CHECK(cudaMallocHost(&pinned_h, 2 * kSize));
    const std::unique_ptr<std::byte, PinnedFree> host{ pinned_h };
    const poly::span<std::byte> expected{ host.get(), kSize };
    const poly::span<std::byte> actual{ host.get() + kSize, kSize };
    for (size_t i = 0; i < kSize; ++i) {
        expected[i] = static_cast<std::byte>(i * 7);
        actual[i]   = std::byte{ 0 };
    }
    cudaStream_t native = nullptr;
    ZL_CUDA_CHECK(cudaStreamCreateWithFlags(&native, cudaStreamNonBlocking));
    const std::unique_ptr<CUstream_st, StreamDestroy> streamOwner{ native };
    const std::unique_ptr<Device> device = makeCurrentCudaDevice();
    ASSERT_NE(device, nullptr);
    std::optional<Stream> stream;
    ASSERT_FALSE(ZL_isError(device->wrapStream(native, stream)));
    ZL_CUDA_CHECK(cudaLaunchHostFunc(native, holdStream, nullptr));
    void* source_d      = nullptr;
    void* destination_d = nullptr;
    ASSERT_FALSE(ZL_isError(stream->allocate(kSize, kAlignment, source_d)));
    ASSERT_FALSE(
            ZL_isError(stream->allocate(kSize, kAlignment, destination_d)));
    EXPECT_EQ(reinterpret_cast<uintptr_t>(source_d) % kAlignment, 0);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(destination_d) % kAlignment, 0);
    ZL_CUDA_CHECK(cudaMemcpyAsync(
            source_d, expected.data(), kSize, cudaMemcpyHostToDevice, native));
    const std::vector<DeviceToDeviceCopy> copies{
        { .dst_d = static_cast<std::byte*>(destination_d),
          .src_d = static_cast<const std::byte*>(source_d),
          .size  = kSize },
        { .dst_d = nullptr, .src_d = nullptr, .size = 0 },
    };

    ASSERT_FALSE(ZL_isError(stream->copyDeviceToDevice(copies)));
    stream->deallocate(source_d);
    ZL_CUDA_CHECK(cudaMemcpyAsync(
            actual.data(),
            destination_d,
            kSize,
            cudaMemcpyDeviceToHost,
            native));
    stream->deallocate(destination_d);
    ZL_CUDA_CHECK(cudaStreamSynchronize(native));

    EXPECT_EQ(
            std::vector<std::byte>(actual.begin(), actual.end()),
            std::vector<std::byte>(expected.begin(), expected.end()));
}

TEST(CudaDeviceTest, AllocatesNothingForZeroBytes)
{
    // This fails if a 0-byte allocation reaches the runtime or leaves a
    // non-null address that a later free would pass to the runtime.
    const std::unique_ptr<Device> device = makeCurrentCudaDevice();
    ASSERT_NE(device, nullptr);
    const Stream stream = device->defaultStream();
    int sentinel        = 0;
    void* ptr_d         = &sentinel;

    ASSERT_FALSE(ZL_isError(stream.allocate(0, 16, ptr_d)));

    EXPECT_EQ(ptr_d, nullptr);
    stream.deallocate(ptr_d);
}

TEST(CudaDeviceTest, ReportsAFailedAllocationAndLeavesNoCudaError)
{
    // The device cannot hold this many bytes. The report carries the failure,
    // so the runtime's last error must stay clear.
    const std::unique_ptr<Device> device = makeCurrentCudaDevice();
    ASSERT_NE(device, nullptr);
    const Stream stream = device->defaultStream();
    void* ptr_d         = nullptr;

    const ZL_Report result = stream.allocate(size_t{ 1 } << 60, 1, ptr_d);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_allocation);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST(CudaDeviceTest, WrapsAStreamOfTheCurrentDevice)
{
    // This fails if the device rejects a stream that belongs to the current
    // device, or wraps a different handle.
    const std::unique_ptr<Device> device = makeCurrentCudaDevice();
    ASSERT_NE(device, nullptr);
    cudaStream_t native = nullptr;
    ZL_CUDA_CHECK(cudaStreamCreate(&native));
    std::optional<Stream> stream;

    ZL_Report const result = device->wrapStream(native, stream);

    EXPECT_FALSE(ZL_isError(result));
    ASSERT_TRUE(stream.has_value());
    EXPECT_EQ(stream->native(), static_cast<void*>(native));
    EXPECT_EQ(&stream->device(), device.get());
    ZL_CUDA_CHECK(cudaStreamDestroy(native));
}

TEST(CudaDeviceTest, WrapsTheSpecialDefaultStreams)
{
    // Callers may pass the per-thread or the legacy default stream. This fails
    // if the device check rejects either handle.
    const std::unique_ptr<Device> device = makeCurrentCudaDevice();
    ASSERT_NE(device, nullptr);

    for (cudaStream_t const native :
         { cudaStreamPerThread, cudaStreamLegacy }) {
        std::optional<Stream> stream;
        ZL_Report const result = device->wrapStream(native, stream);
        EXPECT_FALSE(ZL_isError(result))
                << ZL_ErrorCode_toString(ZL_errorCode(result));
        EXPECT_TRUE(stream.has_value());
    }
}

/**
 * The memory pool of @p ptr_d, a live stream-ordered allocation. The CUDA
 * runtime has no query for it, so this calls the driver's
 * cuPointerGetAttribute through the runtime's driver entry point.
 */
cudaMemPool_t poolOf(const void* ptr_d)
{
    PFN_cuPointerGetAttribute_v4000 getAttribute = nullptr;
    cudaDriverEntryPointQueryResult found = cudaDriverEntryPointSymbolNotFound;
    ZL_CUDA_CHECK(cudaGetDriverEntryPointByVersion(
            "cuPointerGetAttribute",
            reinterpret_cast<void**>(&getAttribute),
            4000,
            cudaEnableDefault,
            &found));
    if (found != cudaDriverEntryPointSuccess || getAttribute == nullptr) {
        ADD_FAILURE() << "The driver has no cuPointerGetAttribute";
        return nullptr;
    }
    CUmemoryPool pool = nullptr;
    EXPECT_EQ(
            getAttribute(
                    &pool,
                    CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE,
                    reinterpret_cast<CUdeviceptr>(ptr_d)),
            CUDA_SUCCESS);
    return pool;
}

uint64_t poolAttribute(cudaMemPool_t pool, cudaMemPoolAttr attribute)
{
    uint64_t value = 0;
    ZL_CUDA_CHECK(cudaMemPoolGetAttribute(pool, attribute, &value));
    return value;
}

TEST(CudaDeviceTest, AllocatesFromAPrivatePoolThatKeepsFreedMemory)
{
    // A pool with the default release threshold of 0 returns freed memory to
    // the driver at the next synchronization.
    constexpr size_t kSize = size_t{ 1 } << 20;
    cudaStream_t native    = nullptr;
    ZL_CUDA_CHECK(cudaStreamCreateWithFlags(&native, cudaStreamNonBlocking));
    const std::unique_ptr<CUstream_st, StreamDestroy> streamOwner{ native };
    const std::unique_ptr<Device> device = makeCurrentCudaDevice();
    ASSERT_NE(device, nullptr);
    std::optional<Stream> stream;
    ASSERT_FALSE(ZL_isError(device->wrapStream(native, stream)));
    cudaMemPool_t defaultPool = nullptr;
    ZL_CUDA_CHECK(cudaDeviceGetDefaultMemPool(&defaultPool, currentDevice()));
    void* block_d = nullptr;

    ASSERT_FALSE(ZL_isError(stream->allocate(kSize, 256, block_d)));
    const cudaMemPool_t pool = poolOf(block_d);
    stream->deallocate(block_d);
    ZL_CUDA_CHECK(cudaStreamSynchronize(native));

    ASSERT_NE(pool, nullptr);
    EXPECT_NE(pool, defaultPool);
    EXPECT_GE(poolAttribute(pool, cudaMemPoolAttrReservedMemCurrent), kSize);
}

TEST(CudaDeviceTest, LeavesTheDefaultPoolUnchanged)
{
    constexpr size_t kSize = size_t{ 1 } << 20;
    cudaStream_t native    = nullptr;
    ZL_CUDA_CHECK(cudaStreamCreateWithFlags(&native, cudaStreamNonBlocking));
    const std::unique_ptr<CUstream_st, StreamDestroy> streamOwner{ native };
    const std::unique_ptr<Device> device = makeCurrentCudaDevice();
    ASSERT_NE(device, nullptr);
    std::optional<Stream> stream;
    ASSERT_FALSE(ZL_isError(device->wrapStream(native, stream)));
    cudaMemPool_t defaultPool = nullptr;
    ZL_CUDA_CHECK(cudaDeviceGetDefaultMemPool(&defaultPool, currentDevice()));
    const uint64_t thresholdBefore =
            poolAttribute(defaultPool, cudaMemPoolAttrReleaseThreshold);
    const uint64_t usedBefore =
            poolAttribute(defaultPool, cudaMemPoolAttrUsedMemCurrent);
    void* block_d = nullptr;

    ASSERT_FALSE(ZL_isError(stream->allocate(kSize, 256, block_d)));
    const uint64_t usedWhileLive =
            poolAttribute(defaultPool, cudaMemPoolAttrUsedMemCurrent);
    stream->deallocate(block_d);
    ZL_CUDA_CHECK(cudaStreamSynchronize(native));

    EXPECT_EQ(usedWhileLive, usedBefore);
    EXPECT_EQ(
            poolAttribute(defaultPool, cudaMemPoolAttrReleaseThreshold),
            thresholdBefore);
}

TEST(CudaDeviceTest, CapturesAnAllocationAndItsFreeInAGraphThatRunsTwice)
{
    // A per-call provider allocates and frees a block with these two
    // operations. If the process has not allocated on this CUDA device before,
    // the first allocation creates the private pool during a capture in global
    // mode.
    constexpr size_t kSize = 4096;
    std::vector<std::byte> expected(kSize);
    for (size_t i = 0; i < kSize; ++i) {
        expected[i] = static_cast<std::byte>(i * 7);
    }
    const DevicePtr<std::byte> source_d = deviceAlloc<std::byte>(kSize);
    const DevicePtr<std::byte> output_d = deviceAlloc<std::byte>(kSize);
    ZL_CUDA_CHECK(cudaMemcpy(
            source_d.get(), expected.data(), kSize, cudaMemcpyHostToDevice));
    cudaStream_t native = nullptr;
    ZL_CUDA_CHECK(cudaStreamCreateWithFlags(&native, cudaStreamNonBlocking));
    const std::unique_ptr<CUstream_st, StreamDestroy> streamOwner{ native };
    const std::unique_ptr<Device> device = makeCurrentCudaDevice();
    ASSERT_NE(device, nullptr);
    // cudaStreamGetDevice, which wrapStream calls, fails during a capture.
    std::optional<Stream> stream;
    ASSERT_FALSE(ZL_isError(device->wrapStream(native, stream)));

    for (const cudaStreamCaptureMode mode :
         { cudaStreamCaptureModeGlobal, cudaStreamCaptureModeRelaxed }) {
        ZL_CUDA_CHECK(cudaStreamBeginCapture(native, mode));
        void* block_d             = nullptr;
        const ZL_Report allocated = stream->allocate(kSize, 256, block_d);
        ZL_Report copied          = allocated;
        if (!ZL_isError(allocated)) {
            const std::vector<DeviceToDeviceCopy> toBlock{
                { .dst_d = static_cast<std::byte*>(block_d),
                  .src_d = source_d.get(),
                  .size  = kSize },
            };
            const std::vector<DeviceToDeviceCopy> fromBlock{
                { .dst_d = output_d.get(),
                  .src_d = static_cast<const std::byte*>(block_d),
                  .size  = kSize },
            };
            copied = stream->copyDeviceToDevice(toBlock);
            if (!ZL_isError(copied)) {
                copied = stream->copyDeviceToDevice(fromBlock);
            }
            stream->deallocate(block_d);
        }
        cudaGraph_t graph       = nullptr;
        const cudaError_t ended = cudaStreamEndCapture(native, &graph);
        ASSERT_FALSE(ZL_isError(allocated)) << mode;
        ASSERT_FALSE(ZL_isError(copied)) << mode;
        ASSERT_EQ(ended, cudaSuccess)
                << mode << ": " << cudaGetErrorString(ended);
        cudaGraphExec_t exec = nullptr;
        ZL_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        ZL_CUDA_CHECK(cudaGraphDestroy(graph));

        for (int launch = 0; launch < 2; ++launch) {
            std::vector<std::byte> actual(kSize);
            ZL_CUDA_CHECK(cudaMemsetAsync(output_d.get(), 0, kSize, native));
            ZL_CUDA_CHECK(cudaGraphLaunch(exec, native));
            ZL_CUDA_CHECK(cudaMemcpyAsync(
                    actual.data(),
                    output_d.get(),
                    kSize,
                    cudaMemcpyDeviceToHost,
                    native));
            ZL_CUDA_CHECK(cudaStreamSynchronize(native));
            EXPECT_EQ(actual, expected) << mode << ", launch " << launch;
        }
        ZL_CUDA_CHECK(cudaGraphExecDestroy(exec));
    }
}

TEST(CudaDeviceTest, SharesOnePoolAcrossDevices)
{
    // A per-call device, as in ZL_CUDA_decompress, reuses the memory that an
    // earlier destroyed device kept. This fails if each device gets its own
    // pool, or if destroying a device releases the pool memory.
    constexpr size_t kSize = size_t{ 1 } << 20;
    cudaStream_t native    = nullptr;
    ZL_CUDA_CHECK(cudaStreamCreateWithFlags(&native, cudaStreamNonBlocking));
    const std::unique_ptr<CUstream_st, StreamDestroy> streamOwner{ native };
    std::unique_ptr<Device> first = makeCurrentCudaDevice();
    ASSERT_NE(first, nullptr);
    std::optional<Stream> firstStream;
    ASSERT_FALSE(ZL_isError(first->wrapStream(native, firstStream)));
    void* firstBlock_d = nullptr;
    ASSERT_FALSE(ZL_isError(firstStream->allocate(kSize, 256, firstBlock_d)));
    const cudaMemPool_t firstPool = poolOf(firstBlock_d);
    ASSERT_NE(firstPool, nullptr);
    firstStream->deallocate(firstBlock_d);
    ZL_CUDA_CHECK(cudaStreamSynchronize(native));
    firstStream.reset();
    first.reset();
    const uint64_t reservedAfterDestruction =
            poolAttribute(firstPool, cudaMemPoolAttrReservedMemCurrent);

    const std::unique_ptr<Device> second = makeCurrentCudaDevice();
    ASSERT_NE(second, nullptr);
    std::optional<Stream> secondStream;
    ASSERT_FALSE(ZL_isError(second->wrapStream(native, secondStream)));
    void* secondBlock_d = nullptr;
    ASSERT_FALSE(ZL_isError(secondStream->allocate(kSize, 256, secondBlock_d)));
    const cudaMemPool_t secondPool = poolOf(secondBlock_d);
    secondStream->deallocate(secondBlock_d);
    ZL_CUDA_CHECK(cudaStreamSynchronize(native));

    EXPECT_GE(reservedAfterDestruction, kSize);
    EXPECT_EQ(secondPool, firstPool);
}

/// Holds a stream until the test releases it, or for at most 10 seconds, so a
/// test that waits for the stream cannot hang.
struct StreamHold {
    std::promise<void> release;
    std::future<void> released = release.get_future();
    std::atomic<bool> timedOut{ false };
};

void CUDART_CB waitForRelease(void* hold)
{
    StreamHold& self = *static_cast<StreamHold*>(hold);
    if (self.released.wait_for(std::chrono::seconds(10))
        == std::future_status::timeout) {
        self.timedOut = true;
    }
}

TEST(CudaDeviceTest, QueuedWorkUsesAFreedBlockAfterTheDeviceIsDestroyed)
{
    // The hold keeps the stream busy until the device is destroyed, so the
    // memset and the copy through the freed block run after the destruction.
    constexpr size_t kSize = size_t{ 1 } << 20;
    std::byte* pinned_h    = nullptr;
    ZL_CUDA_CHECK(cudaMallocHost(&pinned_h, kSize));
    const std::unique_ptr<std::byte, PinnedFree> actual_h{ pinned_h };
    std::memset(actual_h.get(), 0, kSize);
    cudaStream_t native = nullptr;
    ZL_CUDA_CHECK(cudaStreamCreateWithFlags(&native, cudaStreamNonBlocking));
    const std::unique_ptr<CUstream_st, StreamDestroy> streamOwner{ native };
    std::unique_ptr<Device> device = makeCurrentCudaDevice();
    ASSERT_NE(device, nullptr);
    std::optional<Stream> stream;
    ASSERT_FALSE(ZL_isError(device->wrapStream(native, stream)));
    void* block_d = nullptr;
    ASSERT_FALSE(ZL_isError(stream->allocate(kSize, 256, block_d)));
    StreamHold hold;
    ZL_CUDA_CHECK(cudaLaunchHostFunc(native, waitForRelease, &hold));

    // Nothing from here to the release throws: the host function reads
    // `hold` until then.
    const cudaError_t filled = cudaMemsetAsync(block_d, 0x5a, kSize, native);
    const cudaError_t copied = cudaMemcpyAsync(
            actual_h.get(), block_d, kSize, cudaMemcpyDeviceToHost, native);
    stream->deallocate(block_d);
    device.reset();
    const cudaError_t queued = cudaStreamQuery(native);
    hold.release.set_value();
    ZL_CUDA_CHECK(cudaStreamSynchronize(native));

    EXPECT_EQ(filled, cudaSuccess);
    EXPECT_EQ(copied, cudaSuccess);
    EXPECT_EQ(queued, cudaErrorNotReady);
    EXPECT_FALSE(hold.timedOut);
    EXPECT_EQ(
            std::vector<std::byte>(actual_h.get(), actual_h.get() + kSize),
            std::vector<std::byte>(kSize, std::byte{ 0x5a }));
}

TEST(CudaDeviceTest, KeepsACaptureInGlobalModeValidWhenDestroyed)
{
    // The device allocates before the capture, and is destroyed inside it.
    constexpr size_t kSize              = 4096;
    const DevicePtr<std::byte> output_d = deviceAlloc<std::byte>(4);
    cudaStream_t native                 = nullptr;
    ZL_CUDA_CHECK(cudaStreamCreateWithFlags(&native, cudaStreamNonBlocking));
    const std::unique_ptr<CUstream_st, StreamDestroy> streamOwner{ native };
    std::unique_ptr<Device> device = makeCurrentCudaDevice();
    ASSERT_NE(device, nullptr);
    std::optional<Stream> stream;
    ASSERT_FALSE(ZL_isError(device->wrapStream(native, stream)));
    void* block_d = nullptr;
    ASSERT_FALSE(ZL_isError(stream->allocate(kSize, 256, block_d)));
    stream->deallocate(block_d);
    ZL_CUDA_CHECK(cudaMemsetAsync(output_d.get(), 0, 4, native));
    ZL_CUDA_CHECK(cudaStreamSynchronize(native));

    ZL_CUDA_CHECK(cudaStreamBeginCapture(native, cudaStreamCaptureModeGlobal));
    const cudaError_t filled = cudaMemsetAsync(output_d.get(), 0x5a, 4, native);
    device.reset();
    cudaGraph_t graph       = nullptr;
    const cudaError_t ended = cudaStreamEndCapture(native, &graph);

    ASSERT_EQ(filled, cudaSuccess) << cudaGetErrorString(filled);
    ASSERT_EQ(ended, cudaSuccess) << cudaGetErrorString(ended);
    cudaGraphExec_t exec = nullptr;
    ZL_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    ZL_CUDA_CHECK(cudaGraphDestroy(graph));
    ZL_CUDA_CHECK(cudaGraphLaunch(exec, native));
    EXPECT_EQ(
            readFourBytes(output_d.get(), native),
            std::vector<uint8_t>(4, 0x5a));
    ZL_CUDA_CHECK(cudaGraphExecDestroy(exec));
}

TEST(CudaDeviceTest, CreationAndDestructionKeepPendingCudaErrorAndCurrentDevice)
{
    // Explicit device setup queries hardware/runtime facts without changing
    // currentDevice or clearing a caller's pending CUDA error; destruction
    // makes no CUDA calls. (Only a build linking a single CUDA runtime observes
    // pending-error interference across translation units.)
    const int callerDevice = currentDevice();
    ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);
    {
        const std::unique_ptr<Device> device = makeCurrentCudaDevice();
        ASSERT_NE(device, nullptr);
    }
    EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidDevice);
    EXPECT_EQ(currentDevice(), callerDevice);
}

} // namespace
} // namespace openzl::gpu
