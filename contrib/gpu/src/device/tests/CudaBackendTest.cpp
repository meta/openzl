// Copyright (c) Meta Platforms, Inc. and affiliates.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <memory>
#include <new>
#include <optional>
#include <thread>
#include <type_traits>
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
#include "contrib/gpu/src/device/backend.hpp"
#include "contrib/gpu/src/device/cuda_backend.hpp"
#include "contrib/gpu/src/device/cuda_kernel_table.hpp"
#include "contrib/gpu/src/device/decode_dispatch.hpp"
#include "contrib/gpu/src/device/platform.hpp"
#include "openzl/common/wire_format.h"
#include "openzl/zl_version.h"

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

/// Drains the calling thread's CUDA error slot on scope exit so an early
/// assertion never leaks an injected error into later tests.
struct PendingCudaErrorGuard {
    ~PendingCudaErrorGuard()
    {
        (void)cudaGetLastError();
    }
};

template <typename Fn>
bool loadDriverFn(const char* name, unsigned long long version, Fn& out)
{
    cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
    void* entry                            = nullptr;
    if (cudaGetDriverEntryPointByVersion(
                name, &entry, version, cudaEnableDefault, &status)
                != cudaSuccess
        || status != cudaDriverEntryPointSuccess || entry == nullptr) {
        return false;
    }
    out = reinterpret_cast<std::decay_t<Fn>>(entry);
    return true;
}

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

std::unique_ptr<Device> makeCurrentTestDevice()
{
    Result<std::unique_ptr<Device>> created = makeCudaDevice(currentDevice());
    return created.isError() ? nullptr : std::move(created).value();
}

TEST(CudaBackendTest, MatchesMinArchBuildListConservatively)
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

TEST(CudaBackendTest, MixedTokenizeTransformsKeepDistinctKernelIdentities)
{
    // tokenize_fixed and tokenize_numeric share the same selector function, so
    // the device kernel table must store distinct DecodeKernel records per
    // transform slot to prevent chooseDecodeShards from merging them.
    const DeviceKernelTable table = cudaKernelTable(CudaTarget{ 10, 0, 13000 });
    const auto& fixed   = table.decode[ZL_StandardTransformID_tokenize_fixed];
    const auto& numeric = table.decode[ZL_StandardTransformID_tokenize_numeric];
    ASSERT_FALSE(fixed.empty());
    ASSERT_FALSE(numeric.empty());
    EXPECT_NE(&fixed.front(), &numeric.front());

    const uint8_t fixedHeader[1]   = { 0 };
    const uint8_t numericHeader[1] = { 0 };
    InputStreamInfo fixedInputs[2]{
        { .shape = { .type = ZL_Type_struct, .numElts = 4, .eltWidth = 4 },
          .availableStorage = { 16, 0 } },
        { .shape = { .type = ZL_Type_numeric, .numElts = 8, .eltWidth = 1 },
          .availableStorage = { 8, 0 } },
    };
    InputStreamInfo numericInputs[2]{
        { .shape = { .type = ZL_Type_numeric, .numElts = 4, .eltWidth = 4 },
          .availableStorage = { 16, 0 } },
        { .shape = { .type = ZL_Type_numeric, .numElts = 8, .eltWidth = 1 },
          .availableStorage = { 8, 0 } },
    };
    OutputStreamInfo fixedOutput{
        .shape       = { .type = ZL_Type_struct, .numElts = 8, .eltWidth = 4 },
        .storageSize = { 32, 0 },
    };
    OutputStreamInfo numericOutput{
        .shape       = { .type = ZL_Type_numeric, .numElts = 8, .eltWidth = 4 },
        .storageSize = { 32, 0 },
    };
    CodecRunInfo runs[2]{};
    runs[0].transform = { trt_standard, ZL_StandardTransformID_tokenize_fixed };
    runs[0].frameFormatVersion = ZL_MAX_FORMAT_VERSION;
    runs[0].codecHeader_h = { reinterpret_cast<const std::byte*>(fixedHeader),
                              sizeof(fixedHeader) };
    runs[0].inputs        = fixedInputs;
    runs[0].outputs       = { &fixedOutput, 1 };
    runs[1].transform     = { trt_standard,
                              ZL_StandardTransformID_tokenize_numeric };
    runs[1].frameFormatVersion = ZL_MAX_FORMAT_VERSION;
    runs[1].codecHeader_h = { reinterpret_cast<const std::byte*>(numericHeader),
                              sizeof(numericHeader) };
    runs[1].inputs        = numericInputs;
    runs[1].outputs       = { &numericOutput, 1 };

    std::vector<DecodeShard> shards;
    ASSERT_FALSE(ZL_isError(chooseDecodeShards(table, runs, shards)));
    ASSERT_EQ(shards.size(), 2u);
    EXPECT_NE(shards[0].kernel, shards[1].kernel);
}

TEST(CudaBackendTest, CreatesImmutableDevicePerOrdinalAndValidatesAtBind)
{
    int count = 0;
    ZL_CUDA_CHECK(cudaGetDeviceCount(&count));
    ASSERT_GT(count, 0);

    // Invalid ordinals fail explicitly with parameter_invalid without
    // polluting the caller's CUDA error slot.
    EXPECT_EQ(
            ZL_errorCode(makeCudaDevice(-1).report()),
            ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(cudaPeekAtLastError(), cudaSuccess);
    EXPECT_EQ(
            ZL_errorCode(makeCudaDevice(count).report()),
            ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(cudaPeekAtLastError(), cudaSuccess);

    const DeviceKernelTable baseline = cudaKernelTable();
    constexpr auto kTranspose        = ZL_StandardTransformID_transpose_split;
    constexpr auto kTokFixed         = ZL_StandardTransformID_tokenize_fixed;
    constexpr auto kTokNumeric       = ZL_StandardTransformID_tokenize_numeric;
    std::vector<std::future<void>> workers;
    for (int ordinal = 0; ordinal < count; ++ordinal) {
        workers.push_back(std::async(std::launch::async, [&, ordinal] {
            SCOPED_TRACE(ordinal);
            ZL_CUDA_CHECK(cudaSetDevice(ordinal));
            Result<std::unique_ptr<Device>> created = makeCudaDevice(ordinal);
            ASSERT_FALSE(created.isError())
                    << ZL_ErrorCode_toString(ZL_errorCode(created.report()));
            const std::unique_ptr<Device> device = std::move(created).value();
            EXPECT_EQ(device->id(), DeviceId{ ordinal });
            const CudaStream explicitStream;
            const bool wideStores = transposeSplitWideStoresOnCurrentDevice();
            const bool sectorStores =
                    tokenizeSectorStoresPreferredOnCurrentDevice();
            for (auto native :
                 std::array<cudaStream_t, 4>{ nullptr,
                                              explicitStream.get(),
                                              cudaStreamLegacy,
                                              cudaStreamPerThread }) {
                const Result<Stream> bound = device->bindStream(native);
                ASSERT_FALSE(bound.isError());
                const Stream& stream = bound.value();
                const auto& table    = stream.device().kernelTable();
                EXPECT_EQ(&table, &device->kernelTable());
                EXPECT_EQ(&stream.device(), device.get());
                EXPECT_EQ(stream.deviceId().ordinal, ordinal);
                EXPECT_EQ(
                        table.decode[kTranspose].front().launch
                                != baseline.decode[kTranspose].front().launch,
                        wideStores);
                EXPECT_EQ(
                        table.decode[kTokFixed].front().launch
                                != baseline.decode[kTokFixed].front().launch,
                        sectorStores);
                EXPECT_EQ(
                        table.decode[kTokNumeric].front().launch
                                != baseline.decode[kTokNumeric].front().launch,
                        sectorStores);
            }
            EXPECT_EQ(currentDevice(), ordinal);
        }));
    }
    for (auto& worker : workers) {
        worker.get();
    }

    if (count >= 2) {
        const int callerDev = currentDevice();
        const int otherDev  = (callerDev + 1) % count;
        // Creating a Device for otherDev must not switch the current GPU.
        Result<std::unique_ptr<Device>> otherCreated = makeCudaDevice(otherDev);
        ASSERT_FALSE(otherCreated.isError());
        EXPECT_EQ(currentDevice(), callerDev);
        // Binding on otherDev while callerDev is current must fail with
        // parameter_invalid without changing the current device.
        const Result<Stream> wrongGpu =
                otherCreated.value()->bindStream(nullptr);
        EXPECT_EQ(
                ZL_errorCode(wrongGpu.report()),
                ZL_ErrorCode_parameter_invalid);
        EXPECT_EQ(currentDevice(), callerDev);
    }
}

TEST(CudaBackendTest, PreservesPendingCudaErrorOnSetupAndBind)
{
    // Only a build linking one CUDA runtime observes cross-TU error-slot
    // interference.
    const int ordinal = currentDevice();
    int count         = 0;
    ZL_CUDA_CHECK(cudaGetDeviceCount(&count));
    ASSERT_GT(count, 0);

    const std::optional<CudaTarget> expectedTarget = probeCudaTarget(ordinal);
    ASSERT_TRUE(expectedTarget.has_value());

    const PendingCudaErrorGuard clearOnExit;
    ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);
    EXPECT_EQ(probeCudaTarget(ordinal), expectedTarget);
    EXPECT_EQ(probeCurrentCudaTarget(), expectedTarget);
    CudaTarget invalidTarget{};
    EXPECT_EQ(queryCudaTargetStatus(-1, invalidTarget), cudaErrorInvalidDevice);
    EXPECT_EQ(cudaPeekAtLastError(), cudaErrorInvalidDevice);

    Result<std::unique_ptr<Device>> created = makeCudaDevice(ordinal);
    ASSERT_FALSE(created.isError())
            << ZL_ErrorCode_toString(ZL_errorCode(created.report()));
    EXPECT_EQ(cudaPeekAtLastError(), cudaErrorInvalidDevice);
    EXPECT_EQ(currentDevice(), ordinal);
    const std::unique_ptr<Device> device = std::move(created).value();

    for (const int badOrdinal : { -1, count }) {
        EXPECT_EQ(
                ZL_errorCode(makeCudaDevice(badOrdinal).report()),
                ZL_ErrorCode_parameter_invalid);
        EXPECT_EQ(cudaPeekAtLastError(), cudaErrorInvalidDevice);
    }

    const CudaStream native;
    for (cudaStream_t handle : { cudaStream_t{ nullptr }, native.get() }) {
        const Result<Stream> bound = device->bindStream(handle);
        EXPECT_FALSE(bound.isError());
        if (!bound.isError()) {
            EXPECT_EQ(
                    &bound.value().device().kernelTable(),
                    &device->kernelTable());
        }
        EXPECT_EQ(cudaPeekAtLastError(), cudaErrorInvalidDevice);
    }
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
}

TEST(CudaBackendTest, UnboundStreamDoesNotInventOrdinalZero)
{
    const Device unboundDevice{ makeCudaBackend(),
                                DeviceId{},
                                cudaKernelTable() };
    const Stream unbound = unboundDevice.unboundStream();
    EXPECT_EQ(&unbound.device(), &unboundDevice);
    EXPECT_EQ(unbound.native(), nullptr);
    EXPECT_FALSE(unbound.deviceId().isBound());
    EXPECT_FALSE(unbound.deviceId().ordinal.has_value());
    EXPECT_FALSE(unbound.executionContext().has_value());
}

TEST(CudaBackendTest, ForkPreservesBoundDeviceAndKeepsPendingError)
{
    // Only a build that links one CUDA runtime observes pending-error
    // interference across translation units.
    const std::unique_ptr<Device> device = makeCurrentTestDevice();
    ASSERT_NE(device, nullptr);

    const CudaStream native;
    const Result<Stream> bound = device->bindStream(native.get());
    ASSERT_FALSE(bound.isError());
    const Stream& stream = bound.value();
    ASSERT_TRUE(stream.executionContext().has_value());

    const PendingCudaErrorGuard clearOnExit;
    ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);
    ASSERT_EQ(cudaPeekAtLastError(), cudaErrorInvalidDevice);

    std::vector<Stream> branches;
    const ZL_Report forked = stream.fork(2, branches);
    EXPECT_FALSE(ZL_isError(forked));
    EXPECT_EQ(cudaPeekAtLastError(), cudaErrorInvalidDevice);
    if (!ZL_isError(forked)) {
        EXPECT_EQ(branches.size(), 2u);
        for (const Stream& branch : branches) {
            EXPECT_EQ(&branch.device(), device.get());
            EXPECT_EQ(branch.deviceId(), stream.deviceId());
            EXPECT_EQ(
                    &branch.device().kernelTable(),
                    &stream.device().kernelTable());
            EXPECT_EQ(branch.executionContext(), stream.executionContext());
        }
        EXPECT_FALSE(ZL_isError(stream.join(branches)));
    }
    EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidDevice);
}

TEST(CudaBackendTest, InitializesDecodeStatusesInStreamOrder)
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
    const std::unique_ptr<Device> device = makeCurrentTestDevice();
    ASSERT_NE(device, nullptr);
    const Result<Stream> bound = device->bindStream(native);
    ASSERT_FALSE(bound.isError());
    const Stream& stream = bound.value();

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
        const ZL_Report initialized = stream.initializeDecodeStatuses(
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

    ASSERT_FALSE(ZL_isError(stream.initializeDecodeStatuses(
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
        ASSERT_FALSE(ZL_isError(stream.initializeDecodeStatuses(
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

TEST(CudaBackendTest, RejectsCodecsThatItDoesNotImplement)
{
    // No runtime implements custom transforms, and the CUDA device has no
    // constant decoder. This fails if the device chooses a kernel for a run
    // that it cannot decode, or changes the caller's current device.
    const int callerDevice               = currentDevice();
    const std::unique_ptr<Device> device = makeCurrentTestDevice();
    ASSERT_NE(device, nullptr);
    for (const PublicTransformInfo transform :
         { PublicTransformInfo{ trt_custom, 0 },
           PublicTransformInfo{ trt_standard,
                                ZL_StandardTransformID_constant_serial } }) {
        CodecRunInfo run;
        run.transform = transform;
        std::vector<DecodeShard> shards;

        ZL_Report const result = chooseDecodeShards(
                device->kernelTable(),
                poly::span<const CodecRunInfo>{ &run, 1 },
                shards);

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

TEST(CudaBackendTest, KeepsAnErrorThatTheCallerLeftPending)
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
    const std::unique_ptr<Device> device = makeCurrentTestDevice();
    ASSERT_NE(device, nullptr);
    ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);

    ZL_Report const result = device->unboundStream().launchBatch(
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
    ZL_Report const second = device->unboundStream().launchBatch(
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

TEST(CudaBackendTest, BranchesStartAfterTheWorkOfTheirStream)
{
    // The stream is busy when the memset and the fork are enqueued. This fails
    // if a branch copies the buffer before the memset that came before the
    // fork.
    cudaStream_t native = nullptr;
    ZL_CUDA_CHECK(cudaStreamCreateWithFlags(&native, cudaStreamNonBlocking));
    const std::unique_ptr<CUstream_st, StreamDestroy> streamOwner{ native };
    const std::unique_ptr<Device> device = makeCurrentTestDevice();
    ASSERT_NE(device, nullptr);
    const Result<Stream> bound = device->bindStream(native);
    ASSERT_FALSE(bound.isError());
    const Stream& stream                = bound.value();
    const DevicePtr<std::byte> source_d = deviceAlloc<std::byte>(4);
    const DevicePtr<std::byte> copies_d = deviceAlloc<std::byte>(8);
    ZL_CUDA_CHECK(cudaMemsetAsync(source_d.get(), 0, 4, native));
    ZL_CUDA_CHECK(cudaMemsetAsync(copies_d.get(), 0, 8, native));
    ZL_CUDA_CHECK(cudaLaunchHostFunc(native, holdStream, nullptr));
    ZL_CUDA_CHECK(cudaMemsetAsync(source_d.get(), 7, 4, native));
    std::vector<Stream> branches;

    ASSERT_FALSE(ZL_isError(stream.fork(2, branches)));
    for (size_t i = 0; i < branches.size(); ++i) {
        ZL_CUDA_CHECK(cudaMemcpyAsync(
                copies_d.get() + 4 * i,
                source_d.get(),
                4,
                cudaMemcpyDeviceToDevice,
                static_cast<cudaStream_t>(branches[i].native())));
    }
    ASSERT_FALSE(ZL_isError(stream.join(branches)));

    EXPECT_EQ(
            readFourBytes(copies_d.get(), native), std::vector<uint8_t>(4, 7));
    EXPECT_EQ(
            readFourBytes(copies_d.get() + 4, native),
            std::vector<uint8_t>(4, 7));
}

TEST(CudaBackendTest, StreamWaitsForEveryBranchAfterJoin)
{
    // The second branch is busy when its memset is enqueued. This fails if
    // work on the stream after the join runs before that memset.
    cudaStream_t native = nullptr;
    ZL_CUDA_CHECK(cudaStreamCreateWithFlags(&native, cudaStreamNonBlocking));
    const std::unique_ptr<CUstream_st, StreamDestroy> streamOwner{ native };
    const std::unique_ptr<Device> device = makeCurrentTestDevice();
    ASSERT_NE(device, nullptr);
    const Result<Stream> bound = device->bindStream(native);
    ASSERT_FALSE(bound.isError());
    const Stream& stream                 = bound.value();
    const DevicePtr<std::byte> outputs_d = deviceAlloc<std::byte>(8);
    ZL_CUDA_CHECK(cudaMemsetAsync(outputs_d.get(), 0, 8, native));
    std::vector<Stream> branches;

    ASSERT_FALSE(ZL_isError(stream.fork(2, branches)));
    const auto first  = static_cast<cudaStream_t>(branches[0].native());
    const auto second = static_cast<cudaStream_t>(branches[1].native());
    ZL_CUDA_CHECK(cudaMemsetAsync(outputs_d.get(), 8, 4, first));
    ZL_CUDA_CHECK(cudaLaunchHostFunc(second, holdStream, nullptr));
    ZL_CUDA_CHECK(cudaMemsetAsync(outputs_d.get() + 4, 9, 4, second));
    ASSERT_FALSE(ZL_isError(stream.join(branches)));

    EXPECT_EQ(
            readFourBytes(outputs_d.get(), native), std::vector<uint8_t>(4, 8));
    EXPECT_EQ(
            readFourBytes(outputs_d.get() + 4, native),
            std::vector<uint8_t>(4, 9));
}

TEST(CudaBackendTest, AllocatesCopiesAndFreesInStreamOrder)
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
    const std::unique_ptr<Device> device = makeCurrentTestDevice();
    ASSERT_NE(device, nullptr);
    const Result<Stream> bound = device->bindStream(native);
    ASSERT_FALSE(bound.isError());
    const Stream& stream = bound.value();
    ZL_CUDA_CHECK(cudaLaunchHostFunc(native, holdStream, nullptr));
    void* source_d      = nullptr;
    void* destination_d = nullptr;
    ASSERT_FALSE(ZL_isError(stream.allocate(kSize, kAlignment, source_d)));
    ASSERT_FALSE(ZL_isError(stream.allocate(kSize, kAlignment, destination_d)));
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

    ASSERT_FALSE(ZL_isError(stream.copyDeviceToDevice(copies)));
    stream.deallocate(source_d);
    ZL_CUDA_CHECK(cudaMemcpyAsync(
            actual.data(),
            destination_d,
            kSize,
            cudaMemcpyDeviceToHost,
            native));
    stream.deallocate(destination_d);
    ZL_CUDA_CHECK(cudaStreamSynchronize(native));

    EXPECT_EQ(
            std::vector<std::byte>(actual.begin(), actual.end()),
            std::vector<std::byte>(expected.begin(), expected.end()));
}

TEST(CudaBackendTest, AllocatesNothingForZeroBytes)
{
    // This fails if a 0-byte allocation reaches the runtime or leaves a
    // non-null address that a later free would pass to the runtime.
    const std::unique_ptr<Device> device = makeCurrentTestDevice();
    ASSERT_NE(device, nullptr);
    const Stream stream = device->unboundStream();
    int sentinel        = 0;
    void* ptr_d         = &sentinel;

    ASSERT_FALSE(ZL_isError(stream.allocate(0, 16, ptr_d)));

    EXPECT_EQ(ptr_d, nullptr);
    stream.deallocate(ptr_d);
}

TEST(CudaBackendTest, ReportsAFailedAllocationAndLeavesNoCudaError)
{
    // The device cannot hold this many bytes. The report carries the failure,
    // so the runtime's last error must stay clear.
    const std::unique_ptr<Device> device = makeCurrentTestDevice();
    ASSERT_NE(device, nullptr);
    const Stream stream = device->unboundStream();
    void* ptr_d         = nullptr;

    const ZL_Report result = stream.allocate(size_t{ 1 } << 60, 1, ptr_d);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_allocation);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST(CudaBackendTest, WrapsAStreamOfTheCurrentDevice)
{
    // This fails if the device rejects a stream that belongs to the current
    // device, or wraps a different handle.
    const std::unique_ptr<Device> device = makeCurrentTestDevice();
    ASSERT_NE(device, nullptr);
    cudaStream_t native = nullptr;
    ZL_CUDA_CHECK(cudaStreamCreate(&native));

    const Result<Stream> result = device->bindStream(native);

    ASSERT_FALSE(result.isError());
    EXPECT_EQ(result.value().native(), static_cast<void*>(native));
    EXPECT_EQ(&result.value().device(), device.get());
    EXPECT_EQ(result.value().deviceId().ordinal, currentDevice());
    ZL_CUDA_CHECK(cudaStreamDestroy(native));
}

TEST(CudaBackendTest, WrapsTheSpecialDefaultStreams)
{
    // Callers may pass the per-thread or the legacy default stream. This fails
    // if the device check rejects either handle.
    const std::unique_ptr<Device> device = makeCurrentTestDevice();
    ASSERT_NE(device, nullptr);

    for (cudaStream_t const native :
         { cudaStreamPerThread, cudaStreamLegacy }) {
        const Result<Stream> result = device->bindStream(native);
        EXPECT_FALSE(result.isError())
                << ZL_ErrorCode_toString(ZL_errorCode(result.report()));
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

TEST(CudaBackendTest, AllocatesFromAPrivatePoolThatKeepsFreedMemory)
{
    // A pool with the default release threshold of 0 returns freed memory to
    // the driver at the next synchronization.
    constexpr size_t kSize = size_t{ 1 } << 20;
    cudaStream_t native    = nullptr;
    ZL_CUDA_CHECK(cudaStreamCreateWithFlags(&native, cudaStreamNonBlocking));
    const std::unique_ptr<CUstream_st, StreamDestroy> streamOwner{ native };
    const std::unique_ptr<Device> device = makeCurrentTestDevice();
    ASSERT_NE(device, nullptr);
    const Result<Stream> bound = device->bindStream(native);
    ASSERT_FALSE(bound.isError());
    const Stream& stream      = bound.value();
    cudaMemPool_t defaultPool = nullptr;
    ZL_CUDA_CHECK(cudaDeviceGetDefaultMemPool(&defaultPool, currentDevice()));
    void* block_d = nullptr;

    ASSERT_FALSE(ZL_isError(stream.allocate(kSize, 256, block_d)));
    const cudaMemPool_t pool = poolOf(block_d);
    stream.deallocate(block_d);
    ZL_CUDA_CHECK(cudaStreamSynchronize(native));

    ASSERT_NE(pool, nullptr);
    EXPECT_NE(pool, defaultPool);
    EXPECT_GE(poolAttribute(pool, cudaMemPoolAttrReservedMemCurrent), kSize);
}

TEST(CudaBackendTest, LeavesTheDefaultPoolUnchanged)
{
    constexpr size_t kSize = size_t{ 1 } << 20;
    cudaStream_t native    = nullptr;
    ZL_CUDA_CHECK(cudaStreamCreateWithFlags(&native, cudaStreamNonBlocking));
    const std::unique_ptr<CUstream_st, StreamDestroy> streamOwner{ native };
    const std::unique_ptr<Device> device = makeCurrentTestDevice();
    ASSERT_NE(device, nullptr);
    const Result<Stream> bound = device->bindStream(native);
    ASSERT_FALSE(bound.isError());
    const Stream& stream      = bound.value();
    cudaMemPool_t defaultPool = nullptr;
    ZL_CUDA_CHECK(cudaDeviceGetDefaultMemPool(&defaultPool, currentDevice()));
    const uint64_t thresholdBefore =
            poolAttribute(defaultPool, cudaMemPoolAttrReleaseThreshold);
    const uint64_t usedBefore =
            poolAttribute(defaultPool, cudaMemPoolAttrUsedMemCurrent);
    void* block_d = nullptr;

    ASSERT_FALSE(ZL_isError(stream.allocate(kSize, 256, block_d)));
    const uint64_t usedWhileLive =
            poolAttribute(defaultPool, cudaMemPoolAttrUsedMemCurrent);
    stream.deallocate(block_d);
    ZL_CUDA_CHECK(cudaStreamSynchronize(native));

    EXPECT_EQ(usedWhileLive, usedBefore);
    EXPECT_EQ(
            poolAttribute(defaultPool, cudaMemPoolAttrReleaseThreshold),
            thresholdBefore);
}

TEST(CudaBackendTest, CapturesAnAllocationAndItsFreeInAGraphThatRunsTwice)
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
    const std::unique_ptr<Device> device = makeCurrentTestDevice();
    ASSERT_NE(device, nullptr);
    // cudaStreamGetDevice, which bindStream calls, fails during a capture.
    const Result<Stream> bound = device->bindStream(native);
    ASSERT_FALSE(bound.isError());
    const Stream& stream = bound.value();

    for (const cudaStreamCaptureMode mode :
         { cudaStreamCaptureModeGlobal, cudaStreamCaptureModeRelaxed }) {
        ZL_CUDA_CHECK(cudaStreamBeginCapture(native, mode));
        void* block_d             = nullptr;
        const ZL_Report allocated = stream.allocate(kSize, 256, block_d);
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
            copied = stream.copyDeviceToDevice(toBlock);
            if (!ZL_isError(copied)) {
                copied = stream.copyDeviceToDevice(fromBlock);
            }
            stream.deallocate(block_d);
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

TEST(CudaBackendTest, SharesOnePoolAcrossBackends)
{
    // A per-call backend, as in ZL_CUDA_decompress, reuses the memory that an
    // earlier destroyed backend kept. This fails if each backend gets its own
    // pool, or if destroying a backend releases the pool memory.
    constexpr size_t kSize = size_t{ 1 } << 20;
    cudaStream_t native    = nullptr;
    ZL_CUDA_CHECK(cudaStreamCreateWithFlags(&native, cudaStreamNonBlocking));
    const std::unique_ptr<CUstream_st, StreamDestroy> streamOwner{ native };
    std::unique_ptr<Device> first = makeCurrentTestDevice();
    ASSERT_NE(first, nullptr);
    void* firstBlock_d      = nullptr;
    cudaMemPool_t firstPool = nullptr;
    {
        const Result<Stream> firstBound = first->bindStream(native);
        ASSERT_FALSE(firstBound.isError());
        const Stream& firstStream = firstBound.value();
        ASSERT_FALSE(
                ZL_isError(firstStream.allocate(kSize, 256, firstBlock_d)));
        firstPool = poolOf(firstBlock_d);
        ASSERT_NE(firstPool, nullptr);
        firstStream.deallocate(firstBlock_d);
        ZL_CUDA_CHECK(cudaStreamSynchronize(native));
    }
    first.reset();
    const uint64_t reservedAfterDestruction =
            poolAttribute(firstPool, cudaMemPoolAttrReservedMemCurrent);

    const std::unique_ptr<Device> second = makeCurrentTestDevice();
    ASSERT_NE(second, nullptr);
    const Result<Stream> secondBound = second->bindStream(native);
    ASSERT_FALSE(secondBound.isError());
    const Stream& secondStream = secondBound.value();
    void* secondBlock_d        = nullptr;
    ASSERT_FALSE(ZL_isError(secondStream.allocate(kSize, 256, secondBlock_d)));
    const cudaMemPool_t secondPool = poolOf(secondBlock_d);
    secondStream.deallocate(secondBlock_d);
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

TEST(CudaBackendTest, QueuedWorkUsesAFreedBlockAfterTheDeviceIsDestroyed)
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
    std::unique_ptr<Device> device = makeCurrentTestDevice();
    ASSERT_NE(device, nullptr);
    const Result<Stream> bound = device->bindStream(native);
    ASSERT_FALSE(bound.isError());
    const Stream& stream = bound.value();
    void* block_d        = nullptr;
    ASSERT_FALSE(ZL_isError(stream.allocate(kSize, 256, block_d)));
    StreamHold hold;
    ZL_CUDA_CHECK(cudaLaunchHostFunc(native, waitForRelease, &hold));

    // Nothing from here to the release throws: the host function reads
    // `hold` until then.
    const cudaError_t filled = cudaMemsetAsync(block_d, 0x5a, kSize, native);
    const cudaError_t copied = cudaMemcpyAsync(
            actual_h.get(), block_d, kSize, cudaMemcpyDeviceToHost, native);
    stream.deallocate(block_d);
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

TEST(CudaBackendTest, KeepsACaptureInGlobalModeValidWhenDestroyed)
{
    // The device allocates before the capture, and is destroyed inside it.
    constexpr size_t kSize              = 4096;
    const DevicePtr<std::byte> output_d = deviceAlloc<std::byte>(4);
    cudaStream_t native                 = nullptr;
    ZL_CUDA_CHECK(cudaStreamCreateWithFlags(&native, cudaStreamNonBlocking));
    const std::unique_ptr<CUstream_st, StreamDestroy> streamOwner{ native };
    std::unique_ptr<Device> device = makeCurrentTestDevice();
    ASSERT_NE(device, nullptr);
    const Result<Stream> bound = device->bindStream(native);
    ASSERT_FALSE(bound.isError());
    const Stream& stream = bound.value();
    void* block_d        = nullptr;
    ASSERT_FALSE(ZL_isError(stream.allocate(kSize, 256, block_d)));
    stream.deallocate(block_d);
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

TEST(CudaBackendTest, CreationKeepsPendingCudaErrorAndCurrentDevice)
{
    // Stateless backend creation and destruction must not access the CUDA
    // runtime. Only a build that links one CUDA runtime observes pending-error
    // interference across translation units.
    const int callerDevice = currentDevice();
    const PendingCudaErrorGuard clearOnExit;
    ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);
    {
        const std::unique_ptr<Backend> backend = makeCudaBackend();
        ASSERT_NE(backend, nullptr);
    }
    EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidDevice);
    EXPECT_EQ(currentDevice(), callerDevice);
}

TEST(CudaBackendTest, RejectsExplicitStreamFromAnotherContextOnSameGpu)
{
    // Two distinct CUDA contexts on the same physical GPU must not bind each
    // other's explicit streams.
    const int dev   = currentDevice();
    int computeMode = cudaComputeModeDefault;
    ZL_CUDA_CHECK(
            cudaDeviceGetAttribute(&computeMode, cudaDevAttrComputeMode, dev));
    if (computeMode != cudaComputeModeDefault) {
        GTEST_SKIP() << "Secondary context test requires default compute mode";
    }
    ZL_CUDA_CHECK(cudaFree(nullptr));

    PFN_cuCtxCreate_v3020 createCtx    = nullptr;
    PFN_cuCtxPushCurrent_v4000 pushCtx = nullptr;
    PFN_cuCtxPopCurrent_v4000 popCtx   = nullptr;
    PFN_cuCtxDestroy_v4000 destroyCtx  = nullptr;
    ASSERT_TRUE(loadDriverFn("cuCtxCreate", 3020, createCtx));
    ASSERT_TRUE(loadDriverFn("cuCtxPushCurrent", 4000, pushCtx));
    ASSERT_TRUE(loadDriverFn("cuCtxPopCurrent", 4000, popCtx));
    ASSERT_TRUE(loadDriverFn("cuCtxDestroy", 4000, destroyCtx));

    CUcontext secondaryCtx = nullptr;
    ASSERT_EQ(createCtx(&secondaryCtx, 0, dev), CUDA_SUCCESS);
    cudaStream_t secondaryStream = nullptr;
    struct SecondaryGuard {
        PFN_cuCtxPushCurrent_v4000 push;
        PFN_cuCtxPopCurrent_v4000 pop;
        PFN_cuCtxDestroy_v4000 destroy;
        CUcontext ctx        = nullptr;
        cudaStream_t* stream = nullptr;
        bool pushed          = false;
        ~SecondaryGuard()
        {
            if (stream != nullptr && *stream != nullptr) {
                if (!pushed && push(ctx) == CUDA_SUCCESS) {
                    pushed = true;
                }
                if (pushed) {
                    (void)cudaStreamDestroy(*stream);
                    *stream = nullptr;
                }
            }
            if (pushed) {
                CUcontext popped = nullptr;
                (void)pop(&popped);
                pushed = false;
            }
            if (ctx != nullptr) {
                (void)destroy(ctx);
            }
        }
    } guard{
        pushCtx, popCtx, destroyCtx, secondaryCtx, &secondaryStream, true
    };

    ZL_CUDA_CHECK(
            cudaStreamCreateWithFlags(&secondaryStream, cudaStreamNonBlocking));
    CUcontext popped = nullptr;
    ASSERT_EQ(popCtx(&popped), CUDA_SUCCESS);
    guard.pushed = false;
    ASSERT_EQ(popped, secondaryCtx);

    const std::unique_ptr<Device> device = makeCurrentTestDevice();
    ASSERT_NE(device, nullptr);

    // Primary context is current on the same GPU; binding secondaryStream must
    // fail with parameter_invalid without leaving a CUDA error pending.
    const Result<Stream> primaryBound = device->bindStream(nullptr);
    ASSERT_FALSE(primaryBound.isError());
    const std::optional<ExecutionContextId> primaryCtxId =
            primaryBound.value().executionContext();
    ASSERT_TRUE(primaryCtxId.has_value());

    const Result<Stream> mismatched = device->bindStream(secondaryStream);
    EXPECT_TRUE(mismatched.isError());
    EXPECT_EQ(
            ZL_errorCode(mismatched.report()), ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(cudaPeekAtLastError(), cudaSuccess);

    // Switching to secondaryCtx on the same GPU allows binding secondaryStream
    // and reports a distinct execution context identity.
    ASSERT_EQ(pushCtx(secondaryCtx), CUDA_SUCCESS);
    guard.pushed                 = true;
    const Result<Stream> matched = device->bindStream(secondaryStream);
    ASSERT_FALSE(matched.isError())
            << ZL_ErrorCode_toString(ZL_errorCode(matched.report()));
    EXPECT_EQ(matched.value().deviceId(), DeviceId{ dev });
    EXPECT_EQ(matched.value().native(), secondaryStream);
    const std::optional<ExecutionContextId> secondaryCtxId =
            matched.value().executionContext();
    ASSERT_TRUE(secondaryCtxId.has_value());
    EXPECT_NE(*secondaryCtxId, *primaryCtxId);
}

TEST(CudaBackendTest,
     GreenContextIdentityDistinguishesPrimaryAndRecreatedContexts)
{
    const int dev   = currentDevice();
    int computeMode = cudaComputeModeDefault;
    ZL_CUDA_CHECK(
            cudaDeviceGetAttribute(&computeMode, cudaDevAttrComputeMode, dev));
    if (computeMode != cudaComputeModeDefault) {
        GTEST_SKIP() << "Green context test requires default compute mode";
    }
    ZL_CUDA_CHECK(cudaFree(nullptr));

    PFN_cuDeviceGetDevResource_v12040 getDevResource = nullptr;
    PFN_cuDevSmResourceSplitByCount_v12040 splitSm   = nullptr;
    PFN_cuDevResourceGenerateDesc_v12040 genDesc     = nullptr;
    PFN_cuGreenCtxCreate_v12040 createGreen          = nullptr;
    PFN_cuGreenCtxDestroy_v12040 destroyGreen        = nullptr;
    PFN_cuCtxFromGreenCtx_v12040 fromGreen           = nullptr;
    PFN_cuGreenCtxStreamCreate_v12050 createStream   = nullptr;
    PFN_cuCtxPushCurrent_v4000 pushCtx               = nullptr;
    PFN_cuCtxPopCurrent_v4000 popCtx                 = nullptr;
    PFN_cuCtxGetId_v12000 getCtxId                   = nullptr;
    if (!loadDriverFn("cuDeviceGetDevResource", 12040, getDevResource)
        || !loadDriverFn("cuDevSmResourceSplitByCount", 12040, splitSm)
        || !loadDriverFn("cuDevResourceGenerateDesc", 12040, genDesc)
        || !loadDriverFn("cuGreenCtxCreate", 12040, createGreen)
        || !loadDriverFn("cuGreenCtxDestroy", 12040, destroyGreen)
        || !loadDriverFn("cuCtxFromGreenCtx", 12040, fromGreen)
        || !loadDriverFn("cuGreenCtxStreamCreate", 12050, createStream)
        || !loadDriverFn("cuCtxPushCurrent", 4000, pushCtx)
        || !loadDriverFn("cuCtxPopCurrent", 4000, popCtx)
        || !loadDriverFn("cuCtxGetId", 12000, getCtxId)) {
        GTEST_SKIP() << "CUDA driver green context entry points unavailable";
    }

    CUdevResource smRes{};
    const CUresult resQuery =
            getDevResource(dev, &smRes, CU_DEV_RESOURCE_TYPE_SM);
    if (resQuery == CUDA_ERROR_NOT_SUPPORTED || smRes.sm.smCount < 2) {
        GTEST_SKIP() << "Device does not support SM green context partitions";
    }
    ASSERT_EQ(resQuery, CUDA_SUCCESS);

    const std::unique_ptr<Device> device = makeCurrentTestDevice();
    ASSERT_NE(device, nullptr);
    const CudaStream primaryStream;
    auto queryId = [&](cudaStream_t s) -> ExecutionContextId {
        const Result<Stream> b = device->bindStream(s);
        EXPECT_FALSE(b.isError());
        if (b.isError()) {
            return ExecutionContextId{};
        }
        EXPECT_TRUE(b.value().executionContext().has_value());
        return b.value().executionContext().value_or(ExecutionContextId{});
    };
    const ExecutionContextId primaryId = queryId(primaryStream.get());
    ASSERT_NE(primaryId.primary, 0u);
    EXPECT_EQ(primaryId.secondary, 0u);

    struct GreenScope {
        PFN_cuCtxPopCurrent_v4000 pop;
        PFN_cuGreenCtxDestroy_v12040 destroy;
        CUgreenCtx green      = nullptr;
        CUcontext converted   = nullptr;
        unsigned long long id = 0;
        cudaStream_t stream   = nullptr;
        bool pushed           = false;
        ~GreenScope()
        {
            if (stream != nullptr) {
                (void)cudaStreamDestroy(stream);
            }
            if (pushed) {
                CUcontext popped = nullptr;
                (void)pop(&popped);
            }
            if (green != nullptr) {
                (void)destroy(green);
            }
        }
    };
    auto createScope = [&](GreenScope& out) -> CUresult {
        CUdevResource split[2]{};
        CUdevResource rem{};
        unsigned int groups = 1;
        CUresult r =
                splitSm(split,
                        &groups,
                        &smRes,
                        &rem,
                        0,
                        smRes.sm.smCount < 8u ? smRes.sm.smCount : 8u);
        if (r != CUDA_SUCCESS || groups == 0) {
            return r == CUDA_SUCCESS ? CUDA_ERROR_NOT_SUPPORTED : r;
        }
        CUdevResourceDesc desc = nullptr;
        if ((r = genDesc(&desc, &split[0], 1)) != CUDA_SUCCESS
            || (r = createGreen(
                        &out.green, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM))
                    != CUDA_SUCCESS
            || (r = fromGreen(&out.converted, out.green)) != CUDA_SUCCESS
            || (r = getCtxId(out.converted, &out.id)) != CUDA_SUCCESS) {
            return r;
        }
        return createStream(&out.stream, out.green, CU_STREAM_NON_BLOCKING, 0);
    };

    ExecutionContextId firstGreenId{};
    {
        GreenScope gA{ popCtx, destroyGreen };
        const CUresult r = createScope(gA);
        if (r == CUDA_ERROR_NOT_SUPPORTED) {
            GTEST_SKIP() << "Green context creation unsupported on this GPU";
        }
        ASSERT_EQ(r, CUDA_SUCCESS);
        EXPECT_EQ(
                ZL_errorCode(device->bindStream(gA.stream).report()),
                ZL_ErrorCode_parameter_invalid);

        ASSERT_EQ(pushCtx(gA.converted), CUDA_SUCCESS);
        gA.pushed    = true;
        firstGreenId = queryId(gA.stream);
        EXPECT_EQ(firstGreenId, queryId(nullptr));
        EXPECT_NE(firstGreenId, primaryId);
        EXPECT_EQ(firstGreenId.secondary, static_cast<uint64_t>(gA.id));
        EXPECT_EQ(
                ZL_errorCode(device->bindStream(primaryStream.get()).report()),
                ZL_ErrorCode_parameter_invalid);
        EXPECT_EQ(
                ZL_errorCode(device->bindStream(cudaStreamPerThread).report()),
                ZL_ErrorCode_parameter_invalid);
    }
    {
        GreenScope gB{ popCtx, destroyGreen };
        ASSERT_EQ(createScope(gB), CUDA_SUCCESS);
        ASSERT_EQ(pushCtx(gB.converted), CUDA_SUCCESS);
        gB.pushed                              = true;
        const ExecutionContextId secondGreenId = queryId(gB.stream);
        EXPECT_NE(secondGreenId, primaryId);
        EXPECT_NE(secondGreenId, firstGreenId);
        EXPECT_EQ(secondGreenId.secondary, static_cast<uint64_t>(gB.id));
    }
}

TEST(CudaBackendTest, BindsSpecialStreamsAndCrossThreadPrimaryStream)
{
    const int dev = currentDevice();
    if (dev != 0) {
        GTEST_SKIP() << "Fresh-worker uninitialized-context test requires "
                        "device 0";
    }
    PFN_cuCtxGetCurrent_v4000 getCurrentCtx = nullptr;
    ASSERT_TRUE(loadDriverFn("cuCtxGetCurrent", 4000, getCurrentCtx));

    const CudaStream primaryStream;
    const std::unique_ptr<Device> device = makeCurrentTestDevice();
    ASSERT_NE(device, nullptr);
    const Result<Stream> mainBound = device->bindStream(primaryStream.get());
    ASSERT_FALSE(mainBound.isError());
    const std::optional<ExecutionContextId> mainCtxId =
            mainBound.value().executionContext();
    ASSERT_TRUE(mainCtxId.has_value());

    for (cudaStream_t handle : { static_cast<cudaStream_t>(nullptr),
                                 cudaStreamLegacy,
                                 cudaStreamPerThread,
                                 primaryStream.get() }) {
        CUresult beforeRes  = CUDA_ERROR_UNKNOWN;
        CUcontext beforeCtx = nullptr;
        ZL_ErrorCode code   = ZL_ErrorCode_GENERIC;
        std::optional<ExecutionContextId> workerCtxId;
        std::thread([&]() {
            beforeRes                  = getCurrentCtx(&beforeCtx);
            const Result<Stream> bound = device->bindStream(handle);
            code = bound.isError() ? ZL_errorCode(bound.report())
                                   : ZL_ErrorCode_no_error;
            if (!bound.isError()) {
                workerCtxId = bound.value().executionContext();
            }
        }).join();
        EXPECT_EQ(beforeRes, CUDA_SUCCESS);
        EXPECT_EQ(beforeCtx, nullptr);
        EXPECT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
        EXPECT_EQ(workerCtxId, mainCtxId);
    }
}

TEST(CudaBackendTest, PreservesPendingCudaErrorOnPlatformAndGatherFailures)
{
    // Clean-entry failures clear our own runtime error slot, while dirty-entry
    // failures never consume the caller's pre-existing pending CUDA error
    // (observable across TUs only when linking one CUDA runtime).
    const CudaStream native;
    const std::unique_ptr<Device> device = makeCurrentTestDevice();
    ASSERT_NE(device, nullptr);
    const Result<Stream> bound = device->bindStream(native.get());
    ASSERT_FALSE(bound.isError());
    const Stream& stream = bound.value();

    void* ptr_d = nullptr;
    EXPECT_EQ(
            ZL_errorCode(stream.allocate(
                    std::numeric_limits<size_t>::max() / 2, 256, ptr_d)),
            ZL_ErrorCode_allocation);
    EXPECT_EQ(cudaPeekAtLastError(), cudaSuccess);

    const PendingCudaErrorGuard clearOnExit;
    ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);
    EXPECT_EQ(
            ZL_errorCode(stream.allocate(
                    std::numeric_limits<size_t>::max() / 2, 256, ptr_d)),
            ZL_ErrorCode_allocation);
    EXPECT_NE(cudaGetLastError(), cudaSuccess);

    const ZL_Report canGather = stream.canGatherJumpTables();
    ASSERT_FALSE(ZL_isError(canGather));
    const bool gatherSupported = ZL_validResult(canGather) != 0;
    if (gatherSupported) {
        ZL_CUDA_CHECK(cudaStreamBeginCapture(
                native.get(), cudaStreamCaptureModeRelaxed));
    }
    ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);
    GatheredJumpTables gathered;
    EXPECT_EQ(
            ZL_errorCode(stream.gatherJumpTables(
                    jump_table::GatherMode::Heads, {}, {}, 0, gathered)),
            gatherSupported ? ZL_ErrorCode_GENERIC
                            : ZL_ErrorCode_temporaryLibraryLimitation);
    EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidDevice);
    if (gatherSupported) {
        cudaGraph_t graph = nullptr;
        ZL_CUDA_CHECK(cudaStreamEndCapture(native.get(), &graph));
        ZL_CUDA_CHECK(cudaGraphDestroy(graph));
    }
}

} // namespace
} // namespace openzl::gpu
