// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/delta/decode_delta_cuda.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <type_traits>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/delta/decode_delta.cuh"
#include "contrib/gpu/src/codecs/delta/decode_delta_binding.hpp"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "openzl/common/errors_internal.h"

namespace openzl::gpu {
namespace {

constexpr const char* kName      = "delta_int.warp.cuda";
constexpr size_t kMaxDescriptors = std::min(
        size_t{ UINT32_MAX },
        std::numeric_limits<size_t>::max() / sizeof(DeltaRange));
static_assert(std::is_trivially_copyable_v<DeltaRange>);

ZL_Report measureRuns(
        poly::span<const CodecRunInfo> runs,
        ShardMeasure& measure)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    measure      = {};
    size_t count = 0;
    for (const auto& run : runs) {
        ZL_ERR_IF_NE(run.outputs.size(), 1, parameter_invalid);
        const size_t n = run.outputs.front().shape.numElts != 0;
        ZL_ERR_IF_GT(n, kMaxDescriptors - count, temporaryLibraryLimitation);
        count += n;
    }
    measure.scratch.numDescriptors = count;
    return ZL_returnSuccess();
}

ZL_Report chooseLaunch(
        poly::span<const ShardMeasure> shards,
        BatchChoices& choices)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t count = 0;
    for (const auto& shard : shards) {
        ZL_ERR_IF_GT(
                shard.scratch.numDescriptors,
                kMaxDescriptors - count,
                allocation);
        count += shard.scratch.numDescriptors;
    }
    choices                = {};
    choices.descriptorSize = sizeof(DeltaRange);
    choices.alignment      = alignof(DeltaRange);
    return ZL_returnSuccess();
}

ZL_Report describeRuns(
        const BatchChoices& choices,
        poly::span<const BoundCodecRun> runs,
        poly::span<std::byte> descriptors_h)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    constexpr size_t stride = sizeof(DeltaRange);
    ZL_ERR_IF_NE(choices.descriptorSize, stride, logicError);
    for (const auto& run : runs) {
        const auto range = asDeltaRange(run);
        ZL_ERR_IF(!range, parameter_invalid, "%s: invalid bound run", kName);
        if (range->nbElts == 0) {
            continue;
        }
        ZL_ERR_IF_LT(descriptors_h.size(), stride, logicError);
        std::memcpy(descriptors_h.data(), &*range, stride);
        descriptors_h = descriptors_h.subspan(stride);
    }
    ZL_ERR_IF(
            !descriptors_h.empty(),
            logicError,
            "%s: missing descriptors",
            kName);
    return ZL_returnSuccess();
}

template <bool WidePackets>
ZL_Report launchRuns(
        const BatchChoices& choices,
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        size_t scratchBytes,
        FailureOutputs /* failure */,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (descriptors_h.empty()) {
        return ZL_returnSuccess();
    }
    constexpr size_t stride = sizeof(DeltaRange);
    const size_t bytes      = descriptors_h.size();
    const size_t count      = bytes / stride;
    ZL_ERR_IF(
            choices.descriptorSize != stride || bytes % stride != 0
                    || count > kMaxDescriptors || bytes > scratchBytes
                    || scratch_d == nullptr
                    || reinterpret_cast<uintptr_t>(scratch_d)
                                    % alignof(DeltaRange)
                            != 0,
            parameter_invalid,
            "%s: invalid descriptor scratch",
            kName);

    try {
        const auto cudaStream = static_cast<cudaStream_t>(stream);
        ZL_CUDA_CHECK(cudaMemcpyAsync(
                scratch_d,
                descriptors_h.data(),
                bytes,
                cudaMemcpyHostToDevice,
                cudaStream));
        // All values decode; shape/header errors are handled during planning.
        launchDeltaRuns(
                static_cast<const DeltaRange*>(scratch_d),
                static_cast<uint32_t>(count),
                WidePackets,
                cudaStream);
    } catch (const std::exception& e) {
        ZL_ERR(transform_executionFailure, "%s: %s", kName, e.what());
    }
    return ZL_returnSuccess();
}

template <bool WidePackets>
poly::span<const DecodeKernel> kernels()
{
    static constexpr DecodeKernel kKernels[] = {
        { .name     = kName,
          .accepts  = isDeltaRun,
          .measure  = measureRuns,
          .choose   = chooseLaunch,
          .describe = describeRuns,
          .launch   = launchRuns<WidePackets> },
    };
    return kKernels;
}

} // namespace

std::optional<bool> queryDeltaWidePackets(int ordinal)
{
#if CUDART_VERSION >= 13000
    int runtime, major, minor;
    if (cudaRuntimeGetVersion(&runtime) != cudaSuccess) {
        return std::nullopt;
    }
    if (runtime < 13000) {
        return false;
    }
    if (cudaDeviceGetAttribute(
                &major, cudaDevAttrComputeCapabilityMajor, ordinal)
                != cudaSuccess
        || cudaDeviceGetAttribute(
                   &minor, cudaDevAttrComputeCapabilityMinor, ordinal)
                != cudaSuccess) {
        return std::nullopt;
    }
    return major == 10 && minor == 0;
#else
    (void)ordinal;
    return false;
#endif
}

bool deltaWidePacketsOnCurrentDevice()
{
#if CUDART_VERSION >= 13000
    int ordinal;
    return cudaGetDevice(&ordinal) == cudaSuccess
            && queryDeltaWidePackets(ordinal).value_or(false);
#else
    return false;
#endif
}

poly::span<const DecodeKernel> deltaCudaKernels(bool widePackets)
{
    return widePackets ? kernels<true>() : kernels<false>();
}

} // namespace openzl::gpu
