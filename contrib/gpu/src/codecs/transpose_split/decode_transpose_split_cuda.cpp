// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_cuda.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <type_traits>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split.cuh"
#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_binding.hpp"
#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_staged.cuh"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "openzl/common/errors_internal.h"
#include "openzl/shared/overflow.h"

namespace openzl::gpu {
namespace {

constexpr const char* kName = "transpose_split.cuda";
using PlanePtr              = const uint8_t*;
using Descriptor            = TransposeSplitDescriptor;
constexpr size_t kMaxPlanes = 0; // ShardMeasure values slot
constexpr size_t kStaged    = 1; // BatchChoices values slot
static_assert(std::is_trivially_copyable_v<Descriptor>);
static_assert(alignof(Descriptor) == alignof(PlanePtr));

template <bool Staged>
bool accepts(const CodecRunInfo& run)
{
    return usesTransposeSplitStaging(run.inputs.size()) == Staged
            && isTransposeSplitRun(run);
}

ZL_Report measureRuns(
        poly::span<const CodecRunInfo> runs,
        ShardMeasure& measure)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    measure = {};
    for (const auto& run : runs) {
        ZL_ERR_IF(
                run.inputs.empty(), parameter_invalid, "%s: no planes", kName);
        const size_t count = run.inputs.front().shape.numElts;
        if (count == 0) {
            continue;
        }
        ZL_ERR_IF(
                measure.scratch.numDescriptors == UINT32_MAX,
                temporaryLibraryLimitation);
        ++measure.scratch.numDescriptors;
        measure.values[kMaxPlanes] = std::max<uint64_t>(
                measure.values[kMaxPlanes], run.inputs.size());
    }
    return ZL_returnSuccess();
}

template <bool Staged>
ZL_Report chooseLaunch(
        poly::span<const ShardMeasure> shards,
        BatchChoices& choices)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t count     = 0;
    size_t maxPlanes = 0;
    for (const auto& shard : shards) {
        ZL_ERR_IF_GT(
                shard.scratch.numDescriptors, UINT32_MAX - count, allocation);
        ZL_ERR_IF_GT(shard.values[kMaxPlanes], UINT32_MAX, logicError);
        count += shard.scratch.numDescriptors;
        maxPlanes = std::max<size_t>(maxPlanes, shard.values[kMaxPlanes]);
    }
    size_t planeBytes, descriptorSize;
    size_t bytes;
    ZL_ERR_IF(
            ZL_overflowMulST(maxPlanes, sizeof(PlanePtr), &planeBytes)
                    || ZL_overflowAddST(
                            sizeof(Descriptor), planeBytes, &descriptorSize)
                    || ZL_overflowMulST(count, descriptorSize, &bytes),
            allocation);
    choices                 = {};
    choices.values[kStaged] = Staged;
    choices.descriptorSize  = descriptorSize;
    choices.alignment       = alignof(Descriptor);
    return ZL_returnSuccess();
}

ZL_Report describeRuns(
        const BatchChoices& choices,
        poly::span<const BoundCodecRun> runs,
        poly::span<std::byte> descriptors_h)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const size_t stride = choices.descriptorSize;
    for (const auto& run : runs) {
        const auto range = asTransposeSplitRange(run);
        ZL_ERR_IF(!range, parameter_invalid, "%s: invalid bound run", kName);
        const size_t count = range->numElts;
        if (count == 0) {
            continue;
        }
        const size_t width = range->eltWidth;
        ZL_ERR_IF_LT(
                stride,
                sizeof(Descriptor) + width * sizeof(PlanePtr),
                logicError);
        ZL_ERR_IF_LT(descriptors_h.size(), stride, logicError);
        Descriptor descriptor{
            range->dst_d,
            count,
            static_cast<uint32_t>(width),
            0,
        };
        const auto dst = reinterpret_cast<uintptr_t>(descriptor.dst_d);
        if (width != 2 || dst % alignof(uint16_t) != 0) {
            descriptor.flags |= kTransposeNotPacked2;
        }
        if (width != 8) {
            descriptor.flags |= kTransposeNotWidth8;
        }
        if (dst % 32 != 0) {
            descriptor.flags |= kTransposeSkewedOutput32;
        }
        if (count * width < kTransposeStageBytes
            || dst % detail::kTransposeStageAlignment != 0) {
            descriptor.flags |= kTransposeNeedsBounded;
        }
        auto* slot = descriptors_h.data() + sizeof(Descriptor);
        for (const auto& input : run.inputs) {
            const auto* plane = static_cast<PlanePtr>(input.data_d);
            if (reinterpret_cast<uintptr_t>(plane)
                        % detail::kTransposeStageAlignment
                != 0) {
                descriptor.flags |= kTransposeSkewedPlanes;
            }
            std::memcpy(slot, &plane, sizeof(plane));
            slot += sizeof(plane);
        }
        std::memcpy(descriptors_h.data(), &descriptor, sizeof(descriptor));
        // A merged batch may have a larger stride than this run.
        std::memset(slot, 0, descriptors_h.data() + stride - slot);
        descriptors_h = descriptors_h.subspan(stride);
    }
    ZL_ERR_IF(
            !descriptors_h.empty(),
            logicError,
            "%s: missing descriptors",
            kName);
    return ZL_returnSuccess();
}

template <bool WideStores>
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
    const size_t stride = choices.descriptorSize;
    ZL_ERR_IF(
            stride < sizeof(Descriptor) + sizeof(PlanePtr)
                    || stride % alignof(Descriptor) != 0
                    || descriptors_h.size() % stride != 0
                    || descriptors_h.size() / stride > UINT32_MAX
                    || descriptors_h.size() > scratchBytes
                    || scratch_d == nullptr
                    || reinterpret_cast<uintptr_t>(scratch_d)
                                    % alignof(Descriptor)
                            != 0,
            parameter_invalid,
            "%s: invalid descriptor scratch",
            kName);

    try {
        const auto cudaStream           = static_cast<cudaStream_t>(stream);
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (cudaStream != nullptr && cudaStream != cudaStreamLegacy) {
            ZL_CUDA_CHECK(cudaStreamIsCapturing(cudaStream, &capture));
        }
        if (capture == cudaStreamCaptureStatusActive) {
            uploadCapturedTransposeSplitDescriptors(
                    scratch_d, descriptors_h, cudaStream);
        } else {
            ZL_CUDA_CHECK(cudaMemcpyAsync(
                    scratch_d,
                    descriptors_h.data(),
                    descriptors_h.size(),
                    cudaMemcpyHostToDevice,
                    cudaStream));
        }
        const auto launch = planDescribedTransposeSplitLaunch(
                choices, descriptors_h, WideStores);
        // Every byte plane value decodes; there is no device failure to report.
        launchTransposeSplit(
                launch,
                { static_cast<const std::byte*>(scratch_d),
                  stride,
                  static_cast<uint32_t>(descriptors_h.size() / stride) },
                cudaStream);
    } catch (const std::exception& e) {
        ZL_ERR(transform_executionFailure, "%s: %s", kName, e.what());
    }
    return ZL_returnSuccess();
}

template <bool Staged, bool WideStores>
constexpr DecodeKernel kernel(const char* name)
{
    return { .name     = name,
             .accepts  = accepts<Staged>,
             .measure  = measureRuns,
             .choose   = chooseLaunch<Staged>,
             .describe = describeRuns,
             .launch   = launchRuns<WideStores> };
}

template <bool WideStores>
poly::span<const DecodeKernel> kernels()
{
    static constexpr DecodeKernel kKernels[] = {
        kernel<true, WideStores>("transpose_split.staged.cuda"),
        kernel<false, false>("transpose_split.cuda"),
    };
    return kKernels;
}

} // namespace

TransposeSplitLaunch planDescribedTransposeSplitLaunch(
        const BatchChoices& choices,
        poly::span<const std::byte> descriptors_h,
        bool wideStores)
{
    uint8_t flags = 0;
    for (size_t offset = 0; offset < descriptors_h.size();
         offset += choices.descriptorSize) {
        flags |= std::to_integer<uint8_t>(
                descriptors_h[offset + offsetof(Descriptor, flags)]);
    }
    return planTransposeSplitLaunch(
            static_cast<uint32_t>(
                    descriptors_h.size() / choices.descriptorSize),
            flags,
            choices.values[kStaged] != 0,
            wideStores);
}

bool transposeSplitWideStoresOnCurrentDevice()
{
#if CUDART_VERSION >= 12090
    int runtime, device, major, minor;
    return cudaRuntimeGetVersion(&runtime) == cudaSuccess && runtime >= 12090
            && cudaGetDevice(&device) == cudaSuccess
            && cudaDeviceGetAttribute(
                       &major, cudaDevAttrComputeCapabilityMajor, device)
            == cudaSuccess
            && cudaDeviceGetAttribute(
                       &minor, cudaDevAttrComputeCapabilityMinor, device)
            == cudaSuccess
            && major == 10 && minor == 0;
#else
    return false;
#endif
}

poly::span<const DecodeKernel> transposeSplitCudaKernels(bool wideStores)
{
    return wideStores ? kernels<true>() : kernels<false>();
}

} // namespace openzl::gpu
