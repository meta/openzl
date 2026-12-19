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
using Schedule              = TransposeSplitSchedule;
using Descriptor            = TransposeSplitDescriptor;
constexpr size_t kMaxPlanes = 0; // ShardMeasure values slot
constexpr size_t kBlock     = 1; // BatchChoices values slots
constexpr size_t kStaged    = 2;
static_assert(std::is_trivially_copyable_v<Descriptor>);
static_assert(alignof(Descriptor) == alignof(PlanePtr));
static_assert(kTransposeWarpBytes <= UINT16_MAX);

size_t planesPerGroup(size_t width)
{
    return std::min(width, kTransposeMaxPlanesPerRange);
}

Schedule scheduleFor(const CodecRunInfo& run)
{
    const size_t width = run.inputs.size();
    // Select the schedule per run, independent of batch size.
    const size_t warpBytes = usesTransposeSplitStaging(width)
            ? kTransposeWarpBytes
            : kTransposeFallbackWarpBytes;
    return run.inputs.front().shape.numElts > warpBytes / planesPerGroup(width)
            ? Schedule::Block
            : Schedule::Warp;
}

size_t ceilDiv(size_t n, size_t d)
{
    return n == 0 ? 0 : 1 + (n - 1) / d;
}

template <Schedule Route, bool Staged>
bool accepts(const CodecRunInfo& run)
{
    return !run.inputs.empty()
            && usesTransposeSplitStaging(run.inputs.size()) == Staged
            && scheduleFor(run) == Route && isTransposeSplitRun(run);
}

template <Schedule Route>
size_t eltsPerRange(size_t width, size_t count)
{
    return Route == Schedule::Block
            ? kTransposeBlockBytes / planesPerGroup(width)
            : count;
}

template <Schedule Route>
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
        const size_t width = run.inputs.size();
        const size_t group = planesPerGroup(width);
        size_t ranges;
        ZL_ERR_IF(
                ZL_overflowMulST(
                        ceilDiv(count, eltsPerRange<Route>(width, count)),
                        ceilDiv(width, group),
                        &ranges)
                        || ranges > UINT32_MAX - measure.scratch.numDescriptors,
                temporaryLibraryLimitation);
        measure.scratch.numDescriptors += ranges;
        measure.values[kMaxPlanes] =
                std::max<uint64_t>(measure.values[kMaxPlanes], group);
    }
    return ZL_returnSuccess();
}

template <Schedule Route, bool Staged>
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
        ZL_ERR_IF_GT(
                shard.values[kMaxPlanes],
                kTransposeMaxPlanesPerRange,
                logicError);
        count += shard.scratch.numDescriptors;
        maxPlanes = std::max<size_t>(maxPlanes, shard.values[kMaxPlanes]);
    }
    choices                 = {};
    choices.values[kBlock]  = Route == Schedule::Block;
    choices.values[kStaged] = Staged;
    choices.descriptorSize  = sizeof(Descriptor) + maxPlanes * sizeof(PlanePtr);
    choices.alignment       = alignof(Descriptor);
    size_t bytes;
    ZL_ERR_IF(
            ZL_overflowMulST(count, choices.descriptorSize, &bytes),
            allocation);
    return ZL_returnSuccess();
}

template <Schedule Route>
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
        ZL_ERR_IF(scheduleFor(run.info) != Route, logicError);
        const size_t width = range->eltWidth;
        const size_t group = planesPerGroup(width);
        ZL_ERR_IF_LT(
                stride,
                sizeof(Descriptor) + group * sizeof(PlanePtr),
                logicError);
        const size_t tile = eltsPerRange<Route>(width, count);
        for (size_t first = 0; first < count;) {
            const size_t elts = std::min(tile, count - first);
            for (size_t p = 0; p < width; p += group) {
                ZL_ERR_IF_LT(descriptors_h.size(), stride, logicError);
                Descriptor descriptor{
                    range->dst_d + first * width + p,
                    static_cast<uint32_t>(width),
                    static_cast<uint16_t>(elts),
                    static_cast<uint8_t>(std::min(group, width - p)),
                    0,
                };
                const auto dstAddress =
                        reinterpret_cast<uintptr_t>(descriptor.dst_d);
                if (width != 2 || dstAddress % alignof(uint16_t) != 0) {
                    descriptor.flags |= kTransposeNotPacked2;
                }
                if (width != 8) {
                    descriptor.flags |= kTransposeNotWidth8;
                }
                if (dstAddress % 32 != 0) {
                    descriptor.flags |= kTransposeSkewedOutput32;
                }
                if (elts * width < kTransposeStageBytes
                    || dstAddress % detail::kTransposeStageAlignment != 0) {
                    descriptor.flags |= kTransposeNeedsBounded;
                }
                auto* slot_h = descriptors_h.data() + sizeof(Descriptor);
                for (size_t i = 0; i < descriptor.numPlanes; ++i) {
                    const auto* plane_d =
                            static_cast<PlanePtr>(run.inputs[p + i].data_d)
                            + first;
                    if (reinterpret_cast<uintptr_t>(plane_d)
                                % detail::kTransposeStageAlignment
                        != 0) {
                        descriptor.flags |= kTransposeSkewedPlanes;
                    }
                    std::memcpy(slot_h, &plane_d, sizeof(plane_d));
                    slot_h += sizeof(plane_d);
                }
                std::memcpy(
                        descriptors_h.data(), &descriptor, sizeof(descriptor));
                // A merged batch may have a larger stride than this group.
                std::memset(slot_h, 0, descriptors_h.data() + stride - slot_h);
                descriptors_h = descriptors_h.subspan(stride);
            }
            first += elts;
        }
    }
    ZL_ERR_IF(
            !descriptors_h.empty(),
            logicError,
            "%s: missing descriptors",
            kName);
    return ZL_returnSuccess();
}

struct DescribedBatch {
    uint32_t count;
    uint8_t flags;
};

DescribedBatch inspectDescriptors(
        poly::span<const std::byte> descriptors_h,
        size_t stride)
{
    uint8_t flags = 0;
    for (size_t offset = 0; offset < descriptors_h.size(); offset += stride) {
        flags |= std::to_integer<uint8_t>(
                descriptors_h[offset + offsetof(Descriptor, flags)]);
    }
    return { static_cast<uint32_t>(descriptors_h.size() / stride), flags };
}

TransposeSplitLaunch
planBatch(const BatchChoices& choices, DescribedBatch batch, bool wideStores)
{
    return planTransposeSplitLaunch(
            batch.count,
            batch.flags,
            choices.values[kBlock] ? Schedule::Block : Schedule::Warp,
            choices.values[kStaged] != 0,
            wideStores);
}

template <bool AllowWideStores>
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
        const auto cudaStream = static_cast<cudaStream_t>(stream);
        const auto batch      = inspectDescriptors(descriptors_h, stride);
        const auto launch     = planBatch(choices, batch, AllowWideStores);
        ZL_CUDA_CHECK(cudaMemcpyAsync(
                scratch_d,
                descriptors_h.data(),
                descriptors_h.size(),
                cudaMemcpyHostToDevice,
                cudaStream));
        // Every byte plane value decodes; there is no device failure to report.
        launchTransposeSplit(
                launch,
                { static_cast<const std::byte*>(scratch_d),
                  stride,
                  batch.count },
                cudaStream);
    } catch (const std::exception& e) {
        ZL_ERR(transform_executionFailure, "%s: %s", kName, e.what());
    }
    return ZL_returnSuccess();
}

template <Schedule Route, bool Staged, bool AllowWideStores>
constexpr DecodeKernel kernel(const char* name)
{
    return { .name     = name,
             .accepts  = accepts<Route, Staged>,
             .measure  = measureRuns<Route>,
             .choose   = chooseLaunch<Route, Staged>,
             .describe = describeRuns<Route>,
             .launch   = launchRuns<AllowWideStores> };
}

template <bool AllowWideStores>
poly::span<const DecodeKernel> kernels()
{
    static constexpr DecodeKernel kKernels[] = {
        kernel<Schedule::Warp, true, AllowWideStores>(
                "transpose_split.staged_warp.cuda"),
        kernel<Schedule::Block, true, AllowWideStores>(
                "transpose_split.staged_block.cuda"),
        kernel<Schedule::Warp, false, false>("transpose_split.warp.cuda"),
        kernel<Schedule::Block, false, false>("transpose_split.block.cuda"),
    };
    return kKernels;
}

} // namespace

TransposeSplitLaunch planDescribedTransposeSplitLaunch(
        const BatchChoices& choices,
        poly::span<const std::byte> descriptors_h,
        bool wideStores)
{
    return planBatch(
            choices,
            inspectDescriptors(descriptors_h, choices.descriptorSize),
            wideStores);
}

std::optional<bool> queryTransposeSplitWideStores(int ordinal)
{
#if CUDART_VERSION >= 12090
    int runtime, major, minor;
    if (cudaRuntimeGetVersion(&runtime) != cudaSuccess) {
        return std::nullopt;
    }
    if (runtime < 12090) {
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

bool transposeSplitWideStoresOnCurrentDevice()
{
#if CUDART_VERSION >= 12090
    int ordinal;
    return cudaGetDevice(&ordinal) == cudaSuccess
            && queryTransposeSplitWideStores(ordinal).value_or(false);
#else
    return false;
#endif
}

poly::span<const DecodeKernel> transposeSplitCudaKernels(bool allowWideStores)
{
    return allowWideStores ? kernels<true>() : kernels<false>();
}

} // namespace openzl::gpu
