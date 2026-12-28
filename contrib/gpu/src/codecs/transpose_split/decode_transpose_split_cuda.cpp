// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_cuda.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <optional>
#include <type_traits>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split.cuh"
#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_binding.hpp"
#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_staged.cuh"
#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_wide.cuh"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_target.hpp"
#include "contrib/gpu/src/common/cuda_target_probe.hpp"
#include "openzl/common/errors_internal.h"
#include "openzl/shared/overflow.h"
#include "openzl/zl_errors.h"

namespace openzl::gpu {
namespace {

constexpr const char* kName = "transpose_split.cuda";
using PlanePtr              = const uint8_t*;
using Schedule              = TransposeSplitSchedule;
using Descriptor            = TransposeSplitDescriptor;
constexpr size_t kMaxPlanes = 0;
constexpr size_t kTiled     = 1;
constexpr size_t kHeavy     = 2;
constexpr size_t kShape     = 3; // Maximum elements (width 8) or width mask.
constexpr size_t kBlock     = 0; // BatchChoices values slots
constexpr size_t kTileShift = 1;
constexpr size_t kWidths    = 2;
constexpr size_t kWidth2    = 1;
constexpr size_t kWidth4    = 2;
constexpr size_t kOther     = 4;
static_assert(std::is_trivially_copyable_v<Descriptor>);
static_assert(alignof(Descriptor) == alignof(PlanePtr));
static_assert(kTransposeWarpBytes <= UINT16_MAX);
static_assert(kTransposeWideRangeElts <= UINT16_MAX);

size_t planesPerGroup(size_t width)
{
    return std::min(width, kTransposeMaxPlanesPerRange);
}

size_t ceilDiv(size_t n, size_t d)
{
    return n == 0 ? 0 : 1 + (n - 1) / d;
}

template <bool Width8>
bool accepts(const CodecRunInfo& run)
{
    return (run.inputs.size() == 8) == Width8 && isTransposeSplitRun(run);
}

size_t eltsPerRange(size_t width, size_t count)
{
    if (width == 8) {
        // Multiple blocks can share the pointers of a long range.
        return std::min(count, kTransposeWideRangeElts);
    }
    const size_t group = planesPerGroup(width);
    const bool packed  = width == 2 || usesTransposeSplitStaging(width);
    const size_t maxRun =
            (packed ? kTransposeWarpBytes : kTransposeFallbackWarpBytes)
            / group;
    if (count <= maxRun) {
        return count;
    }
    const size_t tile = kTransposeBlockBytes / group;
    // Balance the last few vector tiles instead of scheduling a separate
    // block with only a handful of elements. Starts remain packet-aligned.
    if (packed && count - maxRun < tile) {
        const size_t alignment = detail::kTransposeStageAlignment;
        return ceilDiv(ceilDiv(count, 2), alignment) * alignment;
    }
    return tile;
}

template <bool Width8>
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
        const size_t tile  = eltsPerRange(width, count);
        const size_t tiles = ceilDiv(count, tile);
        size_t ranges;
        ZL_ERR_IF(
                ZL_overflowMulST(tiles, ceilDiv(width, group), &ranges)
                        || ranges > UINT32_MAX - measure.scratch.numDescriptors,
                temporaryLibraryLimitation);
        measure.scratch.numDescriptors += ranges;
        measure.values[kMaxPlanes] =
                std::max<uint64_t>(measure.values[kMaxPlanes], group);
        if constexpr (Width8) {
            // Count the work available to blocks, not the number of pointer
            // records that describe it. A coarse range can keep many blocks
            // busy even in a batch where most runs are short.
            if (count > kTransposeWarpBytes / 8) {
                measure.values[kTiled] +=
                        ceilDiv(count, kTransposeBlockBytes / 8);
            }
        } else if (tiles > 1) {
            measure.values[kTiled] += ranges;
        }
        if (count > kTransposeFallbackWarpBytes / group) {
            measure.values[kHeavy] += ranges;
        }
        if constexpr (Width8) {
            measure.values[kShape] = std::max<uint64_t>(
                    measure.values[kShape], std::min(count, tile));
        } else {
            measure.values[kShape] |= width == 2 ? kWidth2
                    : width == 4                 ? kWidth4
                                                 : kOther;
        }
    }
    return ZL_returnSuccess();
}

template <bool Width8>
ZL_Report chooseLaunch(
        poly::span<const ShardMeasure> shards,
        BatchChoices& choices)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t count     = 0;
    size_t maxPlanes = 0;
    uint64_t tiled   = 0;
    size_t heavy     = 0;
    size_t shape     = 0;
    for (const auto& shard : shards) {
        ZL_ERR_IF_GT(
                shard.scratch.numDescriptors, UINT32_MAX - count, allocation);
        ZL_ERR_IF_GT(
                shard.values[kMaxPlanes],
                kTransposeMaxPlanesPerRange,
                logicError);
        count += shard.scratch.numDescriptors;
        maxPlanes = std::max<size_t>(maxPlanes, shard.values[kMaxPlanes]);
        tiled += shard.values[kTiled];
        heavy += shard.values[kHeavy];
        if constexpr (Width8) {
            shape = std::max<size_t>(shape, shard.values[kShape]);
        } else {
            shape |= shard.values[kShape];
        }
    }
    choices = {};
    // A block gives large slices more lanes. Dense batches with mostly
    // short, independent ranges can keep several ranges in each block.
    choices.values[kBlock] = tiled >= ceilDiv(count, 4)
            || (count <= 1024 && heavy >= ceilDiv(count, 2));
    if constexpr (Width8) {
        const size_t blocksPerRange = ceilDiv(shape, kTransposeBlockBytes / 8);
        if (choices.values[kBlock] && blocksPerRange > 3) {
            // Reserve a power-of-two group so blocks can use the same range
            // pointers with only a shift and mask in the grid-stride loop.
            unsigned shift = 2;
            while (shift < kTransposeBlockTileShift
                   && (1u << shift) < blocksPerRange) {
                ++shift;
            }
            choices.values[kTileShift] = shift;
        }
    } else {
        choices.values[kWidths] = shape;
        if (shape != kWidth2 && shape != kWidth4 && shape != kOther
            && tiled != 0) {
            // Mixed widths use the direct decoder. Keep its long tiles
            // distributed across blocks regardless of the other runs.
            choices.values[kBlock] = true;
        }
    }
    choices.descriptorSize = sizeof(Descriptor) + maxPlanes * sizeof(PlanePtr);
    choices.alignment      = alignof(Descriptor);
    size_t bytes;
    ZL_ERR_IF(
            ZL_overflowMulST(count, choices.descriptorSize, &bytes),
            allocation);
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
        const size_t group = planesPerGroup(width);
        ZL_ERR_IF_LT(
                stride,
                sizeof(Descriptor) + group * sizeof(PlanePtr),
                logicError);
        const size_t tile = eltsPerRange(width, count);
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
                if (width != 2) {
                    descriptor.flags |= kTransposeNotWidth2;
                }
                if (width != 8) {
                    descriptor.flags |= kTransposeNotWidth8;
                }
                if (width != 4) {
                    descriptor.flags |= kTransposeNotWidth4;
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
        const BatchChoices& choices)
{
    const auto stride = choices.descriptorSize;
    const auto count  = static_cast<uint32_t>(descriptors_h.size() / stride);
    if (choices.values[kWidths] == kWidth2) {
        return { count, kTransposeNotWidth4 | kTransposeNotWidth8 };
    }
    if (choices.values[kWidths] != 0 && choices.values[kWidths] != kWidth4) {
        return { count,
                 kTransposeNotWidth2 | kTransposeNotWidth4
                         | kTransposeNotWidth8 };
    }
    uint8_t flags = 0;
    for (size_t offset = 0; offset < descriptors_h.size(); offset += stride) {
        flags |= std::to_integer<uint8_t>(
                descriptors_h[offset + offsetof(Descriptor, flags)]);
        constexpr uint8_t boundedShifted =
                kTransposeNeedsBounded | kTransposeSkewedPlanes;
        if ((flags & boundedShifted) == boundedShifted) {
            break;
        }
    }
    return { count, flags };
}

TransposeSplitLaunch
planBatch(const BatchChoices& choices, DescribedBatch batch, bool wideStores)
{
    return planTransposeSplitLaunch(
            batch.count,
            batch.flags,
            choices.values[kBlock] ? Schedule::Block : Schedule::Warp,
            static_cast<unsigned>(choices.values[kTileShift]),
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
        const auto batch      = inspectDescriptors(descriptors_h, choices);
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

template <bool Width8, bool AllowWideStores>
constexpr DecodeKernel kernel(const char* name)
{
    return { .name     = name,
             .accepts  = accepts<Width8>,
             .measure  = measureRuns<Width8>,
             .choose   = chooseLaunch<Width8>,
             .describe = describeRuns,
             .launch   = launchRuns<AllowWideStores> };
}

template <bool AllowWideStores>
poly::span<const DecodeKernel> kernels()
{
    static constexpr DecodeKernel kKernels[] = {
        kernel<true, AllowWideStores>("transpose_split.8.cuda"),
        kernel<false, false>("transpose_split.cuda"),
    };
    return kKernels;
}

bool useWideStores(const CudaTarget& target) noexcept
{
#if CUDART_VERSION >= 12090
    return target.runtimeVersion >= 12090 && target.computeCapabilityMajor == 10
            && target.computeCapabilityMinor == 0
            && detail::transposeSplitWideBuiltFor(
                    target.computeCapabilityMajor,
                    target.computeCapabilityMinor);
#else
    (void)target;
    return false;
#endif
}

} // namespace

TransposeSplitLaunch planDescribedTransposeSplitLaunch(
        const BatchChoices& choices,
        poly::span<const std::byte> descriptors_h,
        bool wideStores)
{
    return planBatch(
            choices, inspectDescriptors(descriptors_h, choices), wideStores);
}

bool transposeSplitWideStoresOnCurrentDevice()
{
#if CUDART_VERSION >= 12090
    const std::optional<CudaTarget> target = probeCurrentCudaTarget();
    return target.has_value() && useWideStores(*target);
#else
    return false;
#endif
}

poly::span<const DecodeKernel> transposeSplitCudaKernels(
        const CudaTarget& target)
{
    return transposeSplitCudaKernels(useWideStores(target));
}

poly::span<const DecodeKernel> transposeSplitCudaKernels(bool allowWideStores)
{
    return allowWideStores ? kernels<true>() : kernels<false>();
}

} // namespace openzl::gpu
