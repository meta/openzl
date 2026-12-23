// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/flatpack/decode_flatpack_cuda.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <type_traits>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/flatpack/decode_flatpack.cuh"
#include "contrib/gpu/src/codecs/flatpack/decode_flatpack_binding.hpp"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "openzl/common/errors_internal.h"

namespace openzl::gpu {
namespace {

constexpr size_t kHasLargeTile = 0;
static_assert(std::is_trivially_copyable_v<FlatpackRange>);

template <FlatpackRoute Route>
constexpr size_t kMaxDescriptors = std::min(
        size_t{ flatpackMaxDescriptors(Route) },
        std::numeric_limits<size_t>::max() / sizeof(FlatpackRange));

template <FlatpackRoute Route>
constexpr const char* kName =
        Route == FlatpackRoute::Warp ? "flatpack.cuda.warp"
                                     : "flatpack.cuda.cta";

template <FlatpackRoute Route>
bool acceptsRun(const CodecRunInfo& run)
{
    return isFlatpackRun(run)
            && flatpackRoute(run.outputs.front().shape.numElts) == Route;
}

bool needsDecode(const CodecRunInfo& run)
{
    return run.inputs[0].shape.numElts != 0 && run.inputs[1].shape.numElts != 0;
}

template <FlatpackRoute Route>
ZL_Report measureRuns(
        poly::span<const CodecRunInfo> runs_h,
        ShardMeasure& measure)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    measure               = {};
    size_t numDescriptors = 0;
    for (const auto& run : runs_h) {
        if (needsDecode(run)) {
            const size_t numElts  = run.outputs.front().shape.numElts;
            const size_t numTiles = Route == FlatpackRoute::Warp
                    ? 1
                    : flatpackTileCount(numElts);
            ZL_ERR_IF_GT(
                    numTiles,
                    kMaxDescriptors<Route> - numDescriptors,
                    temporaryLibraryLimitation);
            numDescriptors += numTiles;
            if constexpr (Route == FlatpackRoute::Cta) {
                measure.values[kHasLargeTile] |= numElts >= kFlatpackTileElts;
            }
        }
    }
    measure.scratch.numDescriptors = numDescriptors;
    return ZL_returnSuccess();
}

template <FlatpackRoute Route>
ZL_Report chooseRuns(
        poly::span<const ShardMeasure> shards_h,
        BatchChoices& choices)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    choices               = {};
    size_t numDescriptors = 0;
    for (const auto& shard : shards_h) {
        ZL_ERR_IF_GT(
                shard.scratch.numDescriptors,
                kMaxDescriptors<Route> - numDescriptors,
                allocation);
        numDescriptors += shard.scratch.numDescriptors;
        choices.values[kHasLargeTile] |= shard.values[kHasLargeTile];
    }
    choices.descriptorSize = sizeof(FlatpackRange);
    choices.alignment      = alignof(FlatpackRange);
    return ZL_returnSuccess();
}

template <FlatpackRoute Route>
ZL_Report describeRuns(
        const BatchChoices& choices,
        poly::span<const BoundCodecRun> runs_h,
        poly::span<std::byte> descriptors_h)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    constexpr size_t stride = sizeof(FlatpackRange);
    ZL_ERR_IF_NE(choices.descriptorSize, stride, logicError);
    for (const auto& run : runs_h) {
        const auto range = asFlatpackRange(run);
        ZL_ERR_IF(
                !range || flatpackRoute(range->numElts) != Route,
                parameter_invalid,
                "%s: invalid bound run",
                kName<Route>);
        if (!needsDecode(run.info)) {
            continue;
        }
        const size_t numTiles = Route == FlatpackRoute::Warp
                ? 1
                : flatpackTileCount(range->numElts);
        ZL_ERR_IF_GT(numTiles, descriptors_h.size() / stride, logicError);
        for (size_t tile = 0; tile < numTiles; ++tile) {
            const auto descriptor =
                    flatpackTile(*range, tile * kFlatpackTileElts);
            std::memcpy(descriptors_h.data(), &descriptor, stride);
            descriptors_h = descriptors_h.subspan(stride);
        }
    }
    ZL_ERR_IF(!descriptors_h.empty(), logicError);
    return ZL_returnSuccess();
}

template <FlatpackRoute Route>
ZL_Report launchRuns(
        const BatchChoices& choices,
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        size_t scratchBytes,
        FailureOutputs failure,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (descriptors_h.empty()) {
        return ZL_returnSuccess();
    }
    constexpr size_t stride      = sizeof(FlatpackRange);
    const size_t descriptorBytes = descriptors_h.size();
    const size_t numDescriptors  = descriptorBytes / stride;
    ZL_ERR_IF(
            choices.descriptorSize != stride || descriptorBytes % stride != 0
                    || numDescriptors > kMaxDescriptors<Route>
                    || scratchBytes < descriptorBytes || scratch_d == nullptr
                    || reinterpret_cast<uintptr_t>(scratch_d)
                                    % alignof(FlatpackRange)
                            != 0,
            parameter_invalid,
            "%s: invalid descriptor scratch",
            kName<Route>);
    try {
        const auto cudaStream = static_cast<cudaStream_t>(stream);
        const FlatpackRouteLaunch launch(
                Route, choices.values[kHasLargeTile] != 0);
        ZL_CUDA_CHECK(cudaMemcpyAsync(
                scratch_d,
                descriptors_h.data(),
                descriptorBytes,
                cudaMemcpyHostToDevice,
                cudaStream));
        launch.launch(
                static_cast<const FlatpackRange*>(scratch_d),
                static_cast<uint32_t>(numDescriptors),
                cudaStream,
                failure);
    } catch (const std::exception& e) {
        ZL_ERR(transform_executionFailure, "%s: %s", kName<Route>, e.what());
    }
    return ZL_returnSuccess();
}

} // namespace

poly::span<const DecodeKernel> flatpackCudaKernels()
{
    static constexpr DecodeKernel kKernels[] = {
        { kName<FlatpackRoute::Warp>,
          acceptsRun<FlatpackRoute::Warp>,
          measureRuns<FlatpackRoute::Warp>,
          chooseRuns<FlatpackRoute::Warp>,
          describeRuns<FlatpackRoute::Warp>,
          launchRuns<FlatpackRoute::Warp> },
        { kName<FlatpackRoute::Cta>,
          acceptsRun<FlatpackRoute::Cta>,
          measureRuns<FlatpackRoute::Cta>,
          chooseRuns<FlatpackRoute::Cta>,
          describeRuns<FlatpackRoute::Cta>,
          launchRuns<FlatpackRoute::Cta> },
    };
    return kKernels;
}

} // namespace openzl::gpu
