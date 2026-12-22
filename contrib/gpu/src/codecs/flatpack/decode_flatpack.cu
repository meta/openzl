// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/flatpack/decode_flatpack.cuh"

#include <algorithm>
#include <cstdint>

#include "contrib/gpu/src/codecs/flatpack/decode_flatpack_device.cuh"

namespace openzl::gpu {

uint32_t FlatpackRouteLaunch::ctasPerTile(uint32_t numDescriptors) const
{
    // Small CTA groups can spread a descriptor across blocks without
    // increasing descriptor storage or changing the independent warp group.
    uint32_t slices = 1;
    if (hasLargeTile_) {
        constexpr uint32_t kTargetBlocks = 512;
        constexpr uint32_t kMaxSlices = kFlatpackTileElts / kFlatpackCtaMinElts;
        while (slices < kMaxSlices
               && numDescriptors <= kTargetBlocks / (2 * slices)) {
            slices *= 2;
        }
    }
    return slices;
}

uint32_t FlatpackRouteLaunch::blocks(uint32_t numDescriptors) const
{
    if (route_ == FlatpackRoute::Cta) {
        return numDescriptors * ctasPerTile(numDescriptors);
    }
    if (numDescriptors < detail::kFlatpackMinGroupedWarpRuns) {
        return numDescriptors;
    }
    return std::min(
            1 + (numDescriptors - 1) / detail::kFlatpackTinyRunsPerBlock,
            detail::kFlatpackWarpMaxBlocks);
}

void FlatpackRouteLaunch::launch(
        const FlatpackRange* descriptors_d,
        uint32_t numDescriptors,
        cudaStream_t stream,
        FailureOutputs failure) const
{
    if (numDescriptors == 0) {
        return;
    }
    const dim3 grid = route_ == FlatpackRoute::Cta
            ? dim3(numDescriptors, ctasPerTile(numDescriptors))
            : dim3(blocks(numDescriptors));
    detail::launchFlatpackRuns(
            descriptors_d, numDescriptors, grid, stream, route_, failure);
}

} // namespace openzl::gpu
