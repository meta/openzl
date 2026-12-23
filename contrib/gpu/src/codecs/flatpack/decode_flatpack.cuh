// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstdint>

#include <cuda_runtime_api.h>

#include "contrib/gpu/src/codecs/flatpack/decode_flatpack_binding.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"

namespace openzl::gpu {

constexpr uint32_t flatpackMaxDescriptors(FlatpackRoute route)
{
    // The CTA grid assigns one X coordinate to each tile. Y may subdivide
    // each tile. The warp kernel grid-strides over its descriptors.
    return route == FlatpackRoute::Cta ? INT32_MAX : UINT32_MAX;
}

/// Configures one already partitioned route for the adapter and benchmark.
class FlatpackRouteLaunch {
   public:
    explicit FlatpackRouteLaunch(FlatpackRoute route, bool hasLargeTile = false)
            : route_(route), hasLargeTile_(hasLargeTile)
    {
    }

    /// Number of CTAs for this descriptor group.
    uint32_t blocks(uint32_t numDescriptors) const;

    /**
     * Enqueues validated descriptors on @p stream. Input extents need no
     * padding; outputs must be disjoint. Descriptors and their buffers must
     * remain valid until the work finishes. Throws on launch errors.
     *
     * Invalid payloads report corruption when failure outputs are provided.
     * An invalid index writes zero; an invalid trailer zeros the output.
     */
    void launch(
            const FlatpackRange* descriptors_d,
            uint32_t numDescriptors,
            cudaStream_t stream,
            FailureOutputs failure = {}) const;

   private:
    uint32_t ctasPerTile(uint32_t numDescriptors) const;

    FlatpackRoute route_;
    bool hasLargeTile_;
};

} // namespace openzl::gpu
