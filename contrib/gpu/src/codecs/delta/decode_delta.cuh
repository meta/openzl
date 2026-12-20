// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstdint>

#include <cuda_runtime_api.h>

#include "contrib/gpu/src/codecs/delta/decode_delta_binding.hpp"

namespace openzl::gpu {

/**
 * Enqueues one delta kernel for @p count validated ranges on @p stream.
 *
 * @p runs_d points to an aligned, device-resident array, as produced by
 * binding with @c asDeltaRange and uploading the result. Stream buffers can
 * start at any byte address, and size and element width may vary per range.
 * Outputs must not overlap inputs or other outputs. Descriptors and buffers
 * must stay valid until decode completes.
 * A zero count launches nothing. Throws on CUDA launch errors.
 */
void launchDeltaRuns(
        const DeltaRange* runs_d,
        uint32_t count,
        bool widePackets,
        cudaStream_t stream);

} // namespace openzl::gpu
