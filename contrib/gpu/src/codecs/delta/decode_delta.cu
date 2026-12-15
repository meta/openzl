// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/delta/decode_delta.cuh"

#include <stdexcept>

namespace openzl::gpu {

void launchDeltaRuns(const DeltaRange*, uint32_t count, cudaStream_t)
{
    if (count != 0) {
        throw std::logic_error("CUDA delta_int decode is not implemented");
    }
}

} // namespace openzl::gpu
