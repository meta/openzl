// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/tokenize/decode_tokenize.cuh"

#include <stdexcept>

namespace openzl::gpu {

void launchTokenizeRuns(const TokenizeRange*, uint32_t numRuns, cudaStream_t)
{
    if (numRuns != 0) {
        throw std::logic_error("CUDA tokenize decode is not implemented");
    }
}

KernelLaunchInfo tokenizeDecodeLaunchInfo()
{
    return { 0, 0 };
}

} // namespace openzl::gpu
