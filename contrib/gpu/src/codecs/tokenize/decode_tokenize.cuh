// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstdint>

#include "contrib/gpu/src/codecs/tokenize/decode_tokenize_binding.hpp"
#include "contrib/gpu/src/common/cuda_launch.cuh"

namespace openzl::gpu {

/**
 * Enqueues decode of @p numRuns validated runs on @p stream.
 *
 * @p runs_d points to a naturally aligned array of @c TokenizeRange on the
 * device. The descriptors and their buffers must remain valid until the
 * stream work completes. The dictionary, indices, and destination buffers
 * may be unaligned.
 *
 * Each warp decodes one run at a time. A zero count launches nothing.
 * Throws on CUDA errors.
 */
void launchTokenizeRuns(
        const TokenizeRange* runs_d,
        uint32_t numRuns,
        cudaStream_t stream);

/// Block size and maximum resident blocks per SM on the current device.
KernelLaunchInfo tokenizeDecodeLaunchInfo();

} // namespace openzl::gpu
