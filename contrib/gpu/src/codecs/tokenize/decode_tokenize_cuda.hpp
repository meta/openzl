// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include "contrib/gpu/src/common/codec_decode_execution.hpp"

namespace openzl::gpu {

/**
 * The CUDA runtime's kernel for @c tokenize_numeric and @c tokenize_fixed.
 *
 * `tokenize.cuda` uses one warp per independent run. Its scratch holds the
 * run descriptors, and the kernel accepts unaligned stream addresses.
 */
poly::span<const DecodeKernel> tokenizeCudaKernels();

} // namespace openzl::gpu
