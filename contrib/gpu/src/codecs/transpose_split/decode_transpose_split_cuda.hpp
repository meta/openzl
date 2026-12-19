// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include "contrib/gpu/src/common/codec_decode_execution.hpp"

namespace openzl::gpu {

/// Detect at device creation, before any decode (including graph capture).
bool transposeSplitWideStoresOnCurrentDevice();

/// CUDA callbacks for the warp and block routes of the existing transform.
poly::span<const DecodeKernel> transposeSplitCudaKernels(bool wideStores);

} // namespace openzl::gpu
