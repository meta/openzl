// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include "contrib/gpu/src/common/codec_decode_execution.hpp"

namespace openzl::gpu {

/// The CUDA implementation, shared by both standard bitpack IDs.
poly::span<const DecodeKernel> bitpackCudaKernels();

} // namespace openzl::gpu
