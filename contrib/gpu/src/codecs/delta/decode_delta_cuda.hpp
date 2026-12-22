// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include "contrib/gpu/src/codecs/delta/decode_delta_cuda_mode.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"

namespace openzl::gpu {

/// CUDA decode kernels registered for standard delta_int.
poly::span<const DecodeKernel> deltaCudaKernels(
        DeltaCudaMode mode = DeltaCudaMode::portable);

} // namespace openzl::gpu
