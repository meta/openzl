// Copyright (c) Meta Platforms, Inc. and affiliates.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#pragma once

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/cuda_target.hpp"

namespace openzl::gpu {

/// The CUDA device's kernels for each standard codec, and its utility kernels.
DeviceKernelTable cudaKernelTable(const CudaTarget& target = {});

} // namespace openzl::gpu
