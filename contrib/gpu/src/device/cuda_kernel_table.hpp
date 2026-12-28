// Copyright (c) Meta Platforms, Inc. and affiliates.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#pragma once

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/cuda_target.hpp"
#include "contrib/gpu/src/device/cuda_device.hpp"

namespace openzl::gpu {

/// The CUDA runtime's kernels for each standard codec, and its utility
/// kernels, selected for @p target without calling CUDA.
DeviceKernelTable cudaKernelTable(
        const CudaDeviceOptions& options = {},
        const CudaTarget& target         = {});

} // namespace openzl::gpu
