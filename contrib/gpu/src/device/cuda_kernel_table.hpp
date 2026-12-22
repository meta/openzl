// Copyright (c) Meta Platforms, Inc. and affiliates.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#pragma once

#include "contrib/gpu/src/codecs/delta/decode_delta_cuda_mode.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/device/cuda_device.hpp"

namespace openzl::gpu {

/// The CUDA runtime's kernels for each standard codec, and its utility
/// kernels.
DeviceKernelTable cudaKernelTable(
        const CudaDeviceOptions& options = {},
        bool transposeSplitWideStores    = false,
        DeltaCudaMode deltaMode          = DeltaCudaMode::portable);

} // namespace openzl::gpu
