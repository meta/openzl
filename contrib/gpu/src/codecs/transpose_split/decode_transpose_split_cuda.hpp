// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstddef>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/cuda_target.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

struct TransposeSplitLaunch;

/// Plans the kernel launch that @c transposeSplitCudaKernels will issue for
/// @p descriptors_h described with @p choices.
TransposeSplitLaunch planDescribedTransposeSplitLaunch(
        const BatchChoices& choices,
        poly::span<const std::byte> descriptors_h,
        bool wideStores);

/// Whether the current CUDA device and compile-time build configuration prefer
/// wide stores for callers that launch this codec directly. Does not inspect
/// which cubin or PTX image the driver loads.
bool transposeSplitWideStoresOnCurrentDevice();

/// CUDA callbacks specialized for @p target.
poly::span<const DecodeKernel> transposeSplitCudaKernels(
        const CudaTarget& target = {});

/// CUDA callbacks specialized for the capability selected by the caller.
poly::span<const DecodeKernel> transposeSplitCudaKernels(bool wideStores);

} // namespace openzl::gpu
