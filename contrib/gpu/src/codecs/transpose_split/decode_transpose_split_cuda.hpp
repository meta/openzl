// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstddef>
#include <optional>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

struct TransposeSplitLaunch;

/// Plans the kernel launch that @c transposeSplitCudaKernels will issue for
/// @p descriptors_h described with @p choices.
TransposeSplitLaunch planDescribedTransposeSplitLaunch(
        const BatchChoices& choices,
        poly::span<const std::byte> descriptors_h,
        bool wideStores);

/// Probes an ordinal at stream binding. No value means the probe failed.
std::optional<bool> queryTransposeSplitWideStores(int ordinal);

/// Capability for callers that launch this codec directly.
bool transposeSplitWideStoresOnCurrentDevice();

/// CUDA callbacks specialized for the capability selected by the caller.
poly::span<const DecodeKernel> transposeSplitCudaKernels(bool wideStores);

} // namespace openzl::gpu
