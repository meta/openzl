// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <optional>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"

namespace openzl::gpu {

/// CUDA decode kernels registered for standard delta_int.
poly::span<const DecodeKernel> deltaCudaKernels(bool widePackets = false);

/// Probe at stream binding, not in a decode launch.
std::optional<bool> queryDeltaWidePackets(int ordinal);

/// For benchmarks and tests that bypass the device's stream binding.
bool deltaWidePacketsOnCurrentDevice();

} // namespace openzl::gpu
