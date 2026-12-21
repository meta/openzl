// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <optional>

namespace openzl::gpu {

enum class DeltaCudaMode {
    portable,
    sm80,
    widePackets,
};

/// Probe once per device at stream binding, not in a decode launch.
std::optional<DeltaCudaMode> queryDeltaCudaMode(int ordinal);

/// For benchmarks and tests that bypass the device's stream binding.
DeltaCudaMode deltaCudaModeOnCurrentDevice();

} // namespace openzl::gpu
