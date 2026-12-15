// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "openzl/zl_version.h"

namespace openzl::gpu::test {

inline constexpr std::array<uint32_t, 3> kDeltaTestVersions{
    12,
    13,
    ZL_MAX_FORMAT_VERSION
};
inline constexpr std::array<size_t, 4> kDeltaTestWidths{ 1, 2, 4, 8 };

struct DeltaTestRun {
    uint32_t version;
    size_t width;
    std::vector<uint8_t> original;
    std::vector<uint8_t> encoded;
    std::vector<std::byte> header;
};

/// Encodes with the standard CPU node and copies the actual stream and header.
void encodeDeltaTestRun(DeltaTestRun& run, size_t count);

} // namespace openzl::gpu::test
