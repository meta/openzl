// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace openzl::gpu::test {

struct EncodedTransposeSplit {
    size_t eltWidth;
    size_t numElts;
    uint32_t formatVersion;
    std::vector<uint8_t> original;
    std::vector<std::vector<uint8_t>> planes;
};

EncodedTransposeSplit encodeTransposeSplit(
        size_t eltWidth,
        size_t numElts,
        uint32_t formatVersion,
        uint32_t seed);

} // namespace openzl::gpu::test
