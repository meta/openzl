// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"

namespace openzl::gpu {

/// A validated LSB-first packed stream and its separate destination.
struct BitpackRange {
    const uint8_t* src_d = nullptr;
    uint8_t* dst_d       = nullptr;
    size_t srcBytes      = 0;
    size_t nbElts        = 0;
    uint32_t eltWidth    = 0;
    uint32_t nbBits      = 0;
};

bool isBitpackRun(const CodecRunInfo& run);

/// Returns a range only when the metadata, extents and addresses agree.
std::optional<BitpackRange> asBitpackRange(const BoundCodecRun& run);

} // namespace openzl::gpu
