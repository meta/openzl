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

/// Addresses and seed for a single delta_int decode. Buffers may be unaligned.
struct DeltaRange {
    const uint8_t* src; ///< Deltas, including the seed for legacy frames.
    uint8_t* dst;
    size_t nbElts; ///< Number of output elements including the seed, if any.
    uint64_t firstValue; ///< Numeric value of the header seed, if present.
    uint8_t eltWidth;    ///< Width of both streams, in bytes.
    bool firstInHeader;  ///< If set, src has one fewer element than dst.
};

/// Checks the transform, metadata, and declared stream extents before binding.
bool isDeltaRun(const CodecRunInfo& run);

/// Validates and stages a bound run, reading only its host codec header.
std::optional<DeltaRange> asDeltaRange(const BoundCodecRun& run);

} // namespace openzl::gpu
