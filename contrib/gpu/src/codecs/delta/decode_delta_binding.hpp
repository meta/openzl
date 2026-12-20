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
    const uint8_t* src_d; ///< Deltas, including the seed for legacy frames.
    uint8_t* dst_d;
    size_t nbElts; ///< Number of output elements including the seed, if any.
    uint64_t firstValue; ///< Numeric value of the header seed, if present.
    uint8_t eltWidth;    ///< Width of both streams, in bytes.
    bool firstInHeader;  ///< If set, src_d has one fewer element than dst_d.
};

/// Checks the transform, metadata, and declared stream extents before binding.
bool isDeltaRun(const CodecRunInfo& run);

/// Validates device addresses and reads the seed from the host header, if
/// present.
std::optional<DeltaRange> asDeltaRange(const BoundCodecRun& run);

} // namespace openzl::gpu
