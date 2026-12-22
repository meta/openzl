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

/// One whole run or a tile of a long run. All pointers are device addresses.
struct TokenizeRange {
    const uint8_t* alphabet_d = nullptr;
    const uint8_t* indices_d  = nullptr;
    uint8_t* dst_d            = nullptr;
    size_t alphabetSize       = 0;
    size_t nbElts             = 0;
    size_t eltWidth           = 0;
    size_t indexWidth         = 0;
    uint8_t tiled             = 0;
    // There are at least 16 valid index elements on both sides of this tile.
    uint8_t interior = 0;
};

/**
 * Whether @p run is a supported tokenize run with consistent stream shapes
 * and enough input and output storage. This does not inspect device addresses.
 */
bool isTokenizeRun(const CodecRunInfo& run);

/**
 * Describes the arrays of @p run for the tokenize kernel.
 *
 * @returns The descriptor, or no value if @p run fails @c isTokenizeRun, the
 * bound stream counts are wrong, or a nonempty run has a null address.
 */
std::optional<TokenizeRange> asTokenizeRange(const BoundCodecRun& run);

} // namespace openzl::gpu
