// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"

namespace openzl::gpu {

/// A flatpack run whose exact output size has already been planned.
struct FlatpackRange {
    const uint8_t* alphabet_d;
    const uint8_t* packed_d;
    uint8_t* dst_d;
    // Readable bytes from packed_d through the original run's trailer.
    size_t packedBytes;
    size_t numElts;
    uint32_t alphabetSize;
    uint32_t bitsPerIndex;
    uint32_t frameIndex = 0;
    uint32_t trailerBit = 0;
    uint64_t reportRank = 0;
};

enum class FlatpackRoute { Warp, Cta };

constexpr size_t kFlatpackCtaMinElts   = 1024;
constexpr size_t kFlatpackTileElts     = 8192;
constexpr size_t kFlatpackWholeRunElts = 2 * kFlatpackTileElts;
static_assert(kFlatpackTileElts % 32 == 0); // packed bytes and vector stores

constexpr FlatpackRoute flatpackRoute(size_t elements)
{
    // Route the original run, never an individual tile (even a tiny tail).
    return elements < kFlatpackCtaMinElts ? FlatpackRoute::Warp
                                          : FlatpackRoute::Cta;
}

constexpr size_t flatpackTileCount(size_t elements)
{
    return elements <= kFlatpackWholeRunElts
            ? 1
            : 1 + (elements - 1) / kFlatpackTileElts;
}

inline FlatpackRange flatpackTile(FlatpackRange run, size_t startElt)
{
    if (run.numElts <= kFlatpackWholeRunElts) {
        return run;
    }
    // Tile starts are whole packed bytes for all widths. Retain the original
    // extent's end for validation and bounds; only this tile writes outputs.
    const size_t startByte = startElt / 8 * run.bitsPerIndex;
    run.packed_d += startByte;
    run.packedBytes -= startByte;
    if (startElt != 0) {
        run.dst_d += startElt;
    }
    run.numElts = std::min(run.numElts - startElt, kFlatpackTileElts);
    return run;
}

bool isFlatpackRun(const CodecRunInfo& run);
std::optional<FlatpackRange> asFlatpackRange(const BoundCodecRun& run);

} // namespace openzl::gpu
