// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime_api.h>

#include "contrib/gpu/src/codecs/delta/decode_delta_binding.hpp"

namespace openzl::gpu {

inline constexpr size_t kDeltaSmallRunBytes     = 16 * 1024;
inline constexpr size_t kDeltaTileBytes         = 8 * 1024;
inline constexpr unsigned kDeltaExtentTileShift = 4;
inline constexpr unsigned kDeltaTilesPerExtent  = 1u << kDeltaExtentTileShift;
inline constexpr size_t kDeltaExtentBytes =
        kDeltaTileBytes * kDeltaTilesPerExtent;
inline constexpr size_t kDeltaDenseRunCount     = 1024;
inline constexpr size_t kDeltaInlineExtentCount = 32;

struct DeltaExtent {
    DeltaRange run;
    uint32_t firstTile;
};

struct DeltaInlineExtents {
    DeltaExtent extents[kDeltaInlineExtentCount];
};

/// Count deltas rather than outputs; the last tile also writes the final carry.
constexpr size_t deltaTileCount(size_t numElts, size_t width)
{
    return numElts <= 1 ? numElts
                        : 1 + (numElts - 2) / (kDeltaTileBytes / width);
}

constexpr size_t deltaExtentCount(size_t tiles)
{
    return tiles == 0 ? 0 : 1 + (tiles - 1) / kDeltaTilesPerExtent;
}

constexpr unsigned deltaTileShift(size_t maxTiles)
{
    unsigned shift = 0;
    while ((1u << shift) < maxTiles) {
        ++shift;
    }
    return shift;
}

constexpr bool
tileSparseDeltaRuns(size_t runs, size_t mediumRuns, unsigned tileShift)
{
    // Sparse launches can spread their work across blocks when the state
    // reserved by the medium runs also covers the shorter neighbors.
    return runs < kDeltaDenseRunCount && mediumRuns != 0
            && (runs << tileShift) <= mediumRuns * kDeltaTilesPerExtent;
}

constexpr bool tileInlineDeltaTail(size_t runs, size_t mediumRuns)
{
    return runs < kDeltaDenseRunCount && mediumRuns != 0 && mediumRuns < runs
            && mediumRuns <= kDeltaInlineExtentCount;
}

struct DeltaTileState {
    uint64_t* aggregates_d;
    uint64_t* inclusives_d;
    uint32_t* flags_d;
    uint32_t* next_d;
};

/**
 * Enqueues one delta kernel for @p count validated ranges on @p stream.
 *
 * @p runs_d points to an aligned, device-resident array, as produced by
 * binding with @c asDeltaRange and uploading the result. Stream buffers can
 * start at any byte address, and size and element width may vary per range.
 * Outputs must not overlap inputs or other outputs. Descriptors and buffers
 * must stay valid until decode completes.
 * With @p smallOnly, runs larger than kDeltaSmallRunBytes are skipped.
 * A zero count launches nothing. Throws on CUDA launch errors.
 */
void launchDeltaRuns(
        const DeltaRange* runs_d,
        uint32_t count,
        bool widePackets,
        cudaStream_t stream,
        bool smallOnly = false);

/// The caller clears flags_d and next_d before launching tiled work.
void launchDeltaExtents(
        const DeltaExtent* extents_d,
        DeltaTileState state,
        uint32_t count,
        unsigned tileShift,
        bool widePackets,
        cudaStream_t stream);

void launchDeltaTiledRuns(
        const DeltaRange* runs_d,
        DeltaTileState state,
        uint32_t count,
        unsigned tileShift,
        bool widePackets,
        cudaStream_t stream);

void launchInlineDeltaExtents(
        const DeltaInlineExtents& extents,
        DeltaTileState state,
        uint32_t count,
        unsigned tileShift,
        bool widePackets,
        cudaStream_t stream);

} // namespace openzl::gpu
