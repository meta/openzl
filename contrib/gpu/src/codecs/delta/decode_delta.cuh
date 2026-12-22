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
#include "contrib/gpu/src/codecs/delta/decode_delta_cuda_mode.hpp"

namespace openzl::gpu {

inline constexpr size_t kDeltaSmallRunBytes         = 16 * 1024;
inline constexpr size_t kDeltaSm80WideSmallRunBytes = 12 * 1024;
inline constexpr size_t kDeltaTileBytes             = 8 * 1024;
inline constexpr unsigned kDeltaExtentTileShift     = 4;
inline constexpr unsigned kDeltaTilesPerExtent = 1u << kDeltaExtentTileShift;
inline constexpr size_t kDeltaExtentBytes =
        kDeltaTileBytes * kDeltaTilesPerExtent;
inline constexpr size_t kDeltaDenseMediumRuns       = 512;
inline constexpr size_t kDeltaSm80DenseMediumRuns   = 832;
inline constexpr size_t kDeltaSm80MaxDenseWarpBytes = 9 * kDeltaTileBytes;
inline constexpr size_t kDeltaDenseLongRuns         = 768;
inline constexpr size_t kDeltaInlineExtentCount     = 64;
inline constexpr size_t kDeltaInlineScanRuns        = 1024;
inline constexpr size_t kDeltaSmallMixMaxRuns       = 1024;
inline constexpr size_t kDeltaSmallMixMaxTiles      = 4;

/// The host planner and the warp kernel must agree on which runs to tile.
__host__ __device__ constexpr size_t deltaSmallRunBytes(
        size_t width,
        DeltaCudaMode mode)
{
    return mode == DeltaCudaMode::sm80 && width == sizeof(uint64_t)
            ? kDeltaSm80WideSmallRunBytes
            : kDeltaSmallRunBytes;
}

constexpr size_t deltaDenseMediumRuns(DeltaCudaMode mode)
{
    return mode == DeltaCudaMode::sm80 ? kDeltaSm80DenseMediumRuns
                                       : kDeltaDenseMediumRuns;
}

constexpr size_t deltaMaxWarpRunBytes(size_t width)
{
    return width == sizeof(uint64_t) ? kDeltaExtentBytes / 2
                                     : kDeltaExtentBytes;
}

constexpr bool
canUseDenseDeltaWarpExtent(size_t numElts, size_t width, DeltaCudaMode mode)
{
    // Keep the ordinary extent route for sparse batches and larger runs.
    // A dense-warp candidate always fits in one extent.
    const size_t maxBytes = mode == DeltaCudaMode::sm80
            ? kDeltaSm80MaxDenseWarpBytes
            : kDeltaExtentBytes;
    return mode != DeltaCudaMode::portable && width == sizeof(uint64_t)
            && numElts > deltaMaxWarpRunBytes(width) / width + 1
            && numElts - 1 <= maxBytes / width;
}

constexpr bool useDenseDeltaWarpExtents(
        size_t count,
        size_t eligible,
        size_t maxTiles,
        DeltaCudaMode mode)
{
    if (mode == DeltaCudaMode::sm80) {
        return count == eligible && count >= deltaDenseMediumRuns(mode);
    }
    // The first tile beyond the regular warp limit still benefits at the
    // regular density cutoff. Longer runs need more independent warps.
    constexpr size_t kFirstExtentTiles =
            deltaMaxWarpRunBytes(sizeof(uint64_t)) / kDeltaTileBytes + 1;
    const size_t minRuns = maxTiles <= kFirstExtentTiles ? kDeltaDenseMediumRuns
                                                         : kDeltaDenseLongRuns;
    return mode == DeltaCudaMode::widePackets && count == eligible
            && count >= minRuns;
}

constexpr unsigned deltaDenseExtentTileShift(size_t count, bool widePackets)
{
    return CUDART_VERSION >= 13000 && widePackets
                    && count >= kDeltaDenseLongRuns
            ? kDeltaExtentTileShift - 1
            : kDeltaExtentTileShift;
}

inline bool hasDenseDeltaWarpAlignment(
        const DeltaRange& run,
        DeltaCudaMode mode)
{
    const auto src = reinterpret_cast<uintptr_t>(run.src_d)
            + (run.firstInHeader ? 0 : run.eltWidth);
    const auto dst       = reinterpret_cast<uintptr_t>(run.dst_d);
    const uintptr_t mask = mode == DeltaCudaMode::sm80 ? 15u : 31u;
    return ((src | dst) & mask) == 0;
}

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

constexpr bool
canTileSmallDeltaMixRun(size_t numElts, size_t width, DeltaCudaMode mode)
{
    // A near-cutoff run has at least one full tile. Leave tiny runs and
    // the portable schedules alone.
    return mode != DeltaCudaMode::portable && width == sizeof(uint64_t)
            && numElts > kDeltaTileBytes / width
            && deltaTileCount(numElts, width) <= kDeltaSmallMixMaxTiles;
}

constexpr bool
tileSmallDeltaMix(size_t count, size_t mediumRuns, size_t eligibleRuns)
{
    return mediumRuns != 0 && mediumRuns < count && eligibleRuns == count
            && count <= kDeltaSmallMixMaxRuns;
}

constexpr unsigned deltaTileShift(size_t maxTiles)
{
    unsigned shift = 0;
    while ((1u << shift) < maxTiles) {
        ++shift;
    }
    return shift;
}

constexpr bool tileSparseDeltaRuns(
        size_t runs,
        size_t mediumRuns,
        unsigned tileShift,
        DeltaCudaMode mode)
{
    // Sparse launches can spread their work across blocks when the state
    // reserved by the medium runs also covers the shorter neighbors.
    return mediumRuns != 0 && mediumRuns < deltaDenseMediumRuns(mode)
            && runs <= (mediumRuns * kDeltaTilesPerExtent >> tileShift);
}

constexpr bool tileDeltaTail(size_t runs, size_t mediumRuns, DeltaCudaMode mode)
{
    // Only the medium work itself can be dense enough to stay on warps.
    return mediumRuns != 0 && mediumRuns < runs
            && mediumRuns < deltaDenseMediumRuns(mode);
}

constexpr bool inlineDeltaExtents(size_t extents, size_t runsToScan)
{
    // A small tile list need not be cheap to find in a large mixed batch.
    return extents <= kDeltaInlineExtentCount
            && runsToScan <= kDeltaInlineScanRuns;
}

struct DeltaWarpTail {
    DeltaRange* runs_d = nullptr;
    uint32_t* count_d  = nullptr;
};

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
 * With @p smallOnly, runs larger than the small-run limit are skipped.
 * If @p tail supplies buffers, the skipped ranges are compacted there.
 * The caller must zero the tail count and reserve one slot per skipped range.
 * A zero count launches nothing. Throws on CUDA launch errors.
 */
void launchDeltaRuns(
        const DeltaRange* runs_d,
        uint32_t count,
        DeltaCudaMode mode,
        cudaStream_t stream,
        bool smallOnly     = false,
        DeltaWarpTail tail = {});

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
        cudaStream_t stream,
        bool denseWideExtents = false);

void launchInlineDeltaExtents(
        const DeltaInlineExtents& extents,
        DeltaTileState state,
        uint32_t count,
        unsigned tileShift,
        bool widePackets,
        cudaStream_t stream);

} // namespace openzl::gpu
