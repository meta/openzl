// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "contrib/gpu/src/codecs/tokenize/decode_tokenize_binding.hpp"
#include "contrib/gpu/src/common/cuda_launch.cuh"
#include "contrib/gpu/src/common/slice_plan.cuh"

namespace openzl::gpu {

inline size_t tokenizeSplitThreshold(size_t totalElts)
{
    // Aim for about 512 slices of work, in multiples of four elements.
    // This is the whole-run cutoff; the long kernel can use smaller tiles.
    const size_t target =
            std::clamp(sliceCount(totalElts, 512), size_t{ 4096 }, size_t{ 16384 });
    return (target + 3) & ~size_t{ 3 };
}

__host__ __device__ constexpr bool isWide32BitGather(
        size_t valueWidth,
        size_t indexWidth,
        size_t alphabetSize)
{
    return valueWidth == 4 && indexWidth == 2 && alphabetSize >= 8192;
}

__host__ __device__ constexpr bool isCompactFixed2Run(
        size_t numElts,
        size_t valueWidth,
        size_t indexWidth,
        size_t alphabetSize)
{
    return numElts == 128 && valueWidth == 2 && indexWidth == 1
            && alphabetSize <= 32;
}

// Dense batches amortize the work of packing four independent runs per warp.
constexpr size_t kMinCompactFixed2Runs = size_t{ 1 } << 18;

constexpr bool isSmallFixed2Tile(
        size_t numElts,
        size_t valueWidth,
        size_t indexWidth,
        size_t alphabetSize)
{
    return numElts <= 4096 && valueWidth == 2 && indexWidth == 1
            && alphabetSize <= 256;
}

inline size_t tokenizeTileElements(
        size_t threshold,
        size_t valueWidth,
        size_t indexWidth,
        size_t alphabetSize)
{
    if (threshold <= 8192 && valueWidth == 2 && indexWidth == 1
        && alphabetSize <= 256) {
        // Keep more tiles in flight for small fixed dictionaries.
        return threshold <= 4096 ? 2048 : 4096;
    }
    // Smaller shards benefit from more blocks. All full tile sizes preserve
    // 32-byte output sector alignment for the typed store paths.
    if (threshold <= 8192
        || (threshold < 16384 && valueWidth == 3 && indexWidth == 1
            && alphabetSize <= 256)) {
        return 2048;
    }
    if (valueWidth == 8 && indexWidth == 2 && alphabetSize == 256) {
        return 4096;
    }
    // More independent blocks hide the latency of wide dictionary lookups.
    return isWide32BitGather(valueWidth, indexWidth, alphabetSize)
            ? 4096
            : threshold < 16384 ? 8192 : 16384;
}

inline size_t tokenizeDescriptorCount(
        size_t numElts,
        size_t threshold,
        size_t valueWidth,
        size_t indexWidth,
        size_t alphabetSize)
{
    return numElts <= threshold
            ? (numElts != 0)
            : sliceCount(
                      numElts,
                      tokenizeTileElements(
                              threshold, valueWidth, indexWidth, alphabetSize));
}

template <typename Emit>
void describeTokenizeRange(TokenizeRange run, size_t threshold, Emit emit)
{
    if (run.nbElts <= threshold) {
        if (run.nbElts != 0) {
            emit(run);
        }
        return;
    }
    const size_t tileElts = tokenizeTileElements(
            threshold, run.eltWidth, run.indexWidth, run.alphabetSize);
    bool first = true;
    while (run.nbElts != 0) {
        const size_t count = std::min(run.nbElts, tileElts);
        TokenizeRange tile = run;
        tile.nbElts        = count;
        tile.tiled         = 1;
        tile.interior      = !first && run.nbElts - count >= 16;
        emit(tile);
        run.indices += count * run.indexWidth;
        run.dst += count * run.eltWidth;
        run.nbElts -= count;
        first = false;
    }
}

/**
 * Enqueues decode of @p numRuns validated short runs on @p stream.
 *
 * @p runs_d points to a naturally aligned array of @c TokenizeRange on the
 * device. The descriptors and their buffers must remain valid until the
 * stream work completes. The dictionary, indices, and destination buffers
 * may be unaligned.
 *
 * Each warp decodes one run at a time unless @p compactFixed2 selects dense
 * fixed-record batches on devices supporting sector stores. The device selects
 * SectorStores at creation. A zero count launches nothing. Throws on CUDA errors.
 */
template <bool SectorStores>
void launchTokenizeRuns(
        const TokenizeRange* runs_d,
        uint32_t numRuns,
        cudaStream_t stream,
        bool compactFixed2 = false);

/// Each 128-thread block decodes one tile at a time, sharing a dictionary.
template <bool SectorStores>
void launchTokenizeTiles(
        const TokenizeRange* tiles_d,
        uint32_t numTiles,
        cudaStream_t stream,
        bool smallFixed2 = false);

/// Block size and maximum resident blocks per SM on the current device.
template <bool SectorStores>
KernelLaunchInfo tokenizeDecodeLaunchInfo(bool compactFixed2 = false);
template <bool SectorStores>
KernelLaunchInfo tokenizeTileLaunchInfo(bool smallFixed2 = false);

} // namespace openzl::gpu
