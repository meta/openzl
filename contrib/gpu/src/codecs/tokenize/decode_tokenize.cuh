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

template <typename Value>
__host__ __device__ constexpr bool isWideDictionaryGather(
        size_t valueWidth,
        size_t indexWidth,
        size_t alphabetSize)
{
    constexpr size_t kWideDictionaryBytes = 32 * 1024;
    return valueWidth == sizeof(Value) && indexWidth == sizeof(uint16_t)
            && alphabetSize >= kWideDictionaryBytes / sizeof(Value);
}

inline bool isTiledTokenizeRun(
        size_t numElts,
        size_t threshold,
        size_t valueWidth,
        size_t indexWidth,
        size_t alphabetSize)
{
    // Little of a wide 64-bit dictionary fits in the warp's 2 KiB prefix.
    // Use blocks sooner to avoid a tail of global gathers in a few warps.
    constexpr size_t kWideU64ShortLimit = 1024;
    const size_t cutoff = isWideDictionaryGather<uint64_t>(
                                  valueWidth, indexWidth, alphabetSize)
            ? std::min(threshold, kWideU64ShortLimit)
            : threshold;
    return numElts > cutoff;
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

__host__ __device__ constexpr bool isFixed2SectorRun(
        size_t numElts,
        size_t valueWidth,
        size_t indexWidth,
        size_t alphabetSize)
{
    // One warp's worth of 16-index packets.
    return numElts >= 512 && valueWidth == 2 && indexWidth == 1
            && alphabetSize <= 256;
}

enum class TokenizeShortPath { generic, compactFixed2, sectorFixed2 };

enum TokenizeShortFlag : uint64_t {
    kHasNonSectorShortRun = 1,
    kHasNonTinyShortRun   = 2,
};

constexpr uint64_t tokenizeShortFlags(
        size_t numElts,
        size_t valueWidth,
        size_t indexWidth,
        size_t alphabetSize)
{
    uint64_t flags = 0;
    if (!isFixed2SectorRun(numElts, valueWidth, indexWidth, alphabetSize)) {
        flags |= kHasNonSectorShortRun;
    }
    // Four positions per lane is one warp packet step.
    if (numElts > 4 * 32) {
        flags |= kHasNonTinyShortRun;
    }
    return flags;
}

inline TokenizeShortPath chooseTokenizeShortPath(
        size_t numRuns,
        size_t compactRuns,
        uint64_t shortFlags)
{
    if (numRuns >= kMinCompactFixed2Runs && compactRuns == numRuns) {
        return TokenizeShortPath::compactFixed2;
    }
    if (numRuns != 0 && (shortFlags & kHasNonSectorShortRun) == 0) {
        return TokenizeShortPath::sectorFixed2;
    }
    return TokenizeShortPath::generic;
}

enum class TokenizeTilePath { generic, smallFixed2, lowLatency };

constexpr bool useTokenizeLatencyTiles(
        size_t numShort,
        size_t numRanges,
        uint64_t shortFlags)
{
    // In a small merged batch, a block per short run exposes more work than
    // four runs per block. Short runs and existing tiles can share a launch
    // without splitting again or rearranging the pre-sized descriptors.
    constexpr size_t kMaxLatencyDescriptors = 2048;
    if (numShort == 0 || numRanges > kMaxLatencyDescriptors) {
        return false;
    }
    // 512 short runs already give the warp path 128 blocks. Keep sufficiently
    // populated uniform launches on that path and avoid spending a full
    // block on each of many tiny runs.
    constexpr size_t kPopulatedWarpRuns = 4 * 128;
    const bool fewShorts = numShort < kPopulatedWarpRuns;
    const bool hasNonTiny = (shortFlags & kHasNonTinyShortRun) != 0;
    return numShort == numRanges ? fewShorts && hasNonTiny
                                 : fewShorts || hasNonTiny;
}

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
    return isWideDictionaryGather<uint32_t>(valueWidth, indexWidth, alphabetSize)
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
    return !isTiledTokenizeRun(
                   numElts, threshold, valueWidth, indexWidth, alphabetSize)
            ? (numElts != 0)
            : sliceCount(
                      numElts,
                      tokenizeTileElements(
                              threshold, valueWidth, indexWidth, alphabetSize));
}

template <typename Emit>
void describeTokenizeRange(TokenizeRange run, size_t threshold, Emit emit)
{
    if (!isTiledTokenizeRun(
                run.nbElts,
                threshold,
                run.eltWidth,
                run.indexWidth,
                run.alphabetSize)) {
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
 * Each warp decodes one run at a time unless @p path selects the compact
 * fixed-record variant. On devices supporting sector stores, @p path may
 * also select a variant for batches of ordinary two-byte runs. The device
 * selects SectorStores at creation. A zero count launches nothing.
 */
template <bool SectorStores>
void launchTokenizeRuns(
        const TokenizeRange* runs_d,
        uint32_t numRuns,
        cudaStream_t stream,
        TokenizeShortPath path = TokenizeShortPath::generic);

/// Each 128-thread block decodes one range at a time. The low-latency path
/// also accepts whole runs so a small merged batch needs only one launch.
template <bool SectorStores>
void launchTokenizeTiles(
        const TokenizeRange* tiles_d,
        uint32_t numTiles,
        cudaStream_t stream,
        TokenizeTilePath path = TokenizeTilePath::generic);

/// Block size and maximum resident blocks per SM on the current device.
template <bool SectorStores>
KernelLaunchInfo tokenizeDecodeLaunchInfo(
        TokenizeShortPath path = TokenizeShortPath::generic);
template <bool SectorStores>
KernelLaunchInfo tokenizeTileLaunchInfo(
        TokenizeTilePath path = TokenizeTilePath::generic);

} // namespace openzl::gpu
