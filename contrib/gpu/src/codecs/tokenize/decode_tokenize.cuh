// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// Copyright (c) Meta Platforms, Inc. and affiliates.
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

constexpr size_t kTokenizeDictionaryPrefixBytes = 2 * 1024;

inline size_t tokenizeSplitThreshold(size_t totalElts)
{
    // Aim for about 512 slices of work, in multiples of four elements.
    // This is the whole-run cutoff; the long kernel can use smaller tiles.
    const size_t target = std::clamp(
            sliceCount(totalElts, 512), size_t{ 4096 }, size_t{ 16384 });
    return (target + 3) & ~size_t{ 3 };
}

template <typename Value>
__host__ __device__ constexpr bool isWideDictionaryGather(
        size_t valueWidth,
        size_t indexWidth,
        size_t alphabetSize)
{
    // A U64 alphabet that no longer fits in the prefix uses the direct
    // block gather. For U32 the crossover is a 32 KiB alphabet.
    constexpr size_t minEntries = sizeof(Value) == sizeof(uint64_t)
            ? kTokenizeDictionaryPrefixBytes / sizeof(Value) + 1
            : 32 * 1024 / sizeof(Value);
    return valueWidth == sizeof(Value) && indexWidth == sizeof(uint16_t)
            && alphabetSize >= minEntries;
}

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

constexpr bool isBlockFixed2Run(
        size_t numElts,
        size_t valueWidth,
        size_t indexWidth,
        size_t alphabetSize)
{
    // A block can use at least one 16-index packet per lane. Retain the
    // warp path for denser batches of shorter runs.
    return numElts >= 128 * 16
            && isFixed2SectorRun(numElts, valueWidth, indexWidth, alphabetSize);
}

inline bool isTiledTokenizeRun(
        size_t numElts,
        size_t threshold,
        size_t valueWidth,
        size_t indexWidth,
        size_t alphabetSize)
{
    // The block path has a direct gather for wide 64-bit dictionaries.
    // Keep that route even when a run fits in one tile or the merged
    // batch is too large to combine short runs and tiles in one launch.
    return numElts > threshold
            || isBlockFixed2Run(numElts, valueWidth, indexWidth, alphabetSize)
            || (numElts != 0
                && isWideDictionaryGather<uint64_t>(
                        valueWidth, indexWidth, alphabetSize));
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

inline TokenizeShortPath
chooseTokenizeShortPath(size_t numRuns, size_t compactRuns, uint64_t shortFlags)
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

constexpr bool
useTokenizeLatencyTiles(size_t numShort, size_t numRanges, uint64_t shortFlags)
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
    const bool fewShorts                = numShort < kPopulatedWarpRuns;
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
    return isWideDictionaryGather<uint32_t>(
                   valueWidth, indexWidth, alphabetSize)
            ? 4096
            : threshold < 16384 ? 8192
                                : 16384;
}

inline size_t tokenizeBlockElements(
        size_t numElts,
        size_t threshold,
        size_t valueWidth,
        size_t indexWidth,
        size_t alphabetSize)
{
    // Give an ordinary fixed2 run a block without adding descriptors when
    // it is already short enough to stay whole.
    if (numElts <= threshold
        && isBlockFixed2Run(numElts, valueWidth, indexWidth, alphabetSize)) {
        return numElts;
    }
    return tokenizeTileElements(
            threshold, valueWidth, indexWidth, alphabetSize);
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
                      tokenizeBlockElements(
                              numElts,
                              threshold,
                              valueWidth,
                              indexWidth,
                              alphabetSize));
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
    const size_t tileElts = tokenizeBlockElements(
            run.nbElts,
            threshold,
            run.eltWidth,
            run.indexWidth,
            run.alphabetSize);
    bool first = true;
    while (run.nbElts != 0) {
        const size_t count = std::min(run.nbElts, tileElts);
        TokenizeRange tile = run;
        tile.nbElts        = count;
        tile.tiled         = 1;
        tile.interior      = !first && run.nbElts - count >= 16;
        emit(tile);
        run.indices_d += count * run.indexWidth;
        run.dst_d += count * run.eltWidth;
        run.nbElts -= count;
        first = false;
    }
}

/**
 * Whether this translation unit's compile-time build configuration prefers
 * Blackwell sector-store tokenize kernels for compute capability
 * `(major, minor)`.
 *
 * Checks only NVCC 13+ and `__CUDA_ARCH_LIST__`; makes no CUDA calls and does
 * not inspect which cubin or PTX image the CUDA driver loads at runtime.
 */
bool tokenizeSectorStoresBuiltFor(int major, int minor) noexcept;

/**
 * Whether the calling thread's current CUDA device and this translation unit's
 * compile-time build configuration prefer Blackwell sector-store tokenize
 * kernels.
 *
 * Requires an SM 100+ device, NVCC 13+, CUDA runtime 13+, and a qualifying
 * SM 100+ virtual architecture (`<=` target SM) in `__CUDA_ARCH_LIST__`. Does
 * not inspect which cubin or PTX image the CUDA driver loads; if a mixed build
 * JIT-compiles an older PTX image, the `SectorStores = true` kernel executes
 * its portable device fallback and produces the same bytes. Returns @c false
 * on CUDA 12.8 or `sm_80`-only builds, or if querying the current CUDA device
 * fails. Preserves any pending caller CUDA error.
 */
bool tokenizeSectorStoresPreferredOnCurrentDevice();

/**
 * Enqueues decode of @p numRuns validated short runs on @p stream without
 * probing device capability. Callers choose @c SectorStores at setup time
 * (for example via @c tokenizeSectorStoresPreferredOnCurrentDevice() or
 * @c tokenizeCudaKernels(target)).
 *
 * @p runs_d points to a naturally aligned array of @c TokenizeRange on the
 * device. The descriptors and their buffers must remain valid until the
 * stream work completes. The dictionary, indices, and destination buffers
 * may be unaligned. When compiled without SM 100+ sector stores, the
 * @c SectorStores = @c true instantiation executes the portable fallback body.
 * A zero count launches nothing.
 */
template <bool SectorStores>
void launchTokenizeRuns(
        const TokenizeRange* runs_d,
        uint32_t numRuns,
        cudaStream_t stream,
        TokenizeShortPath path = TokenizeShortPath::generic);

/// Each 128-thread block decodes one non-empty range (@c nbElts > 0) at a time
/// without probing device capability. The low-latency path also accepts whole
/// runs so a small merged batch needs only one launch. When compiled without
/// SM 100+ sector stores, @c SectorStores = @c true executes the portable
/// fallback body.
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
