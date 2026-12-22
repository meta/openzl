// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/delta/decode_delta_cuda.hpp"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <type_traits>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/delta/decode_delta.cuh"
#include "contrib/gpu/src/codecs/delta/decode_delta_binding.hpp"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "openzl/common/errors_internal.h"
#include "openzl/shared/overflow.h"

namespace openzl::gpu {
namespace {

constexpr const char* kName         = "delta_int.cuda";
constexpr size_t kStateBytesPerTile = 2 * sizeof(uint64_t) + sizeof(uint32_t);
constexpr size_t kMaxTiles          = 0;
constexpr size_t kMediumRuns        = 1;
constexpr size_t kSmallMixRuns      = 2;
constexpr size_t kDenseExtentRuns   = 3;
constexpr size_t kTileShift         = 0;
constexpr size_t kLaunchTiles       = 1;
constexpr size_t kTailRuns          = 2;
constexpr size_t kDenseWarpExtents  = 3;

template <bool Tiled>
using Descriptor = std::conditional_t<Tiled, DeltaExtent, DeltaRange>;

static_assert(std::is_trivially_copyable_v<DeltaRange>);
static_assert(std::is_trivially_copyable_v<DeltaExtent>);
static_assert(alignof(DeltaExtent) >= alignof(uint64_t));

bool exceedsBytes(const StreamShape& output, size_t bytes)
{
    // The seed does not consume a delta slot, in either frame format.
    return output.numElts != 0 && output.numElts - 1 > bytes / output.eltWidth;
}

bool needsExtents(const StreamShape& output)
{
    return exceedsBytes(output, deltaMaxWarpRunBytes(output.eltWidth));
}

template <bool Tiled>
bool accepts(const CodecRunInfo& run)
{
    return isDeltaRun(run) && needsExtents(run.outputs.front().shape) == Tiled;
}

template <bool Tiled>
constexpr size_t maxDescriptors()
{
    return Tiled ? size_t{ INT_MAX } / kDeltaTilesPerExtent
                 : size_t{ UINT32_MAX };
}

bool stateSizeOverflows(size_t count, size_t counters, size_t& bytes)
{
    return ZL_overflowMulST(count, kStateBytesPerTile, &bytes)
            || ZL_overflowAddST(bytes, counters * sizeof(uint32_t), &bytes);
}

template <bool Tiled>
bool extentScratchSizeOverflows(size_t extents, size_t& bytes)
{
    size_t tiles, tailBytes;
    return ZL_overflowMulST(extents, kDeltaTilesPerExtent, &tiles)
            || stateSizeOverflows(tiles, Tiled ? 1 : 2, bytes)
            || (!Tiled
                && (ZL_overflowMulST(extents, sizeof(DeltaRange), &tailBytes)
                    || ZL_overflowAddST(bytes, tailBytes, &bytes)));
}

template <bool Tiled, DeltaCudaMode Mode>
ZL_Report measureRuns(
        poly::span<const CodecRunInfo> runs,
        ShardMeasure& measure)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    measure      = {};
    size_t count = 0;
    for (const auto& run : runs) {
        ZL_ERR_IF_NE(run.outputs.size(), 1, parameter_invalid);
        const auto& out = run.outputs.front().shape;
        ZL_ERR_IF(
                out.eltWidth != 1 && out.eltWidth != 2 && out.eltWidth != 4
                        && out.eltWidth != 8,
                parameter_invalid);
        size_t n = out.numElts != 0;
        if constexpr (Tiled) {
            const size_t tiles = deltaTileCount(out.numElts, out.eltWidth);
            n                  = deltaExtentCount(tiles);
            if (canUseDenseDeltaWarpExtent(out.numElts, out.eltWidth, Mode)) {
                ++measure.values[kDenseExtentRuns];
                measure.values[kMaxTiles] =
                        std::max<uint64_t>(measure.values[kMaxTiles], tiles);
            }
        } else {
            if (exceedsBytes(out, deltaSmallRunBytes(out.eltWidth, Mode))) {
                measure.values[kMaxTiles] = std::max<uint64_t>(
                        measure.values[kMaxTiles],
                        deltaTileCount(out.numElts, out.eltWidth));
                ++measure.values[kMediumRuns];
            }
            measure.values[kSmallMixRuns] +=
                    canTileSmallDeltaMixRun(out.numElts, out.eltWidth, Mode);
        }
        ZL_ERR_IF_GT(
                n, maxDescriptors<Tiled>() - count, temporaryLibraryLimitation);
        count += n;
    }
    measure.scratch.numDescriptors = count;
    const size_t stateExtents = Tiled ? count : measure.values[kMediumRuns];
    if (stateExtents != 0) {
        ZL_ERR_IF(
                extentScratchSizeOverflows<Tiled>(
                        stateExtents, measure.scratch.extraBytes),
                temporaryLibraryLimitation);
    }
    if constexpr (!Tiled && Mode != DeltaCudaMode::portable) {
        if (count != 0 && count == measure.values[kSmallMixRuns]
            && count <= kDeltaSmallMixMaxRuns) {
            // Another shard can supply the medium work. Reserve enough
            // state for a promoted batch even in an all-short shard.
            size_t promotedBytes;
            ZL_ERR_IF(
                    stateSizeOverflows(
                            count * kDeltaSmallMixMaxTiles, 1, promotedBytes),
                    temporaryLibraryLimitation);
            measure.scratch.extraBytes =
                    std::max(measure.scratch.extraBytes, promotedBytes);
        }
    }
    return ZL_returnSuccess();
}

template <bool Tiled, DeltaCudaMode Mode>
ZL_Report chooseLaunch(
        poly::span<const ShardMeasure> shards,
        BatchChoices& choices)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t count           = 0;
    size_t maxTiles        = 0;
    size_t mediumRuns      = 0;
    size_t smallMixRuns    = 0;
    size_t denseExtentRuns = 0;
    for (const auto& shard : shards) {
        ZL_ERR_IF_GT(
                shard.scratch.numDescriptors,
                maxDescriptors<Tiled>() - count,
                allocation);
        count += shard.scratch.numDescriptors;
        maxTiles = std::max<size_t>(maxTiles, shard.values[kMaxTiles]);
        if constexpr (Tiled) {
            ZL_ERR_IF_GT(
                    shard.values[kDenseExtentRuns],
                    shard.scratch.numDescriptors,
                    logicError);
            denseExtentRuns += shard.values[kDenseExtentRuns];
        } else {
            ZL_ERR_IF_GT(
                    shard.values[kMediumRuns],
                    shard.scratch.numDescriptors,
                    logicError);
            mediumRuns += shard.values[kMediumRuns];
            ZL_ERR_IF_GT(
                    shard.values[kSmallMixRuns],
                    shard.scratch.numDescriptors,
                    logicError);
            smallMixRuns += shard.values[kSmallMixRuns];
        }
    }
    choices                     = {};
    const bool denseWarpExtents = Tiled
            && useDenseDeltaWarpExtents(count, denseExtentRuns, maxTiles, Mode);
    choices.values[kDenseWarpExtents] = denseWarpExtents;
    choices.descriptorSize =
            denseWarpExtents ? sizeof(DeltaRange) : sizeof(Descriptor<Tiled>);
    choices.alignment =
            denseWarpExtents ? alignof(DeltaRange) : alignof(Descriptor<Tiled>);
    size_t bytes;
    ZL_ERR_IF(
            ZL_overflowMulST(count, choices.descriptorSize, &bytes),
            allocation);
    if constexpr (Tiled) {
        choices.values[kTileShift]   = kDeltaExtentTileShift;
        choices.values[kLaunchTiles] = true;
    } else {
        ZL_ERR_IF_GT(maxTiles, kDeltaTilesPerExtent, logicError);
        const auto shift           = deltaTileShift(maxTiles);
        choices.values[kTileShift] = shift;
        choices.values[kLaunchTiles] =
                tileSparseDeltaRuns(count, mediumRuns, shift, Mode)
                || tileSmallDeltaMix(count, mediumRuns, smallMixRuns);
        if (!choices.values[kLaunchTiles]
            && tileDeltaTail(count, mediumRuns, Mode)) {
            choices.values[kTailRuns] = mediumRuns;
        }
    }
    const size_t stateExtents = Tiled ? count : mediumRuns;
    if (stateExtents != 0) {
        size_t stateBytes;
        ZL_ERR_IF(
                extentScratchSizeOverflows<Tiled>(stateExtents, stateBytes)
                        || ZL_overflowAddST(bytes, stateBytes, &bytes),
                allocation);
    }
    return ZL_returnSuccess();
}

template <bool Tiled, DeltaCudaMode Mode>
ZL_Report describeRuns(
        const BatchChoices& choices,
        poly::span<const BoundCodecRun> runs,
        poly::span<std::byte> descriptors_h)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const bool denseWarpExtents =
            Tiled && choices.values[kDenseWarpExtents] != 0;
    const size_t stride =
            denseWarpExtents ? sizeof(DeltaRange) : sizeof(Descriptor<Tiled>);
    ZL_ERR_IF_NE(choices.descriptorSize, stride, logicError);
    for (const auto& run : runs) {
        const auto range = asDeltaRange(run);
        ZL_ERR_IF(!range, parameter_invalid, "%s: invalid bound run", kName);
        if (range->nbElts == 0) {
            continue;
        }
        ZL_ERR_IF(
                needsExtents(run.info.outputs.front().shape) != Tiled,
                logicError);
        const size_t n = Tiled ? deltaExtentCount(deltaTileCount(
                                         range->nbElts, range->eltWidth))
                               : 1;
        ZL_ERR_IF(
                denseWarpExtents
                        && (n != 1
                            || !canUseDenseDeltaWarpExtent(
                                    range->nbElts, range->eltWidth, Mode)),
                logicError);
        ZL_ERR_IF_GT(n, descriptors_h.size() / stride, logicError);
        for (size_t i = 0; i < n; ++i) {
            if constexpr (Tiled) {
                if (denseWarpExtents) {
                    std::memcpy(descriptors_h.data(), &*range, stride);
                } else {
                    const DeltaExtent extent{
                        *range, static_cast<uint32_t>(i * kDeltaTilesPerExtent)
                    };
                    std::memcpy(descriptors_h.data(), &extent, stride);
                }
            } else {
                std::memcpy(descriptors_h.data(), &*range, stride);
            }
            descriptors_h = descriptors_h.subspan(stride);
        }
    }
    ZL_ERR_IF(
            !descriptors_h.empty(),
            logicError,
            "%s: missing descriptors",
            kName);
    return ZL_returnSuccess();
}

template <bool Tiled, DeltaCudaMode Mode>
ZL_Report launchRuns(
        const BatchChoices& choices,
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        size_t scratchBytes,
        FailureOutputs /* failure */,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (descriptors_h.empty()) {
        return ZL_returnSuccess();
    }
    const bool denseWarpExtents =
            Tiled && choices.values[kDenseWarpExtents] != 0;
    const size_t stride =
            denseWarpExtents ? sizeof(DeltaRange) : sizeof(Descriptor<Tiled>);
    const size_t alignment =
            denseWarpExtents ? alignof(DeltaRange) : alignof(Descriptor<Tiled>);
    const size_t bytes = descriptors_h.size();
    const size_t count = bytes / stride;
    ZL_ERR_IF(
            choices.descriptorSize != stride || bytes % stride != 0
                    || count > maxDescriptors<Tiled>() || bytes > scratchBytes
                    || scratch_d == nullptr
                    || reinterpret_cast<uintptr_t>(scratch_d) % alignment != 0,
            parameter_invalid,
            "%s: invalid descriptor scratch",
            kName);
    const size_t tailRuns = Tiled ? 0 : choices.values[kTailRuns];
    ZL_ERR_IF(
            tailRuns >= count || tailRuns >= deltaDenseMediumRuns(Mode),
            parameter_invalid,
            "%s: invalid tail count",
            kName);
    bool useDenseWarps = denseWarpExtents;
    if (denseWarpExtents) {
        ZL_ERR_IF(
                Mode == DeltaCudaMode::portable
                        || count < deltaDenseMediumRuns(Mode),
                parameter_invalid);
        // Binding supplies the addresses after choose(). An offset batch
        // keeps tiled execution without another descriptor upload.
        for (size_t i = 0; i < count; ++i) {
            DeltaRange run;
            std::memcpy(&run, descriptors_h.data() + i * stride, stride);
            if (!hasDenseDeltaWarpAlignment(run, Mode)) {
                useDenseWarps = false;
                break;
            }
        }
    }
    const size_t tiledDescriptors = tailRuns == 0 ? count : tailRuns;
    const bool tile               = !useDenseWarps
            && (Tiled || choices.values[kLaunchTiles] != 0 || tailRuns != 0);
    const bool inlineExtents = tile && !denseWarpExtents
            && inlineDeltaExtents(tiledDescriptors, tailRuns == 0 ? 0 : count);
    const size_t compactRuns = inlineExtents ? 0 : tailRuns;
    const auto tileShift = static_cast<unsigned>(choices.values[kTileShift]);
    size_t numTiles      = 0;
    size_t compactBytes  = 0;
    if (tile) {
        ZL_ERR_IF(
                choices.values[kTileShift] > kDeltaExtentTileShift
                        || tiledDescriptors > (size_t{ INT_MAX } >> tileShift),
                parameter_invalid,
                "%s: invalid tile grid",
                kName);
        numTiles = tiledDescriptors << tileShift;
        size_t stateBytes;
        ZL_ERR_IF(
                stateSizeOverflows(
                        numTiles, compactRuns == 0 ? 1 : 2, stateBytes)
                        || ZL_overflowMulST(
                                compactRuns, sizeof(DeltaRange), &compactBytes)
                        || compactBytes > scratchBytes - bytes
                        || stateBytes > scratchBytes - bytes - compactBytes,
                parameter_invalid,
                "%s: insufficient tile state",
                kName);
    }

    try {
        const auto cudaStream      = static_cast<cudaStream_t>(stream);
        constexpr bool WidePackets = Mode == DeltaCudaMode::widePackets;
        if (!inlineExtents || tailRuns != 0) {
            ZL_CUDA_CHECK(cudaMemcpyAsync(
                    scratch_d,
                    descriptors_h.data(),
                    bytes,
                    cudaMemcpyHostToDevice,
                    cudaStream));
        }
        // All values decode; shape/header errors are handled during planning.
        if (tile) {
            auto* const extra_d = static_cast<std::byte*>(scratch_d) + bytes;
            auto* const aggregates_d =
                    reinterpret_cast<uint64_t*>(extra_d + compactBytes);
            auto* const inclusives_d = aggregates_d + numTiles;
            auto* const flags_d =
                    reinterpret_cast<uint32_t*>(inclusives_d + numTiles);
            const DeltaTileState state{
                aggregates_d, inclusives_d, flags_d, flags_d + numTiles
            };
            ZL_CUDA_CHECK(cudaMemsetAsync(
                    flags_d,
                    0,
                    (numTiles + 1 + (compactRuns != 0)) * sizeof(*flags_d),
                    cudaStream));
            if (inlineExtents) {
                // Kernel argument storage owns this copy, including in a graph.
                DeltaInlineExtents packed{};
                if constexpr (Tiled) {
                    std::memcpy(packed.extents, descriptors_h.data(), bytes);
                } else {
                    size_t packedCount = 0;
                    for (size_t i = 0; i < count; ++i) {
                        DeltaRange run;
                        std::memcpy(
                                &run,
                                descriptors_h.data() + i * stride,
                                stride);
                        if (tailRuns != 0
                            && (run.nbElts - 1) * run.eltWidth
                                    <= deltaSmallRunBytes(run.eltWidth, Mode)) {
                            continue;
                        }
                        ZL_ERR_IF_GE(
                                packedCount,
                                tiledDescriptors,
                                parameter_invalid);
                        packed.extents[packedCount++].run = run;
                    }
                    ZL_ERR_IF_NE(
                            packedCount, tiledDescriptors, parameter_invalid);
                    if (tailRuns != 0) {
                        launchDeltaRuns(
                                static_cast<const DeltaRange*>(scratch_d),
                                static_cast<uint32_t>(count),
                                Mode,
                                cudaStream,
                                /* smallOnly */ true);
                    }
                }
                launchInlineDeltaExtents(
                        packed,
                        state,
                        static_cast<uint32_t>(tiledDescriptors),
                        tileShift,
                        WidePackets,
                        cudaStream);
            } else if constexpr (Tiled) {
                if (denseWarpExtents) {
                    launchDeltaTiledRuns(
                            static_cast<const DeltaRange*>(scratch_d),
                            state,
                            static_cast<uint32_t>(count),
                            tileShift,
                            WidePackets,
                            cudaStream,
                            /* denseWideExtents */ true);
                } else {
                    launchDeltaExtents(
                            static_cast<const DeltaExtent*>(scratch_d),
                            state,
                            static_cast<uint32_t>(count),
                            tileShift,
                            WidePackets,
                            cudaStream);
                }
            } else {
                const auto* tileRuns_d =
                        static_cast<const DeltaRange*>(scratch_d);
                if (compactRuns != 0) {
                    auto* const compacted_d =
                            reinterpret_cast<DeltaRange*>(extra_d);
                    // The warp launch fills the tile list as it decodes the
                    // short runs. Both kernels use the caller's stream.
                    launchDeltaRuns(
                            tileRuns_d,
                            static_cast<uint32_t>(count),
                            Mode,
                            cudaStream,
                            /* smallOnly */ true,
                            { compacted_d, state.next_d + 1 });
                    tileRuns_d = compacted_d;
                }
                launchDeltaTiledRuns(
                        tileRuns_d,
                        state,
                        static_cast<uint32_t>(tiledDescriptors),
                        tileShift,
                        WidePackets,
                        cudaStream);
            }
        } else {
            launchDeltaRuns(
                    static_cast<const DeltaRange*>(scratch_d),
                    static_cast<uint32_t>(count),
                    Mode,
                    cudaStream);
        }
    } catch (const std::exception& e) {
        ZL_ERR(transform_executionFailure, "%s: %s", kName, e.what());
    }
    return ZL_returnSuccess();
}

template <bool Tiled, DeltaCudaMode Mode>
constexpr DecodeKernel kernel(const char* name)
{
    return { .name     = name,
             .accepts  = accepts<Tiled>,
             .measure  = measureRuns<Tiled, Mode>,
             .choose   = chooseLaunch<Tiled, Mode>,
             .describe = describeRuns<Tiled, Mode>,
             .launch   = launchRuns<Tiled, Mode> };
}

template <DeltaCudaMode Mode>
poly::span<const DecodeKernel> kernels()
{
    static constexpr DecodeKernel kKernels[] = {
        kernel<false, Mode>("delta_int.warp.cuda"),
        kernel<true, Mode>("delta_int.tiles.cuda"),
    };
    return kKernels;
}

} // namespace

std::optional<DeltaCudaMode> queryDeltaCudaMode(int ordinal)
{
    int major, minor;
    if (cudaDeviceGetAttribute(
                &major, cudaDevAttrComputeCapabilityMajor, ordinal)
                != cudaSuccess
        || cudaDeviceGetAttribute(
                   &minor, cudaDevAttrComputeCapabilityMinor, ordinal)
                != cudaSuccess) {
        return std::nullopt;
    }
    if (major == 8 && minor == 0) {
        return DeltaCudaMode::sm80;
    }
#if CUDART_VERSION >= 13000
    if (major == 10 && minor == 0) {
        int runtime;
        if (cudaRuntimeGetVersion(&runtime) != cudaSuccess) {
            return std::nullopt;
        }
        if (runtime >= 13000) {
            return DeltaCudaMode::widePackets;
        }
    }
#endif
    return DeltaCudaMode::portable;
}

DeltaCudaMode deltaCudaModeOnCurrentDevice()
{
    int ordinal;
    if (cudaGetDevice(&ordinal) != cudaSuccess) {
        return DeltaCudaMode::portable;
    }
    return queryDeltaCudaMode(ordinal).value_or(DeltaCudaMode::portable);
}

poly::span<const DecodeKernel> deltaCudaKernels(DeltaCudaMode mode)
{
    switch (mode) {
        case DeltaCudaMode::sm80:
            return kernels<DeltaCudaMode::sm80>();
        case DeltaCudaMode::widePackets:
            return kernels<DeltaCudaMode::widePackets>();
        case DeltaCudaMode::portable:
            break;
    }
    return kernels<DeltaCudaMode::portable>();
}

} // namespace openzl::gpu
