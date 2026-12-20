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
constexpr size_t kTileShift         = 0;
constexpr size_t kLaunchTiles       = 1;
constexpr size_t kInlineTailRuns    = 2;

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

template <bool Tiled>
bool accepts(const CodecRunInfo& run)
{
    return isDeltaRun(run)
            && exceedsBytes(run.outputs.front().shape, kDeltaExtentBytes)
            == Tiled;
}

template <bool Tiled>
constexpr size_t maxDescriptors()
{
    return Tiled ? size_t{ INT_MAX } / kDeltaTilesPerExtent
                 : size_t{ UINT32_MAX };
}

bool stateSizeOverflows(size_t count, size_t& bytes)
{
    return ZL_overflowMulST(count, kStateBytesPerTile, &bytes)
            || ZL_overflowAddST(bytes, sizeof(uint32_t), &bytes);
}

bool extentStateSizeOverflows(size_t extents, size_t& bytes)
{
    size_t tiles;
    return ZL_overflowMulST(extents, kDeltaTilesPerExtent, &tiles)
            || stateSizeOverflows(tiles, bytes);
}

template <bool Tiled>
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
            n = deltaExtentCount(deltaTileCount(out.numElts, out.eltWidth));
        } else if (exceedsBytes(out, kDeltaSmallRunBytes)) {
            measure.values[kMaxTiles] = std::max<uint64_t>(
                    measure.values[kMaxTiles],
                    deltaTileCount(out.numElts, out.eltWidth));
            ++measure.values[kMediumRuns];
        }
        ZL_ERR_IF_GT(
                n, maxDescriptors<Tiled>() - count, temporaryLibraryLimitation);
        count += n;
    }
    measure.scratch.numDescriptors = count;
    const size_t stateExtents = Tiled ? count : measure.values[kMediumRuns];
    if (stateExtents != 0) {
        ZL_ERR_IF(
                extentStateSizeOverflows(
                        stateExtents, measure.scratch.extraBytes),
                temporaryLibraryLimitation);
    }
    return ZL_returnSuccess();
}

template <bool Tiled>
ZL_Report chooseLaunch(
        poly::span<const ShardMeasure> shards,
        BatchChoices& choices)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t count      = 0;
    size_t maxTiles   = 0;
    size_t mediumRuns = 0;
    for (const auto& shard : shards) {
        ZL_ERR_IF_GT(
                shard.scratch.numDescriptors,
                maxDescriptors<Tiled>() - count,
                allocation);
        count += shard.scratch.numDescriptors;
        if constexpr (!Tiled) {
            maxTiles = std::max<size_t>(maxTiles, shard.values[kMaxTiles]);
            ZL_ERR_IF_GT(
                    shard.values[kMediumRuns],
                    shard.scratch.numDescriptors,
                    logicError);
            mediumRuns += shard.values[kMediumRuns];
        }
    }
    choices                = {};
    choices.descriptorSize = sizeof(Descriptor<Tiled>);
    choices.alignment      = alignof(Descriptor<Tiled>);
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
                tileSparseDeltaRuns(count, mediumRuns, shift);
        if (!choices.values[kLaunchTiles]
            && tileInlineDeltaTail(count, mediumRuns)) {
            choices.values[kInlineTailRuns] = mediumRuns;
        }
    }
    const size_t stateExtents = Tiled ? count : mediumRuns;
    if (stateExtents != 0) {
        size_t stateBytes;
        ZL_ERR_IF(
                extentStateSizeOverflows(stateExtents, stateBytes)
                        || ZL_overflowAddST(bytes, stateBytes, &bytes),
                allocation);
    }
    return ZL_returnSuccess();
}

template <bool Tiled>
ZL_Report describeRuns(
        const BatchChoices& choices,
        poly::span<const BoundCodecRun> runs,
        poly::span<std::byte> descriptors_h)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    constexpr size_t stride = sizeof(Descriptor<Tiled>);
    ZL_ERR_IF_NE(choices.descriptorSize, stride, logicError);
    for (const auto& run : runs) {
        const auto range = asDeltaRange(run);
        ZL_ERR_IF(!range, parameter_invalid, "%s: invalid bound run", kName);
        if (range->nbElts == 0) {
            continue;
        }
        ZL_ERR_IF(
                exceedsBytes(run.info.outputs.front().shape, kDeltaExtentBytes)
                        != Tiled,
                logicError);
        const size_t n = Tiled ? deltaExtentCount(deltaTileCount(
                                         range->nbElts, range->eltWidth))
                               : 1;
        ZL_ERR_IF_GT(n, descriptors_h.size() / stride, logicError);
        for (size_t i = 0; i < n; ++i) {
            if constexpr (Tiled) {
                const DeltaExtent extent{
                    *range, static_cast<uint32_t>(i * kDeltaTilesPerExtent)
                };
                std::memcpy(descriptors_h.data(), &extent, stride);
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

template <bool Tiled, bool WidePackets>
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
    constexpr size_t stride = sizeof(Descriptor<Tiled>);
    const size_t bytes      = descriptors_h.size();
    const size_t count      = bytes / stride;
    ZL_ERR_IF(
            choices.descriptorSize != stride || bytes % stride != 0
                    || count > maxDescriptors<Tiled>() || bytes > scratchBytes
                    || scratch_d == nullptr
                    || reinterpret_cast<uintptr_t>(scratch_d)
                                    % alignof(Descriptor<Tiled>)
                            != 0,
            parameter_invalid,
            "%s: invalid descriptor scratch",
            kName);
    const size_t inlineTailRuns = Tiled ? 0 : choices.values[kInlineTailRuns];
    ZL_ERR_IF(
            inlineTailRuns >= count || inlineTailRuns > kDeltaInlineExtentCount,
            parameter_invalid,
            "%s: invalid inline tail count",
            kName);
    const size_t tiledDescriptors =
            inlineTailRuns == 0 ? count : inlineTailRuns;
    const bool tile =
            Tiled || choices.values[kLaunchTiles] != 0 || inlineTailRuns != 0;
    const auto tileShift = static_cast<unsigned>(choices.values[kTileShift]);
    size_t numTiles      = 0;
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
                stateSizeOverflows(numTiles, stateBytes)
                        || stateBytes > scratchBytes - bytes,
                parameter_invalid,
                "%s: insufficient tile state",
                kName);
    }

    const bool inlineExtents =
            tile && tiledDescriptors <= kDeltaInlineExtentCount;
    try {
        const auto cudaStream = static_cast<cudaStream_t>(stream);
        if (!inlineExtents || inlineTailRuns != 0) {
            ZL_CUDA_CHECK(cudaMemcpyAsync(
                    scratch_d,
                    descriptors_h.data(),
                    bytes,
                    cudaMemcpyHostToDevice,
                    cudaStream));
        }
        // All values decode; shape/header errors are handled during planning.
        if (tile) {
            auto* const aggregates_d = reinterpret_cast<uint64_t*>(
                    static_cast<std::byte*>(scratch_d) + bytes);
            auto* const inclusives_d = aggregates_d + numTiles;
            auto* const flags_d =
                    reinterpret_cast<uint32_t*>(inclusives_d + numTiles);
            const DeltaTileState state{
                aggregates_d, inclusives_d, flags_d, flags_d + numTiles
            };
            ZL_CUDA_CHECK(cudaMemsetAsync(
                    flags_d, 0, (numTiles + 1) * sizeof(*flags_d), cudaStream));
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
                        if (inlineTailRuns != 0
                            && (run.nbElts - 1) * run.eltWidth
                                    <= kDeltaSmallRunBytes) {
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
                    if (inlineTailRuns != 0) {
                        launchDeltaRuns(
                                static_cast<const DeltaRange*>(scratch_d),
                                static_cast<uint32_t>(count),
                                WidePackets,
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
                launchDeltaExtents(
                        static_cast<const DeltaExtent*>(scratch_d),
                        state,
                        static_cast<uint32_t>(count),
                        tileShift,
                        WidePackets,
                        cudaStream);
            } else {
                launchDeltaTiledRuns(
                        static_cast<const DeltaRange*>(scratch_d),
                        state,
                        static_cast<uint32_t>(count),
                        tileShift,
                        WidePackets,
                        cudaStream);
            }
        } else {
            launchDeltaRuns(
                    static_cast<const DeltaRange*>(scratch_d),
                    static_cast<uint32_t>(count),
                    WidePackets,
                    cudaStream);
        }
    } catch (const std::exception& e) {
        ZL_ERR(transform_executionFailure, "%s: %s", kName, e.what());
    }
    return ZL_returnSuccess();
}

template <bool Tiled, bool WidePackets>
constexpr DecodeKernel kernel(const char* name)
{
    return { .name     = name,
             .accepts  = accepts<Tiled>,
             .measure  = measureRuns<Tiled>,
             .choose   = chooseLaunch<Tiled>,
             .describe = describeRuns<Tiled>,
             .launch   = launchRuns<Tiled, WidePackets> };
}

template <bool WidePackets>
poly::span<const DecodeKernel> kernels()
{
    static constexpr DecodeKernel kKernels[] = {
        kernel<false, WidePackets>("delta_int.warp.cuda"),
        kernel<true, WidePackets>("delta_int.tiles.cuda"),
    };
    return kKernels;
}

} // namespace

std::optional<bool> queryDeltaWidePackets(int ordinal)
{
#if CUDART_VERSION >= 13000
    int runtime, major, minor;
    if (cudaRuntimeGetVersion(&runtime) != cudaSuccess) {
        return std::nullopt;
    }
    if (runtime < 13000) {
        return false;
    }
    if (cudaDeviceGetAttribute(
                &major, cudaDevAttrComputeCapabilityMajor, ordinal)
                != cudaSuccess
        || cudaDeviceGetAttribute(
                   &minor, cudaDevAttrComputeCapabilityMinor, ordinal)
                != cudaSuccess) {
        return std::nullopt;
    }
    return major == 10 && minor == 0;
#else
    (void)ordinal;
    return false;
#endif
}

bool deltaWidePacketsOnCurrentDevice()
{
#if CUDART_VERSION >= 13000
    int ordinal;
    return cudaGetDevice(&ordinal) == cudaSuccess
            && queryDeltaWidePackets(ordinal).value_or(false);
#else
    return false;
#endif
}

poly::span<const DecodeKernel> deltaCudaKernels(bool widePackets)
{
    return widePackets ? kernels<true>() : kernels<false>();
}

} // namespace openzl::gpu
