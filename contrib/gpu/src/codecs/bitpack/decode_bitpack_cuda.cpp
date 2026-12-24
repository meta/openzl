// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/bitpack/decode_bitpack_cuda.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <optional>
#include <type_traits>

#include <cuda_runtime_api.h>

#include "contrib/gpu/src/codecs/bitpack/decode_bitpack.cuh"
#include "contrib/gpu/src/codecs/bitpack/decode_bitpack_binding.hpp"
#include "contrib/gpu/src/codecs/bitpack/decode_bitpack_optimized.cuh"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "openzl/common/errors_internal.h"

namespace openzl::gpu {
namespace {

constexpr const char* kName = "bitpack.cuda";
constexpr size_t kMaxRuns   = std::min<size_t>(
        std::numeric_limits<uint32_t>::max(),
        std::numeric_limits<size_t>::max() / sizeof(BitpackRange));
static_assert(std::is_trivially_copyable_v<BitpackRange>);
static_assert(std::is_trivially_copyable_v<BitpackPlanes>);
static_assert(std::is_trivially_copyable_v<BitpackInt33Tile>);
static_assert(std::is_trivially_copyable_v<BitpackPacketTile>);

using UniformShape = BitpackUniform::Shape;

constexpr BitpackUniform mergeLayouts(BitpackUniform a, BitpackUniform b)
{
    if (a.bits != b.bits) {
        return {};
    }
    const auto aShape = a.hasEdges() ? UniformShape::Long : a.shape;
    const auto bShape = b.hasEdges() ? UniformShape::Long : b.shape;
    if (aShape != bShape) {
        return {};
    }
    return a.hasEdges() ? a : b;
}

constexpr BitpackUniform chosenLayout(const BatchChoices& choices)
{
    return {
        static_cast<UniformShape>(choices.values[1]),
        static_cast<unsigned>(choices.values[2]),
    };
}

template <BitpackRoute Route>
BitpackUniform uniformLayout(size_t elts, unsigned width, unsigned bits)
{
    if (width != 8 || (bits != 33 && bits != 64)) {
        return {};
    }
    if constexpr (Route == BitpackRoute::Warp) {
        if (elts == 32) {
            return { UniformShape::Short32, bits };
        }
        if (elts == 128) {
            return { UniformShape::Short128, bits };
        }
    }
    if constexpr (Route == BitpackRoute::Block) {
        // Every original run and every planning shard must end on a
        // whole group. A bulk CTA can then cover several adjacent tiles
        // without crossing an input or output allocation boundary.
        const auto eltsPerGroup =
                uniformBlockElements(bits) * uniformBlockGroup(bits);
        return {
            elts % eltsPerGroup == 0 ? UniformShape::Long
                                     : UniformShape::LongWithEdges,
            bits,
        };
    }
    return {};
}

template <BitpackRoute Route>
constexpr unsigned chosenStagedFormat(const BatchChoices& choices)
{
    return Route == BitpackRoute::Block
            ? static_cast<unsigned>(choices.values[3])
            : 0;
}

constexpr size_t descriptorSize(BitpackUniform layout, unsigned stagedFormat)
{
    if (stagedFormat != 0) {
        return sizeof(BitpackPacketTile);
    }
    if (layout.hasEdges() && layout.bits == 33) {
        return sizeof(BitpackInt33Tile);
    }
    return layout.compact() ? sizeof(BitpackPlanes) : sizeof(BitpackRange);
}

constexpr size_t descriptorAlignment(
        BitpackUniform layout,
        unsigned stagedFormat)
{
    if (stagedFormat != 0) {
        return alignof(BitpackPacketTile);
    }
    if (layout.hasEdges() && layout.bits == 33) {
        return alignof(BitpackInt33Tile);
    }
    return layout.compact() ? alignof(BitpackPlanes) : alignof(BitpackRange);
}

std::optional<BitpackTiles> planOf(const CodecRunInfo& run)
{
    if (run.outputs.size() != 1 || run.codecHeader_h.empty()) {
        return std::nullopt;
    }
    const auto& shape = run.outputs.front().shape;
    if (shape.eltWidth != 1 && shape.eltWidth != 2 && shape.eltWidth != 4
        && shape.eltWidth != 8) {
        return std::nullopt;
    }
    const auto bits =
            1 + (std::to_integer<unsigned>(run.codecHeader_h[0]) & 63);
    if (bits > 8 * shape.eltWidth) {
        return std::nullopt;
    }
    return BitpackTiles(shape.numElts, shape.eltWidth, bits);
}

template <BitpackRoute Route>
bool accepts(const CodecRunInfo& run)
{
    const auto plan = planOf(run);
    return plan && plan->route() == Route && isBitpackRun(run);
}

template <BitpackRoute Route>
ZL_Report measureRuns(
        poly::span<const CodecRunInfo> runs,
        ShardMeasure& measure)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t count = 0;
    BitpackUniform layout;
    // Warp waves summarize interleaved eligibility. CTA waves summarize
    // whether their tiles all share one staged packet format.
    unsigned launchFormat = Route == BitpackRoute::Warp;
    for (const auto& run : runs) {
        const auto plan = planOf(run);
        ZL_ERR_IF(!plan || plan->route() != Route, logicError);
        ZL_ERR_IF_GT(
                plan->size(), kMaxRuns - count, temporaryLibraryLimitation);
        if constexpr (
                Route == BitpackRoute::Warp || Route == BitpackRoute::Block) {
            if (plan->size() != 0
                && (count == 0 || layout.shape != UniformShape::None
                    || launchFormat != 0)) {
                const auto& shape = run.outputs.front().shape;
                const auto bits   = 1
                        + (std::to_integer<unsigned>(run.codecHeader_h[0])
                           & 63);
                const auto candidate = uniformLayout<Route>(
                        shape.numElts, shape.eltWidth, bits);
                layout = count == 0 ? candidate
                                    : mergeLayouts(layout, candidate);
                if constexpr (Route == BitpackRoute::Block) {
                    const unsigned format =
                            stagedPacketFormat(shape.eltWidth, bits);
                    launchFormat =
                            count == 0 || launchFormat == format ? format : 0;
                } else {
                    launchFormat = launchFormat
                            && canUseInterleavedBitpack(shape.eltWidth, bits);
                }
            }
        }
        count += plan->size();
    }
    measure                        = {};
    measure.scratch.numDescriptors = count;
    measure.values                 = { static_cast<uint64_t>(layout.shape),
                                       layout.bits,
                                       launchFormat };
    return ZL_returnSuccess();
}

template <BitpackRoute Route>
ZL_Report chooseLaunch(
        poly::span<const ShardMeasure> shards,
        BatchChoices& choices)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t total = 0;
    BitpackUniform layout;
    uint64_t launchFormat = 0;
    for (const auto& shard : shards) {
        ZL_ERR_IF_GT(
                shard.scratch.numDescriptors, kMaxRuns - total, allocation);
        if (shard.scratch.numDescriptors != 0) {
            const BitpackUniform shardLayout{
                static_cast<UniformShape>(shard.values[0]),
                static_cast<unsigned>(shard.values[1]),
            };
            layout = total == 0 ? shardLayout
                                : mergeLayouts(layout, shardLayout);
            if constexpr (
                    Route == BitpackRoute::Warp
                    || Route == BitpackRoute::Block) {
                const auto shardFormat = shard.values[2];
                launchFormat = total == 0 || launchFormat == shardFormat
                        ? shardFormat
                        : 0;
            }
        }
        total += shard.scratch.numDescriptors;
    }
    // Keep the original launch shape for sparse and mixed-width waves.
    if (total
        < (Route == BitpackRoute::Warp ? kBitpackDenseWarpRuns
                                       : kBitpackBulkBlockTiles)) {
        layout = {};
    }
    if (layout.shape != UniformShape::None) {
        launchFormat = 0;
    }
    const unsigned stagedFormat = Route == BitpackRoute::Block
            ? static_cast<unsigned>(launchFormat)
            : 0;
    choices                     = {
                            .values         = { total,
                                                static_cast<uint64_t>(layout.shape),
                                                layout.bits,
                                                launchFormat },
                            .descriptorSize = descriptorSize(layout, stagedFormat),
                            .alignment      = descriptorAlignment(layout, stagedFormat),
    };
    return ZL_returnSuccess();
}

template <BitpackRoute Route>
ZL_Report describeRuns(
        const BatchChoices& choices,
        poly::span<const BoundCodecRun> runs,
        poly::span<std::byte> descriptors_h)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const auto layout       = chosenLayout(choices);
    const bool compact      = layout.compact();
    const auto stagedFormat = chosenStagedFormat<Route>(choices);
    const size_t stride     = descriptorSize(layout, stagedFormat);
    ZL_ERR_IF_NE(choices.descriptorSize, stride, logicError);
    size_t offset = 0;
    for (const auto& run : runs) {
        const auto range = asBitpackRange(run);
        ZL_ERR_IF(!range, parameter_invalid, "%s: invalid bound run", kName);
        const BitpackTiles tiles(range->nbElts, range->eltWidth, range->nbBits);
        ZL_ERR_IF(tiles.route() != Route, logicError);
        if constexpr (Route == BitpackRoute::Block) {
            ZL_ERR_IF(
                    stagedFormat != 0 && tiles.size() != 0
                            && stagedPacketFormat(
                                       range->eltWidth, range->nbBits)
                                    != stagedFormat,
                    logicError);
        }
        BitpackUniform runLayout;
        if (layout.shape != UniformShape::None && tiles.size() != 0) {
            runLayout = uniformLayout<Route>(
                    range->nbElts, range->eltWidth, range->nbBits);
            ZL_ERR_IF(!(mergeLayouts(layout, runLayout) == layout), logicError);
        }
        for (size_t i = 0; i < tiles.size(); ++i) {
            ZL_ERR_IF_LT(descriptors_h.size() - offset, stride, logicError);
            if (compact) {
                const size_t first = Route == BitpackRoute::Block
                        ? i * uniformBlockElements(layout.bits)
                        : 0;
                const BitpackPlanes planes{
                    range->src_d + (first / 8) * range->nbBits,
                    range->dst_d + first * range->eltWidth,
                };
                std::memcpy(
                        descriptors_h.data() + offset, &planes, sizeof(planes));
            } else {
                const BitpackRange tile = tiles.at(*range, i);
                if (stagedFormat != 0) {
                    const auto packet = bitpackPacketTile(tile);
                    std::memcpy(
                            descriptors_h.data() + offset,
                            &packet,
                            sizeof(packet));
                } else if (layout.hasEdges() && layout.bits == 33) {
                    const auto group = uniformBlockGroup(layout.bits);
                    bool whole       = tiles.size() - i >= group;
                    if (whole && runLayout.hasEdges()) {
                        const auto last = tiles.at(*range, i + group - 1);
                        const auto beforeLast =
                                reinterpret_cast<uintptr_t>(last.dst_d)
                                - reinterpret_cast<uintptr_t>(tile.dst_d);
                        whole = beforeLast / sizeof(uint64_t) + last.nbElts
                                == uniformBlockElements(layout.bits) * group;
                    }
                    const BitpackInt33Tile edge{
                        tile.src_d,
                        tile.dst_d,
                        static_cast<uint32_t>(tile.nbElts),
                        whole,
                    };
                    std::memcpy(
                            descriptors_h.data() + offset, &edge, sizeof(edge));
                } else {
                    std::memcpy(
                            descriptors_h.data() + offset, &tile, sizeof(tile));
                }
            }
            offset += stride;
        }
    }
    ZL_ERR_IF_NE(offset, descriptors_h.size(), logicError);
    return ZL_returnSuccess();
}

void uploadDescriptors(
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        bool staged,
        cudaStream_t stream)
{
    // Two small pageable transfers avoid the submission stall seen with
    // medium-sized staged waves. Keep one bulk copy for larger waves.
    constexpr size_t kSegmentBytes = 64 * 1024;
    const auto upload              = [&](size_t offset, size_t bytes) {
        ZL_CUDA_CHECK(cudaMemcpyAsync(
                static_cast<std::byte*>(scratch_d) + offset,
                descriptors_h.data() + offset,
                bytes,
                cudaMemcpyHostToDevice,
                stream));
    };
    const size_t bytes = descriptors_h.size();
    if (staged && bytes > kSegmentBytes && bytes <= 2 * kSegmentBytes) {
        upload(0, kSegmentBytes);
        upload(kSegmentBytes, bytes - kSegmentBytes);
    } else {
        upload(0, bytes);
    }
}

template <BitpackRoute Route>
ZL_Report launchRuns(
        const BatchChoices& choices,
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        size_t scratchBytes,
        FailureOutputs,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (descriptors_h.empty()) {
        return ZL_returnSuccess();
    }
    const auto layout       = chosenLayout(choices);
    const bool compact      = layout.compact();
    const auto stagedFormat = chosenStagedFormat<Route>(choices);
    const size_t stride     = descriptorSize(layout, stagedFormat);
    ZL_ERR_IF_NE(descriptors_h.size() % stride, 0, logicError);
    const size_t count = descriptors_h.size() / stride;
    ZL_ERR_IF_NE(choices.descriptorSize, stride, logicError);
    ZL_ERR_IF_NE(count, choices.values[0], logicError);
    ZL_ERR_IF_GT(count, kMaxRuns, allocation);
    ZL_ERR_IF(
            layout.shape == UniformShape::Long
                    && count % uniformBlockGroup(layout.bits) != 0,
            logicError);
    ZL_ERR_IF(
            scratchBytes < descriptors_h.size() || scratch_d == nullptr
                    || reinterpret_cast<uintptr_t>(scratch_d)
                                    % descriptorAlignment(layout, stagedFormat)
                            != 0,
            parameter_invalid,
            "%s: invalid scratch",
            kName);

    // Each packed bit pattern is valid once the header and sizes are checked.
    // The decoder needs no device-side failure state.
    BitpackLaunch selection(
            Route, Route != BitpackRoute::Warp || choices.values[3] != 0);
    // Only alignment-sensitive launches need to examine bound addresses.
    if constexpr (Route == BitpackRoute::StagedU32Warp) {
        if (!compact) {
            for (size_t i = 0; i < count; ++i) {
                BitpackRange range;
                std::memcpy(
                        &range,
                        descriptors_h.data() + i * sizeof(range),
                        sizeof(range));
                selection.addRun(range);
            }
        }
    }
    try {
        const auto cudaStream = static_cast<cudaStream_t>(stream);
        if (stagedPacketWidth(stagedFormat) == 1
            && tryLaunchInlineStagedBitpackBytes(
                    descriptors_h.data(),
                    static_cast<uint32_t>(count),
                    stagedPacketBits(stagedFormat),
                    cudaStream)) {
            return ZL_returnSuccess();
        }
        uploadDescriptors(
                descriptors_h, scratch_d, stagedFormat != 0, cudaStream);
        if (compact) {
            launchDenseU64Bitpack(
                    layout,
                    static_cast<const BitpackPlanes*>(scratch_d),
                    static_cast<uint32_t>(count),
                    cudaStream);
        } else if (layout.hasEdges()) {
            launchDenseU64BitpackWithEdges(
                    layout,
                    scratch_d,
                    static_cast<uint32_t>(count),
                    cudaStream);
        } else if (stagedFormat != 0) {
            launchStagedBitpackPackets(
                    static_cast<const BitpackPacketTile*>(scratch_d),
                    static_cast<uint32_t>(count),
                    stagedPacketWidth(stagedFormat),
                    stagedPacketBits(stagedFormat),
                    cudaStream);
        } else {
            selection.launch(
                    static_cast<const BitpackRange*>(scratch_d),
                    static_cast<uint32_t>(count),
                    cudaStream);
        }
    } catch (const std::exception& e) {
        ZL_ERR(transform_executionFailure, "%s: %s", kName, e.what());
    }
    return ZL_returnSuccess();
}

template <BitpackRoute Route>
constexpr DecodeKernel kernel(const char* name)
{
    return {
        .name     = name,
        .accepts  = accepts<Route>,
        .measure  = measureRuns<Route>,
        .choose   = chooseLaunch<Route>,
        .describe = describeRuns<Route>,
        .launch   = launchRuns<Route>,
    };
}

} // namespace

poly::span<const DecodeKernel> bitpackCudaKernels()
{
    static constexpr DecodeKernel kKernels[] = {
        kernel<BitpackRoute::Warp>("bitpack.warp.cuda"),
        kernel<BitpackRoute::DirectU8Warp>("bitpack.u8.direct.warp.cuda"),
        kernel<BitpackRoute::StagedU32Warp>("bitpack.u32.staged.warp.cuda"),
        kernel<BitpackRoute::Block>("bitpack.block.cuda"),
        kernel<BitpackRoute::DirectU8Block>("bitpack.u8.direct.block.cuda"),
        kernel<BitpackRoute::StagedU32Block>("bitpack.u32.staged.block.cuda"),
    };
    return kKernels;
}

} // namespace openzl::gpu
