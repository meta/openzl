// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/tokenize/decode_tokenize_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <limits>
#include <new>
#include <vector>

#include "contrib/gpu/src/codecs/tokenize/decode_tokenize.cuh"
#include "contrib/gpu/src/codecs/tokenize/decode_tokenize_binding.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_target.hpp"
#include "openzl/common/errors_internal.h"
#include "openzl/common/wire_format.h"
#include "openzl/shared/overflow.h"
#include "openzl/zl_errors.h"

namespace openzl::gpu {
namespace {

constexpr const char* kName      = "tokenize.cuda";
constexpr size_t kMaxDescriptors = std::min(
        size_t{ std::numeric_limits<uint32_t>::max() },
        std::numeric_limits<size_t>::max() / sizeof(TokenizeRange));
// Kernel-specific slots in both ShardMeasure and BatchChoices.
constexpr size_t kShortRuns        = 0;
constexpr size_t kCompactFixedRuns = 1;
constexpr size_t kSmallFixedTiles  = 2;
constexpr size_t kShortFlags       = 3;

const CodecRunInfo& runInfo(const CodecRunInfo& run)
{
    return run;
}

const CodecRunInfo& runInfo(const BoundCodecRun& run)
{
    return run.info;
}

template <typename Run>
ZL_Report splitThresholdFor(poly::span<const Run> runs, size_t& threshold)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t total = 0;
    for (const auto& run : runs) {
        const auto inputs = runInfo(run).inputs;
        ZL_ERR_IF_NE(inputs.size(), 2, parameter_invalid);
        if (ZL_overflowAddST(total, inputs[1].shape.numElts, &total)) {
            total = std::numeric_limits<size_t>::max();
        }
    }
    threshold = tokenizeSplitThreshold(total);
    return ZL_returnSuccess();
}

size_t descriptorCount(const CodecRunInfo& run, size_t threshold)
{
    const auto& alphabet = run.inputs[0].shape;
    const auto& indices  = run.inputs[1].shape;
    return tokenizeDescriptorCount(
            indices.numElts,
            threshold,
            alphabet.eltWidth,
            indices.eltWidth,
            alphabet.numElts);
}

bool isTiledRun(const CodecRunInfo& run, size_t threshold)
{
    const auto& alphabet = run.inputs[0].shape;
    const auto& indices  = run.inputs[1].shape;
    return isTiledTokenizeRun(
            indices.numElts,
            threshold,
            alphabet.eltWidth,
            indices.eltWidth,
            alphabet.numElts);
}

ZL_Report measureRuns(
        poly::span<const CodecRunInfo> runs,
        ShardMeasure& measure)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t threshold = 0;
    ZL_ERR_IF_ERR(splitThresholdFor(runs, threshold));
    measure = {};
    for (const CodecRunInfo& run : runs) {
        const size_t count       = run.inputs[1].shape.numElts;
        const size_t descriptors = descriptorCount(run, threshold);
        ZL_ERR_IF_GT(
                descriptors,
                kMaxDescriptors - measure.scratch.numDescriptors,
                temporaryLibraryLimitation);
        measure.scratch.numDescriptors += descriptors;
        const bool tiled = isTiledRun(run, threshold);
        if (count != 0 && !tiled) {
            const auto& alphabet = run.inputs[0].shape;
            ++measure.values[kShortRuns];
            measure.values[kCompactFixedRuns] += isCompactFixed2Run(
                    count,
                    alphabet.eltWidth,
                    run.inputs[1].shape.eltWidth,
                    alphabet.numElts);
            measure.values[kShortFlags] |= tokenizeShortFlags(
                    count,
                    alphabet.eltWidth,
                    run.inputs[1].shape.eltWidth,
                    alphabet.numElts);
        } else if (tiled) {
            const auto& alphabet    = run.inputs[0].shape;
            const size_t indexWidth = run.inputs[1].shape.eltWidth;
            const size_t tileElts   = tokenizeBlockElements(
                    count,
                    threshold,
                    alphabet.eltWidth,
                    indexWidth,
                    alphabet.numElts);
            if (isSmallFixed2Tile(
                        tileElts,
                        alphabet.eltWidth,
                        indexWidth,
                        alphabet.numElts)) {
                measure.values[kSmallFixedTiles] += descriptors;
            }
        }
    }
    return ZL_returnSuccess();
}

ZL_Report chooseLaunch(
        poly::span<const ShardMeasure> shards,
        BatchChoices& choices)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t total = 0;
    choices      = { .descriptorSize = sizeof(TokenizeRange),
                     .alignment      = alignof(TokenizeRange) };
    for (const auto& shard : shards) {
        ZL_ERR_IF_GT(
                shard.scratch.numDescriptors,
                kMaxDescriptors - total,
                allocation);
        ZL_ERR_IF_GT(
                shard.values[kShortRuns],
                shard.scratch.numDescriptors,
                logicError);
        ZL_ERR_IF_GT(
                shard.values[kCompactFixedRuns],
                shard.values[kShortRuns],
                logicError);
        ZL_ERR_IF_GT(
                shard.values[kSmallFixedTiles],
                shard.scratch.numDescriptors - shard.values[kShortRuns],
                logicError);
        total += shard.scratch.numDescriptors;
        choices.values[kShortRuns] += shard.values[kShortRuns];
        choices.values[kCompactFixedRuns] += shard.values[kCompactFixedRuns];
        choices.values[kSmallFixedTiles] += shard.values[kSmallFixedTiles];
        choices.values[kShortFlags] |= shard.values[kShortFlags];
    }
    return ZL_returnSuccess();
}

ZL_Report describeRuns(
        const BatchChoices&,
        poly::span<const BoundCodecRun> runs,
        poly::span<std::byte> descriptors_h)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t threshold = 0;
    ZL_ERR_IF_ERR(splitThresholdFor(runs, threshold));
    size_t offset = 0;
    // Each shard gets one contiguous span. Its whole runs come first so
    // a single mixed shard is already partitioned for upload.
    for (const bool tiled : { false, true }) {
        for (const BoundCodecRun& run : runs) {
            if (isTiledRun(run.info, threshold) != tiled) {
                continue;
            }
            const auto range = asTokenizeRange(run);
            ZL_ERR_IF(
                    !range, parameter_invalid, "%s: invalid bound run", kName);
            ZL_ERR_IF_GT(
                    descriptorCount(run.info, threshold),
                    (descriptors_h.size() - offset) / sizeof(TokenizeRange),
                    logicError,
                    "%s: too many described ranges",
                    kName);
            describeTokenizeRange(
                    *range, threshold, [&](const TokenizeRange& r) {
                        std::memcpy(
                                descriptors_h.data() + offset, &r, sizeof(r));
                        offset += sizeof(r);
                    });
        }
    }
    ZL_ERR_IF_NE(
            offset,
            descriptors_h.size(),
            logicError,
            "%s: missing ranges",
            kName);
    return ZL_returnSuccess();
}

template <bool SectorStores>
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
    ZL_ERR_IF(
            descriptors_h.size() % sizeof(TokenizeRange) != 0
                    || descriptors_h.size() > scratchBytes
                    || scratch_d == nullptr
                    || reinterpret_cast<uintptr_t>(scratch_d)
                                    % alignof(TokenizeRange)
                            != 0,
            parameter_invalid,
            "%s: invalid descriptor scratch",
            kName);
    const size_t numRanges = descriptors_h.size() / sizeof(TokenizeRange);
    ZL_ERR_IF_GT(numRanges, kMaxDescriptors, allocation);
    ZL_ERR_IF_GT(choices.values[kShortRuns], numRanges, logicError);
    const auto numShort = static_cast<size_t>(choices.values[kShortRuns]);
    try {
        const auto cudaStream = static_cast<cudaStream_t>(stream);
        auto* const ranges_d  = static_cast<TokenizeRange*>(scratch_d);
        const auto upload     = [&](size_t dst, size_t begin, size_t count) {
            ZL_CUDA_CHECK(cudaMemcpyAsync(
                    ranges_d + dst,
                    descriptors_h.data() + begin * sizeof(TokenizeRange),
                    count * sizeof(TokenizeRange),
                    cudaMemcpyHostToDevice,
                    cudaStream));
        };
        const uint64_t shortFlags = choices.values[kShortFlags];
        if (useTokenizeLatencyTiles(numShort, numRanges, shortFlags)) {
            // The block kernel accepts both whole runs and tiles in their
            // original shard order, so there is nothing to partition.
            upload(0, 0, numRanges);
            launchTokenizeTiles<SectorStores>(
                    ranges_d,
                    static_cast<uint32_t>(numRanges),
                    cudaStream,
                    TokenizeTilePath::lowLatency);
            return ZL_returnSuccess();
        }
        if (numShort == 0 || numShort == numRanges) {
            upload(0, 0, numRanges);
        } else {
            // Shards arrive concatenated in shard order. Check whether the
            // descriptors are already partitioned as [short..., tile...];
            // otherwise regroup on the host so the batch uploads in one copy.
            const auto isTile = [&](size_t i) {
                return descriptors_h
                               [i * sizeof(TokenizeRange)
                                + offsetof(TokenizeRange, tiled)]
                        != std::byte{ 0 };
            };
            size_t shortCount = 0;
            bool partitioned  = true;
            for (size_t i = 0; i < numRanges; ++i) {
                const bool tiled = isTile(i);
                if (!tiled) {
                    ++shortCount;
                }
                if (tiled != (i >= numShort)) {
                    partitioned = false;
                }
            }
            ZL_ERR_IF_NE(shortCount, numShort, logicError);
            if (partitioned) {
                upload(0, 0, numRanges);
            } else {
                std::vector<TokenizeRange> partitioned_h(numRanges);
                size_t shortAt = 0;
                size_t tileAt  = numShort;
                for (size_t begin = 0; begin < numRanges;) {
                    const bool tiled = isTile(begin);
                    size_t end       = begin + 1;
                    while (end < numRanges && isTile(end) == tiled) {
                        ++end;
                    }
                    size_t& dst        = tiled ? tileAt : shortAt;
                    const size_t limit = tiled ? numRanges : numShort;
                    ZL_ERR_IF_GT(end - begin, limit - dst, logicError);
                    std::memcpy(
                            partitioned_h.data() + dst,
                            descriptors_h.data()
                                    + begin * sizeof(TokenizeRange),
                            (end - begin) * sizeof(TokenizeRange));
                    dst += end - begin;
                    begin = end;
                }
                ZL_ERR_IF(
                        shortAt != numShort || tileAt != numRanges, logicError);
                ZL_CUDA_CHECK(cudaMemcpyAsync(
                        ranges_d,
                        partitioned_h.data(),
                        numRanges * sizeof(TokenizeRange),
                        cudaMemcpyHostToDevice,
                        cudaStream));
            }
        }
        // Any index, including an out-of-range index, selects a dictionary
        // entry under the CPU decoder's rules; there is no failure to report.
        const auto path = chooseTokenizeShortPath(
                numShort,
                static_cast<size_t>(choices.values[kCompactFixedRuns]),
                shortFlags);
        const size_t numTiles = numRanges - numShort;
        const auto tilePath   = choices.values[kSmallFixedTiles] == numTiles
                  ? TokenizeTilePath::smallFixed2
                  : TokenizeTilePath::generic;
        launchTokenizeRuns<SectorStores>(
                ranges_d, static_cast<uint32_t>(numShort), cudaStream, path);
        launchTokenizeTiles<SectorStores>(
                ranges_d + numShort,
                static_cast<uint32_t>(numTiles),
                cudaStream,
                tilePath);
    } catch (const std::bad_alloc&) {
        ZL_ERR(allocation, "%s: allocation failed", kName);
    } catch (const std::exception& e) {
        ZL_ERR(transform_executionFailure, "%s: %s", kName, e.what());
    }
    return ZL_returnSuccess();
}

template <ZL_StandardTransformID TransformId, bool SectorStores>
poly::span<const DecodeKernel> tokenizeCudaKernelsImpl()
{
    static constexpr DecodeKernel kKernels[] = {
        { .name     = kName,
          .accepts  = isTokenizeRun,
          .measure  = measureRuns,
          .choose   = chooseLaunch,
          .describe = describeRuns,
          .launch   = launchRuns<SectorStores> },
    };
    return kKernels;
}

bool useSectorStores(const CudaTarget& target) noexcept
{
    return target.runtimeVersion >= 13000 && target.computeCapabilityMajor >= 10
            && tokenizeSectorStoresBuiltFor(
                    target.computeCapabilityMajor,
                    target.computeCapabilityMinor);
}

} // namespace

poly::span<const DecodeKernel> tokenizeFixedCudaKernels(
        const CudaTarget& target)
{
    return useSectorStores(target)
            ? tokenizeCudaKernelsImpl<
                      ZL_StandardTransformID_tokenize_fixed,
                      true>()
            : tokenizeCudaKernelsImpl<
                      ZL_StandardTransformID_tokenize_fixed,
                      false>();
}

poly::span<const DecodeKernel> tokenizeNumericCudaKernels(
        const CudaTarget& target)
{
    return useSectorStores(target)
            ? tokenizeCudaKernelsImpl<
                      ZL_StandardTransformID_tokenize_numeric,
                      true>()
            : tokenizeCudaKernelsImpl<
                      ZL_StandardTransformID_tokenize_numeric,
                      false>();
}

poly::span<const DecodeKernel> tokenizeCudaKernels(const CudaTarget& target)
{
    return tokenizeCudaKernels(useSectorStores(target));
}

poly::span<const DecodeKernel> tokenizeCudaKernels(bool sectorStores)
{
    return sectorStores ? tokenizeCudaKernelsImpl<
                                  ZL_StandardTransformID_tokenize_numeric,
                                  true>()
                        : tokenizeCudaKernelsImpl<
                                  ZL_StandardTransformID_tokenize_numeric,
                                  false>();
}

} // namespace openzl::gpu
