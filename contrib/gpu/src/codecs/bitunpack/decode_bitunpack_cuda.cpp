// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/bitunpack/decode_bitunpack_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

#include "contrib/gpu/src/codecs/bitunpack/bitunpack.hpp"
#include "contrib/gpu/src/codecs/bitunpack/decode_bitunpack_binding.hpp"
#include "contrib/gpu/src/codecs/bitunpack/decode_bitunpack_kernel.cuh"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/cuda_target.hpp"
#include "openzl/common/errors_internal.h"
#include "openzl/zl_errors.h"

namespace openzl::gpu {
namespace {

constexpr const char* kName = "bitunpack.cuda";

// Threshold in combined (input + output) bytes per slice below which
// warp-per-slice dispatch avoids idle warps on batches of tiny runs.
constexpr uint64_t kSmallSliceWorkThreshold = 8192u;

constexpr size_t ceilDivSize(size_t num, size_t denom)
{
    return num / denom + (num % denom != 0 ? 1u : 0u);
}

uint64_t saturatingAddU64(uint64_t a, uint64_t b)
{
    return a > std::numeric_limits<uint64_t>::max() - b
            ? std::numeric_limits<uint64_t>::max()
            : a + b;
}

uint64_t widthBitFor(uint8_t eltWidth)
{
    switch (eltWidth) {
        case 1:
            return 1u;
        case 2:
            return 2u;
        case 4:
            return 4u;
        case 8:
            return 8u;
        default:
            return 0u;
    }
}

bool writeSliceDescriptor(
        const BitunpackRange& slice,
        bool useCompact,
        poly::span<std::byte> descriptors_h,
        size_t& offset)
{
    if (useCompact) {
        if (descriptors_h.size() - offset < sizeof(CompactBitunpackRange)) {
            return false;
        }
        const CompactBitunpackRange compact{
            .src_d      = slice.src_d,
            .dst_d      = slice.dst_d,
            .nbElts     = static_cast<uint32_t>(slice.nbElts),
            .byteOffset = static_cast<uint32_t>(slice.byteOffset),
            .numBytes   = static_cast<uint32_t>(slice.numBytes),
            .eltWidth   = slice.eltWidth,
            .nbBits     = slice.nbBits,
            .tailOrMask = slice.tailOrMask,
            .reserved   = 0,
        };
        std::copy_n(
                reinterpret_cast<const std::byte*>(&compact),
                sizeof(compact),
                descriptors_h.data() + offset);
        offset += sizeof(compact);
        return true;
    }
    if (descriptors_h.size() - offset < sizeof(slice)) {
        return false;
    }
    std::copy_n(
            reinterpret_cast<const std::byte*>(&slice),
            sizeof(slice),
            descriptors_h.data() + offset);
    offset += sizeof(slice);
    return true;
}

bool acceptsRun(const CodecRunInfo& run)
{
    return isBitunpackCodecRun(run);
}

/// Counts descriptors across @p runs and records width mask and work bounds for
/// specialized kernel selection.
ZL_Report measureRuns(
        poly::span<const CodecRunInfo> runs,
        ShardMeasure& measure)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const bool keepUnsliced = runs.size() <= kBitunpackMaxInlineDescriptors;
    size_t totalSlices      = 0;
    uint64_t maxSliceWork   = 0;
    uint64_t totalWork      = 0;
    uint64_t flags          = 0;

    for (const CodecRunInfo& run : runs) {
        ZL_ERR_IF_NE(run.inputs.size(), 1, logicError);
        ZL_ERR_IF_NE(run.outputs.size(), 1, logicError);
        ZL_ERR_IF_LT(run.codecHeader_h.size(), 1, logicError);
        const uint8_t eltWidth =
                static_cast<uint8_t>(run.inputs[0].shape.eltWidth);
        const uint8_t nbBits =
                std::to_integer<uint8_t>(run.codecHeader_h.front());
        const size_t dstBytes = run.outputs[0].shape.numElts;
        if (dstBytes == 0 || nbBits == 0) {
            continue;
        }
        flags |= widthBitFor(eltWidth) << 2;
        if (nbBits != static_cast<uint8_t>(eltWidth * 8u)) {
            flags |= uint64_t{ 2 };
        }
        if (run.inputs[0].shape.numElts > std::numeric_limits<uint32_t>::max()
            || dstBytes > std::numeric_limits<uint32_t>::max()) {
            flags |= uint64_t{ 1 };
        }
        const uint64_t runWork =
                bitunpackCombinedWorkBytes(dstBytes, eltWidth, nbBits);
        totalWork = saturatingAddU64(totalWork, runWork);
        if (keepUnsliced) {
            ZL_ERR_IF(
                    1u > std::numeric_limits<uint32_t>::max() - totalSlices,
                    temporaryLibraryLimitation);
            totalSlices += 1u;
            maxSliceWork = std::max(maxSliceWork, runWork);
        } else {
            const size_t sliceOutBytes =
                    bitunpackSliceBytesForRun(eltWidth, nbBits);
            const size_t slices = ceilDivSize(dstBytes, sliceOutBytes);
            ZL_ERR_IF(
                    slices > std::numeric_limits<uint32_t>::max() - totalSlices,
                    temporaryLibraryLimitation);
            totalSlices += slices;
            maxSliceWork = std::max(
                    maxSliceWork,
                    bitunpackCombinedWorkBytes(
                            std::min(dstBytes, sliceOutBytes),
                            eltWidth,
                            nbBits));
        }
    }
    measure.values[0]              = maxSliceWork;
    measure.values[1]              = flags;
    measure.values[2]              = totalWork;
    measure.scratch.numDescriptors = totalSlices;
    measure.scratch.extraBytes     = 0;
    return ZL_returnSuccess();
}

ZL_Report chooseLaunch(
        poly::span<const ShardMeasure> shards,
        BatchChoices& choices)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t totalSlices    = 0;
    uint64_t maxSliceWork = 0;
    uint64_t totalWork    = 0;
    uint64_t flags        = 0;
    for (const ShardMeasure& shard : shards) {
        ZL_ERR_IF(
                shard.scratch.numDescriptors
                        > std::numeric_limits<uint32_t>::max() - totalSlices,
                temporaryLibraryLimitation);
        totalSlices += shard.scratch.numDescriptors;
        maxSliceWork = std::max(maxSliceWork, shard.values[0]);
        flags |= shard.values[1];
        totalWork = saturatingAddU64(totalWork, shard.values[2]);
    }
    const bool needsWide64   = (flags & 1u) != 0u;
    const bool hasPacked     = (flags & 2u) != 0u;
    const uint64_t widthMask = (flags >> 2) & 0xfu;
    const uint64_t avgSliceWork =
            totalSlices > 0u ? (totalWork / totalSlices) : 0u;

    BitunpackLaunchMode mode = BitunpackLaunchMode::mixedCta;
    if (maxSliceWork <= kSmallSliceWorkThreshold) {
        mode = BitunpackLaunchMode::warpPerSlice;
    } else if (
            avgSliceWork <= kSmallSliceWorkThreshold
            && maxSliceWork <= 4u * kSmallSliceWorkThreshold) {
        mode = BitunpackLaunchMode::mediumCta128;
    } else if (!hasPacked) {
        mode = BitunpackLaunchMode::fullWidthCta;
    } else if (widthMask == 1u) {
        mode = BitunpackLaunchMode::width1Cta;
    } else if (widthMask == 2u) {
        mode = BitunpackLaunchMode::width2Cta;
    } else if (widthMask == 4u) {
        mode = BitunpackLaunchMode::width4Cta;
    } else if (widthMask == 8u) {
        mode = BitunpackLaunchMode::width8Cta;
    }
    const bool useCompact = !needsWide64;
    choices               = {
                      .values         = { static_cast<uint64_t>(mode),
                    useCompact ? uint64_t{ 1 } : uint64_t{ 0 },
                                          0,
                                          0 },
                      .descriptorSize = useCompact ? sizeof(CompactBitunpackRange)
                                                   : sizeof(BitunpackRange),
                      .alignment      = useCompact ? alignof(CompactBitunpackRange)
                                                   : alignof(BitunpackRange),
    };
    return ZL_returnSuccess();
}

ZL_Report describeRuns(
        const BatchChoices& choices,
        poly::span<const BoundCodecRun> runs,
        poly::span<std::byte> descriptors_h)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const bool keepUnsliced = runs.size() <= kBitunpackMaxInlineDescriptors;
    const bool useCompact   = (choices.values[1] != 0u);
    size_t offset           = 0;

    for (const BoundCodecRun& run : runs) {
        const std::optional<BitunpackRange> range = asBitunpackCodecRun(run);
        ZL_ERR_IF(
                !range.has_value(),
                parameter_invalid,
                "%s: bound run is invalid or has a null address",
                kName);
        if (range->numBytes == 0) {
            continue;
        }
        if (keepUnsliced) {
            ZL_ERR_IF_NOT(
                    writeSliceDescriptor(
                            *range, useCompact, descriptors_h, offset),
                    logicError,
                    "%s: the runs have more slices than measured",
                    kName);
        } else {
            const size_t sliceOutBytes =
                    bitunpackSliceBytesForRun(range->eltWidth, range->nbBits);
            for (BitunpackRange rest = *range; rest.numBytes > 0;) {
                ZL_ERR_IF_NOT(
                        writeSliceDescriptor(
                                rest.peel(sliceOutBytes),
                                useCompact,
                                descriptors_h,
                                offset),
                        logicError,
                        "%s: the runs have more slices than measured",
                        kName);
            }
        }
    }
    ZL_ERR_IF_NE(
            offset,
            descriptors_h.size(),
            logicError,
            "%s: the runs have fewer slices than measured",
            kName);
    return ZL_returnSuccess();
}

ZL_Report launchSlices(
        const BatchChoices& choices,
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        size_t scratchBytes,
        FailureOutputs /* failure */,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const auto mode       = static_cast<BitunpackLaunchMode>(choices.values[0]);
    const bool useCompact = (choices.values[1] != 0u);
    const size_t descSize =
            useCompact ? sizeof(CompactBitunpackRange) : sizeof(BitunpackRange);
    ZL_ERR_IF_NE(
            descriptors_h.size() % descSize,
            0,
            logicError,
            "%s: descriptor buffer size is not a multiple of descriptor size",
            kName);
    const size_t numSlices = descriptors_h.size() / descSize;
    ZL_ERR_IF_GT(numSlices, std::numeric_limits<uint32_t>::max(), allocation);
    const cudaError_t err = useCompact
            ? bitunpackDecodeCompactSlices(
                      reinterpret_cast<const CompactBitunpackRange*>(
                              descriptors_h.data()),
                      static_cast<uint32_t>(numSlices),
                      scratch_d,
                      scratchBytes,
                      static_cast<cudaStream_t>(stream),
                      mode)
            : bitunpackDecodeSlices(
                      reinterpret_cast<const BitunpackRange*>(
                              descriptors_h.data()),
                      static_cast<uint32_t>(numSlices),
                      scratch_d,
                      scratchBytes,
                      static_cast<cudaStream_t>(stream),
                      mode);
    ZL_ERR_IF(
            err != cudaSuccess,
            transform_executionFailure,
            "%s: %s",
            kName,
            cudaGetErrorString(err));
    return ZL_returnSuccess();
}

} // namespace

poly::span<const DecodeKernel> bitunpackCudaKernels(const CudaTarget& target)
{
    (void)target;
    static constexpr DecodeKernel kKernels[] = {
        { .name     = kName,
          .accepts  = acceptsRun,
          .measure  = measureRuns,
          .choose   = chooseLaunch,
          .describe = describeRuns,
          .launch   = launchSlices },
    };
    return kKernels;
}

} // namespace openzl::gpu
