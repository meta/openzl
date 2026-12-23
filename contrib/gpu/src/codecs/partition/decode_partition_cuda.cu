// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/partition/decode_partition_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <optional>
#include <vector>

#include "contrib/gpu/src/codecs/partition/decode_partition_binding.hpp"
#include "contrib/gpu/src/codecs/partition/partition_decode_device.cuh"
#include "contrib/gpu/src/codecs/partition/partition_decode_kernels.cuh"
#include "contrib/gpu/src/common/cuda_launch.cuh"
#include "contrib/gpu/src/common/failure_word.cuh"
#include "openzl/codecs/zl_partition.h"
#include "openzl/common/errors_internal.h"
#include "openzl/shared/overflow.h"

namespace openzl::gpu {
namespace {

using namespace partition_detail;

constexpr const char* kName = "partition.cuda";

// ---------------------------------------------------------------------------
// Host DecodeKernel lifecycle hooks
// ---------------------------------------------------------------------------

ZL_Report reportOf(cudaError_t error)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_NE(
            error,
            cudaSuccess,
            transform_executionFailure,
            "%s: %s",
            kName,
            cudaGetErrorString(error));
    return ZL_returnSuccess();
}

uint32_t presetHeaderInvalid(const PartitionRunHeader& h)
{
    if (h.preset < 0) {
        return 0u;
    }
    if (h.preset == ZL_PartitionParamsPreset_quantizeOffsets) {
        return static_cast<uint32_t>(
                (h.numPartitions != 32u) | (h.maxBits > 31u));
    }
    if (h.preset == ZL_PartitionParamsPreset_quantizeLengths) {
        return static_cast<uint32_t>(
                (h.numPartitions != 44u) | (h.maxBits > 31u));
    }
    if (h.preset == ZL_PartitionParamsPreset_varbyte16) {
        return static_cast<uint32_t>(
                (h.numPartitions != 16u) | (h.maxBits > 15u));
    }
    return 1u;
}

uint32_t tableSlotsOf(int preset, size_t numPartitions, size_t eltWidth)
{
    if (preset >= 0) {
        return 0;
    }
    const size_t tableBytes = numPartitions * (eltWidth + sizeof(uint8_t));
    return static_cast<uint32_t>(
            (tableBytes + sizeof(PartitionRunHeader) - 1)
            / sizeof(PartitionRunHeader));
}

uint32_t tableSlotsOf(const PartitionHeaderInfo& header)
{
    return tableSlotsOf(header.preset, header.numPartitions, header.eltWidth);
}

uint64_t tilesOfRun(uint64_t numElts)
{
    return (numElts - 1) / kTileElts + 1;
}

bool extraScratchBytesOf(
        uint64_t numSmall,
        uint64_t numLarge,
        uint64_t numTiles,
        size_t& outBytes)
{
    size_t tileOffsetsBytes = 0;
    size_t failedBytes      = 0;
    size_t largeMetaBytes   = 0;
    size_t smallSlotsBytes  = 0;
    size_t total            = 0;
    if (numSmall > std::numeric_limits<size_t>::max()
        || numLarge > std::numeric_limits<size_t>::max()
        || numTiles > std::numeric_limits<size_t>::max()) {
        return true;
    }
    if (ZL_overflowMulST(
                static_cast<size_t>(numTiles),
                sizeof(uint64_t),
                &tileOffsetsBytes)
        || ZL_overflowMulST(
                static_cast<size_t>(numLarge), sizeof(uint32_t), &failedBytes)
        || ZL_overflowMulST(
                static_cast<size_t>(numLarge),
                sizeof(LargeRunMeta),
                &largeMetaBytes)
        || ZL_overflowMulST(
                static_cast<size_t>(numSmall),
                sizeof(uint32_t),
                &smallSlotsBytes)
        || ZL_overflowAddST(tileOffsetsBytes, failedBytes, &total)
        || ZL_overflowAddST(total, largeMetaBytes, &total)
        || ZL_overflowAddST(total, smallSlotsBytes, &total)) {
        return true;
    }
    outBytes = total;
    return false;
}

bool acceptsRun(const CodecRunInfo& run)
{
    return isPartitionCodecRun(run);
}

ZL_Report measureRuns(
        poly::span<const CodecRunInfo> runs,
        ShardMeasure& measure)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    uint64_t numSmall   = 0;
    uint64_t numLarge   = 0;
    uint64_t numTiles   = 0;
    uint64_t totalSlots = 0;

    for (const CodecRunInfo& run : runs) {
        ZL_ERR_IF(
                run.inputs.size() != 2 || run.outputs.size() != 1,
                logicError,
                "%s: unexpected stream counts in measure",
                kName);
        PartitionHeaderMeta header{};
        ZL_ERR_IF_ERR(parsePartitionHeaderMeta(run.codecHeader_h, header));
        const uint64_t numElts = run.inputs[0].shape.numElts;
        if (numElts == 0) {
            continue;
        }

        const uint64_t runSlots = 1
                + static_cast<uint64_t>(tableSlotsOf(
                        header.preset, header.numPartitions, header.eltWidth));
        ZL_ERR_IF(
                ZL_overflowAddU64(totalSlots, runSlots, &totalSlots)
                        || totalSlots > std::numeric_limits<uint32_t>::max(),
                temporaryLibraryLimitation,
                "%s: descriptor slot count exceeds 32-bit limit",
                kName);

        if (numElts <= kLargeRunThreshold) {
            ZL_ERR_IF(
                    ZL_overflowAddU64(numSmall, 1, &numSmall)
                            || numSmall > std::numeric_limits<uint32_t>::max(),
                    temporaryLibraryLimitation,
                    "%s: small run count exceeds 32-bit limit",
                    kName);
        } else {
            const uint64_t runTiles = tilesOfRun(numElts);
            ZL_ERR_IF(
                    ZL_overflowAddU64(numLarge, 1, &numLarge)
                            || numLarge > std::numeric_limits<uint32_t>::max()
                            || ZL_overflowAddU64(numTiles, runTiles, &numTiles)
                            || numTiles > std::numeric_limits<uint32_t>::max(),
                    temporaryLibraryLimitation,
                    "%s: large run or tile count exceeds 32-bit limit",
                    kName);
        }
    }

    size_t extraBytes = 0;
    ZL_ERR_IF(
            extraScratchBytesOf(numSmall, numLarge, numTiles, extraBytes),
            allocation,
            "%s: extra scratch size overflows size_t",
            kName);

    measure         = {};
    measure.values  = { numSmall, numLarge, numTiles, totalSlots };
    measure.scratch = {
        .numDescriptors = static_cast<size_t>(totalSlots),
        .extraBytes     = extraBytes,
    };
    return ZL_returnSuccess();
}

ZL_Report chooseLaunch(
        poly::span<const ShardMeasure> shards,
        BatchChoices& choices)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    choices = {};
    for (const ShardMeasure& shard : shards) {
        for (size_t i = 0; i < 4; ++i) {
            ZL_ERR_IF(
                    ZL_overflowAddU64(
                            choices.values[i],
                            shard.values[i],
                            &choices.values[i]),
                    temporaryLibraryLimitation,
                    "%s: merged batch count overflows uint64_t",
                    kName);
        }
    }
    constexpr uint64_t kMaxU32 = std::numeric_limits<uint32_t>::max();
    ZL_ERR_IF(
            choices.values[0] > kMaxU32 || choices.values[1] > kMaxU32
                    || choices.values[2] > kMaxU32
                    || choices.values[3] > kMaxU32,
            temporaryLibraryLimitation,
            "%s: merged batch counts exceed 32-bit limit",
            kName);

    size_t extraBytes = 0;
    ZL_ERR_IF(
            extraScratchBytesOf(
                    choices.values[0],
                    choices.values[1],
                    choices.values[2],
                    extraBytes),
            allocation,
            "%s: merged extra scratch overflows size_t",
            kName);

    choices.descriptorSize = sizeof(PartitionRunHeader);
    choices.alignment      = alignof(PartitionRunHeader);
    return ZL_returnSuccess();
}

void writeCompactBases(
        const uint64_t* bases_h,
        size_t numPartitions,
        size_t eltWidth,
        std::byte* dst_h)
{
    switch (eltWidth) {
        case 1: {
            auto* const out_h = reinterpret_cast<uint8_t*>(dst_h);
            for (size_t i = 0; i < numPartitions; ++i) {
                out_h[i] = static_cast<uint8_t>(bases_h[i]);
            }
            return;
        }
        case 2: {
            auto* const out_h = reinterpret_cast<uint16_t*>(dst_h);
            for (size_t i = 0; i < numPartitions; ++i) {
                out_h[i] = static_cast<uint16_t>(bases_h[i]);
            }
            return;
        }
        case 4: {
            auto* const out_h = reinterpret_cast<uint32_t*>(dst_h);
            for (size_t i = 0; i < numPartitions; ++i) {
                out_h[i] = static_cast<uint32_t>(bases_h[i]);
            }
            return;
        }
        case 8: {
            std::copy_n(
                    reinterpret_cast<const std::byte*>(bases_h),
                    numPartitions * sizeof(uint64_t),
                    dst_h);
            return;
        }
        default:
            return;
    }
}

ZL_Report describeRuns(
        const BatchChoices&,
        poly::span<const BoundCodecRun> runs,
        poly::span<std::byte> descriptors_h)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_NE(
            descriptors_h.size() % sizeof(PartitionRunHeader),
            0,
            logicError,
            "%s: descriptor buffer size is not a multiple of slot size",
            kName);

    size_t offset = 0;
    for (const BoundCodecRun& run : runs) {
        const std::optional<PartitionCodecRun> bound = asPartitionCodecRun(run);
        ZL_ERR_IF(
                !bound.has_value(),
                parameter_invalid,
                "%s: run failed binding checks",
                kName);
        if (bound->numElts == 0) {
            continue;
        }

        const uint32_t tableSlots = tableSlotsOf(bound->header);
        const size_t runBytes =
                (size_t{ 1 } + tableSlots) * sizeof(PartitionRunHeader);
        ZL_ERR_IF_LT(
                descriptors_h.size() - offset,
                runBytes,
                logicError,
                "%s: runs require more descriptor slots than measured",
                kName);

        uint8_t maxBits = 0;
        for (size_t i = 0; i < bound->header.numPartitions; ++i) {
            maxBits = std::max(maxBits, bound->header.bits[i]);
        }

        const PartitionRunHeader header{
            .buckets_d     = bound->buckets_d,
            .offsets_d     = bound->offsets_d,
            .dst_d         = bound->dst_d,
            .numElts       = bound->numElts,
            .offsetsSize   = bound->offsetsSize,
            .reportRank    = bound->reportRank,
            .frameIndex    = bound->frameIndex,
            .numPartitions = static_cast<uint16_t>(bound->header.numPartitions),
            .eltWidth      = static_cast<uint8_t>(bound->header.eltWidth),
            .preset        = static_cast<int8_t>(bound->header.preset),
            .tableSlots    = tableSlots,
            .maxBits       = maxBits,
            .reserved      = { 0, 0, 0 },
        };
        std::copy_n(
                reinterpret_cast<const std::byte*>(&header),
                sizeof(header),
                descriptors_h.data() + offset);

        if (tableSlots != 0) {
            const size_t tableRegionBytes =
                    size_t{ tableSlots } * sizeof(PartitionRunHeader);
            std::byte* const tableDst_h =
                    descriptors_h.data() + offset + sizeof(PartitionRunHeader);
            std::fill_n(tableDst_h, tableRegionBytes, std::byte{ 0 });
            const size_t basesBytes =
                    bound->header.numPartitions * bound->header.eltWidth;
            writeCompactBases(
                    bound->header.bases.data(),
                    bound->header.numPartitions,
                    bound->header.eltWidth,
                    tableDst_h);
            std::copy_n(
                    reinterpret_cast<const std::byte*>(
                            bound->header.bits.data()),
                    bound->header.numPartitions,
                    tableDst_h + basesBytes);
        }
        offset += runBytes;
    }

    ZL_ERR_IF_NE(
            offset,
            descriptors_h.size(),
            logicError,
            "%s: runs wrote fewer descriptor slots than measured",
            kName);
    return ZL_returnSuccess();
}

template <typename OutT>
cudaError_t launchSmallTyped(
        unsigned blocks,
        cudaStream_t stream,
        const PartitionRunHeader* headers_d,
        const uint32_t* smallSlots_d,
        uint32_t uniformStride,
        uint32_t numSmall,
        bool anyCustom,
        int uniformPreset,
        bool anyWideBits,
        FailureOutputs failure)
{
    if (!anyCustom) {
        switch (uniformPreset) {
            case ZL_PartitionParamsPreset_quantizeOffsets:
                return launchKernel(
                        decodePartitionSmallPresetKernel<
                                OutT,
                                ZL_PartitionParamsPreset_quantizeOffsets>,
                        blocks,
                        kSmallThreads,
                        0,
                        stream,
                        headers_d,
                        smallSlots_d,
                        uniformStride,
                        numSmall,
                        failure);
            case ZL_PartitionParamsPreset_quantizeLengths:
                return launchKernel(
                        decodePartitionSmallPresetKernel<
                                OutT,
                                ZL_PartitionParamsPreset_quantizeLengths>,
                        blocks,
                        kSmallThreads,
                        0,
                        stream,
                        headers_d,
                        smallSlots_d,
                        uniformStride,
                        numSmall,
                        failure);
            case ZL_PartitionParamsPreset_varbyte16:
                return launchKernel(
                        decodePartitionSmallPresetKernel<
                                OutT,
                                ZL_PartitionParamsPreset_varbyte16>,
                        blocks,
                        kSmallThreads,
                        0,
                        stream,
                        headers_d,
                        smallSlots_d,
                        uniformStride,
                        numSmall,
                        failure);
            default:
                return launchKernel(
                        decodePartitionSmallPresetKernel<OutT, 3>,
                        blocks,
                        kSmallThreads,
                        0,
                        stream,
                        headers_d,
                        smallSlots_d,
                        uniformStride,
                        numSmall,
                        failure);
        }
    }
    if (!anyWideBits) {
        return launchKernel(
                decodePartitionSmallCustomKernel<OutT, true>,
                blocks,
                kSmallThreads,
                0,
                stream,
                headers_d,
                smallSlots_d,
                uniformStride,
                numSmall,
                failure);
    }
    return launchKernel(
            decodePartitionSmallCustomKernel<OutT, false>,
            blocks,
            kSmallThreads,
            0,
            stream,
            headers_d,
            smallSlots_d,
            uniformStride,
            numSmall,
            failure);
}

template <typename OutT>
cudaError_t launchLargeDecodeTyped(
        unsigned blocks,
        cudaStream_t stream,
        const PartitionRunHeader* headers_d,
        const LargeRunMeta* largeRuns_d,
        uint32_t numLarge,
        uint32_t numTiles,
        const uint64_t* tileBitOffsets_d,
        const uint32_t* runFailed_d,
        bool anyCustom,
        int uniformPreset,
        bool anyWideBits)
{
    if (!anyCustom) {
        switch (uniformPreset) {
            case ZL_PartitionParamsPreset_quantizeOffsets:
                return launchKernel(
                        decodePartitionTilesPresetKernel<
                                OutT,
                                ZL_PartitionParamsPreset_quantizeOffsets>,
                        blocks,
                        kTileThreads,
                        0,
                        stream,
                        headers_d,
                        largeRuns_d,
                        numLarge,
                        numTiles,
                        tileBitOffsets_d,
                        runFailed_d);
            case ZL_PartitionParamsPreset_quantizeLengths:
                return launchKernel(
                        decodePartitionTilesPresetKernel<
                                OutT,
                                ZL_PartitionParamsPreset_quantizeLengths>,
                        blocks,
                        kTileThreads,
                        0,
                        stream,
                        headers_d,
                        largeRuns_d,
                        numLarge,
                        numTiles,
                        tileBitOffsets_d,
                        runFailed_d);
            case ZL_PartitionParamsPreset_varbyte16:
                return launchKernel(
                        decodePartitionTilesPresetKernel<
                                OutT,
                                ZL_PartitionParamsPreset_varbyte16>,
                        blocks,
                        kTileThreads,
                        0,
                        stream,
                        headers_d,
                        largeRuns_d,
                        numLarge,
                        numTiles,
                        tileBitOffsets_d,
                        runFailed_d);
            default:
                return launchKernel(
                        decodePartitionTilesPresetKernel<OutT, 3>,
                        blocks,
                        kTileThreads,
                        0,
                        stream,
                        headers_d,
                        largeRuns_d,
                        numLarge,
                        numTiles,
                        tileBitOffsets_d,
                        runFailed_d);
        }
    }
    if (!anyWideBits) {
        return launchKernel(
                decodePartitionTilesCustomKernel<OutT, true>,
                blocks,
                kTileThreads,
                0,
                stream,
                headers_d,
                largeRuns_d,
                numLarge,
                numTiles,
                tileBitOffsets_d,
                runFailed_d);
    }
    return launchKernel(
            decodePartitionTilesCustomKernel<OutT, false>,
            blocks,
            kTileThreads,
            0,
            stream,
            headers_d,
            largeRuns_d,
            numLarge,
            numTiles,
            tileBitOffsets_d,
            runFailed_d);
}

ZL_Report launchBatch(
        const BatchChoices& choices,
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        size_t scratchBytes,
        FailureOutputs failure,
        void* nativeStream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (descriptors_h.empty()) {
        return ZL_returnSuccess();
    }
    ZL_ERR_IF(
            !hasValidFailureOutputs(failure),
            parameter_invalid,
            "%s: invalid failure outputs",
            kName);
    ZL_ERR_IF_NE(
            descriptors_h.size() % sizeof(PartitionRunHeader),
            0,
            logicError,
            "%s: descriptors are not whole slots",
            kName);

    const uint64_t totalSlots =
            descriptors_h.size() / sizeof(PartitionRunHeader);
    const uint64_t numSmall = choices.values[0];
    const uint64_t numLarge = choices.values[1];
    const uint64_t numTiles = choices.values[2];
    ZL_ERR_IF_NE(
            totalSlots,
            choices.values[3],
            logicError,
            "%s: descriptor slot count differs from chosen total",
            kName);

    const size_t descBytes   = descriptors_h.size();
    const size_t extraOffset = extraScratchOffset(choices, descBytes);
    size_t extraBytes        = 0;
    size_t needed            = descBytes;
    ZL_ERR_IF(
            extraScratchBytesOf(numSmall, numLarge, numTiles, extraBytes)
                    || (extraBytes != 0
                        && (extraOffset < descBytes
                            || ZL_overflowAddST(
                                    extraOffset, extraBytes, &needed))),
            logicError,
            "%s: scratch size overflows size_t",
            kName);
    ZL_ERR_IF(
            scratch_d == nullptr || scratchBytes < needed
                    || reinterpret_cast<uintptr_t>(scratch_d)
                                    % alignof(PartitionRunHeader)
                            != 0
                    || reinterpret_cast<uintptr_t>(descriptors_h.data())
                                    % alignof(PartitionRunHeader)
                            != 0,
            logicError,
            "%s: scratch or descriptor buffer is null, short, or misaligned",
            kName);

    const bool candidateUniformSmall =
            (numLarge == 0 && numSmall != 0 && totalSlots % numSmall == 0);
    const uint32_t candidateStride = candidateUniformSmall
            ? static_cast<uint32_t>(totalSlots / numSmall)
            : 0u;

    bool uniformSmallStride = candidateUniformSmall;
    uint64_t smallIdx       = 0;
    uint64_t largeIdx       = 0;
    uint64_t tileIdx        = 0;

    uint8_t smallWidth     = 0;
    bool smallAnyCustom    = false;
    int smallUniformPreset = -2; // -2=unset, 0..2=uniform preset, -1=mixed
    bool smallAnyWideBits  = false;
    uint8_t largeWidth     = 0;
    bool largeAnyCustom    = false;
    int largeUniformPreset = -2;
    bool largeAnyWideBits  = false;

    std::vector<std::byte> uploadMeta_h;
    const size_t largeMetaBytes =
            static_cast<size_t>(numLarge) * sizeof(LargeRunMeta);
    const size_t smallSlotsBytes =
            static_cast<size_t>(numSmall) * sizeof(uint32_t);
    LargeRunMeta* largeRuns_h = nullptr;
    uint32_t* smallSlots_h    = nullptr;

    if (!uniformSmallStride) {
        try {
            uploadMeta_h.resize(largeMetaBytes + smallSlotsBytes);
        } catch (const std::bad_alloc&) {
            ZL_ERR(allocation,
                   "%s: failed to allocate host launch buffer",
                   kName);
        }
        largeRuns_h  = reinterpret_cast<LargeRunMeta*>(uploadMeta_h.data());
        smallSlots_h = reinterpret_cast<uint32_t*>(
                uploadMeta_h.data() + largeMetaBytes);
    }

    auto decodeWidthMask = [](uint32_t mask) -> uint8_t {
        if (mask == (1u << 1)) {
            return 1;
        }
        if (mask == (1u << 2)) {
            return 2;
        }
        if (mask == (1u << 4)) {
            return 4;
        }
        if (mask == (1u << 8)) {
            return 8;
        }
        return 0xFF;
    };
    auto decodePresetMask = [](uint32_t mask) -> int {
        if (mask == (1u << 0)) {
            return 0;
        }
        if (mask == (1u << 1)) {
            return 1;
        }
        if (mask == (1u << 2)) {
            return 2;
        }
        return -1;
    };

    const std::byte* const desc_h = descriptors_h.data();
    if (numLarge == 0 && totalSlots == numSmall) {
        // Pure small-preset batches store one 64-byte header per slot with no
        // trailing custom tables.
        uint32_t badAny     = 0u;
        uint32_t widthMask  = 0u;
        uint32_t presetMask = 0u;
        const auto* const hdrs_h =
                reinterpret_cast<const PartitionRunHeader*>(desc_h);
        for (uint64_t i = 0; i < numSmall; ++i) {
            const PartitionRunHeader& h = hdrs_h[i];
            badAny |=
                    static_cast<uint32_t>(
                            (h.numElts == 0) | (h.numElts > kLargeRunThreshold)
                            | (h.buckets_d == nullptr) | (h.dst_d == nullptr)
                            | ((h.offsetsSize != 0) & (h.offsets_d == nullptr))
                            | (h.numPartitions == 0)
                            | (h.numPartitions > ZL_PARTITION_MAX_PARTITIONS)
                            | (h.tableSlots != 0) | (h.preset < 0)
                            | (h.preset >= ZL_PartitionParamsPreset_custom)
                            | (h.maxBits > 64u)
                            | ((h.eltWidth != 1) & (h.eltWidth != 2)
                               & (h.eltWidth != 4) & (h.eltWidth != 8)))
                    | presetHeaderInvalid(h);
            widthMask |= 1u << (h.eltWidth & 15u);
            presetMask |= 1u << (static_cast<uint32_t>(h.preset) & 3u);
        }
        ZL_ERR_IF(
                badAny != 0u,
                logicError,
                "%s: invalid run header in descriptors",
                kName);
        smallIdx           = numSmall;
        smallWidth         = decodeWidthMask(widthMask);
        smallUniformPreset = decodePresetMask(presetMask);
    } else {
        uint32_t smallWidthMask  = 0u;
        uint32_t smallPresetMask = 0u;
        uint32_t smallMaxBits    = 0u;
        uint32_t largeWidthMask  = 0u;
        uint32_t largePresetMask = 0u;
        uint32_t largeMaxBits    = 0u;

        for (size_t offset = 0; offset < descBytes;) {
            const PartitionRunHeader& hdr =
                    *reinterpret_cast<const PartitionRunHeader*>(
                            desc_h + offset);
            const uint32_t badHdr =
                    static_cast<uint32_t>(
                            (hdr.numElts == 0) | (hdr.buckets_d == nullptr)
                            | (hdr.dst_d == nullptr)
                            | ((hdr.offsetsSize != 0)
                               & (hdr.offsets_d == nullptr))
                            | (hdr.numPartitions == 0)
                            | (hdr.numPartitions > ZL_PARTITION_MAX_PARTITIONS)
                            | ((hdr.eltWidth != 1) & (hdr.eltWidth != 2)
                               & (hdr.eltWidth != 4) & (hdr.eltWidth != 8))
                            | (hdr.preset < -1)
                            | (hdr.preset >= ZL_PartitionParamsPreset_custom)
                            | (hdr.maxBits > 64u))
                    | presetHeaderInvalid(hdr);
            if (badHdr != 0u) {
                ZL_ERR(logicError,
                       "%s: invalid run header in descriptors",
                       kName);
            }
            const uint32_t expectedTableSlots =
                    tableSlotsOf(hdr.preset, hdr.numPartitions, hdr.eltWidth);
            if (hdr.tableSlots != expectedTableSlots) {
                ZL_ERR(logicError,
                       "%s: table slot count mismatches partition count",
                       kName);
            }

            const size_t runSlots = size_t{ 1 } + hdr.tableSlots;
            const size_t runBytes = runSlots * sizeof(PartitionRunHeader);
            if (descBytes - offset < runBytes) {
                ZL_ERR(logicError, "%s: truncated descriptor record", kName);
            }

            const auto slotIdx =
                    static_cast<uint32_t>(offset / sizeof(PartitionRunHeader));
            const uint32_t pBit = hdr.preset < 0
                    ? (1u << 3)
                    : (1u << (static_cast<uint32_t>(hdr.preset) & 3u));

            if (hdr.numElts <= kLargeRunThreshold) {
                if (smallIdx >= numSmall) {
                    ZL_ERR(logicError,
                           "%s: more small runs than measured",
                           kName);
                }
                smallWidthMask |= 1u << (hdr.eltWidth & 15u);
                smallPresetMask |= pBit;
                smallMaxBits = std::max<uint32_t>(smallMaxBits, hdr.maxBits);
                if (uniformSmallStride && runSlots != candidateStride) {
                    uniformSmallStride = false;
                    try {
                        uploadMeta_h.resize(largeMetaBytes + smallSlotsBytes);
                    } catch (const std::bad_alloc&) {
                        ZL_ERR(allocation,
                               "%s: failed to allocate host launch buffer",
                               kName);
                    }
                    largeRuns_h = reinterpret_cast<LargeRunMeta*>(
                            uploadMeta_h.data());
                    smallSlots_h = reinterpret_cast<uint32_t*>(
                            uploadMeta_h.data() + largeMetaBytes);
                    for (uint64_t i = 0; i < smallIdx; ++i) {
                        smallSlots_h[i] =
                                static_cast<uint32_t>(i) * candidateStride;
                    }
                }
                if (!uniformSmallStride) {
                    smallSlots_h[smallIdx] = slotIdx;
                }
                ++smallIdx;
            } else {
                if (largeIdx >= numLarge) {
                    ZL_ERR(logicError,
                           "%s: more large runs than measured",
                           kName);
                }
                largeWidthMask |= 1u << (hdr.eltWidth & 15u);
                largePresetMask |= pBit;
                largeMaxBits = std::max<uint32_t>(largeMaxBits, hdr.maxBits);
                const uint64_t runTiles = tilesOfRun(hdr.numElts);
                if (runTiles > numTiles - tileIdx) {
                    ZL_ERR(logicError, "%s: more tiles than measured", kName);
                }
                largeRuns_h[largeIdx++] = {
                    .slotOffset = slotIdx,
                    .firstTile  = static_cast<uint32_t>(tileIdx),
                    .endTile    = static_cast<uint32_t>(tileIdx + runTiles),
                    .reserved   = 0,
                };
                tileIdx += runTiles;
            }
            offset += runBytes;
        }

        smallWidth         = decodeWidthMask(smallWidthMask);
        smallAnyCustom     = (smallPresetMask & (1u << 3)) != 0u;
        smallUniformPreset = decodePresetMask(smallPresetMask);
        smallAnyWideBits   = smallMaxBits > 32u;
        largeWidth         = decodeWidthMask(largeWidthMask);
        largeAnyCustom     = (largePresetMask & (1u << 3)) != 0u;
        largeUniformPreset = decodePresetMask(largePresetMask);
        largeAnyWideBits   = largeMaxBits > 32u;
    }

    ZL_ERR_IF(
            smallIdx != numSmall || largeIdx != numLarge || tileIdx != numTiles,
            logicError,
            "%s: parsed run or tile counts differ from measures",
            kName);

    const auto stream     = static_cast<cudaStream_t>(nativeStream);
    auto* const base_d    = static_cast<std::byte*>(scratch_d);
    const auto* headers_d = reinterpret_cast<const PartitionRunHeader*>(base_d);

    if (!uniformSmallStride && !uploadMeta_h.empty()) {
        // Reject stream capture before enqueuing any copy because uploadMeta_h
        // is a local host buffer destroyed when launchBatch returns.
        cudaStreamCaptureStatus captureStatus = cudaStreamCaptureStatusNone;
        ZL_ERR_IF_ERR(reportOf(cudaStreamIsCapturing(stream, &captureStatus)));
        ZL_ERR_IF(
                captureStatus != cudaStreamCaptureStatusNone,
                temporaryLibraryLimitation,
                "%s: stream capture is not supported for non-uniform or large "
                "batches",
                kName);
    }

    // CUDA stages pageable host memory before cudaMemcpyAsync returns.
    ZL_ERR_IF_ERR(reportOf(cudaMemcpyAsync(
            base_d,
            descriptors_h.data(),
            descBytes,
            cudaMemcpyHostToDevice,
            stream)));

    std::byte* const extra_d = base_d + extraOffset;
    const size_t tileOffsetsBytes =
            static_cast<size_t>(numTiles) * sizeof(uint64_t);
    const size_t failedBytes = static_cast<size_t>(numLarge) * sizeof(uint32_t);

    auto* const tileBitOffsets_d = reinterpret_cast<uint64_t*>(extra_d);
    auto* const runFailed_d =
            reinterpret_cast<uint32_t*>(extra_d + tileOffsetsBytes);
    std::byte* const meta_d = extra_d + tileOffsetsBytes + failedBytes;

    if (!uniformSmallStride && !uploadMeta_h.empty()) {
        ZL_ERR_IF_ERR(reportOf(cudaMemcpyAsync(
                meta_d,
                uploadMeta_h.data(),
                uploadMeta_h.size(),
                cudaMemcpyHostToDevice,
                stream)));
    }

    const auto* const largeRuns_d =
            reinterpret_cast<const LargeRunMeta*>(meta_d);
    const auto* const smallSlots_d = uniformSmallStride
            ? nullptr
            : reinterpret_cast<const uint32_t*>(meta_d + largeMetaBytes);

    if (numSmall != 0) {
        const auto smallBlocks = static_cast<unsigned>(std::min<uint64_t>(
                kMaxGridBlocks,
                (numSmall + kSmallWarpsPerBlock - 1) / kSmallWarpsPerBlock));
        const uint32_t stride  = uniformSmallStride ? candidateStride : 0u;
        const auto nSmall32    = static_cast<uint32_t>(numSmall);
        cudaError_t err        = cudaSuccess;
        switch (smallWidth) {
            case 1:
                err = launchSmallTyped<uint8_t>(
                        smallBlocks,
                        stream,
                        headers_d,
                        smallSlots_d,
                        stride,
                        nSmall32,
                        smallAnyCustom,
                        smallUniformPreset,
                        smallAnyWideBits,
                        failure);
                break;
            case 2:
                err = launchSmallTyped<uint16_t>(
                        smallBlocks,
                        stream,
                        headers_d,
                        smallSlots_d,
                        stride,
                        nSmall32,
                        smallAnyCustom,
                        smallUniformPreset,
                        smallAnyWideBits,
                        failure);
                break;
            case 4:
                err = launchSmallTyped<uint32_t>(
                        smallBlocks,
                        stream,
                        headers_d,
                        smallSlots_d,
                        stride,
                        nSmall32,
                        smallAnyCustom,
                        smallUniformPreset,
                        smallAnyWideBits,
                        failure);
                break;
            case 8:
                err = launchSmallTyped<uint64_t>(
                        smallBlocks,
                        stream,
                        headers_d,
                        smallSlots_d,
                        stride,
                        nSmall32,
                        smallAnyCustom,
                        smallUniformPreset,
                        smallAnyWideBits,
                        failure);
                break;
            default:
                err = launchKernel(
                        decodePartitionSmallMixedKernel,
                        smallBlocks,
                        kSmallThreads,
                        0,
                        stream,
                        headers_d,
                        smallSlots_d,
                        stride,
                        nSmall32,
                        failure);
                break;
        }
        ZL_ERR_IF_ERR(reportOf(err));
    }

    if (numLarge != 0) {
        const auto tileBlocks = static_cast<unsigned>(
                std::min<uint64_t>(kMaxGridBlocks, numTiles));
        const auto scanBlocks = static_cast<unsigned>(
                std::min<uint64_t>(kMaxGridBlocks, numLarge));
        const auto nLarge32 = static_cast<uint32_t>(numLarge);
        const auto nTiles32 = static_cast<uint32_t>(numTiles);

        ZL_ERR_IF_ERR(reportOf(launchKernel(
                countPartitionTilesKernel,
                tileBlocks,
                kTileThreads,
                0,
                stream,
                headers_d,
                largeRuns_d,
                nLarge32,
                nTiles32,
                tileBitOffsets_d)));

        ZL_ERR_IF_ERR(reportOf(launchKernel(
                scanPartitionTilesKernel,
                scanBlocks,
                kTileThreads,
                0,
                stream,
                headers_d,
                largeRuns_d,
                nLarge32,
                tileBitOffsets_d,
                runFailed_d,
                failure)));

        cudaError_t err = cudaSuccess;
        switch (largeWidth) {
            case 1:
                err = launchLargeDecodeTyped<uint8_t>(
                        tileBlocks,
                        stream,
                        headers_d,
                        largeRuns_d,
                        nLarge32,
                        nTiles32,
                        tileBitOffsets_d,
                        runFailed_d,
                        largeAnyCustom,
                        largeUniformPreset,
                        largeAnyWideBits);
                break;
            case 2:
                err = launchLargeDecodeTyped<uint16_t>(
                        tileBlocks,
                        stream,
                        headers_d,
                        largeRuns_d,
                        nLarge32,
                        nTiles32,
                        tileBitOffsets_d,
                        runFailed_d,
                        largeAnyCustom,
                        largeUniformPreset,
                        largeAnyWideBits);
                break;
            case 4:
                err = launchLargeDecodeTyped<uint32_t>(
                        tileBlocks,
                        stream,
                        headers_d,
                        largeRuns_d,
                        nLarge32,
                        nTiles32,
                        tileBitOffsets_d,
                        runFailed_d,
                        largeAnyCustom,
                        largeUniformPreset,
                        largeAnyWideBits);
                break;
            case 8:
                err = launchLargeDecodeTyped<uint64_t>(
                        tileBlocks,
                        stream,
                        headers_d,
                        largeRuns_d,
                        nLarge32,
                        nTiles32,
                        tileBitOffsets_d,
                        runFailed_d,
                        largeAnyCustom,
                        largeUniformPreset,
                        largeAnyWideBits);
                break;
            default:
                err = launchKernel(
                        decodePartitionTilesMixedKernel,
                        tileBlocks,
                        kTileThreads,
                        0,
                        stream,
                        headers_d,
                        largeRuns_d,
                        nLarge32,
                        nTiles32,
                        tileBitOffsets_d,
                        runFailed_d);
                break;
        }
        ZL_ERR_IF_ERR(reportOf(err));
    }

    return ZL_returnSuccess();
}

} // namespace

poly::span<const DecodeKernel> partitionCudaKernels()
{
    static constexpr DecodeKernel kKernels[] = {
        { .name     = kName,
          .accepts  = acceptsRun,
          .measure  = measureRuns,
          .choose   = chooseLaunch,
          .describe = describeRuns,
          .launch   = launchBatch },
    };
    return { kKernels, 1 };
}

} // namespace openzl::gpu
