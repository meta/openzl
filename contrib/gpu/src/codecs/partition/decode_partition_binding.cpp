// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/partition/decode_partition_binding.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/codecs/partition/common_partition.h"
#include "openzl/codecs/zl_partition.h"
#include "openzl/common/errors_internal.h"
#include "openzl/common/wire_format.h"
#include "openzl/shared/overflow.h"
#include "openzl/zl_data.h"
#include "openzl/zl_errors.h"

namespace openzl::gpu {
namespace {

constexpr uint64_t kMaxPartitionElementsForBitOffsets =
        std::numeric_limits<uint64_t>::max() / 64;

int matchPresetId(const ZL_PartitionParams& params)
{
    for (int p = 0; p < static_cast<int>(ZL_PartitionParamsPreset_custom);
         ++p) {
        const ZL_PartitionParams* const preset = ZL_PartitionParams_getPreset(
                static_cast<ZL_PartitionParamsPreset>(p));
        if (preset != nullptr
            && params.partitionSizes == preset->partitionSizes) {
            return p;
        }
    }
    return -1;
}

ZL_Report parseHeaderParams(
        poly::span<const std::byte> codecHeader_h,
        ZL_PartitionParams& params,
        uint64_t (&partitionSizesBuffer)[ZL_PARTITION_MAX_PARTITIONS],
        PartitionHeaderMeta& meta,
        ZL_OperationContext* opCtx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(opCtx);
    ZL_ERR_IF(codecHeader_h.empty(), corruption);

    size_t eltWidth = 0;
    const auto* const headerPtr =
            reinterpret_cast<const uint8_t*>(codecHeader_h.data());
    ZL_ERR_IF_ERR(ZL_PartitionParams_parseHeader(
            &params,
            &eltWidth,
            headerPtr,
            codecHeader_h.size(),
            partitionSizesBuffer));

    meta.eltWidth      = eltWidth;
    meta.numPartitions = params.numPartitions;
    meta.preset        = matchPresetId(params);
    return ZL_returnSuccess();
}

bool hasPartitionShapesAndStorage(
        const InputStreamInfo& buckets,
        const InputStreamInfo& offsets,
        const OutputStreamInfo& output,
        size_t expectedEltWidth)
{
    const size_t numElts     = buckets.shape.numElts;
    const size_t offsetsSize = offsets.shape.numElts;
    if (buckets.shape.type != ZL_Type_numeric || buckets.shape.eltWidth != 1) {
        return false;
    }
    if (offsets.shape.type != ZL_Type_serial || offsets.shape.eltWidth != 1) {
        return false;
    }
    if (output.shape.type != ZL_Type_numeric
        || output.shape.eltWidth != expectedEltWidth
        || output.shape.numElts != numElts) {
        return false;
    }
    if (buckets.availableStorage.dataBytes < numElts
        || offsets.availableStorage.dataBytes < offsetsSize) {
        return false;
    }
    size_t outputBytes = 0;
    if (ZL_overflowMulST(numElts, expectedEltWidth, &outputBytes)
        || output.storageSize.dataBytes < outputBytes) {
        return false;
    }
    // Each element consumes at most 64 extra bits, so bounding numElts prevents
    // cumulative bit-offset overflow in 64-bit device scans.
    if (static_cast<uint64_t>(numElts) > kMaxPartitionElementsForBitOffsets) {
        return false;
    }
    return true;
}

bool hasPartitionTransformAndCounts(const CodecRunInfo& run)
{
    return run.transform.trt == trt_standard
            && run.transform.trid == ZL_StandardTransformID_partition
            && run.frameFormatVersion >= kPartitionMinFormatVersion
            && run.inputs.size() == 2 && run.outputs.size() == 1;
}

} // namespace

ZL_Report parsePartitionHeaderMeta(
        poly::span<const std::byte> codecHeader_h,
        PartitionHeaderMeta& out,
        ZL_OperationContext* opCtx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(opCtx);
    ZL_PartitionParams params{};
    uint64_t partitionSizesBuffer[ZL_PARTITION_MAX_PARTITIONS];
    PartitionHeaderMeta meta{};
    ZL_ERR_IF_ERR(parseHeaderParams(
            codecHeader_h, params, partitionSizesBuffer, meta, opCtx));
    out = meta;
    return ZL_returnSuccess();
}

ZL_Report parsePartitionHeader(
        poly::span<const std::byte> codecHeader_h,
        PartitionHeaderInfo& out,
        ZL_OperationContext* opCtx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(opCtx);
    ZL_PartitionParams params{};
    uint64_t partitionSizesBuffer[ZL_PARTITION_MAX_PARTITIONS];
    PartitionHeaderMeta meta{};
    ZL_ERR_IF_ERR(parseHeaderParams(
            codecHeader_h, params, partitionSizesBuffer, meta, opCtx));

    out.eltWidth      = meta.eltWidth;
    out.numPartitions = meta.numPartitions;
    out.preset        = meta.preset;
    ZL_PartitionParams_computeBasesU64(&params, out.bases.data());
    ZL_PartitionParams_computeBits(&params, out.bits.data());
    if (meta.numPartitions < ZL_PARTITION_MAX_PARTITIONS) {
        std::fill(
                out.bases.begin() + meta.numPartitions,
                out.bases.end(),
                uint64_t{ 0 });
        std::fill(
                out.bits.begin() + meta.numPartitions,
                out.bits.end(),
                uint8_t{ 0 });
    }
    return ZL_returnSuccess();
}

bool isPartitionCodecRun(const CodecRunInfo& run)
{
    if (!hasPartitionTransformAndCounts(run)) {
        return false;
    }
    PartitionHeaderMeta meta{};
    if (ZL_isError(parsePartitionHeaderMeta(run.codecHeader_h, meta))) {
        return false;
    }
    return hasPartitionShapesAndStorage(
            run.inputs[0], run.inputs[1], run.outputs[0], meta.eltWidth);
}

std::optional<PartitionCodecRun> asPartitionCodecRun(const BoundCodecRun& run)
{
    if (!hasPartitionTransformAndCounts(run.info) || run.inputs.size() != 2
        || run.outputs.size() != 1) {
        return std::nullopt;
    }

    const BoundInputStream& buckets = run.inputs[0];
    const BoundInputStream& offsets = run.inputs[1];
    const BoundOutputStream& output = run.outputs[0];
    const uint64_t numElts          = run.info.inputs[0].shape.numElts;
    const uint64_t offsetsSize      = run.info.inputs[1].shape.numElts;
    if (numElts != 0
        && (buckets.data_d == nullptr || output.data_d == nullptr)) {
        return std::nullopt;
    }
    if (offsetsSize != 0 && offsets.data_d == nullptr) {
        return std::nullopt;
    }

    std::optional<PartitionCodecRun> result;
    result.emplace();
    if (ZL_isError(
                parsePartitionHeader(run.info.codecHeader_h, result->header))) {
        return std::nullopt;
    }
    if (!hasPartitionShapesAndStorage(
                run.info.inputs[0],
                run.info.inputs[1],
                run.info.outputs[0],
                result->header.eltWidth)) {
        return std::nullopt;
    }

    result->buckets_d   = static_cast<const uint8_t*>(buckets.data_d);
    result->offsets_d   = static_cast<const uint8_t*>(offsets.data_d);
    result->dst_d       = output.data_d;
    result->numElts     = numElts;
    result->offsetsSize = offsetsSize;
    result->frameIndex  = run.info.frameIndex;
    result->reportRank  = run.info.reportRank;
    return result;
}

} // namespace openzl::gpu
