// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/divide_by/decode_divide_by_binding.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>

#include "contrib/gpu/src/codecs/divide_by/divide_by.hpp"
#include "contrib/gpu/src/codecs/divide_by/divide_by_header.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/common/wire_format.h"
#include "openzl/shared/overflow.h"
#include "openzl/zl_data.h"

namespace openzl::gpu {
namespace {

bool parseRunDivisor(const CodecRunInfo& run, uint64_t& divisor)
{
    if (run.transform.trt != trt_standard
        || run.transform.trid != ZL_StandardTransformID_divide_by
        || run.frameFormatVersion < kDivideByMinFormatVersion
        || run.inputs.size() != 1 || run.outputs.size() != 1) {
        return false;
    }
    const InputStreamInfo& input   = run.inputs[0];
    const OutputStreamInfo& output = run.outputs[0];
    if (input.shape.type != ZL_Type_numeric
        || output.shape.type != ZL_Type_numeric
        || !isDivideByEltWidth(input.shape.eltWidth)
        || output.shape.eltWidth != input.shape.eltWidth
        || output.shape.numElts != input.shape.numElts) {
        return false;
    }
    size_t byteSize = 0;
    if (ZL_overflowMulST(
                input.shape.numElts, input.shape.eltWidth, &byteSize)) {
        return false;
    }
    if (input.availableStorage.dataBytes < byteSize
        || output.storageSize.dataBytes < byteSize) {
        return false;
    }
    return parseDivideByDivisor(
            run.codecHeader_h, input.shape.eltWidth, divisor);
}

} // namespace

bool isDivideByCodecRun(const CodecRunInfo& run)
{
    uint64_t divisor = 0;
    return parseRunDivisor(run, divisor);
}

std::optional<DivideByElementRange> asDivideByCodecRun(const BoundCodecRun& run)
{
    uint64_t divisor = 0;
    if (!parseRunDivisor(run.info, divisor) || run.inputs.size() != 1
        || run.outputs.size() != 1) {
        return std::nullopt;
    }
    const BoundInputStream& input   = run.inputs[0];
    const BoundOutputStream& output = run.outputs[0];
    const size_t numElts            = run.info.inputs[0].shape.numElts;
    const size_t eltWidth           = run.info.inputs[0].shape.eltWidth;
    if (numElts != 0 && (input.data_d == nullptr || output.data_d == nullptr)) {
        return std::nullopt;
    }
    return DivideByElementRange{
        .src_d       = static_cast<const std::byte*>(input.data_d),
        .dst_d       = static_cast<std::byte*>(output.data_d),
        .nbElts      = numElts,
        .multiplier  = divisor,
        .maxQuotient = divideByMaxValueForWidth(eltWidth) / divisor,
        .reportRank  = run.info.reportRank,
        .eltWidth    = static_cast<uint32_t>(eltWidth),
        .frameIndex  = run.info.frameIndex,
    };
}

} // namespace openzl::gpu
