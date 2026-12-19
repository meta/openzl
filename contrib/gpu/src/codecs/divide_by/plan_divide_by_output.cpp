// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/divide_by/plan_divide_by_output.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>

#include "contrib/gpu/src/codecs/divide_by/divide_by.hpp"
#include "contrib/gpu/src/codecs/divide_by/divide_by_header.hpp"
#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "openzl/common/errors_internal.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/shared/overflow.h"
#include "openzl/zl_data.h"

namespace openzl::gpu {

ZL_Report planDivideByOutputs(
        const CodecDecodePlanningContext& codec,
        poly::span<const StreamPlanningInput> inputs,
        poly::span<CodecDecodeOutputPlan> outputs,
        ZL_OperationContext* opCtx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(opCtx);

    // The registry calls this planner only for divide_by.
    ZL_ERR_IF_NE(codec.transform.trt, trt_standard, logicError);
    ZL_ERR_IF_NE(
            codec.transform.trid, ZL_StandardTransformID_divide_by, logicError);
    ZL_ERR_IF_LT(
            codec.frameFormatVersion,
            kDivideByMinFormatVersion,
            formatVersion_unsupported);
    ZL_ERR_IF_NE(inputs.size(), 1, corruption);
    ZL_ERR_IF_NE(outputs.size(), 1, corruption);

    const StreamPlanningInput& input = inputs.front();
    ZL_ERR_IF_NE(input.shape.type, ZL_Type_numeric, corruption);
    ZL_ERR_IF_NOT(isDivideByEltWidth(input.shape.eltWidth), corruption);

    size_t byteSize = 0;
    ZL_ERR_IF(
            ZL_overflowMulST(
                    input.shape.numElts, input.shape.eltWidth, &byteSize),
            integerOverflow);
    ZL_ERR_IF_LT(input.availableStorage.dataBytes, byteSize, corruption);

    // Core rejects empty headers, ZL_varintDecode errors, divisor == 0, and
    // divisors exceeding the element width's unsigned maximum regardless of
    // element count. Report corruption so planning marks the frame broken.
    uint64_t divisor = 0;
    ZL_ERR_IF_NOT(
            parseDivideByDivisor(
                    codec.codecHeader_h, input.shape.eltWidth, divisor),
            corruption);

    const CodecDecodeOutputPlan output{
        .shape = {
                .type     = ZL_Type_numeric,
                .numElts  = input.shape.numElts,
                .eltWidth = input.shape.eltWidth,
        },
        .storageSize = {
                .dataBytes          = byteSize,
                .stringLengthsBytes = 0,
        },
        .alias = std::nullopt,
    };
    outputs.front() = output;
    return ZL_returnValue(1);
}

} // namespace openzl::gpu
