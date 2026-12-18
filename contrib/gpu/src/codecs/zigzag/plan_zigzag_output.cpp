// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/zigzag/plan_zigzag_output.hpp"

#include <cstddef>
#include <optional>

#include "contrib/gpu/src/codecs/zigzag/zigzag.hpp"
#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "openzl/common/errors_internal.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/shared/overflow.h"
#include "openzl/zl_data.h"

namespace openzl::gpu {

ZL_Report planZigzagOutputs(
        const CodecDecodePlanningContext& codec,
        poly::span<const StreamPlanningInput> inputs,
        poly::span<CodecDecodeOutputPlan> outputs,
        ZL_OperationContext* opCtx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(opCtx);

    // The registry calls this planner only for zigzag.
    ZL_ERR_IF_NE(codec.transform.trt, trt_standard, logicError);
    ZL_ERR_IF_NE(
            codec.transform.trid, ZL_StandardTransformID_zigzag, logicError);
    ZL_ERR_IF_NE(inputs.size(), 1, corruption);
    ZL_ERR_IF_NE(outputs.size(), 1, corruption);

    const StreamPlanningInput& input = inputs.front();
    ZL_ERR_IF_NE(input.shape.type, ZL_Type_numeric, corruption);
    ZL_ERR_IF_NOT(isZigzagWidth(input.shape.eltWidth), corruption);

    size_t dataBytes = 0;
    ZL_ERR_IF(
            ZL_overflowMulST(
                    input.shape.numElts, input.shape.eltWidth, &dataBytes),
            integerOverflow);
    ZL_ERR_IF_LT(input.availableStorage.dataBytes, dataBytes, corruption);

    const CodecDecodeOutputPlan output{
        .shape = {
                .type     = ZL_Type_numeric,
                .numElts  = input.shape.numElts,
                .eltWidth = input.shape.eltWidth,
        },
        .storageSize = {
                .dataBytes          = dataBytes,
                .stringLengthsBytes = 0,
        },
        .alias = std::nullopt,
    };
    outputs.front() = output;
    return ZL_returnValue(1);
}

} // namespace openzl::gpu
