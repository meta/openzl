// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/delta/plan_delta_int_output.hpp"

#include <cstddef>
#include <optional>

#include "contrib/gpu/src/codecs/delta/delta_int_codec.hpp"
#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "openzl/common/errors_internal.h"
#include "openzl/shared/overflow.h"
#include "openzl/zl_data.h"

namespace openzl::gpu {

ZL_Report planDeltaIntOutputs(
        const CodecDecodePlanningContext& codec,
        poly::span<const StreamPlanningInput> inputs,
        poly::span<CodecDecodeOutputPlan> outputs,
        ZL_OperationContext* opCtx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(opCtx);
    ZL_ERR_IF_NE(inputs.size(), 1, corruption);
    ZL_ERR_IF_NE(outputs.size(), 1, corruption);
    const StreamShape& in = inputs[0].shape;
    ZL_ERR_IF_NE(in.type, ZL_Type_numeric, corruption);
    size_t need;
    ZL_ERR_IF(
            ZL_overflowMulST(in.numElts, in.eltWidth, &need), integerOverflow);
    ZL_ERR_IF_LT(inputs[0].availableStorage.dataBytes, need, corruption);
    const std::optional<DeltaIntHeader> h =
            parseDeltaIntHeader(codec.codecHeader_h, in.eltWidth, in.numElts);
    ZL_ERR_IF(!h.has_value(), corruption, "bad delta_int header");
    size_t bytes;
    ZL_ERR_IF(
            ZL_overflowMulST(h->numInts, in.eltWidth, &bytes), integerOverflow);
    outputs.front() = {
        .shape = {
                .type     = ZL_Type_numeric,
                .numElts  = h->numInts,
                .eltWidth = in.eltWidth,
        },
        .storageSize = {
                .dataBytes          = bytes,
                .stringLengthsBytes = 0,
        },
        .alias = std::nullopt,
    };
    return ZL_returnValue(1);
}

} // namespace openzl::gpu
