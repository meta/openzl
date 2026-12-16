// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/transpose/plan_transpose_output.hpp"

#include <cstddef>
#include <optional>

#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "openzl/common/errors_internal.h"
#include "openzl/shared/overflow.h"
#include "openzl/zl_data.h"

namespace openzl::gpu {

ZL_Report planTransposeSplitOutputs(
        const CodecDecodePlanningContext& codec,
        poly::span<const StreamPlanningInput> inputs,
        poly::span<CodecDecodeOutputPlan> outputs,
        ZL_OperationContext* opCtx)
{
    (void)codec;
    ZL_RESULT_DECLARE_SCOPE_REPORT(opCtx);
    ZL_ERR_IF_EQ(inputs.size(), 0, corruption);
    ZL_ERR_IF_NE(outputs.size(), 1, corruption);
    const size_t n = inputs[0].shape.numElts;
    for (const StreamPlanningInput& in : inputs) {
        ZL_ERR_IF_NE(in.shape.type, ZL_Type_serial, corruption);
        ZL_ERR_IF_NE(in.shape.numElts, n, corruption);
        ZL_ERR_IF_LT(in.availableStorage.dataBytes, n, corruption);
    }
    size_t bytes;
    ZL_ERR_IF(ZL_overflowMulST(n, inputs.size(), &bytes), integerOverflow);
    outputs.front() = {
        .shape = {
                .type     = ZL_Type_struct,
                .numElts  = n,
                .eltWidth = inputs.size(),
        },
        .storageSize = {
                .dataBytes          = bytes,
                .stringLengthsBytes = 0,
        },
        // One input holds the output bytes as they are.
        .alias = inputs.size() == 1
                ? std::optional<StreamInputAlias>(
                          StreamInputAlias{ .inputIndex = 0, .offsetBytes = 0 })
                : std::nullopt,
    };
    return ZL_returnValue(1);
}

} // namespace openzl::gpu
