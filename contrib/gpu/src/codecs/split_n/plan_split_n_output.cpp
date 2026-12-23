// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#include "contrib/gpu/src/codecs/split_n/plan_split_n_output.hpp"

#include "contrib/gpu/src/codecs/split_n/split_n_layout.hpp"
#include "openzl/common/errors_internal.h"

namespace openzl::gpu {

ZL_Report planSplitNOutputs(
        const CodecDecodePlanningContext& codec,
        poly::span<const StreamPlanningInput> inputs,
        poly::span<CodecDecodeOutputPlan> outputs,
        ZL_OperationContext* opCtx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(opCtx);
    ZL_ERR_IF(outputs.empty(), corruption);
    ZL_ERR_IF_NE(outputs.size(), 1, nodeRegen_countIncorrect);
    ZL_ERR_IF_ERR(detail::splitNLayout(codec, inputs, outputs.front(), opCtx));
    return ZL_returnValue(1);
}

} // namespace openzl::gpu
