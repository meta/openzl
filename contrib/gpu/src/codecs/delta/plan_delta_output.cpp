// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/delta/plan_delta_output.hpp"

#include <cstddef>
#include <optional>

#include "openzl/common/errors_internal.h"
#include "openzl/shared/overflow.h"

namespace openzl::gpu {

ZL_Report planDeltaOutputs(
        const CodecDecodePlanningContext& codec,
        poly::span<const StreamPlanningInput> inputs,
        poly::span<CodecDecodeOutputPlan> outputs,
        ZL_OperationContext* opCtx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(opCtx);
    ZL_ERR_IF_NE(codec.transform.trt, trt_standard, invalidTransform);
    ZL_ERR_IF_NE(
            codec.transform.trid,
            ZL_StandardTransformID_delta_int,
            invalidTransform);
    ZL_ERR_IF_LT(
            codec.frameFormatVersion, kDeltaMinFormatVersion, invalidTransform);
    ZL_ERR_IF_NE(inputs.size(), 1, corruption);
    ZL_ERR_IF_NE(outputs.size(), 1, corruption);

    const StreamShape& input = inputs.front().shape;
    const size_t width       = input.eltWidth;
    ZL_ERR_IF_NE(input.type, ZL_Type_numeric, corruption);
    ZL_ERR_IF(width != 1 && width != 2 && width != 4 && width != 8, corruption);

    size_t inputBytes;
    ZL_ERR_IF(
            ZL_overflowMulST(input.numElts, width, &inputBytes),
            integerOverflow);
    ZL_ERR_IF_LT(
            inputs.front().availableStorage.dataBytes, inputBytes, corruption);

    size_t numElts = input.numElts;
    // In older frames the first input element is the seed, and the CPU
    // decoder does not use the codec header.
    if (codec.frameFormatVersion >= kDeltaHeaderSeedVersion) {
        if (codec.codecHeader_h.empty()) {
            ZL_ERR_IF_NE(numElts, 0, corruption);
        } else {
            ZL_ERR_IF_NE(codec.codecHeader_h.size(), width, corruption);
            ZL_ERR_IF(ZL_overflowAddST(numElts, 1, &numElts), integerOverflow);
        }
    }
    size_t outputBytes;
    ZL_ERR_IF(ZL_overflowMulST(numElts, width, &outputBytes), integerOverflow);
    outputs.front() = {
        .shape       = { ZL_Type_numeric, numElts, width },
        .storageSize = { outputBytes, 0 },
        .alias       = std::nullopt,
    };
    return ZL_returnValue(1);
}

} // namespace openzl::gpu
