// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/transpose_split/plan_transpose_split_output.hpp"

#include <optional>

#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "openzl/common/errors_internal.h"
#include "openzl/common/limits.h"
#include "openzl/shared/overflow.h"
#include "openzl/zl_data.h"

namespace openzl::gpu {

bool isTransposeSplitTransform(PublicTransformInfo transform)
{
    return transform.trt == trt_standard
            && transform.trid == ZL_StandardTransformID_transpose_split;
}

bool validTransposeSplitWidth(uint32_t frameFormatVersion, size_t width)
{
    return width != 0
            && width <= ZL_transformOutStreamsLimit(frameFormatVersion);
}

bool validTransposeSplitPlane(
        const StreamShape& shape,
        StreamStorageSize storage,
        size_t numElts)
{
    return shape.type == ZL_Type_serial && shape.eltWidth == 1
            && shape.numElts == numElts && storage.dataBytes >= numElts;
}

ZL_Report planTransposeSplitOutputs(
        const CodecDecodePlanningContext& codec,
        poly::span<const StreamPlanningInput> inputs,
        poly::span<CodecDecodeOutputPlan> outputs,
        ZL_OperationContext* opCtx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(opCtx);
    ZL_ERR_IF(!isTransposeSplitTransform(codec.transform), invalidTransform);
    ZL_ERR_IF_LT(
            codec.frameFormatVersion,
            kTransposeSplitMinFormatVersion,
            formatVersion_unsupported);
    // The core transpose_split decoder does not read the codec header.
    ZL_ERR_IF_NE(outputs.size(), 1, corruption);
    const size_t width = inputs.size();
    ZL_ERR_IF(
            !validTransposeSplitWidth(codec.frameFormatVersion, width),
            corruption);
    const size_t numElts = inputs.front().shape.numElts;
    for (const auto& input : inputs) {
        ZL_ERR_IF(
                !validTransposeSplitPlane(
                        input.shape, input.availableStorage, numElts),
                corruption);
    }
    size_t bytes;
    ZL_ERR_IF(ZL_overflowMulST(numElts, width, &bytes), integerOverflow);
    outputs.front() = {
        .shape       = { ZL_Type_struct, numElts, width },
        .storageSize = { bytes, 0 },
        .alias       = std::nullopt,
    };
    return ZL_returnValue(1);
}

} // namespace openzl::gpu
