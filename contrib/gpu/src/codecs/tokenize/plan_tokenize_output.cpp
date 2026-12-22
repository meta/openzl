// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/tokenize/plan_tokenize_output.hpp"

#include <cstddef>
#include <optional>

#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "openzl/common/errors_internal.h"
#include "openzl/shared/overflow.h"

namespace openzl::gpu {
namespace {

bool isNumericWidth(size_t width)
{
    return width == 1 || width == 2 || width == 4 || width == 8;
}

} // namespace

std::optional<ZL_Type> tokenizeAlphabetType(PublicTransformInfo transform)
{
    if (transform.trt != trt_standard) {
        return std::nullopt;
    }
    switch (transform.trid) {
        case ZL_StandardTransformID_tokenize_numeric:
            return ZL_Type_numeric;
        case ZL_StandardTransformID_tokenize_fixed:
            return ZL_Type_struct;
        default:
            return std::nullopt;
    }
}

bool validTokenizeInputs(
        ZL_Type alphabetType,
        const StreamShape& alphabet,
        const StreamShape& indices)
{
    const bool validAlphabetWidth = (alphabetType == ZL_Type_numeric
                                     && isNumericWidth(alphabet.eltWidth))
            || (alphabetType == ZL_Type_struct && alphabet.eltWidth != 0);
    return alphabet.type == alphabetType && validAlphabetWidth
            && indices.type == ZL_Type_numeric
            && isNumericWidth(indices.eltWidth)
            && (alphabet.numElts != 0 || indices.numElts == 0);
}

ZL_Report planTokenizeOutputs(
        const CodecDecodePlanningContext& codec,
        poly::span<const StreamPlanningInput> inputs,
        poly::span<CodecDecodeOutputPlan> outputs,
        ZL_OperationContext* opCtx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(opCtx);
    const auto alphabetType = tokenizeAlphabetType(codec.transform);
    ZL_ERR_IF(!alphabetType.has_value(), invalidTransform);
    ZL_ERR_IF_NE(inputs.size(), 2, corruption);
    ZL_ERR_IF_NE(outputs.size(), 1, corruption);

    // The CPU decoder uses only the alphabet and indices, not the codec header.
    const StreamShape& alphabet = inputs[0].shape;
    const StreamShape& indices  = inputs[1].shape;
    ZL_ERR_IF(
            !validTokenizeInputs(*alphabetType, alphabet, indices), corruption);
    for (const auto& input : inputs) {
        size_t bytes;
        ZL_ERR_IF(
                ZL_overflowMulST(
                        input.shape.numElts, input.shape.eltWidth, &bytes),
                integerOverflow);
        ZL_ERR_IF_LT(input.availableStorage.dataBytes, bytes, corruption);
    }

    size_t outputBytes;
    ZL_ERR_IF(
            ZL_overflowMulST(indices.numElts, alphabet.eltWidth, &outputBytes),
            integerOverflow);
    outputs.front() = {
        .shape       = { *alphabetType, indices.numElts, alphabet.eltWidth },
        .storageSize = { outputBytes, 0 },
        .alias       = std::nullopt,
    };
    return ZL_returnValue(1);
}

} // namespace openzl::gpu
