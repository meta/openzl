// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/tokenize/plan_tokenize_output.hpp"

#include <cstddef>
#include <optional>

#include "contrib/gpu/src/codecs/tokenize/tokenize_codec.hpp"
#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "openzl/common/errors_internal.h"
#include "openzl/shared/overflow.h"
#include "openzl/zl_data.h"

namespace openzl::gpu {
namespace {

/// Plans one output element of the alphabet's width for each index, with the
/// stream type of @p Layout.
template <typename Layout>
ZL_Report planTokenizeOutputs(
        poly::span<const StreamPlanningInput> inputs,
        poly::span<CodecDecodeOutputPlan> outputs,
        ZL_OperationContext* opCtx)
{
    using Codec = TokenizeCodec<Layout>;
    ZL_RESULT_DECLARE_SCOPE_REPORT(opCtx);
    ZL_ERR_IF_NE(inputs.size(), 2, corruption);
    ZL_ERR_IF_NE(outputs.size(), 1, corruption);
    const StreamShape& alphabet = inputs[Codec::kAlphabet].shape;
    const StreamShape& indices  = inputs[Codec::kIndices].shape;
    ZL_ERR_IF_NE(alphabet.type, Layout::kType, corruption);
    ZL_ERR_IF_NE(indices.type, ZL_Type_numeric, corruption);
    // Core's tokenize decoder rejects indices into an empty alphabet.
    ZL_ERR_IF(alphabet.numElts == 0 && indices.numElts != 0, corruption);
    for (const StreamPlanningInput& in : inputs) {
        size_t need;
        ZL_ERR_IF(
                ZL_overflowMulST(in.shape.numElts, in.shape.eltWidth, &need),
                integerOverflow);
        ZL_ERR_IF_LT(in.availableStorage.dataBytes, need, corruption);
    }
    size_t bytes;
    ZL_ERR_IF(
            ZL_overflowMulST(indices.numElts, alphabet.eltWidth, &bytes),
            integerOverflow);
    outputs.front() = {
        .shape = {
                .type     = Layout::kType,
                .numElts  = indices.numElts,
                .eltWidth = alphabet.eltWidth,
        },
        .storageSize = {
                .dataBytes          = bytes,
                .stringLengthsBytes = 0,
        },
        .alias = std::nullopt,
    };
    return ZL_returnValue(1);
}

} // namespace

ZL_Report planTokenizeNumericOutputs(
        const CodecDecodePlanningContext& codec,
        poly::span<const StreamPlanningInput> inputs,
        poly::span<CodecDecodeOutputPlan> outputs,
        ZL_OperationContext* opCtx)
{
    (void)codec;
    return planTokenizeOutputs<TokenizeNumericLayout>(inputs, outputs, opCtx);
}

ZL_Report planTokenizeFixedOutputs(
        const CodecDecodePlanningContext& codec,
        poly::span<const StreamPlanningInput> inputs,
        poly::span<CodecDecodeOutputPlan> outputs,
        ZL_OperationContext* opCtx)
{
    (void)codec;
    return planTokenizeOutputs<TokenizeFixedLayout>(inputs, outputs, opCtx);
}

} // namespace openzl::gpu
