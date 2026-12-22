// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/bitpack/plan_bitpack_output.hpp"

#include <cstddef>
#include <optional>

#include "contrib/gpu/src/codecs/bitpack/bitpack.hpp"
#include "contrib/gpu/src/codecs/bitpack/bitpack_header.hpp"
#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "openzl/codecs/bitpack/decode_bitpack_binding.h"
#include "openzl/common/errors_internal.h"
#include "openzl/common/wire_format.h"
#include "openzl/zl_data.h"

namespace openzl::gpu {

ZL_Report planBitpackIntOutputs(
        const CodecDecodePlanningContext& codec,
        poly::span<const StreamPlanningInput> inputs,
        poly::span<CodecDecodeOutputPlan> outputs,
        ZL_OperationContext* opCtx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(opCtx);

    // The registry dispatches this planner only for bitpack_int.
    ZL_ERR_IF_NE(codec.transform.trt, trt_standard, logicError);
    ZL_ERR_IF_NE(
            codec.transform.trid,
            ZL_StandardTransformID_bitpack_int,
            logicError);
    ZL_ERR_IF_LT(
            codec.frameFormatVersion,
            kBitpackMinFormatVersion,
            formatVersion_unsupported);
    ZL_ERR_IF_NE(inputs.size(), 1, corruption);
    ZL_ERR_IF_NE(outputs.size(), 1, corruption);

    const StreamPlanningInput& input = inputs.front();
    ZL_ERR_IF_NE(input.shape.type, ZL_Type_serial, corruption);
    ZL_ERR_IF_NE(input.shape.eltWidth, 1, corruption);
    const size_t packedSize = input.shape.numElts;
    ZL_ERR_IF_LT(input.availableStorage.dataBytes, packedSize, corruption);

    ZL_BitpackHeader header{};
    size_t outputBytes = 0;
    ZL_ERR_IF_ERR(parseBitpackIntHeader(
            codec.codecHeader_h, packedSize, header, outputBytes, opCtx));

    outputs.front() = {
        .shape = {
                .type     = ZL_Type_numeric,
                .numElts  = header.numElts,
                .eltWidth = header.eltWidth,
        },
        .storageSize = {
                .dataBytes          = outputBytes,
                .stringLengthsBytes = 0,
        },
        .alias = std::nullopt,
    };
    return ZL_returnValue(1);
}

} // namespace openzl::gpu
