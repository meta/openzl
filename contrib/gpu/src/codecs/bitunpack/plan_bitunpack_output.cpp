// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/bitunpack/plan_bitunpack_output.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>

#include "contrib/gpu/src/codecs/bitunpack/bitunpack.hpp"
#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "openzl/common/errors_internal.h"
#include "openzl/common/wire_format.h"
#include "openzl/shared/overflow.h"
#include "openzl/zl_data.h"

namespace openzl::gpu {

ZL_Report planBitunpackOutputs(
        const CodecDecodePlanningContext& codec,
        poly::span<const StreamPlanningInput> inputs,
        poly::span<CodecDecodeOutputPlan> outputs,
        ZL_OperationContext* opCtx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(opCtx);

    // The registry dispatches this planner only for bitunpack.
    ZL_ERR_IF_NE(codec.transform.trt, trt_standard, logicError);
    ZL_ERR_IF_NE(
            codec.transform.trid, ZL_StandardTransformID_bitunpack, logicError);
    ZL_ERR_IF_NE(inputs.size(), 1, corruption);
    ZL_ERR_IF_NE(outputs.size(), 1, corruption);

    const StreamPlanningInput& input = inputs.front();
    ZL_ERR_IF_NE(input.shape.type, ZL_Type_numeric, corruption);
    ZL_ERR_IF_NOT(isBitunpackNumericWidth(input.shape.eltWidth), corruption);

    // Match DI_bitunpack header checks: 1 or 2 bytes, nbBits <= 8 * eltWidth.
    ZL_ERR_IF_LT(codec.codecHeader_h.size(), 1, header_unknown);
    ZL_ERR_IF_GT(codec.codecHeader_h.size(), 2, header_unknown);
    const uint8_t nbBits =
            std::to_integer<uint8_t>(codec.codecHeader_h.front());
    ZL_ERR_IF_GT(nbBits, 8u * input.shape.eltWidth, corruption);

    // Verify that the input storage holds all declared numeric elements.
    size_t inputBytes = 0;
    ZL_ERR_IF(
            ZL_overflowMulST(
                    input.shape.numElts, input.shape.eltWidth, &inputBytes),
            integerOverflow);
    ZL_ERR_IF_LT(input.availableStorage.dataBytes, inputBytes, corruption);

    // Compute packed serial byte count without overflowing totalBits + 7.
    BitunpackPackedSize packed{};
    ZL_ERR_IF_NOT(
            computeBitunpackPackedSize(input.shape.numElts, nbBits, packed),
            integerOverflow);

    // A 2-byte header requires non-zero trailing bit slots in the last byte.
    // Non-zero remNbBits implies dstSize >= 1.
    if (codec.codecHeader_h.size() == 2) {
        ZL_ERR_IF_EQ(
                packed.remNbBits,
                0,
                corruption,
                "remNbBits is zero although trailing bits are expected");
    }

    const CodecDecodeOutputPlan output{
        .shape = {
                .type     = ZL_Type_serial,
                .numElts  = packed.dstSize,
                .eltWidth = 1,
        },
        .storageSize = {
                .dataBytes          = packed.dstSize,
                .stringLengthsBytes = 0,
        },
        .alias = std::nullopt,
    };
    outputs.front() = output;
    return ZL_returnValue(1);
}

} // namespace openzl::gpu
