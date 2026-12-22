// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/bitpack/plan_bitpack_output.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

#include "contrib/gpu/src/codecs/bitpack/bitpack_layout.hpp"
#include "openzl/codecs/bitpack/decode_bitpack_binding.h"
#include "openzl/common/errors_internal.h"
#include "openzl/shared/overflow.h"

namespace openzl::gpu {
namespace detail {

ZL_Report parseBitpackLayout(
        const CodecDecodePlanningContext& codec,
        const StreamShape& input,
        StreamStorageSize availableStorage,
        BitpackLayout& layout,
        ZL_OperationContext* opCtx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(opCtx);
    ZL_ERR_IF_NE(codec.transform.trt, trt_standard, invalidTransform);
    const bool serial =
            codec.transform.trid == ZL_StandardTransformID_bitpack_serial;
    ZL_ERR_IF(
            !serial
                    && codec.transform.trid
                            != ZL_StandardTransformID_bitpack_int,
            invalidTransform);
    ZL_ERR_IF_LT(codec.frameFormatVersion, 3, invalidTransform);
    ZL_ERR_IF_NE(input.type, ZL_Type_serial, corruption);
    ZL_ERR_IF_NE(input.eltWidth, 1, corruption);
    const size_t packedBytes = input.numElts;
    ZL_ERR_IF_LT(availableStorage.dataBytes, packedBytes, corruption);

    // The CPU parser multiplies packedBytes by 8. Bound that calculation
    // before calling it; the parsed element count then also fits in bits.
    ZL_ERR_IF_GT(
            packedBytes,
            std::numeric_limits<size_t>::max() / 8,
            integerOverflow);
    ZL_BitpackHeader header;
    ZL_ERR_IF_ERR(ZL_BitpackHeader_parse(
            &header,
            codec.codecHeader_h.data(),
            codec.codecHeader_h.size(),
            packedBytes));
    ZL_ERR_IF(serial && header.eltWidth != 1, header_unknown);

    // The CPU binding rejects input that its kernel does not consume in full.
    // Tail metadata may discard padding bits, but not a whole input byte.
    const size_t usedBits  = header.numElts * header.nbBits;
    const size_t usedBytes = usedBits / 8 + (usedBits % 8 != 0);
    ZL_ERR_IF_NE(usedBytes, packedBytes, corruption);

    size_t outputBytes;
    ZL_ERR_IF(
            ZL_overflowMulST(header.numElts, header.eltWidth, &outputBytes),
            integerOverflow);
    layout = {
        { serial ? ZL_Type_serial : ZL_Type_numeric,
          header.numElts,
          header.eltWidth },
        outputBytes,
        static_cast<uint32_t>(header.nbBits),
    };
    return ZL_returnSuccess();
}

} // namespace detail

ZL_Report planBitpackOutputs(
        const CodecDecodePlanningContext& codec,
        poly::span<const StreamPlanningInput> inputs,
        poly::span<CodecDecodeOutputPlan> outputs,
        ZL_OperationContext* opCtx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(opCtx);
    ZL_ERR_IF_NE(inputs.size(), 1, corruption);
    ZL_ERR_IF_NE(outputs.size(), 1, corruption);

    detail::BitpackLayout layout;
    ZL_ERR_IF_ERR(
            detail::parseBitpackLayout(
                    codec,
                    inputs[0].shape,
                    inputs[0].availableStorage,
                    layout,
                    opCtx));
    outputs[0] = {
        .shape       = layout.output,
        .storageSize = { layout.outputBytes, 0 },
        .alias       = std::nullopt,
    };
    return ZL_returnValue(1);
}

} // namespace openzl::gpu
