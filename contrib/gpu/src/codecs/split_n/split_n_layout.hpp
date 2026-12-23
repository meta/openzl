// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include "contrib/gpu/src/codecs/split_n/plan_split_n_output.hpp"
#include "openzl/common/errors_internal.h"
#include "openzl/shared/overflow.h"
#include "openzl/shared/varint.h"

namespace openzl::gpu::detail {

// Planning and binding see the same shapes and readable byte extents.
template <typename InputInfo>
ZL_Report splitNLayout(
        const CodecDecodePlanningContext& codec,
        poly::span<const InputInfo> inputs,
        CodecDecodeOutputPlan& output,
        ZL_OperationContext* opCtx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(opCtx);
    ZL_ERR_IF_NE(codec.transform.trt, trt_standard, invalidTransform);
    ZL_Type type;
    uint32_t minVersion = kTypedSplitNMinFormatVersion;
    switch (codec.transform.trid) {
        case ZL_StandardTransformID_splitn:
            type       = ZL_Type_serial;
            minVersion = kSplitNMinFormatVersion;
            break;
        case ZL_StandardTransformID_splitn_struct:
            type = ZL_Type_struct;
            break;
        case ZL_StandardTransformID_splitn_num:
            type = ZL_Type_numeric;
            break;
        default:
            ZL_ERR(invalidTransform);
    }
    ZL_ERR_IF_LT(
            codec.frameFormatVersion, minVersion, formatVersion_unsupported);

    // The core decoder checks the graph signature before calling DI_splitN.
    for (const auto& input : inputs) {
        ZL_ERR_IF_NE(input.shape.type, type, graph_invalid);
    }

    size_t width = 1;
    if (!inputs.empty()) {
        width = inputs.front().shape.eltWidth;
    } else if (!codec.codecHeader_h.empty()) {
        const auto* ptr_h =
                reinterpret_cast<const uint8_t*>(codec.codecHeader_h.data());
        const auto* const end_h = ptr_h + codec.codecHeader_h.size();
        // As on CPU, the width is present only for a zero-input run. Bytes
        // after the first varint are ignored.
        ZL_TRY_LET_CONST(
                uint64_t, encodedWidth, ZL_varintDecode(&ptr_h, end_h));
        ZL_ERR_IF_GT(encodedWidth, SIZE_MAX, integerOverflow);
        width = static_cast<size_t>(encodedWidth);
    }

    for (const auto& input : inputs) {
        ZL_ERR_IF_NE(input.shape.eltWidth, width, node_unexpected_input_type);
    }
    // Core's output creation rejects these widths. Report a bad frame rather
    // than failing the whole batch as if the GPU had run out of memory.
    ZL_ERR_IF_EQ(width, 0, corruption);
    ZL_ERR_IF(type == ZL_Type_serial && width != 1, corruption);
    ZL_ERR_IF(
            type == ZL_Type_numeric && width != 1 && width != 2 && width != 4
                    && width != 8,
            corruption);

    size_t count         = 0;
    size_t nonEmpty      = 0;
    size_t nonEmptyIndex = 0;
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto& input = inputs[i];
        const size_t n    = input.shape.numElts;
        size_t bytes;
        ZL_ERR_IF(ZL_overflowMulST(n, width, &bytes), integerOverflow);
        ZL_ERR_IF_LT(input.availableStorage.dataBytes, bytes, corruption);
        ZL_ERR_IF(ZL_overflowAddST(count, n, &count), integerOverflow);
        if (n != 0) {
            ++nonEmpty;
            nonEmptyIndex = i;
        }
    }
    size_t bytes;
    ZL_ERR_IF(ZL_overflowMulST(count, width, &bytes), integerOverflow);
    output = {
        .shape       = { type, count, width },
        .storageSize = { bytes, 0 },
        .alias       = nonEmpty == 1
                      ? std::optional<StreamInputAlias>{ { nonEmptyIndex, 0 } }
                      : std::nullopt,
    };
    return ZL_returnSuccess();
}

} // namespace openzl::gpu::detail
