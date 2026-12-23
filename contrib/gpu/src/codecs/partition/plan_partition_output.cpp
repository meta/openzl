// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/partition/plan_partition_output.hpp"

#include <cstddef>
#include <optional>

#include "contrib/gpu/src/codecs/partition/decode_partition_binding.hpp"
#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "openzl/common/errors_internal.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/shared/overflow.h"
#include "openzl/zl_data.h"

namespace openzl::gpu {

ZL_Report planPartitionOutputs(
        const CodecDecodePlanningContext& codec,
        poly::span<const StreamPlanningInput> inputs,
        poly::span<CodecDecodeOutputPlan> outputs,
        ZL_OperationContext* opCtx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(opCtx);

    // The registry dispatches this planner only for the partition transform.
    ZL_ERR_IF_NE(codec.transform.trt, trt_standard, logicError);
    ZL_ERR_IF_NE(
            codec.transform.trid, ZL_StandardTransformID_partition, logicError);
    ZL_ERR_IF_NE(inputs.size(), 2, corruption);
    ZL_ERR_IF_NE(outputs.size(), 1, corruption);

    const StreamPlanningInput& buckets = inputs[0];
    const StreamPlanningInput& offsets = inputs[1];

    // Validate decoder input stream types, widths, and backing capacities.
    ZL_ERR_IF_NE(buckets.shape.type, ZL_Type_numeric, corruption);
    ZL_ERR_IF_NE(buckets.shape.eltWidth, 1, corruption);
    ZL_ERR_IF_LT(
            buckets.availableStorage.dataBytes,
            buckets.shape.numElts,
            corruption);

    ZL_ERR_IF_NE(offsets.shape.type, ZL_Type_serial, corruption);
    ZL_ERR_IF_NE(offsets.shape.eltWidth, 1, corruption);
    ZL_ERR_IF_LT(
            offsets.availableStorage.dataBytes,
            offsets.shape.numElts,
            corruption);

    // Parse and validate the codec header through the shared metadata parser so
    // planning and binding accept the exact same header set.
    PartitionHeaderMeta header{};
    ZL_ERR_IF_ERR(parsePartitionHeaderMeta(codec.codecHeader_h, header, opCtx));

    size_t dataByteCapacity = 0;
    ZL_ERR_IF(
            ZL_overflowMulST(
                    buckets.shape.numElts, header.eltWidth, &dataByteCapacity),
            integerOverflow);

    const CodecDecodeOutputPlan output{
        .shape = {
                .type     = ZL_Type_numeric,
                .numElts  = buckets.shape.numElts,
                .eltWidth = header.eltWidth,
        },
        .storageSize = {
                .dataBytes          = dataByteCapacity,
                .stringLengthsBytes = 0,
        },
        .alias = std::nullopt,
    };
    outputs[0] = output;
    return ZL_returnValue(1);
}

} // namespace openzl::gpu
