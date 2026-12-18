// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/zigzag/decode_zigzag_binding.hpp"

#include <cstddef>
#include <optional>

#include "contrib/gpu/src/codecs/zigzag/zigzag.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/common/wire_format.h"
#include "openzl/shared/overflow.h"
#include "openzl/zl_data.h"

namespace openzl::gpu {
namespace {

bool isZigzagTransform(const CodecRunInfo& run) noexcept
{
    return run.transform.trt == trt_standard
            && run.transform.trid == ZL_StandardTransformID_zigzag
            && run.frameFormatVersion >= kZigzagMinFormatVersion
            && run.inputs.size() == 1 && run.outputs.size() == 1;
}

bool hasZigzagShapesAndStorage(
        const InputStreamInfo& input,
        const OutputStreamInfo& output,
        size_t eltWidth) noexcept
{
    if (input.shape.type != ZL_Type_numeric || input.shape.eltWidth != eltWidth
        || output.shape.type != ZL_Type_numeric
        || output.shape.eltWidth != eltWidth
        || output.shape.numElts != input.shape.numElts) {
        return false;
    }
    size_t dataBytes = 0;
    if (ZL_overflowMulST(input.shape.numElts, eltWidth, &dataBytes)) {
        return false;
    }
    return input.availableStorage.dataBytes >= dataBytes
            && output.storageSize.dataBytes >= dataBytes;
}

} // namespace

bool isZigzagCodecRun(const CodecRunInfo& run, size_t eltWidth) noexcept
{
    return isZigzagWidth(eltWidth) && isZigzagTransform(run)
            && hasZigzagShapesAndStorage(
                    run.inputs[0], run.outputs[0], eltWidth);
}

std::optional<ZigzagElementRange> asZigzagCodecRun(
        const BoundCodecRun& run,
        size_t eltWidth) noexcept
{
    if (!isZigzagCodecRun(run.info, eltWidth) || run.inputs.size() != 1
        || run.outputs.size() != 1) {
        return std::nullopt;
    }
    const BoundInputStream& input   = run.inputs[0];
    const BoundOutputStream& output = run.outputs[0];
    const size_t numElts            = run.info.inputs[0].shape.numElts;
    if (numElts != 0 && (input.data_d == nullptr || output.data_d == nullptr)) {
        return std::nullopt;
    }
    return ZigzagElementRange{
        .src_d  = static_cast<const std::byte*>(input.data_d),
        .dst_d  = static_cast<std::byte*>(output.data_d),
        .nbElts = numElts,
    };
}

} // namespace openzl::gpu
