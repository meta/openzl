// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/float_deconstruct/decode_float_deconstruct_binding.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/common/wire_format.h"
#include "openzl/zl_data.h"

namespace openzl::gpu {
namespace {

bool isFloatDeconstructOf(
        const CodecRunInfo& run,
        const FloatDeconstructLayoutInfo& layout)
{
    return run.transform.trt == trt_standard
            && run.transform.trid == ZL_StandardTransformID_float_deconstruct
            && run.codecHeader_h.size() == 1
            && std::to_integer<unsigned>(run.codecHeader_h.front())
            == static_cast<unsigned>(layout.type)
            && run.inputs.size() == 2 && run.outputs.size() == 1;
}

bool hasShapes(
        const InputStreamInfo& signFrac,
        const InputStreamInfo& exponent,
        const OutputStreamInfo& output,
        const FloatDeconstructLayoutInfo& layout)
{
    const size_t numElts = exponent.shape.numElts;
    return signFrac.shape.type == ZL_Type_struct
            && signFrac.shape.eltWidth == layout.signFracWidth
            && signFrac.shape.numElts == numElts
            && exponent.shape.type == ZL_Type_serial
            && exponent.shape.eltWidth == 1
            && output.shape.type == ZL_Type_numeric
            && output.shape.eltWidth == layout.eltWidth
            && output.shape.numElts == numElts;
}

bool hasStorage(
        const InputStreamInfo& signFrac,
        const InputStreamInfo& exponent,
        const OutputStreamInfo& output,
        const FloatDeconstructLayoutInfo& layout)
{
    if (layout.eltWidth == 0 || layout.signFracWidth == 0) {
        return false;
    }
    const size_t numElts = exponent.shape.numElts;
    if (numElts > SIZE_MAX / layout.eltWidth
        || numElts > SIZE_MAX / layout.signFracWidth) {
        return false;
    }
    return signFrac.availableStorage.dataBytes >= numElts * layout.signFracWidth
            && exponent.availableStorage.dataBytes >= numElts
            && output.storageSize.dataBytes >= numElts * layout.eltWidth;
}

} // namespace

bool isFloatDeconstructRun(
        const CodecRunInfo& run,
        const FloatDeconstructLayoutInfo& layout)
{
    return isFloatDeconstructOf(run, layout)
            && hasShapes(run.inputs[0], run.inputs[1], run.outputs[0], layout)
            && hasStorage(run.inputs[0], run.inputs[1], run.outputs[0], layout);
}

std::optional<FloatDeconstructStreams> floatDeconstructStreamsOf(
        const BoundCodecRun& run,
        const FloatDeconstructLayoutInfo& layout)
{
    if (!isFloatDeconstructRun(run.info, layout) || run.inputs.size() != 2
        || run.outputs.size() != 1) {
        return std::nullopt;
    }
    const BoundInputStream& signFrac = run.inputs[0];
    const BoundInputStream& exponent = run.inputs[1];
    const BoundOutputStream& output  = run.outputs[0];
    const size_t numElts             = run.info.inputs[1].shape.numElts;
    if (numElts != 0
        && (signFrac.data_d == nullptr || exponent.data_d == nullptr
            || output.data_d == nullptr)) {
        return std::nullopt;
    }
    return FloatDeconstructStreams{
        .exponent_d = static_cast<const uint8_t*>(exponent.data_d),
        .signFrac_d = static_cast<const uint8_t*>(signFrac.data_d),
        .dst_d      = output.data_d,
        .nbElts     = numElts,
    };
}

} // namespace openzl::gpu
