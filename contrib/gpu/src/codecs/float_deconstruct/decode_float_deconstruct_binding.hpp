// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/codecs/float_deconstruct/common_float_deconstruct_binding.h"

namespace openzl::gpu {

/** Stream widths of one float_deconstruct element type. */
struct FloatDeconstructLayoutInfo {
    FLTDECON_ElementType_e type;
    /// Bytes of one element's sign and fraction in the signFrac stream.
    size_t signFracWidth;
    /// Bytes of one decoded element.
    size_t eltWidth;
};

constexpr FloatDeconstructLayoutInfo kBf16LayoutInfo{
    .type          = FLTDECON_ElementType_bfloat16,
    .signFracWidth = 1,
    .eltWidth      = sizeof(uint16_t),
};

constexpr FloatDeconstructLayoutInfo kF32LayoutInfo{
    .type          = FLTDECON_ElementType_float32,
    .signFracWidth = 3,
    .eltWidth      = sizeof(uint32_t),
};

constexpr FloatDeconstructLayoutInfo kF16LayoutInfo{
    .type          = FLTDECON_ElementType_float16,
    .signFracWidth = 2,
    .eltWidth      = sizeof(uint16_t),
};

/** Device streams of one bound float_deconstruct run. */
struct FloatDeconstructStreams {
    const uint8_t* exponent_d;
    const uint8_t* signFrac_d;
    void* dst_d;
    size_t nbElts;
};

/**
 * Whether @p run is a float_deconstruct run of @p layout's element type, with
 * consistent shapes and enough storage for its element count.
 */
bool isFloatDeconstructRun(
        const CodecRunInfo& run,
        const FloatDeconstructLayoutInfo& layout);

/**
 * Returns the device streams of @p run, or no value if @p run fails
 * @c isFloatDeconstructRun or has non-zero elements and a null address.
 */
std::optional<FloatDeconstructStreams> floatDeconstructStreamsOf(
        const BoundCodecRun& run,
        const FloatDeconstructLayoutInfo& layout);

} // namespace openzl::gpu
