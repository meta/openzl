// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <optional>

#include "contrib/gpu/src/codecs/divide_by/divide_by.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"

namespace openzl::gpu {

/**
 * Whether @p run is a valid divide_by run (width 1, 2, 4, or 8 bytes) with
 * consistent shapes, a valid varint divisor, and enough storage for its
 * element count.
 */
bool isDivideByCodecRun(const CodecRunInfo& run);

/**
 * Describes the bound arrays and multiplier parameters of @p run for a
 * divide_by decode kernel.
 *
 * @returns The descriptor, or no value if @p run fails @c isDivideByCodecRun,
 * has mismatched bound stream counts, or has elements with a null address.
 */
std::optional<DivideByElementRange> asDivideByCodecRun(
        const BoundCodecRun& run);

} // namespace openzl::gpu
