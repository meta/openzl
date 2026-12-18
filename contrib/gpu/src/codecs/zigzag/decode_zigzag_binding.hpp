// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <optional>

#include "contrib/gpu/src/codecs/zigzag/zigzag.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"

namespace openzl::gpu {

/**
 * Whether @p run is a zigzag run for @p eltWidth-byte numeric elements with
 * consistent shapes, format version, and enough storage for its element count.
 */
bool isZigzagCodecRun(const CodecRunInfo& run, size_t eltWidth) noexcept;

/**
 * Builds the element range of @p run for a zigzag kernel of @p eltWidth-byte
 * elements.
 *
 * @returns The range, or no value if @p run fails @c isZigzagCodecRun or has
 * elements with a null device address. Both input and output addresses may
 * start at any byte offset.
 */
std::optional<ZigzagElementRange> asZigzagCodecRun(
        const BoundCodecRun& run,
        size_t eltWidth) noexcept;

} // namespace openzl::gpu
