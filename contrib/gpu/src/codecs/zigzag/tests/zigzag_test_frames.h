// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace openzl::gpu::test {

/**
 * Generates @p numElts signed values of @p eltWidth bytes (1, 2, 4, or 8) in
 * native-endian bytes matching @c Input::refNumeric (assumes a little-endian
 * host for serial-to-LE fixtures). Includes boundary values (0, 1, -1, 2, -2,
 * signed min, signed min + 1, signed max - 1, signed max) at the start when
 * @p numElts permits, followed by deterministic values derived from @p seed.
 */
std::vector<std::byte>
makeZigzagValues(size_t eltWidth, size_t numElts, unsigned seed);

/**
 * Compresses @p rawValues (@p eltWidth bytes per element) with the real OpenZL
 * zigzag encoder and reflects out the single encoded numeric stream (the
 * decoder's input).
 *
 * Records a test failure and returns an empty vector on error.
 */
std::vector<std::byte> encodeZigzagStream(
        const std::vector<std::byte>& rawValues,
        size_t eltWidth);

/**
 * Builds a real OpenZL serial-output frame that converts @p rawValues to
 * little-endian @p eltWidth-byte numeric elements, encodes them with zigzag,
 * and stores the result. Optional @p commentLength adds a frame header comment
 * to shift the stored stream's byte offset inside the frame.
 */
std::string makeZigzagSerialFrame(
        const std::vector<std::byte>& rawValues,
        size_t eltWidth,
        size_t commentLength = 0);

} // namespace openzl::gpu::test
