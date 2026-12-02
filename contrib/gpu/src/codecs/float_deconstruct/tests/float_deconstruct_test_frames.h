// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace openzl::gpu::test {

/// The one-byte bf16 float_deconstruct codec header.
extern const std::byte kBf16Header[1];

/// The one-byte f32 float_deconstruct codec header.
extern const std::byte kF32Header[1];

/// @returns @p numElts random bf16 bit patterns, the same for each @p seed.
std::vector<uint16_t> makeBf16Values(size_t numElts, unsigned seed);

/// @returns @p numElts random f32 bit patterns, the same for each @p seed.
std::vector<uint32_t> makeF32Values(size_t numElts, unsigned seed);

/// The encoded streams of a float_deconstruct node: the decoder's inputs.
struct FloatDeconStreams {
    std::vector<uint8_t> signFrac;
    std::vector<uint8_t> exponent;
};

/**
 * Compresses @p values with bf16 float_deconstruct through the real encoder,
 * and reads its encoded streams back with the reflection API.
 *
 * Records a test failure and returns empty streams if that fails.
 */
FloatDeconStreams encodeBf16(const std::vector<uint16_t>& values);

/// Like @c encodeBf16, for f32 values.
FloatDeconStreams encodeF32(const std::vector<uint32_t>& values);

} // namespace openzl::gpu::test
