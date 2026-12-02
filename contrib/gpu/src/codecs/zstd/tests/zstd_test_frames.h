// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace openzl::gpu::test {

/// @returns @p size bytes with low entropy, the same for each @p seed.
std::string makeCompressibleBytes(size_t size, unsigned seed);

/// @returns A frame in which zstd at @p level compresses all of @p values.
std::string makeZstdFrame(const std::string& values, int level = 3);

/**
 * Compresses @p values with zstd through the real encoder, and reads the
 * encoded stream back with the reflection API: the zstd decoder's input,
 * starting with the element-width varint.
 *
 * Records a test failure and returns an empty stream if that fails.
 */
std::vector<uint8_t> encodeZstdStream(const std::string& values, int level = 3);

} // namespace openzl::gpu::test
