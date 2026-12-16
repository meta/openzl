// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

namespace openzl::gpu {

/**
 * The descriptor of one check in a batch of the decode engine, the same on
 * every device. A check is a run of the engine with two inputs and no output:
 * input 0 holds the @c size bytes to hash, and input 1 the 4 bytes of the
 * stored checksum. Both ranges are in device memory and can have any
 * alignment.
 *
 * The stored checksum is the low 32 bits of `XXH3_64bits` (seed 0, default
 * secret) of the bytes, in little-endian order, as core writes it. A check that
 * finds another value reports @c code for frame @c frameIndex at rank
 * @c reportRank, as a kernel reports bad data (see @c reportDecodeFailure).
 */
struct ChecksumDescriptor {
    const std::byte* data_d     = nullptr;
    uint64_t size               = 0;
    const std::byte* expected_d = nullptr;
    uint32_t frameIndex         = 0;
    uint32_t code               = 0;
    uint64_t reportRank         = 0;
};

} // namespace openzl::gpu
