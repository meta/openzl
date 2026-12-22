// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "openzl/zl_common_types.h"
#include "openzl/zl_version.h"

namespace openzl::gpu::test {

/// The reflected numeric input and header of one bitunpack decode run.
struct BitunpackEncodedRun {
    std::vector<std::byte> numericBytes;
    std::vector<std::byte> codecHeader;
    size_t numElts  = 0;
    size_t eltWidth = 0;
};

/**
 * Generates deterministic serial bytes of exact length
 * `(nbElts * nbBits + 7) / 8` suitable for `nodes::Bitunpack{nbBits}`.
 *
 * When `(numBytes * 8) % nbBits != 0` (the encoder-visible remainder in
 * `EI_bitunpack`), @p nonZeroTailBits controls whether the top remainder bits
 * of the final byte are non-zero (producing a 2-byte codec header) or zero
 * (producing a 1-byte codec header).
 */
std::string makeBitunpackInputBytes(
        size_t nbElts,
        int nbBits,
        unsigned seed,
        bool nonZeroTailBits);

/**
 * Compresses @p serialBytes with real `nodes::Bitunpack{nbBits} -> Store` and
 * verifies that wire transform 34 landed in the frame.
 */
std::string mintBitunpackFrame(
        const std::string& serialBytes,
        int nbBits,
        int formatVersion                  = ZL_MAX_FORMAT_VERSION,
        ZL_TernaryParam compressedChecksum = ZL_TernaryParam_enable,
        ZL_TernaryParam contentChecksum    = ZL_TernaryParam_enable);

/**
 * Compresses @p serialBytes into a multi-chunk frame where each chunk uses
 * `nodes::Bitunpack{chunkNbBits[i]} -> Store`. The sum of @p chunkByteSizes
 * must equal `serialBytes.size()`.
 */
std::string mintBitunpackMultiChunkFrame(
        const std::string& serialBytes,
        const std::vector<size_t>& chunkByteSizes,
        const std::vector<int>& chunkNbBits);

/**
 * Reflects a real OpenZL bitunpack frame and returns the numeric stream bytes
 * and codec header that the decoder consumes.
 */
BitunpackEncodedRun extractBitunpackRun(const std::string& frame);

} // namespace openzl::gpu::test
