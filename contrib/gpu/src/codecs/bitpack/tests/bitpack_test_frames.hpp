// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "openzl/cpp/CCtx.hpp"
#include "openzl/cpp/Compressor.hpp"
#include "openzl/cpp/DCtx.hpp"
#include "openzl/zl_version.h"

namespace openzl::gpu::test {

struct BitpackCpuFixture {
    PublicTransformInfo transform;
    uint32_t formatVersion;
    StreamShape output;
    unsigned nbBits;
    std::vector<std::byte> header;
    std::vector<uint8_t> packed;
    std::vector<uint8_t> decoded;

    CodecDecodePlanningContext context() const
    {
        return { transform, formatVersion, header };
    }
};

/// Encodes independent runs with the standard CPU bitpack-to-store graphs.
class BitpackFixtureEncoder {
   public:
    BitpackFixtureEncoder();

    /// maxBits=0 generates all-zero data (one bit per value on the wire).
    BitpackCpuFixture encode(
            bool serial,
            size_t width,
            size_t count,
            unsigned maxBits,
            uint64_t seed,
            int formatVersion = ZL_MAX_FORMAT_VERSION);

   private:
    Compressor compressor_;
    CCtx cctx_;
    DCtx parser_;
    DCtx decoder_;
};

std::vector<BitpackCpuFixture> makeBitpackCpuFixtures();

struct BitpackBenchChunk {
    size_t encodedBytes;
    size_t numElts;
};

/// Deterministic mixed payload sizes, maximizing the total up to the
/// requested budget. Every chunk is achievable on the CPU encoder's wire.
std::vector<BitpackBenchChunk> bitpackBenchChunks(
        size_t inputBytes,
        size_t minChunk,
        size_t maxChunk,
        unsigned bits);

} // namespace openzl::gpu::test
