// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "contrib/gpu/testkit/multichunk_frame.h"
#include "openzl/cpp/CParam.hpp"
#include "openzl/openzl.hpp"
#include "openzl/zl_common_types.h"
#include "openzl/zl_version.h"

namespace openzl::gpu::test {

/**
 * A frame with two chunks of @p valuesPerChunk 16-bit values. Each chunk
 * splits its values into two streams that zstd compresses, so planning reads
 * the start of two stored streams in each chunk, apart from each other.
 * Without @p checksums, a small frame has a frame header shorter than the
 * bytes that core's header parser reads.
 */
inline std::string makeTwoStreamZstdFrame(
        size_t valuesPerChunk = 30000,
        bool checksums        = true)
{
    std::vector<uint16_t> values(2 * valuesPerChunk);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<uint16_t>(0x3F80 + (i * 7919) % 251);
    }
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    if (!checksums) {
        compressor.setParameter(
                CParam::ContentChecksum, ZL_TernaryParam_disable);
        compressor.setParameter(
                CParam::CompressedChecksum, ZL_TernaryParam_disable);
    }
    const GraphID zstd  = graphs::Zstd{ 3 }(compressor);
    const GraphID graph = nodes::ConvertSerialToNumLE16{}(
            compressor,
            compressor.buildStaticGraph(
                    nodes::BFloat16Deconstruct::node, { zstd, zstd }));
    return testkit::makeMultiChunkFrame(
            compressor,
            { testkit::ChunkSpec{ valuesPerChunk * sizeof(uint16_t), graph },
              testkit::ChunkSpec{ valuesPerChunk * sizeof(uint16_t), graph } },
            Input::refSerial(values.data(), values.size() * sizeof(uint16_t)));
}

} // namespace openzl::gpu::test
