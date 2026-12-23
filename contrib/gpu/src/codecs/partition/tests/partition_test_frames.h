// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "openzl/codecs/zl_partition.h"
#include "openzl/cpp/codecs/Partition.hpp"

namespace openzl::gpu::test {

/// Encoded streams and codec header of one reflected partition node.
struct PartitionStreams {
    std::vector<uint8_t> buckets;
    std::vector<uint8_t> offsets;
    std::vector<std::byte> codecHeader_h;
    size_t eltWidth = 0;
};

/// Generates @p numElts deterministic unsigned integers in [@p minVal, @p
/// maxVal].
template <typename T>
std::vector<T> makePartitionValues(
        size_t numElts,
        uint64_t minVal,
        uint64_t maxVal,
        unsigned seed);

/// Compresses @p values with @p partitionNode (both outputs stored), reads the
/// partition node's encoded input streams via reflection, and extracts its wire
/// codec header from the staged chunk's transform-header stream.
template <typename T>
PartitionStreams encodePartition(
        const std::vector<T>& values,
        const nodes::Partition& partitionNode);

/// Compresses @p values as a serial-output OpenZL frame using
/// ConvertSerialToNumLE -> @p partitionNode -> (STORE, STORE) so
/// ZL_CUDA_decompress decodes it end-to-end on the GPU.
template <typename T>
std::string makePartitionSerialFrame(
        const std::vector<T>& values,
        const nodes::Partition& partitionNode,
        bool enableChecksums = true);

/// Returns a raw byte string copying @p values.
template <typename T>
std::string bytesOfValues(const std::vector<T>& values);

} // namespace openzl::gpu::test
