// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/codecs/zl_partition.h"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/zl_errors.h"

namespace openzl::gpu {

/// Minimum OpenZL wire format version that defines the partition transform.
constexpr uint32_t kPartitionMinFormatVersion = 24;

/// Lightweight partition header summary parsed without building lookup tables.
struct PartitionHeaderMeta {
    /// Output element width in bytes (1, 2, 4, or 8).
    size_t eltWidth = 0;
    /// Number of valid partitions in [1, ZL_PARTITION_MAX_PARTITIONS].
    size_t numPartitions = 0;
    /// Built-in preset ID (0..2), or -1 for custom partition parameters.
    int preset = -1;
};

/// Parsed partition codec header metadata and tables used by device setup.
struct PartitionHeaderInfo {
    /// Output element width in bytes (1, 2, 4, or 8).
    size_t eltWidth = 0;
    /// Number of valid partitions in [1, ZL_PARTITION_MAX_PARTITIONS].
    size_t numPartitions = 0;
    /// Built-in preset ID (0..2), or -1 for custom partition parameters.
    int preset = -1;
    /// Base value for each partition in [0, numPartitions).
    std::array<uint64_t, ZL_PARTITION_MAX_PARTITIONS> bases{};
    /// Extra-bit count in [0, 64] for each partition in [0, numPartitions).
    std::array<uint8_t, ZL_PARTITION_MAX_PARTITIONS> bits{};
};

/// Runtime-neutral bound descriptor for one partition decode run.
struct PartitionCodecRun {
    const uint8_t* buckets_d = nullptr;
    const uint8_t* offsets_d = nullptr;
    void* dst_d              = nullptr;
    uint64_t numElts         = 0;
    uint64_t offsetsSize     = 0;
    uint32_t frameIndex      = 0;
    uint64_t reportRank      = 0;
    PartitionHeaderInfo header{};
};

/**
 * Parses and validates @p codecHeader_h metadata into @p out using core's
 * partition header parser without computing base or bit-width tables. Leaves
 * @p out unchanged on error.
 */
ZL_Report parsePartitionHeaderMeta(
        poly::span<const std::byte> codecHeader_h,
        PartitionHeaderMeta& out,
        ZL_OperationContext* opCtx = nullptr);

/**
 * Parses and validates @p codecHeader_h into @p out using core's partition
 * header parser, populating @c bases and @c bits for [0, numPartitions) and
 * zeroing unused tail entries. Leaves @p out unchanged on error.
 */
ZL_Report parsePartitionHeader(
        poly::span<const std::byte> codecHeader_h,
        PartitionHeaderInfo& out,
        ZL_OperationContext* opCtx = nullptr);

/**
 * Returns whether @p run is a valid partition codec run that fits checked
 * 64-bit bit-offset bounds and has consistent stream shapes and storage.
 */
bool isPartitionCodecRun(const CodecRunInfo& run);

/**
 * Builds a bound partition run descriptor from @p run.
 *
 * Accepts arbitrary byte alignments on all streams. Allows null @c buckets_d
 * and @c dst_d when @c numElts is zero, and null @c offsets_d when
 * @c offsetsSize is zero.
 *
 * @returns The descriptor, or @c std::nullopt if @p run fails
 * @c isPartitionCodecRun or has a null required address.
 */
std::optional<PartitionCodecRun> asPartitionCodecRun(const BoundCodecRun& run);

} // namespace openzl::gpu
