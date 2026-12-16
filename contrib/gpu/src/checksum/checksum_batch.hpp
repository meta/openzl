// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <vector>

#include "contrib/gpu/src/checksum/checksum_check.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/zl_errors.h"

namespace openzl::gpu {

/**
 * Checks planned as one batch of a checksum kernel, as the decode engine plans
 * the shards of one wave. The kernel tests and the benchmark use it to run a
 * checksum kernel without a decode.
 */
struct ChecksumBatch {
    BatchChoices choices;
    /// The descriptors of all shards, in shard order.
    std::vector<std::byte> descriptors_h;
    /// The device scratch that the launch needs, at @c choices.alignment.
    size_t scratchBytes = 0;
};

/**
 * Plans @p checks for @p kernel in @p numShards shards of about equal size,
 * and writes their descriptors into @p batch, as the engine does for the
 * shards of one batch. Each check reports the code of @p kernel: this
 * function ignores @c ChecksumDescriptor::code of @p checks.
 *
 * @returns Success, or the error of a hook of @p kernel.
 */
ZL_Report planChecksumBatch(
        const DecodeKernel& kernel,
        poly::span<const ChecksumDescriptor> checks,
        size_t numShards,
        ChecksumBatch& batch);

} // namespace openzl::gpu
