// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/zl_errors.h"

namespace openzl::gpu {

/**
 * @returns The kernels of @p transform in @p table, in order of preference, or
 * none if @p transform is not a standard transform.
 */
poly::span<const DecodeKernel> kernelsFor(
        const DecodeKernelTable& table,
        PublicTransformInfo transform);

/**
 * @returns The first kernel in @p candidates that accepts @p run, or nullptr if
 * there is none.
 */
const DecodeKernel* selectDecodeKernel(
        poly::span<const DecodeKernel> candidates,
        const CodecRunInfo& run);

/**
 * Selects a kernel from @p table for each run and groups runs with the same
 * kernel into a shard.
 *
 * Shards follow the order in which their kernels first appear, and runs within
 * each shard keep their input order. Runs must be independent (for example,
 * from a single wave).
 *
 * @param shards Receives the shards on success; unchanged on error.
 * @returns Success, or @c temporaryLibraryLimitation if no kernel accepts a
 * run.
 * @throws std::bad_alloc on host allocation failure.
 */
ZL_Report chooseDecodeShards(
        const DecodeKernelTable& table,
        poly::span<const CodecRunInfo> runs,
        std::vector<DecodeShard>& shards);

/// Selects a kernel from @p table's decode table for each run and groups runs
/// with the same kernel into a shard.
ZL_Report chooseDecodeShards(
        const DeviceKernelTable& table,
        poly::span<const CodecRunInfo> runs,
        std::vector<DecodeShard>& shards);

/**
 * Enqueues a batch decode with @p kernel's @c DecodeKernel::launch on
 * @p stream. Empty @p descriptors_h is a no-op.
 *
 * Converts a kernel's @c temporaryLibraryLimitation into
 * @c transform_executionFailure because earlier batches may already be
 * running, preventing CPU fallback.
 */
ZL_Report launchBatchWith(
        const DecodeKernel& kernel,
        const BatchChoices& choices,
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        size_t scratchBytes,
        FailureOutputs failure,
        void* stream);

} // namespace openzl::gpu
