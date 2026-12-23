// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

/**
 * Returns the CUDA runtime's standalone `partition` decode kernels.
 *
 * `partition.cuda` decodes 1-, 2-, 4-, and 8-byte unsigned numeric outputs for
 * all built-in presets and custom partition headers (power-of-2 and general
 * varint). All input and output streams may start at arbitrary byte offsets.
 * Out-of-range bucket IDs report `ZL_ErrorCode_corruption`; truncated offset
 * bitstreams report `ZL_ErrorCode_srcSize_tooSmall` through `FailureOutputs`
 * with each run's `reportRank`.
 */
poly::span<const DecodeKernel> partitionCudaKernels();

} // namespace openzl::gpu
