// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/cuda_target.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

/**
 * Returns the CUDA runtime's zigzag decode kernels for 1-, 2-, 4-, and 8-byte
 * numeric streams (`zigzag.u8.cuda`, `zigzag.u16.cuda`, `zigzag.u32.cuda`, and
 * `zigzag.u64.cuda`).
 *
 * Each kernel accepts runs of one element width, dispatches whole-run warps or
 * batch-sized warp tiles depending on the batch shape, and handles arbitrary
 * byte offsets on both inputs and outputs.
 */
poly::span<const DecodeKernel> zigzagCudaKernels(const CudaTarget& target = {});

} // namespace openzl::gpu
