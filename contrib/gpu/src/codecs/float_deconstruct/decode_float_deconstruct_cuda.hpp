// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

/**
 * Returns the CUDA runtime's `float_deconstruct` kernels.
 *
 * `float_deconstruct.bf16.cuda` splits each run into fixed-size element slices
 * to balance work across GPU thread blocks. Each descriptor represents one
 * slice, and one launch runs `bf16DeconDecode` over all slices in the batch.
 * Destinations must be 2-byte aligned (guaranteed by layout); inputs may start
 * at any byte offset. Slices use vectorized loads and stores when addresses
 * permit.
 */
poly::span<const DecodeKernel> floatDeconstructCudaKernels();

} // namespace openzl::gpu
