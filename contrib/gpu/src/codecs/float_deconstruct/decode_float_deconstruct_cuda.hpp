// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/cuda_target.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

/**
 * Returns the CUDA runtime's standalone `float_deconstruct` kernels, one for
 * each element type: `float_deconstruct.bf16.cuda`,
 * `float_deconstruct.f32.cuda`, and `float_deconstruct.f16.cuda`. Each kernel
 * accepts only runs of its element type, so dispatch places mixed runs of one
 * wave into separate batches.
 *
 * Each kernel requires a destination aligned for one element, which layout
 * guarantees, and accepts stored inputs at any byte offset. One descriptor
 * describes each run and one launch decodes the merged batch.
 */
poly::span<const DecodeKernel> floatDeconstructCudaKernels(
        const CudaTarget& target = {});

} // namespace openzl::gpu
