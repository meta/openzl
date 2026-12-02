// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

/**
 * The CUDA runtime's float_deconstruct kernels, one for each element type:
 * `FloatDeconstructKernel<BFloat16>` (`float_deconstruct.bf16.cuda`) and
 * `FloatDeconstructKernel<Float32>` (`float_deconstruct.f32.cuda`). Each kernel
 * accepts only the runs of its element type, so a wave with bf16 and f32 runs
 * decodes them in two batches.
 *
 * Each kernel needs a destination aligned for one element, which the layout
 * guarantees. Both kernels balance work across runs, take inputs at any
 * offset, such as inputs stored in a frame, and use vector loads and stores for
 * each slice whose addresses are aligned for them. The descriptors of each
 * kernel are the slices of every part, and one launch decodes them.
 */
poly::span<const DecodeKernel> floatDeconstructCudaKernels();

} // namespace openzl::gpu
