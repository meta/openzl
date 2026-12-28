// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/cuda_target.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

/**
 * Returns the CUDA runtime's `bitunpack` decode kernels.
 *
 * `bitunpack.cuda` splits each run into output-byte slices, handles all valid
 * numeric widths (1, 2, 4, 8 bytes) and bit widths (`0..8 * eltWidth`), and
 * accepts inputs and outputs at any byte offset.
 */
poly::span<const DecodeKernel> bitunpackCudaKernels(
        const CudaTarget& target = {});

} // namespace openzl::gpu
