// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

/// The CUDA kernels of tokenize_numeric, in order of preference.
poly::span<const DecodeKernel> tokenizeNumericCudaKernels();

/// The CUDA kernels of tokenize_fixed, in order of preference.
poly::span<const DecodeKernel> tokenizeFixedCudaKernels();

} // namespace openzl::gpu
