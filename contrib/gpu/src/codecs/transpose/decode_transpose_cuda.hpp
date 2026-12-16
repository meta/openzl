// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

/// The CUDA kernels of transpose_split, in order of preference.
poly::span<const DecodeKernel> transposeSplitCudaKernels();

} // namespace openzl::gpu
