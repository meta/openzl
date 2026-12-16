// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

/// The CUDA kernels of delta_int, one for each element width that core
/// decodes.
poly::span<const DecodeKernel> deltaIntCudaKernels();

} // namespace openzl::gpu
