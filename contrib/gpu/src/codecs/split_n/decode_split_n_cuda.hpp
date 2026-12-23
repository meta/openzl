// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#pragma once

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

poly::span<const DecodeKernel> splitNCudaKernels();

} // namespace openzl::gpu
