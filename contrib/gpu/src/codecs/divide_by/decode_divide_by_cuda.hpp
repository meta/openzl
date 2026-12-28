// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/cuda_target.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

/**
 * Returns the CUDA runtime's `divide_by` decode kernels.
 *
 * `divide_by.cuda` decodes 1-, 2-, 4-, and 8-byte unsigned numeric streams at
 * any input or output byte offset. It checks quotient overflow against core's
 * unsigned multiplication limit and reports `ZL_ErrorCode_corruption` via the
 * call's ranked failure outputs (translating core's `node_invalid_input` so
 * `isBrokenFrameCode` classifies corrupt frames as broken rather than CPU
 * fallback).
 */
poly::span<const DecodeKernel> divideByCudaKernels(
        const CudaTarget& target = {});

} // namespace openzl::gpu
