// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

/**
 * Returns the CUDA runtime's `bitpack_int` decode kernels.
 *
 * `bitpack_int.cuda` splits runs into element slices, supports 1-, 2-, 4-, and
 * 8-byte numeric outputs across bit counts 1..8*eltWidth, and accepts inputs
 * and outputs at any byte offset.
 */
poly::span<const DecodeKernel> bitpackIntCudaKernels();

/**
 * Returns the CUDA runtime's `bitpack_serial` decode kernels.
 *
 * `bitpack_serial.cuda` shares the bitpack slice kernel for 1-byte serial
 * outputs across bit counts 1..8 and accepts inputs and outputs at any byte
 * offset.
 */
poly::span<const DecodeKernel> bitpackSerialCudaKernels();

} // namespace openzl::gpu
