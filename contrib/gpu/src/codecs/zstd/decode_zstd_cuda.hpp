// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

/**
 * The CUDA runtime's zstd decoders, in preference order.
 *
 * - `zstd.cuda` is this library's own decoder (`decodeZstdFramesCuda`). It
 *   accepts every run that `asZstdFrame` describes.
 */
poly::span<const DecodeKernel> zstdCudaKernels();

} // namespace openzl::gpu
