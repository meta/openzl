// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "contrib/gpu/src/codecs/zstd/zstd_frame.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

/**
 * The CUDA zstd kernel, `zstd.cuda`. It accepts every run that `asZstdFrame`
 * describes, decodes it with `decodeZstdFramesDeviceCuda`, and copies the
 * matches of the block pipeline as @p resolution says.
 */
poly::span<const DecodeKernel> zstdCudaKernels(
        ZstdMatchResolution resolution = ZstdMatchResolution::pointerJump);

} // namespace openzl::gpu
