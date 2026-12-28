// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split.cuh"

namespace openzl::gpu::detail {

/// Decodes aligned width-8 runs with 32-byte output stores for full 128-record
/// slices and scalar 8-byte stores for sub-slice runs and partial tails. The
/// launch plan checks device support, 16-byte plane alignment, and 32-byte
/// output alignment.
void launchWideTransposeSplit8(
        const TransposeSplitLaunch& launch,
        TransposeSplitDescriptors descriptors,
        cudaStream_t stream);

/// Whether this translation unit's compile-time build configuration prefers
/// wide stores for `(major, minor)` (CUDA 12.9+ and `__CUDA_ARCH_LIST__`).
/// Makes no CUDA calls and does not inspect which image the driver loads.
bool transposeSplitWideBuiltFor(int major, int minor) noexcept;

} // namespace openzl::gpu::detail
