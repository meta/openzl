// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/cuda_target.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

/**
 * The CUDA runtime's kernel for @c tokenize_numeric and @c tokenize_fixed.
 *
 * `tokenize.cuda` uses warps for small runs and 128-thread blocks for long
 * runs, wide 64-bit dictionaries and ordinary two-byte packet gathers.
 * Small batches can share a block-based launch. All launches use the
 * caller's stream and descriptor workspace and support unaligned streams.
 * See README.md for routing details.
 *
 * The general gather caches a prefix of the alphabet: at most 2 KiB of
 * complete values per warp for short runs or per block for tiled runs.
 * This caps the cache, not the alphabet. A 16-bit index can address 65,536
 * entries, but only 512 four-byte values (or 256 eight-byte values) fit in
 * the prefix. Lookups outside the prefix read the original alphabet in
 * global memory. Eligible block ranges with 16-bit indices can bypass
 * staging when the dictionary has more than 256 eight-byte entries, or
 * at least 8,192 four-byte entries.
 *
 * The @c CudaTarget overload prefers sector stores when @p target reports
 * SM 100+, CUDA runtime 13+, and the tokenize CUDA translation unit compiled
 * with NVCC 13+ and a qualifying SM 100+ virtual architecture (`<=` target SM)
 * in @c __CUDA_ARCH_LIST__. Selection does not inspect which cubin or PTX image
 * the CUDA driver loads; if an older PTX image executes, the sector-store
 * instantiation runs its portable device fallback. The default target selects
 * the portable path.
 */
poly::span<const DecodeKernel> tokenizeCudaKernels(
        const CudaTarget& target = {});

/// Distinct static kernel record for @c ZL_StandardTransformID_tokenize_fixed.
poly::span<const DecodeKernel> tokenizeFixedCudaKernels(
        const CudaTarget& target = {});

/// Distinct static kernel record for @c
/// ZL_StandardTransformID_tokenize_numeric.
poly::span<const DecodeKernel> tokenizeNumericCudaKernels(
        const CudaTarget& target = {});

/// CUDA callbacks for an explicit sector-store choice.
poly::span<const DecodeKernel> tokenizeCudaKernels(bool sectorStores);

} // namespace openzl::gpu
