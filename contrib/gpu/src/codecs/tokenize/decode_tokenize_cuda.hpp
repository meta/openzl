// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include "contrib/gpu/src/common/codec_decode_execution.hpp"

namespace openzl::gpu {

/**
 * The CUDA runtime's kernel for @c tokenize_numeric and @c tokenize_fixed.
 *
 * `tokenize.cuda` uses warps for small runs and 128-thread blocks for long
 * runs, wide 64-bit dictionaries and ordinary two-byte packet gathers.
 * Small batches can share a block-based launch. All launches use the
 * caller's stream and descriptor workspace and support unaligned streams.
 * When @p sectorStores is @c true, each launch selects the Blackwell
 * sector-store variant or the portable variant for the calling thread's
 * current CUDA device based on hardware and compiled kernel eligibility.
 * Passing @c false forces the portable path on every device. See README.md for
 * routing details.
 *
 * The general gather caches a prefix of the alphabet: at most 2 KiB of
 * complete values per warp for short runs or per block for tiled runs.
 * This caps the cache, not the alphabet. A 16-bit index can address 65,536
 * entries, but only 512 four-byte values (or 256 eight-byte values) fit in
 * the prefix. Lookups outside the prefix read the original alphabet in
 * global memory. Eligible block ranges with 16-bit indices can bypass
 * staging when the dictionary has more than 256 eight-byte entries, or
 * at least 8,192 four-byte entries.
 */
poly::span<const DecodeKernel> tokenizeCudaKernels(bool sectorStores = true);

} // namespace openzl::gpu
