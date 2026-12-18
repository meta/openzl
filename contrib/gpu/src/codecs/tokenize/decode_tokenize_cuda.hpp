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
 * `tokenize.cuda` routes short runs to a warp each and splits long runs into
 * tiles for 128-thread blocks. Both launches use the caller's stream and
 * descriptor workspace, and both support unaligned stream addresses.
 * The CUDA device selects @p sectorStores at creation.
 *
 * The general gather caches a prefix of the alphabet: at most 2 KiB of
 * complete values per warp for short runs or per block for tiled runs.
 * This caps the cache, not the alphabet. A 16-bit index can address 65,536
 * entries, but only 512 four-byte values (or 256 eight-byte values) fit in
 * the prefix. Lookups outside the prefix read the original alphabet in
 * global memory. Eligible tiled runs with 16-bit indices and a dictionary
 * of at least 32 KiB (8,192 four-byte or 4,096 eight-byte values) bypass the
 * prefix and gather directly.
 */
poly::span<const DecodeKernel> tokenizeCudaKernels(bool sectorStores);

} // namespace openzl::gpu
