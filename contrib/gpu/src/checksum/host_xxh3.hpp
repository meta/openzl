// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

namespace openzl::gpu {

/// `XXH3_64bits` of the @p size bytes at @p src, from the xxhash copy that
/// core links. CUDA sources call this function and do not include
/// `openzl/shared/xxhash.h`, because nvcc cannot compile the SIMD intrinsics
/// that the header includes on some hosts, such as NEON on aarch64.
uint64_t hostXxh3(const void* src, size_t size);

} // namespace openzl::gpu
