// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/checksum/host_xxh3.hpp"

#include "openzl/shared/xxhash.h"

namespace openzl::gpu {

uint64_t hostXxh3(const void* src, size_t size)
{
    return XXH3_64bits(src, size);
}

} // namespace openzl::gpu
