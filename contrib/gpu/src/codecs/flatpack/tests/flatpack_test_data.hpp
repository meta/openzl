// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "openzl/codecs/flatpack/encode_flatpack_kernel.h"

namespace openzl::gpu::test {

struct EncodedFlatpack {
    std::vector<uint8_t> original;
    std::vector<uint8_t> alphabet;
    std::vector<uint8_t> packed;
};

inline EncodedFlatpack
encodeFlatpack(size_t count, size_t entries, uint8_t seed = 171)
{
    if (entries > count || entries > 256 || (entries == 0) != (count == 0)) {
        throw std::invalid_argument("Invalid Flatpack test alphabet size");
    }
    EncodedFlatpack run;
    run.original.resize(count);
    run.alphabet.resize(256);
    run.packed.resize(ZS_flatpackEncodeBound(count));
    for (size_t i = 0; i < count; ++i) {
        // Every symbol is present; their appearance order is not sorted.
        run.original[i] =
                static_cast<uint8_t>(seed + 57 * ((i + i / entries) % entries));
    }
    const auto size = ZS_flatpackEncode(
            run.alphabet.data(),
            run.alphabet.size(),
            run.packed.data(),
            run.packed.size(),
            run.original.data(),
            run.original.size());
    if (ZS_FlatPack_isError(size)
        || ZS_FlatPack_alphabetSize(size) != entries) {
        throw std::runtime_error("Unexpected CPU Flatpack encoding");
    }
    run.alphabet.resize(ZS_FlatPack_alphabetSize(size));
    run.packed.resize(ZS_FlatPack_packedSize(size, count));
    return run;
}

} // namespace openzl::gpu::test
