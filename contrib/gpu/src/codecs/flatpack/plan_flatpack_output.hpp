// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstddef>
#include <cstdint>

#include "contrib/gpu/src/common/codec_decode_planning.hpp"

namespace openzl::gpu {

inline constexpr uint32_t kFlatpackMinFormatVersion  = 3;
inline constexpr size_t kFlatpackPlanningSuffixBytes = 1;

// A staged suffix is required only when the size and bit width admit more
// than one count. In that case a regenerated packed input needs CPU fallback.
CodecDecodePlanningFn planFlatpackOutputs;

} // namespace openzl::gpu
