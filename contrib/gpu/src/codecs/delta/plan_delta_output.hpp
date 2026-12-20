// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstdint>

#include "contrib/gpu/src/common/codec_decode_planning.hpp"

namespace openzl::gpu {

// Minimum version of the standard transform, not the frame reader's minimum.
inline constexpr uint32_t kDeltaMinFormatVersion  = 3;
inline constexpr uint32_t kDeltaHeaderSeedVersion = 13;

/// Plans the numeric output of standard delta_int without reading its input.
ZL_Report planDeltaOutputs(
        const CodecDecodePlanningContext& codec,
        poly::span<const StreamPlanningInput> inputs,
        poly::span<CodecDecodeOutputPlan> outputs,
        ZL_OperationContext* opCtx);

} // namespace openzl::gpu
