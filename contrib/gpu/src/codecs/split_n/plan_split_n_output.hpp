// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#pragma once

#include <cstdint>

#include "contrib/gpu/src/common/codec_decode_planning.hpp"

namespace openzl::gpu {

// Decoder registry gates, which can predate the corresponding encoder gates.
inline constexpr uint32_t kSplitNMinFormatVersion      = 9;
inline constexpr uint32_t kTypedSplitNMinFormatVersion = 14;

ZL_Report planSplitNOutputs(
        const CodecDecodePlanningContext& codec,
        poly::span<const StreamPlanningInput> inputs,
        poly::span<CodecDecodeOutputPlan> outputs,
        ZL_OperationContext* opCtx);

} // namespace openzl::gpu
