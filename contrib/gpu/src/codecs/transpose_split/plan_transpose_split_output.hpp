// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include "contrib/gpu/src/common/codec_decode_planning.hpp"

namespace openzl::gpu {

inline constexpr uint32_t kTransposeSplitMinFormatVersion = 11;

bool isTransposeSplitTransform(PublicTransformInfo transform);

// The wire width is the number of variable outputs of the CPU encoder.
bool validTransposeSplitWidth(uint32_t frameFormatVersion, size_t width);

bool validTransposeSplitPlane(
        const StreamShape& shape,
        StreamStorageSize storage,
        size_t numElts);

/// Plans the struct reconstructed from serial byte planes in wire order.
ZL_Report planTransposeSplitOutputs(
        const CodecDecodePlanningContext& codec,
        poly::span<const StreamPlanningInput> inputs,
        poly::span<CodecDecodeOutputPlan> outputs,
        ZL_OperationContext* opCtx);

} // namespace openzl::gpu
