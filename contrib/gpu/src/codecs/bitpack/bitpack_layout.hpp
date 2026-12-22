// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstddef>
#include <cstdint>

#include "contrib/gpu/src/common/codec_decode_planning.hpp"

namespace openzl::gpu::detail {

struct BitpackLayout {
    StreamShape output;
    size_t outputBytes;
    uint32_t nbBits;
};

/// Validates the wire metadata identically during planning and binding.
ZL_Report parseBitpackLayout(
        const CodecDecodePlanningContext& codec,
        const StreamShape& input,
        StreamStorageSize availableStorage,
        BitpackLayout& layout,
        ZL_OperationContext* opCtx);

} // namespace openzl::gpu::detail
