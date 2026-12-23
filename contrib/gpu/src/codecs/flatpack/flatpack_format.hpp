// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include "contrib/gpu/src/common/codec_decode_planning.hpp"

namespace openzl::gpu::detail {

inline bool isFlatpackTransform(PublicTransformInfo transform)
{
    return transform.trt == trt_standard
            && transform.trid == ZL_StandardTransformID_flatpack;
}

inline bool hasFlatpackSerialStorage(
        const StreamShape& shape,
        const StreamStorageSize& storage)
{
    return shape.type == ZL_Type_serial && shape.eltWidth == 1
            && shape.numElts <= storage.dataBytes
            && storage.stringLengthsBytes == 0;
}

} // namespace openzl::gpu::detail
