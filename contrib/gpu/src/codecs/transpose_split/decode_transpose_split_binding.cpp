// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_binding.hpp"

#include "contrib/gpu/src/codecs/transpose_split/plan_transpose_split_output.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/shared/overflow.h"
#include "openzl/zl_data.h"

namespace openzl::gpu {

bool isTransposeSplitRun(const CodecRunInfo& run)
{
    const size_t width = run.inputs.size();
    if (!isTransposeSplitTransform(run.transform)
        || run.frameFormatVersion < kTransposeSplitMinFormatVersion
        || run.outputs.size() != 1
        || !validTransposeSplitWidth(run.frameFormatVersion, width)) {
        return false;
    }
    const size_t numElts           = run.inputs.front().shape.numElts;
    const OutputStreamInfo& output = run.outputs.front();
    size_t bytes;
    if (output.shape.type != ZL_Type_struct || output.shape.numElts != numElts
        || output.shape.eltWidth != width
        || ZL_overflowMulST(numElts, width, &bytes)
        || output.storageSize.dataBytes < bytes) {
        return false;
    }
    for (const auto& input : run.inputs) {
        if (!validTransposeSplitPlane(
                    input.shape, input.availableStorage, numElts)) {
            return false;
        }
    }
    return true;
}

std::optional<TransposeSplitRange> asTransposeSplitRange(
        const BoundCodecRun& run)
{
    if (run.inputs.size() != run.info.inputs.size() || run.outputs.size() != 1
        || !isTransposeSplitRun(run.info)) {
        return std::nullopt;
    }
    const size_t numElts = run.info.inputs.front().shape.numElts;
    const auto dst_d     = static_cast<uint8_t*>(run.outputs.front().data_d);
    if (numElts != 0) {
        if (dst_d == nullptr) {
            return std::nullopt;
        }
        for (const auto& plane : run.inputs) {
            if (plane.data_d == nullptr) {
                return std::nullopt;
            }
        }
    }
    return TransposeSplitRange{
        .planes_d = nullptr,
        .dst_d    = dst_d,
        .numElts  = numElts,
        .eltWidth = run.inputs.size(),
    };
}

} // namespace openzl::gpu
