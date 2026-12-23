// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#include "contrib/gpu/src/codecs/split_n/decode_split_n_binding.hpp"

#include <cstddef>

#include "contrib/gpu/src/codecs/split_n/split_n_layout.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/zl_errors.h"

namespace openzl::gpu {

bool isSplitNRun(const CodecRunInfo& run)
{
    if (run.outputs.size() != 1) {
        return false;
    }
    CodecDecodeOutputPlan expected;
    const CodecDecodePlanningContext codec{ run.transform,
                                            run.frameFormatVersion,
                                            run.codecHeader_h };
    if (ZL_isError(
                detail::splitNLayout(codec, run.inputs, expected, nullptr))) {
        return false;
    }
    const auto& output = run.outputs.front();
    return output.shape.type == expected.shape.type
            && output.shape.numElts == expected.shape.numElts
            && output.shape.eltWidth == expected.shape.eltWidth
            && output.storageSize.dataBytes >= expected.storageSize.dataBytes
            && output.storageSize.stringLengthsBytes == 0;
}

bool isBoundSplitNRun(const BoundCodecRun& run)
{
    if (run.inputs.size() != run.info.inputs.size() || run.outputs.size() != 1
        || !isSplitNRun(run.info)) {
        return false;
    }
    if (run.info.outputs.front().shape.numElts != 0
        && run.outputs.front().data_d == nullptr) {
        return false;
    }
    for (size_t i = 0; i < run.inputs.size(); ++i) {
        if (run.info.inputs[i].shape.numElts != 0
            && run.inputs[i].data_d == nullptr) {
            return false;
        }
    }
    return true;
}

} // namespace openzl::gpu
