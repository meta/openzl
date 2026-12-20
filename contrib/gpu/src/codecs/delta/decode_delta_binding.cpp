// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/delta/decode_delta_binding.hpp"

#include "contrib/gpu/src/codecs/delta/plan_delta_output.hpp"

namespace openzl::gpu {

bool isDeltaRun(const CodecRunInfo& run)
{
    if (run.inputs.size() != 1 || run.outputs.size() != 1) {
        return false;
    }
    const StreamPlanningInput input{
        .shape            = run.inputs.front().shape,
        .availableStorage = run.inputs.front().availableStorage,
    };
    CodecDecodeOutputPlan planned;
    if (ZL_isError(planDeltaOutputs(
                { run.transform, run.frameFormatVersion, run.codecHeader_h },
                { &input, 1 },
                { &planned, 1 },
                nullptr))) {
        return false;
    }
    const auto& output = run.outputs.front();
    return output.shape.type == planned.shape.type
            && output.shape.eltWidth == planned.shape.eltWidth
            && output.shape.numElts == planned.shape.numElts
            && output.storageSize.dataBytes >= planned.storageSize.dataBytes;
}

std::optional<DeltaRange> asDeltaRange(const BoundCodecRun& run)
{
    if (run.inputs.size() != 1 || run.outputs.size() != 1
        || !isDeltaRun(run.info)) {
        return std::nullopt;
    }
    const auto* src_d = static_cast<const uint8_t*>(run.inputs.front().data_d);
    auto* dst_d       = static_cast<uint8_t*>(run.outputs.front().data_d);
    const size_t nbElts = run.info.outputs.front().shape.numElts;
    if ((src_d == nullptr && run.info.inputs.front().shape.numElts != 0)
        || (dst_d == nullptr && nbElts != 0)) {
        return std::nullopt;
    }

    const auto header_h = run.info.codecHeader_h;
    const bool firstInHeader =
            run.info.frameFormatVersion >= kDeltaHeaderSeedVersion
            && !header_h.empty();
    uint64_t seed = 0;
    if (firstInHeader) {
        // The header is little-endian and may start at any byte address.
        for (size_t i = 0; i < header_h.size(); ++i) {
            seed |= uint64_t{ std::to_integer<uint8_t>(header_h[i]) }
                    << (8 * i);
        }
    }
    return DeltaRange{
        .src_d      = src_d,
        .dst_d      = dst_d,
        .nbElts     = nbElts,
        .firstValue = seed,
        .eltWidth =
                static_cast<uint8_t>(run.info.inputs.front().shape.eltWidth),
        .firstInHeader = firstInHeader,
    };
}

} // namespace openzl::gpu
