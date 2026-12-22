// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/bitpack/decode_bitpack_binding.hpp"

#include <cstdint>
#include <limits>
#include <optional>

#include "contrib/gpu/src/codecs/bitpack/bitpack_layout.hpp"

namespace openzl::gpu {
namespace {

std::optional<detail::BitpackLayout> boundLayout(const CodecRunInfo& run)
{
    if (run.inputs.size() != 1 || run.outputs.size() != 1) {
        return std::nullopt;
    }
    const InputStreamInfo& input   = run.inputs[0];
    const OutputStreamInfo& output = run.outputs[0];
    detail::BitpackLayout layout;
    if (ZL_isError(
                detail::parseBitpackLayout(
                        { run.transform,
                          run.frameFormatVersion,
                          run.codecHeader_h },
                        input.shape,
                        input.availableStorage,
                        layout,
                        nullptr))) {
        return std::nullopt;
    }
    if (output.shape.type != layout.output.type
        || output.shape.eltWidth != layout.output.eltWidth
        || output.shape.numElts != layout.output.numElts
        || output.storageSize.dataBytes < layout.outputBytes) {
        return std::nullopt;
    }
    return layout;
}

} // namespace

bool isBitpackRun(const CodecRunInfo& run)
{
    return boundLayout(run).has_value();
}

std::optional<BitpackRange> asBitpackRange(const BoundCodecRun& run)
{
    const auto layout = boundLayout(run.info);
    if (!layout || run.inputs.size() != 1 || run.outputs.size() != 1) {
        return std::nullopt;
    }
    const size_t srcBytes   = run.info.inputs[0].shape.numElts;
    const void* const src_d = run.inputs[0].data_d;
    void* const dst_d       = run.outputs[0].data_d;
    if (srcBytes != 0) {
        if (src_d == nullptr || dst_d == nullptr) {
            return std::nullopt;
        }
        // The executor provides the allocations; reject address wrap or an
        // aliased destination (parallel unpack does not operate in-place).
        const auto src            = reinterpret_cast<uintptr_t>(src_d);
        const auto dst            = reinterpret_cast<uintptr_t>(dst_d);
        constexpr auto maxAddress = std::numeric_limits<uintptr_t>::max();
        if (srcBytes > maxAddress - src
            || layout->outputBytes > maxAddress - dst
            || (src < dst + layout->outputBytes && dst < src + srcBytes)) {
            return std::nullopt;
        }
    }
    return BitpackRange{
        .src_d    = static_cast<const uint8_t*>(src_d),
        .dst_d    = static_cast<uint8_t*>(dst_d),
        .srcBytes = srcBytes,
        .nbElts   = layout->output.numElts,
        .eltWidth = static_cast<uint32_t>(layout->output.eltWidth),
        .nbBits   = layout->nbBits,
    };
}

} // namespace openzl::gpu
