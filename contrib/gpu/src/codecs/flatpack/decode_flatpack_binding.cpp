// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/flatpack/decode_flatpack_binding.hpp"

#include "contrib/gpu/src/codecs/flatpack/flatpack_format.hpp"
#include "contrib/gpu/src/codecs/flatpack/plan_flatpack_output.hpp"
#include "openzl/codecs/flatpack/common_flatpack.h"
#include "openzl/shared/overflow.h"

namespace openzl::gpu {

bool isFlatpackRun(const CodecRunInfo& run)
{
    if (!detail::isFlatpackTransform(run.transform)
        || run.frameFormatVersion < kFlatpackMinFormatVersion
        || !run.codecHeader_h.empty() || run.inputs.size() != 2
        || run.outputs.size() != 1) {
        return false;
    }
    for (const auto& input : run.inputs) {
        if (!detail::hasFlatpackSerialStorage(
                    input.shape, input.availableStorage)) {
            return false;
        }
    }
    const auto& output = run.outputs[0];
    if (!detail::hasFlatpackSerialStorage(output.shape, output.storageSize)) {
        return false;
    }
    const ZS_FlatPackSize alphabet{ run.inputs[0].shape.numElts };
    const size_t packedBytes = run.inputs[1].shape.numElts;
    const size_t numElts     = output.shape.numElts;
    if (ZS_FlatPack_isError(alphabet)) {
        return false;
    }
    if (ZS_FlatPack_alphabetSize(alphabet) == 0 || packedBytes == 0) {
        return numElts == 0;
    }
    // The marker must be in the last byte, regardless of its bit offset.
    size_t indexBits;
    return !ZL_overflowMulST(numElts, ZS_FlatPack_nbBits(alphabet), &indexBits)
            && indexBits / 8 == packedBytes - 1;
}

std::optional<FlatpackRange> asFlatpackRange(const BoundCodecRun& run)
{
    if (!isFlatpackRun(run.info) || run.inputs.size() != 2
        || run.outputs.size() != 1) {
        return std::nullopt;
    }
    const ZS_FlatPackSize alphabet{ run.info.inputs[0].shape.numElts };
    const size_t numElts         = run.info.outputs[0].shape.numElts;
    const void* const alphabet_d = run.inputs[0].data_d;
    const void* const packed_d   = run.inputs[1].data_d;
    void* const dst_d            = run.outputs[0].data_d;
    if ((ZS_FlatPack_alphabetSize(alphabet) != 0
         && run.info.inputs[1].shape.numElts != 0
         && (alphabet_d == nullptr || packed_d == nullptr))
        || (numElts != 0 && dst_d == nullptr)) {
        return std::nullopt;
    }
    return FlatpackRange{
        .alphabet_d  = static_cast<const uint8_t*>(alphabet_d),
        .packed_d    = static_cast<const uint8_t*>(packed_d),
        .dst_d       = static_cast<uint8_t*>(dst_d),
        .packedBytes = run.info.inputs[1].shape.numElts,
        .numElts     = numElts,
        .alphabetSize =
                static_cast<uint32_t>(ZS_FlatPack_alphabetSize(alphabet)),
        .bitsPerIndex = static_cast<uint32_t>(ZS_FlatPack_nbBits(alphabet)),
        .frameIndex   = run.info.frameIndex,
        .trailerBit   = static_cast<uint32_t>(
                (numElts % 8 * ZS_FlatPack_nbBits(alphabet)) % 8),
        .reportRank = run.info.reportRank,
    };
}

} // namespace openzl::gpu
