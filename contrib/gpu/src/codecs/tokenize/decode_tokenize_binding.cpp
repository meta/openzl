// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/tokenize/decode_tokenize_binding.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>

#include "contrib/gpu/src/codecs/tokenize/plan_tokenize_output.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "openzl/shared/overflow.h"

namespace openzl::gpu {
namespace {

bool hasStorage(const StreamShape& shape, StreamStorageSize storage)
{
    size_t bytes;
    return !ZL_overflowMulST(shape.numElts, shape.eltWidth, &bytes)
            && storage.dataBytes >= bytes;
}

} // namespace

bool isTokenizeRun(const CodecRunInfo& run)
{
    const auto alphabetType = tokenizeAlphabetType(run.transform);
    if (!alphabetType.has_value()
        || run.frameFormatVersion < kTokenizeMinFormatVersion
        || run.inputs.size() != 2 || run.outputs.size() != 1) {
        return false;
    }
    const InputStreamInfo& alphabet = run.inputs[0];
    const InputStreamInfo& indices  = run.inputs[1];
    const OutputStreamInfo& output  = run.outputs[0];
    return validTokenizeInputs(*alphabetType, alphabet.shape, indices.shape)
            && output.shape.type == *alphabetType
            && output.shape.eltWidth == alphabet.shape.eltWidth
            && output.shape.numElts == indices.shape.numElts
            && hasStorage(alphabet.shape, alphabet.availableStorage)
            && hasStorage(indices.shape, indices.availableStorage)
            && hasStorage(output.shape, output.storageSize);
}

std::optional<TokenizeRange> asTokenizeRange(const BoundCodecRun& run)
{
    if (!isTokenizeRun(run.info) || run.inputs.size() != 2
        || run.outputs.size() != 1) {
        return std::nullopt;
    }
    const StreamShape& alphabet  = run.info.inputs[0].shape;
    const StreamShape& indices   = run.info.inputs[1].shape;
    const void* const alphabet_d = run.inputs[0].data_d;
    const void* const indices_d  = run.inputs[1].data_d;
    void* const dst_d            = run.outputs[0].data_d;
    if (indices.numElts != 0
        && (alphabet_d == nullptr || indices_d == nullptr
            || dst_d == nullptr)) {
        return std::nullopt;
    }
    return TokenizeRange{
        .alphabet_d   = static_cast<const uint8_t*>(alphabet_d),
        .indices_d    = static_cast<const uint8_t*>(indices_d),
        .dst_d        = static_cast<uint8_t*>(dst_d),
        .alphabetSize = alphabet.numElts,
        .nbElts       = indices.numElts,
        .eltWidth     = alphabet.eltWidth,
        .indexWidth   = indices.eltWidth,
    };
}

} // namespace openzl::gpu
