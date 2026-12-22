// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/bitunpack/decode_bitunpack_binding.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>

#include "contrib/gpu/src/codecs/bitunpack/bitunpack.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/common/wire_format.h"
#include "openzl/shared/overflow.h"
#include "openzl/zl_data.h"

namespace openzl::gpu {
namespace {

struct ParsedBitunpackRun {
    size_t nbElts      = 0;
    size_t dstSize     = 0;
    uint8_t eltWidth   = 0;
    uint8_t nbBits     = 0;
    uint8_t tailOrMask = 0;
};

std::optional<ParsedBitunpackRun> parseBitunpackRun(const CodecRunInfo& run)
{
    if (run.transform.trt != trt_standard
        || run.transform.trid != ZL_StandardTransformID_bitunpack
        || run.inputs.size() != 1 || run.outputs.size() != 1) {
        return std::nullopt;
    }
    const size_t headerSize = run.codecHeader_h.size();
    if (headerSize < 1 || headerSize > 2) {
        return std::nullopt;
    }

    const InputStreamInfo& input   = run.inputs[0];
    const OutputStreamInfo& output = run.outputs[0];
    if (input.shape.type != ZL_Type_numeric
        || !isBitunpackNumericWidth(input.shape.eltWidth)
        || output.shape.type != ZL_Type_serial || output.shape.eltWidth != 1) {
        return std::nullopt;
    }

    const uint8_t nbBits = std::to_integer<uint8_t>(run.codecHeader_h[0]);
    if (nbBits > 8u * input.shape.eltWidth) {
        return std::nullopt;
    }

    size_t inputBytes = 0;
    if (ZL_overflowMulST(input.shape.numElts, input.shape.eltWidth, &inputBytes)
        || input.availableStorage.dataBytes < inputBytes) {
        return std::nullopt;
    }

    BitunpackPackedSize packed{};
    if (!computeBitunpackPackedSize(input.shape.numElts, nbBits, packed)) {
        return std::nullopt;
    }

    if (output.shape.numElts != packed.dstSize
        || output.storageSize.dataBytes < packed.dstSize) {
        return std::nullopt;
    }

    uint8_t tailOrMask = 0;
    if (headerSize == 2) {
        if (packed.remNbBits == 0) {
            return std::nullopt;
        }
        const uint8_t remBits = std::to_integer<uint8_t>(run.codecHeader_h[1]);
        tailOrMask            = bitunpackTailMask(remBits, packed.remNbBits);
    }

    return ParsedBitunpackRun{
        .nbElts     = input.shape.numElts,
        .dstSize    = packed.dstSize,
        .eltWidth   = static_cast<uint8_t>(input.shape.eltWidth),
        .nbBits     = nbBits,
        .tailOrMask = tailOrMask,
    };
}

} // namespace

bool isBitunpackCodecRun(const CodecRunInfo& run)
{
    return parseBitunpackRun(run).has_value();
}

std::optional<BitunpackRange> asBitunpackCodecRun(const BoundCodecRun& run)
{
    if (run.inputs.size() != 1 || run.outputs.size() != 1) {
        return std::nullopt;
    }
    const std::optional<ParsedBitunpackRun> parsed =
            parseBitunpackRun(run.info);
    if (!parsed.has_value()) {
        return std::nullopt;
    }
    const void* const src_d = run.inputs[0].data_d;
    void* const dst_d       = run.outputs[0].data_d;
    if (parsed->dstSize != 0 && (src_d == nullptr || dst_d == nullptr)) {
        return std::nullopt;
    }
    return BitunpackRange{
        .src_d      = static_cast<const uint8_t*>(src_d),
        .dst_d      = static_cast<uint8_t*>(dst_d),
        .nbElts     = parsed->nbElts,
        .byteOffset = 0,
        .numBytes   = parsed->dstSize,
        .eltWidth   = parsed->eltWidth,
        .nbBits     = parsed->nbBits,
        .tailOrMask = parsed->tailOrMask,
        .reserved   = 0,
    };
}

} // namespace openzl::gpu
