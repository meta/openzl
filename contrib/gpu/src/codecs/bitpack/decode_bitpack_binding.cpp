// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/bitpack/decode_bitpack_binding.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>

#include "contrib/gpu/src/codecs/bitpack/bitpack.hpp"
#include "contrib/gpu/src/codecs/bitpack/bitpack_header.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/codecs/bitpack/decode_bitpack_binding.h"
#include "openzl/common/wire_format.h"
#include "openzl/zl_data.h"
#include "openzl/zl_errors.h"

namespace openzl::gpu {
namespace {

struct BitpackIntBindingLayout {
    static constexpr ZL_StandardTransformID kTransform =
            ZL_StandardTransformID_bitpack_int;
    static constexpr ZL_Type kOutputType = ZL_Type_numeric;
};

struct BitpackSerialBindingLayout {
    static constexpr ZL_StandardTransformID kTransform =
            ZL_StandardTransformID_bitpack_serial;
    static constexpr ZL_Type kOutputType = ZL_Type_serial;
};

struct ParsedBitpackRun {
    size_t packedSize = 0;
    size_t numElts    = 0;
    uint32_t nbBits   = 0;
    uint32_t eltWidth = 0;
};

template <typename Layout>
std::optional<ParsedBitpackRun> parseBitpackRun(
        const CodecRunInfo& run) noexcept
{
    if (run.transform.trt != trt_standard
        || run.transform.trid != Layout::kTransform
        || run.frameFormatVersion < kBitpackMinFormatVersion
        || run.inputs.size() != 1 || run.outputs.size() != 1) {
        return std::nullopt;
    }
    const InputStreamInfo& input   = run.inputs[0];
    const OutputStreamInfo& output = run.outputs[0];
    if (input.shape.type != ZL_Type_serial || input.shape.eltWidth != 1
        || input.availableStorage.dataBytes < input.shape.numElts) {
        return std::nullopt;
    }
    ZL_BitpackHeader header{};
    size_t outputBytes = 0;
    if (ZL_isError(parseBitpackHeader(
                run.codecHeader_h,
                input.shape.numElts,
                Layout::kOutputType,
                header,
                outputBytes))) {
        return std::nullopt;
    }
    if (output.shape.type != Layout::kOutputType
        || output.shape.eltWidth != header.eltWidth
        || output.shape.numElts != header.numElts
        || output.storageSize.dataBytes < outputBytes) {
        return std::nullopt;
    }
    return ParsedBitpackRun{
        .packedSize = input.shape.numElts,
        .numElts    = header.numElts,
        .nbBits     = static_cast<uint32_t>(header.nbBits),
        .eltWidth   = static_cast<uint32_t>(header.eltWidth),
    };
}

template <typename Layout>
std::optional<BitpackRange> asBitpackRun(const BoundCodecRun& run) noexcept
{
    if (run.inputs.size() != 1 || run.outputs.size() != 1) {
        return std::nullopt;
    }
    const std::optional<ParsedBitpackRun> parsed =
            parseBitpackRun<Layout>(run.info);
    if (!parsed.has_value()) {
        return std::nullopt;
    }
    const auto* const src_d = static_cast<const uint8_t*>(run.inputs[0].data_d);
    auto* const dst_d       = static_cast<uint8_t*>(run.outputs[0].data_d);
    if (parsed->numElts != 0 && (src_d == nullptr || dst_d == nullptr)) {
        return std::nullopt;
    }
    return BitpackRange{
        .src_d     = src_d,
        .srcEnd_d  = src_d != nullptr ? src_d + parsed->packedSize : nullptr,
        .dst_d     = dst_d,
        .bitOffset = 0,
        .nbBits    = parsed->nbBits,
        .eltWidth  = parsed->eltWidth,
        .reserved  = 0,
        .nbElts    = parsed->numElts,
    };
}

} // namespace

bool isBitpackIntCodecRun(const CodecRunInfo& run) noexcept
{
    return parseBitpackRun<BitpackIntBindingLayout>(run).has_value();
}

std::optional<BitpackRange> asBitpackIntCodecRun(
        const BoundCodecRun& run) noexcept
{
    return asBitpackRun<BitpackIntBindingLayout>(run);
}

bool isBitpackSerialCodecRun(const CodecRunInfo& run) noexcept
{
    return parseBitpackRun<BitpackSerialBindingLayout>(run).has_value();
}

std::optional<BitpackRange> asBitpackSerialCodecRun(
        const BoundCodecRun& run) noexcept
{
    return asBitpackRun<BitpackSerialBindingLayout>(run);
}

} // namespace openzl::gpu
