// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/float_deconstruct/tests/bf16_test_frames.h"

#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>

#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_f16.hpp"
#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_f32.hpp"
#include "contrib/gpu/testkit/frame_factory.h"
#include "openzl/codecs/float_deconstruct/common_float_deconstruct_binding.h"
#include "openzl/common/wire_format.h"
#include "openzl/openzl.hpp"
#include "openzl/zl_reflection.h"
#include "openzl/zl_version.h"

namespace openzl::gpu::test {
namespace {

template <typename Word>
std::vector<Word> makeValues(size_t numElts, unsigned seed)
{
    std::mt19937 rng(seed);
    std::uniform_int_distribution<Word> dist(
            0, std::numeric_limits<Word>::max());
    std::vector<Word> values(numElts);
    for (Word& value : values) {
        value = dist(rng);
    }
    return values;
}

FloatDeconStreams
reflectStreams(const std::string& frame, size_t numElts, size_t signFracWidth)
{
    if (frame.empty()) {
        throw std::runtime_error("failed to encode a float_deconstruct frame");
    }

    const std::unique_ptr<ZL_ReflectionCtx, decltype(&ZL_ReflectionCtx_free)>
            rctx{ ZL_ReflectionCtx_create(), ZL_ReflectionCtx_free };
    if (rctx == nullptr) {
        throw std::runtime_error("failed to create ZL_ReflectionCtx");
    }
    const ZL_Report report = ZL_ReflectionCtx_setCompressedFrame(
            rctx.get(), frame.data(), frame.size());
    if (ZL_isError(report)) {
        throw std::runtime_error(
                std::string("ZL_ReflectionCtx_setCompressedFrame failed: ")
                + ZL_ErrorCode_toString(ZL_errorCode(report)));
    }

    FloatDeconStreams streams;
    const size_t numCodecs =
            ZL_ReflectionCtx_getNumCodecs_lastChunk(rctx.get());
    bool found = false;
    for (size_t i = 0; i < numCodecs; ++i) {
        const ZL_CodecInfo* const codec =
                ZL_ReflectionCtx_getCodec_lastChunk(rctx.get(), i);
        if (!ZL_CodecInfo_isStandardCodec(codec)
            || ZL_CodecInfo_getCodecID(codec)
                    != ZL_StandardTransformID_float_deconstruct) {
            continue;
        }
        found = true;
        for (size_t o = 0; o < ZL_CodecInfo_getNumOutputs(codec); ++o) {
            const ZL_DataInfo* const data = ZL_CodecInfo_getOutput(codec, o);
            const auto* const begin =
                    static_cast<const uint8_t*>(ZL_DataInfo_getDataPtr(data));
            const size_t size = ZL_DataInfo_getContentSize(data);
            // Reflection lists outputs in encoder order, so classify by type.
            if (ZL_DataInfo_getType(data) == ZL_Type_struct) {
                streams.signFrac.assign(begin, begin + size);
            } else {
                streams.exponent.assign(begin, begin + size);
            }
        }
        break;
    }
    if (!found) {
        throw std::runtime_error(
                "float_deconstruct codec not found in reflected frame");
    }
    if (streams.signFrac.size() != numElts * signFracWidth
        || streams.exponent.size() != numElts) {
        throw std::runtime_error(
                "reflected float_deconstruct stream size mismatch");
    }
    return streams;
}

template <typename Word>
FloatDeconStreams
encodeFloat(NodeID node, const std::vector<Word>& values, size_t signFracWidth)
{
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const std::string frame = testkit::makeFrameNodeToStore(
            compressor,
            node,
            Input::refNumeric<Word>(values.data(), values.size()));
    return reflectStreams(frame, values.size(), signFracWidth);
}

} // namespace

const std::byte kBf16Header[1] = { std::byte{ FLTDECON_ElementType_bfloat16 } };

const std::byte kF32Header[1] = { std::byte{ FLTDECON_ElementType_float32 } };

const std::byte kF16Header[1] = { std::byte{ FLTDECON_ElementType_float16 } };

std::vector<uint16_t> makeBf16Values(size_t numElts, unsigned seed)
{
    return makeValues<uint16_t>(numElts, seed);
}

std::vector<uint32_t> makeF32Values(size_t numElts, unsigned seed)
{
    return makeValues<uint32_t>(numElts, seed);
}

std::vector<uint16_t> makeF16Values(size_t numElts, unsigned seed)
{
    return makeValues<uint16_t>(numElts, seed);
}

Bf16Streams encodeBf16(const std::vector<uint16_t>& values)
{
    return encodeFloat(nodes::BFloat16Deconstruct::node, values, 1);
}

FloatDeconStreams encodeF32(const std::vector<uint32_t>& values)
{
    return encodeFloat(
            nodes::Float32Deconstruct::node, values, kF32SignFracBytes);
}

FloatDeconStreams encodeF16(const std::vector<uint16_t>& values)
{
    return encodeFloat(
            nodes::Float16Deconstruct::node, values, kF16SignFracBytes);
}

} // namespace openzl::gpu::test
