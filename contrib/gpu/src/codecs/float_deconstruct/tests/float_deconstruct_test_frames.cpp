// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/float_deconstruct/tests/float_deconstruct_test_frames.h"

#include <gtest/gtest.h>

#include <limits>
#include <memory>
#include <random>
#include <string>

#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_f32.hpp"
#include "contrib/gpu/testkit/frame_factory.h"
#include "openzl/codecs/float_deconstruct/common_float_deconstruct_binding.h"
#include "openzl/common/wire_format.h"
#include "openzl/openzl.hpp"
#include "openzl/zl_reflection.h"

namespace openzl::gpu::test {
namespace {

template <typename Word>
std::vector<Word> makeValues(size_t numElts, unsigned seed)
{
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint64_t> dist(
            0, std::numeric_limits<Word>::max());
    std::vector<Word> values(numElts);
    for (Word& value : values) {
        value = static_cast<Word>(dist(rng));
    }
    return values;
}

/**
 * Reads the encoded streams of the float_deconstruct node in @p frame, which
 * encodes @p numElts elements with @p signFracWidth bytes of signFrac each.
 */
FloatDeconStreams
reflectStreams(const std::string& frame, size_t numElts, size_t signFracWidth)
{
    const std::unique_ptr<ZL_ReflectionCtx, void (*)(ZL_ReflectionCtx*)> rctx{
        ZL_ReflectionCtx_create(), ZL_ReflectionCtx_free
    };
    if (rctx == nullptr
        || ZL_isError(ZL_ReflectionCtx_setCompressedFrame(
                rctx.get(), frame.data(), frame.size()))) {
        ADD_FAILURE() << "cannot reflect the float_deconstruct frame";
        return {};
    }
    FloatDeconStreams streams;
    for (size_t i = 0; i < ZL_ReflectionCtx_getNumCodecs_lastChunk(rctx.get());
         ++i) {
        const ZL_CodecInfo* const codec =
                ZL_ReflectionCtx_getCodec_lastChunk(rctx.get(), i);
        if (!ZL_CodecInfo_isStandardCodec(codec)
            || ZL_CodecInfo_getCodecID(codec)
                    != ZL_StandardTransformID_float_deconstruct) {
            continue;
        }
        for (size_t o = 0; o < ZL_CodecInfo_getNumOutputs(codec); ++o) {
            const ZL_DataInfo* const data = ZL_CodecInfo_getOutput(codec, o);
            const auto* const begin =
                    static_cast<const uint8_t*>(ZL_DataInfo_getDataPtr(data));
            const uint8_t* const end = begin + ZL_DataInfo_getContentSize(data);
            // Reflection lists the outputs in encoder order, so classify them
            // by type.
            if (ZL_DataInfo_getType(data) == ZL_Type_struct) {
                streams.signFrac.assign(begin, end);
            } else {
                streams.exponent.assign(begin, end);
            }
        }
    }
    EXPECT_EQ(streams.signFrac.size(), numElts * signFracWidth);
    EXPECT_EQ(streams.exponent.size(), numElts);
    return streams;
}

} // namespace

const std::byte kBf16Header[1] = { std::byte{ FLTDECON_ElementType_bfloat16 } };

const std::byte kF32Header[1] = { std::byte{ FLTDECON_ElementType_float32 } };

std::vector<uint16_t> makeBf16Values(size_t numElts, unsigned seed)
{
    return makeValues<uint16_t>(numElts, seed);
}

std::vector<uint32_t> makeF32Values(size_t numElts, unsigned seed)
{
    return makeValues<uint32_t>(numElts, seed);
}

FloatDeconStreams encodeBf16(const std::vector<uint16_t>& values)
{
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const std::string frame = testkit::makeFrameNodeToStore(
            compressor,
            nodes::BFloat16Deconstruct::node,
            Input::refNumeric<uint16_t>(values.data(), values.size()));
    return reflectStreams(frame, values.size(), 1);
}

FloatDeconStreams encodeF32(const std::vector<uint32_t>& values)
{
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const std::string frame = testkit::makeFrameNodeToStore(
            compressor,
            nodes::Float32Deconstruct::node,
            Input::refNumeric<uint32_t>(values.data(), values.size()));
    return reflectStreams(frame, values.size(), kF32SignFracBytes);
}

} // namespace openzl::gpu::test
