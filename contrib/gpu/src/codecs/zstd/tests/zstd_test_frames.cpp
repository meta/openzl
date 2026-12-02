// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/zstd/tests/zstd_test_frames.h"

#include <gtest/gtest.h>

#include <memory>
#include <random>
#include <string>

#include "contrib/gpu/testkit/frame_factory.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/codecs/Zstd.hpp"
#include "openzl/openzl.hpp"
#include "openzl/zl_reflection.h"

namespace openzl::gpu::test {

std::string makeCompressibleBytes(size_t size, unsigned seed)
{
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> run(1, 40);
    std::uniform_int_distribution<int> symbol(0, 15);
    std::string bytes;
    bytes.reserve(size);
    while (bytes.size() < size) {
        bytes.append(
                static_cast<size_t>(run(rng)),
                static_cast<char>('a' + symbol(rng)));
    }
    bytes.resize(size);
    return bytes;
}

std::string makeZstdFrame(const std::string& values, int level)
{
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    return testkit::makeFrameWithGraph(
            compressor,
            graphs::Zstd{ level }(compressor),
            Input::refSerial(values.data(), values.size()));
}

std::vector<uint8_t> encodeZstdStream(const std::string& values, int level)
{
    const std::string frame = makeZstdFrame(values, level);
    const std::unique_ptr<ZL_ReflectionCtx, void (*)(ZL_ReflectionCtx*)> rctx{
        ZL_ReflectionCtx_create(), ZL_ReflectionCtx_free
    };
    if (rctx == nullptr
        || ZL_isError(ZL_ReflectionCtx_setCompressedFrame(
                rctx.get(), frame.data(), frame.size()))) {
        ADD_FAILURE() << "cannot reflect the zstd frame";
        return {};
    }
    for (size_t i = 0; i < ZL_ReflectionCtx_getNumCodecs_lastChunk(rctx.get());
         ++i) {
        const ZL_CodecInfo* const codec =
                ZL_ReflectionCtx_getCodec_lastChunk(rctx.get(), i);
        if (!ZL_CodecInfo_isStandardCodec(codec)
            || ZL_CodecInfo_getCodecID(codec) != ZL_StandardTransformID_zstd
            || ZL_CodecInfo_getNumOutputs(codec) != 1) {
            continue;
        }
        // Reflection is encoder-oriented: the encoder's output is the
        // decoder's input.
        const ZL_DataInfo* const data = ZL_CodecInfo_getOutput(codec, 0);
        const auto* const begin =
                static_cast<const uint8_t*>(ZL_DataInfo_getDataPtr(data));
        return { begin, begin + ZL_DataInfo_getContentSize(data) };
    }
    ADD_FAILURE() << "the frame has no zstd codec";
    return {};
}

} // namespace openzl::gpu::test
