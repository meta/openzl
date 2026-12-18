// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/zigzag/tests/zigzag_test_frames.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "contrib/gpu/testkit/frame_factory.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/CParam.hpp"
#include "openzl/cpp/codecs/Conversion.hpp"
#include "openzl/cpp/codecs/Zigzag.hpp"
#include "openzl/openzl.hpp"
#include "openzl/zl_common_types.h"
#include "openzl/zl_compress.h"
#include "openzl/zl_data.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_reflection.h"
#include "openzl/zl_version.h"

namespace openzl::gpu::test {
namespace {

template <typename SInt>
std::vector<std::byte> makeSignedValues(size_t numElts, unsigned seed)
{
    std::vector<SInt> values(numElts);
    const std::array<SInt, 9> boundaries{
        SInt{ 0 },
        SInt{ 1 },
        SInt{ -1 },
        SInt{ 2 },
        SInt{ -2 },
        std::numeric_limits<SInt>::min(),
        static_cast<SInt>(std::numeric_limits<SInt>::min() + 1),
        static_cast<SInt>(std::numeric_limits<SInt>::max() - 1),
        std::numeric_limits<SInt>::max(),
    };
    const size_t prefix = std::min(numElts, boundaries.size());
    std::copy_n(boundaries.begin(), prefix, values.begin());

    std::mt19937_64 rng(seed);
    const uint8_t byteMask =
            static_cast<uint8_t>((seed * 0x9E3779B9u) ^ (seed >> 8));
    for (size_t i = prefix; i < numElts; ++i) {
        if constexpr (sizeof(SInt) == 1) {
            // Cover all 256 byte patterns deterministically when numElts
            // allows while varying element order across seeds.
            values[i] = i < prefix + 256
                    ? static_cast<SInt>(
                              static_cast<uint8_t>((i - prefix) ^ byteMask))
                    : static_cast<SInt>(static_cast<uint8_t>(rng()));
        } else {
            values[i] = static_cast<SInt>(rng());
        }
    }

    std::vector<std::byte> bytes(numElts * sizeof(SInt));
    if (!bytes.empty()) {
        std::memcpy(bytes.data(), values.data(), bytes.size());
    }
    return bytes;
}

} // namespace

std::vector<std::byte>
makeZigzagValues(size_t eltWidth, size_t numElts, unsigned seed)
{
    switch (eltWidth) {
        case 1:
            return makeSignedValues<int8_t>(numElts, seed);
        case 2:
            return makeSignedValues<int16_t>(numElts, seed);
        case 4:
            return makeSignedValues<int32_t>(numElts, seed);
        case 8:
            return makeSignedValues<int64_t>(numElts, seed);
        default:
            ADD_FAILURE() << "unsupported zigzag width " << eltWidth;
            return {};
    }
}

std::vector<std::byte> encodeZigzagStream(
        const std::vector<std::byte>& rawValues,
        size_t eltWidth)
{
    if (eltWidth == 0 || rawValues.size() % eltWidth != 0) {
        ADD_FAILURE() << "rawValues size is not a multiple of eltWidth";
        return {};
    }
    const size_t numElts = rawValues.size() / eltWidth;
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const std::string frame = testkit::makeFrameNodeToStore(
            compressor,
            nodes::Zigzag::node,
            Input::refNumeric(rawValues.data(), eltWidth, numElts));

    const std::unique_ptr<ZL_ReflectionCtx, void (*)(ZL_ReflectionCtx*)> rctx{
        ZL_ReflectionCtx_create(), ZL_ReflectionCtx_free
    };
    if (rctx == nullptr
        || ZL_isError(ZL_ReflectionCtx_setCompressedFrame(
                rctx.get(), frame.data(), frame.size()))) {
        ADD_FAILURE() << "cannot reflect the zigzag frame";
        return {};
    }
    for (size_t i = 0; i < ZL_ReflectionCtx_getNumCodecs_lastChunk(rctx.get());
         ++i) {
        const ZL_CodecInfo* const codec =
                ZL_ReflectionCtx_getCodec_lastChunk(rctx.get(), i);
        if (!ZL_CodecInfo_isStandardCodec(codec)
            || ZL_CodecInfo_getCodecID(codec)
                    != ZL_StandardTransformID_zigzag) {
            continue;
        }
        if (ZL_CodecInfo_getNumOutputs(codec) != 1u) {
            ADD_FAILURE() << "expected 1 zigzag output stream";
            return {};
        }
        const ZL_DataInfo* const data = ZL_CodecInfo_getOutput(codec, 0);
        if (data == nullptr || ZL_DataInfo_getType(data) != ZL_Type_numeric
            || ZL_DataInfo_getEltWidth(data) != eltWidth
            || ZL_DataInfo_getNumElts(data) != numElts) {
            ADD_FAILURE() << "reflected zigzag output shape mismatch";
            return {};
        }
        const auto* const begin =
                static_cast<const std::byte*>(ZL_DataInfo_getDataPtr(data));
        const size_t contentBytes = ZL_DataInfo_getContentSize(data);
        if (contentBytes != rawValues.size()
            || (contentBytes > 0 && begin == nullptr)) {
            ADD_FAILURE() << "reflected zigzag output byte size mismatch: got "
                          << contentBytes << ", expected " << rawValues.size();
            return {};
        }
        return std::vector<std::byte>(begin, begin + contentBytes);
    }
    ADD_FAILURE() << "zigzag codec missing from reflected frame";
    return {};
}

std::string makeZigzagSerialFrame(
        const std::vector<std::byte>& rawValues,
        size_t eltWidth,
        size_t commentLength)
{
    Compressor compressor;
    const GraphID zigzagGraph = compressor.buildStaticGraph(
            nodes::Zigzag::node, { graphs::Store{}() });
    const GraphID graph =
            nodes::ConvertSerialToNumLE{ static_cast<int>(eltWidth) }(
                    compressor, zigzagGraph);
    compressor.selectStartingGraph(graph);

    CCtx cctx;
    cctx.refCompressor(compressor);
    cctx.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    cctx.setParameter(CParam::StoreOnExpansion, ZL_TernaryParam_disable);
    cctx.setParameter(CParam::MinStreamSize, -1);
    if (commentLength > 0) {
        const std::string comment(commentLength, 'z');
        const ZL_Report commentReport = ZL_CCtx_addHeaderComment(
                cctx.get(), comment.data(), comment.size());
        EXPECT_FALSE(ZL_isError(commentReport));
    }
    return cctx.compressOne(
            Input::refSerial(rawValues.data(), rawValues.size()));
}

} // namespace openzl::gpu::test
