// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/divide_by/tests/divide_by_test_frames.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <memory>
#include <random>
#include <string_view>

#include "contrib/gpu/testkit/frame_factory.h"
#include "contrib/gpu/testkit/frame_verifier.h"
#include "openzl/common/vector.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/CParam.hpp"
#include "openzl/cpp/DCtx.hpp"
#include "openzl/cpp/FrameInfo.hpp"
#include "openzl/cpp/codecs/Conversion.hpp"
#include "openzl/cpp/codecs/DivideBy.hpp"
#include "openzl/cpp/poly/Optional.hpp"
#include "openzl/decompress/dctx2.h"
#include "openzl/decompress/decode_frameheader.h"
#include "openzl/openzl.hpp"
#include "openzl/zl_common_types.h"
#include "openzl/zl_decompress.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_reflection.h"
#include "openzl/zl_version.h"

namespace openzl::gpu::test {

template <typename T>
std::vector<T> makeDivisibleValues(size_t numElts, T divisor, unsigned seed)
{
    std::vector<T> values(numElts, 0);
    if (numElts == 0 || divisor == 0) {
        return values;
    }
    const T maxQ = static_cast<T>(std::numeric_limits<T>::max() / divisor);
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<uint64_t> dist(0, maxQ);
    for (size_t i = 0; i < numElts; ++i) {
        T q = static_cast<T>(dist(rng));
        if (i == 0) {
            q = 0;
        } else if (i == 1) {
            q = 1;
        } else if (i == 2) {
            q = maxQ;
        }
        values[i] = static_cast<T>(q * divisor);
    }
    return values;
}

template <typename T>
std::string encodeDivideBySerialFrame(
        const std::vector<T>& values,
        std::optional<uint64_t> explicitDivisor,
        bool compressedChecksum,
        bool contentChecksum)
{
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    compressor.setParameter(
            CParam::CompressedChecksum,
            compressedChecksum ? ZL_TernaryParam_enable
                               : ZL_TernaryParam_disable);
    compressor.setParameter(
            CParam::ContentChecksum,
            contentChecksum ? ZL_TernaryParam_enable : ZL_TernaryParam_disable);
    const NodeID divNode =
            nodes::DivideBy{ explicitDivisor }.parameterize(compressor);
    const GraphID divGraph =
            compressor.buildStaticGraph(divNode, { graphs::Store{}() });
    const GraphID graph =
            nodes::ConvertSerialToNumLE{ static_cast<int>(sizeof(T)) }(
                    compressor, divGraph);
    const std::string frame = testkit::makeFrameWithGraph(
            compressor,
            graph,
            Input::refSerial(values.data(), values.size() * sizeof(T)));
    const std::vector<std::vector<uint32_t>> perChunk =
            testkit::standardCodecsPerChunk(frame);
    EXPECT_FALSE(perChunk.empty());
    for (const auto& codecs : perChunk) {
        EXPECT_NE(
                std::find(
                        codecs.begin(),
                        codecs.end(),
                        static_cast<uint32_t>(
                                ZL_StandardTransformID_divide_by)),
                codecs.end())
                << "expected divide_by (53) in chunk";
    }
    return frame;
}

DivideByStreams reflectDivideByRun(const std::string& frame)
{
    const std::unique_ptr<ZL_ReflectionCtx, void (*)(ZL_ReflectionCtx*)> rctx{
        ZL_ReflectionCtx_create(), ZL_ReflectionCtx_free
    };
    if (rctx == nullptr
        || ZL_isError(ZL_ReflectionCtx_setCompressedFrame(
                rctx.get(), frame.data(), frame.size()))) {
        ADD_FAILURE() << "cannot reflect divide_by frame";
        return {};
    }
    DivideByStreams streams;
    for (size_t i = 0; i < ZL_ReflectionCtx_getNumCodecs_lastChunk(rctx.get());
         ++i) {
        const ZL_CodecInfo* const codec =
                ZL_ReflectionCtx_getCodec_lastChunk(rctx.get(), i);
        if (!ZL_CodecInfo_isStandardCodec(codec)
            || ZL_CodecInfo_getCodecID(codec)
                    != ZL_StandardTransformID_divide_by) {
            continue;
        }
        EXPECT_EQ(ZL_CodecInfo_getNumOutputs(codec), 1u);
        if (ZL_CodecInfo_getNumOutputs(codec) == 1u) {
            const ZL_DataInfo* const out = ZL_CodecInfo_getOutput(codec, 0);
            const auto* const begin =
                    static_cast<const uint8_t*>(ZL_DataInfo_getDataPtr(out));
            const size_t bytes = ZL_DataInfo_getContentSize(out);
            streams.quotients.assign(begin, begin + bytes);
            streams.eltWidth = ZL_DataInfo_getEltWidth(out);
            streams.numElts  = ZL_DataInfo_getNumElts(out);
        }
    }

    // ZL_CodecInfo_getHeaderPtr uses frameHeaderSize rather than chunk header
    // offsets on v21+ chunked frames, so read the final chunk's transform
    // header bytes via core's chunk preparation path (same as GPU planning).
    const FrameInfo frameInfo{ std::string_view{ frame } };
    size_t offset = ZL_ReflectionCtx_getFrameHeaderSize(rctx.get());
    while (offset < frame.size()
           && static_cast<unsigned char>(frame[offset]) != 0) {
        streams.codecHeader.clear();
        openzl::DCtx dctx;
        const ZL_Report paramRes = ZL_DCtx_setParameter(
                dctx.get(),
                ZL_DParam_enableCodecFusion,
                ZL_TernaryParam_disable);
        EXPECT_FALSE(ZL_isError(paramRes));
        if (ZL_isError(paramRes)) {
            break;
        }
        const ZL_Report initRes =
                DCTX_initFromFrameInfo(dctx.get(), frameInfo.get());
        EXPECT_FALSE(ZL_isError(initRes));
        if (ZL_isError(initRes)) {
            break;
        }
        const ZL_RESULT_OF(DCTX_FrameChunkInfo) chunkRes =
                DCTX_prepareFrameChunk(
                        dctx.get(), frame.data(), frame.size(), offset);
        EXPECT_FALSE(ZL_RES_isError(chunkRes));
        if (ZL_RES_isError(chunkRes)) {
            break;
        }
        const DCTX_FrameChunkInfo chunk = ZL_RES_value(chunkRes);
        const DFH_Struct* const dfh     = DCtx_getFrameHeader(dctx.get());
        EXPECT_NE(dfh, nullptr);
        if (dfh != nullptr) {
            const auto* const thBase = reinterpret_cast<const std::byte*>(
                    frame.data() + offset + chunk.chunkHeaderSize);
            for (size_t n = 0; n < VECTOR_SIZE(dfh->nodes); ++n) {
                const DFH_NodeInfo& node = VECTOR_AT(dfh->nodes, n);
                if (node.trpid.trt == trt_standard
                    && node.trpid.trid == ZL_StandardTransformID_divide_by) {
                    streams.codecHeader.assign(
                            thBase + node.trhStart,
                            thBase + node.trhStart + node.trhSize);
                }
            }
        }
        offset += chunk.chunkSize;
    }
    return streams;
}

template std::vector<uint8_t>
makeDivisibleValues<uint8_t>(size_t, uint8_t, unsigned);
template std::vector<uint16_t>
makeDivisibleValues<uint16_t>(size_t, uint16_t, unsigned);
template std::vector<uint32_t>
makeDivisibleValues<uint32_t>(size_t, uint32_t, unsigned);
template std::vector<uint64_t>
makeDivisibleValues<uint64_t>(size_t, uint64_t, unsigned);

template std::string encodeDivideBySerialFrame<uint8_t>(
        const std::vector<uint8_t>&,
        std::optional<uint64_t>,
        bool,
        bool);
template std::string encodeDivideBySerialFrame<uint16_t>(
        const std::vector<uint16_t>&,
        std::optional<uint64_t>,
        bool,
        bool);
template std::string encodeDivideBySerialFrame<uint32_t>(
        const std::vector<uint32_t>&,
        std::optional<uint64_t>,
        bool,
        bool);
template std::string encodeDivideBySerialFrame<uint64_t>(
        const std::vector<uint64_t>&,
        std::optional<uint64_t>,
        bool,
        bool);

} // namespace openzl::gpu::test
