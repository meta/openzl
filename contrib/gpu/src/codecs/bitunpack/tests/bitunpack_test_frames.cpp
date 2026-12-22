// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/bitunpack/tests/bitunpack_test_frames.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "contrib/gpu/testkit/frame_verifier.h"
#include "openzl/common/vector.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/CParam.hpp"
#include "openzl/cpp/FrameInfo.hpp"
#include "openzl/cpp/codecs/Bitunpack.hpp"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/decompress/dctx2.h"
#include "openzl/decompress/decode_frameheader.h"
#include "openzl/openzl.hpp"
#include "openzl/zl_data.h"
#include "openzl/zl_decompress.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_graph_api.h"
#include "openzl/zl_localParams.h"
#include "openzl/zl_opaque_types.h"
#include "openzl/zl_reflection.h"
#include "openzl/zl_segmenter.h"
#include "openzl/zl_selector.h"
#include "tests/utils.h"

namespace openzl::gpu::test {
namespace {

constexpr int kDisableMinStreamSize = -1;
constexpr int kNumChunksParamId     = 0;
constexpr int kChunkBytesParamId    = 1;

size_t bitunpackCompressCapacity(size_t serialSize)
{
    // Bitunpack with nbBits == 1 expands 1 serial byte into 8 numeric bytes,
    // which exceeds ZL_COMPRESSBOUND_UNGUARDED(serialSize).
    return 8u * serialSize + ZL_COMPRESSBOUND_UNGUARDED(serialSize);
}

ZL_Report bitunpackSegmenterFn(ZL_Segmenter* sctx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(sctx);
    ZL_ERR_IF_NE(ZL_Segmenter_numInputs(sctx), size_t{ 1 }, parameter_invalid);
    const ZL_IntParam numChunksParam =
            ZL_Segmenter_getLocalIntParam(sctx, kNumChunksParamId);
    ZL_ERR_IF_EQ(
            numChunksParam.paramId, ZL_LP_INVALID_PARAMID, parameter_invalid);
    ZL_ERR_IF_LT(numChunksParam.paramValue, 1, parameter_invalid);
    const size_t numChunks = static_cast<size_t>(numChunksParam.paramValue);

    const ZL_GraphIDList customGraphs = ZL_Segmenter_getCustomGraphs(sctx);
    ZL_ERR_IF_NE(customGraphs.nbGraphIDs, numChunks, parameter_invalid);
    ZL_ERR_IF_NULL(customGraphs.graphids, parameter_invalid);

    for (size_t i = 0; i < numChunks; ++i) {
        const ZL_IntParam chunkParam = ZL_Segmenter_getLocalIntParam(
                sctx, kChunkBytesParamId + static_cast<int>(i));
        ZL_ERR_IF_EQ(
                chunkParam.paramId, ZL_LP_INVALID_PARAMID, parameter_invalid);
        ZL_ERR_IF_LT(chunkParam.paramValue, 0, parameter_invalid);
        size_t chunkBytes = static_cast<size_t>(chunkParam.paramValue);
        const ZL_Report chunkReport = ZL_Segmenter_processChunk(
                sctx, &chunkBytes, 1, customGraphs.graphids[i], nullptr);
        if (ZL_isError(chunkReport)) {
            return chunkReport;
        }
    }
    return ZL_returnSuccess();
}

} // namespace

std::string makeBitunpackInputBytes(
        size_t nbElts,
        int nbBits,
        unsigned seed,
        bool nonZeroTailBits)
{
    if (nbBits <= 0) {
        return {};
    }
    const size_t totalBits = nbElts * static_cast<size_t>(nbBits);
    const size_t numBytes  = (totalBits + 7u) / 8u;
    std::string out(numBytes, '\0');
    std::mt19937 rng(seed);
    std::uniform_int_distribution<unsigned> dist(0, 255);
    for (size_t i = 0; i < numBytes; ++i) {
        out[i] = static_cast<char>(dist(rng));
    }
    // EI_bitunpack unpacks floor(numBytes * 8 / nbBits) elements and treats
    // only the remaining (numBytes * 8) % nbBits bits as trailing tail bits.
    const size_t remNbBits = (numBytes * 8u) % static_cast<size_t>(nbBits);
    if (remNbBits > 0 && remNbBits < 8u && numBytes > 0) {
        const uint8_t lowMask =
                static_cast<uint8_t>((1u << (8u - remNbBits)) - 1u);
        uint8_t last = static_cast<uint8_t>(out.back()) & lowMask;
        if (nonZeroTailBits) {
            const uint8_t remMask =
                    static_cast<uint8_t>((1u << remNbBits) - 1u);
            uint8_t remBits = static_cast<uint8_t>(dist(rng)) & remMask;
            if (remBits == 0) {
                remBits = 1;
            }
            last |= static_cast<uint8_t>(
                    static_cast<unsigned>(remBits) << (8u - remNbBits));
        }
        out.back() = static_cast<char>(last);
    }
    return out;
}

std::string mintBitunpackFrame(
        const std::string& serialBytes,
        int nbBits,
        int formatVersion,
        ZL_TernaryParam compressedChecksum,
        ZL_TernaryParam contentChecksum)
{
    Compressor compressor;
    const GraphID graph =
            nodes::Bitunpack{ nbBits }(compressor, graphs::Store{}());
    compressor.selectStartingGraph(graph);

    CCtx cctx;
    cctx.refCompressor(compressor);
    cctx.setParameter(CParam::FormatVersion, formatVersion);
    cctx.setParameter(CParam::StoreOnExpansion, ZL_TernaryParam_disable);
    cctx.setParameter(CParam::MinStreamSize, kDisableMinStreamSize);
    cctx.setParameter(CParam::CompressedChecksum, compressedChecksum);
    cctx.setParameter(CParam::ContentChecksum, contentChecksum);

    const Input input =
            Input::refSerial(serialBytes.data(), serialBytes.size());
    std::string frame(bitunpackCompressCapacity(serialBytes.size()), '\0');
    frame.resize(cctx.compress(frame, poly::span<const Input>{ &input, 1 }));

    EXPECT_TRUE(
            testkit::frameHasExactlyCodecs(
                    frame,
                    { ZL_StandardTransformID_bitunpack,
                      ZL_StandardTransformID_convert_num_to_serial_le }));
    return frame;
}

std::string mintBitunpackMultiChunkFrame(
        const std::string& serialBytes,
        const std::vector<size_t>& chunkByteSizes,
        const std::vector<int>& chunkNbBits)
{
    if (chunkByteSizes.size() != chunkNbBits.size()) {
        ADD_FAILURE() << "chunkByteSizes.size() (" << chunkByteSizes.size()
                      << ") != chunkNbBits.size() (" << chunkNbBits.size()
                      << ")";
        return {};
    }
    const size_t numChunks = chunkByteSizes.size();
    Compressor compressor;
    std::vector<ZL_GraphID> graphs;
    graphs.reserve(numChunks);
    std::vector<ZL_IntParam> intParams;
    intParams.reserve(numChunks + 1);
    intParams.push_back(
            ZL_IntParam{ kNumChunksParamId, static_cast<int>(numChunks) });
    for (size_t i = 0; i < numChunks; ++i) {
        graphs.push_back(
                nodes::Bitunpack{ chunkNbBits[i] }(
                        compressor, graphs::Store{}()));
        intParams.push_back(
                ZL_IntParam{ kChunkBytesParamId + static_cast<int>(i),
                             static_cast<int>(chunkByteSizes[i]) });
    }

    ZL_LocalParams localParams{};
    localParams.intParams.intParams   = intParams.data();
    localParams.intParams.nbIntParams = intParams.size();

    const ZL_Type inputTypeMask = ZL_Type_serial;
    ZL_SegmenterDesc desc{};
    desc.name                = "bitunpack_test_multichunk";
    desc.segmenterFn         = bitunpackSegmenterFn;
    desc.inputTypeMasks      = &inputTypeMask;
    desc.numInputs           = 1;
    desc.lastInputIsVariable = false;
    desc.customGraphs        = graphs.data();
    desc.numCustomGraphs     = graphs.size();
    desc.localParams         = localParams;

    const GraphID segmenter =
            ZL_Compressor_registerSegmenter(compressor.get(), &desc);
    EXPECT_TRUE(ZL_GraphID_isValid(segmenter));
    compressor.selectStartingGraph(segmenter);

    CCtx cctx;
    cctx.refCompressor(compressor);
    cctx.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    cctx.setParameter(CParam::StoreOnExpansion, ZL_TernaryParam_disable);
    cctx.setParameter(CParam::MinStreamSize, kDisableMinStreamSize);

    const Input input =
            Input::refSerial(serialBytes.data(), serialBytes.size());
    std::string frame(bitunpackCompressCapacity(serialBytes.size()), '\0');
    frame.resize(cctx.compress(frame, poly::span<const Input>{ &input, 1 }));
    return frame;
}

BitunpackEncodedRun extractBitunpackRun(const std::string& frame)
{
    const std::unique_ptr<ZL_ReflectionCtx, void (*)(ZL_ReflectionCtx*)> rctx{
        ZL_ReflectionCtx_create(), ZL_ReflectionCtx_free
    };
    if (rctx == nullptr
        || ZL_isError(ZL_ReflectionCtx_setCompressedFrame(
                rctx.get(), frame.data(), frame.size()))) {
        ADD_FAILURE() << "cannot reflect bitunpack frame";
        return {};
    }

    BitunpackEncodedRun out;
    const size_t numCodecs =
            ZL_ReflectionCtx_getNumCodecs_lastChunk(rctx.get());
    for (size_t i = 0; i < numCodecs; ++i) {
        const ZL_CodecInfo* const codec =
                ZL_ReflectionCtx_getCodec_lastChunk(rctx.get(), i);
        if (!ZL_CodecInfo_isStandardCodec(codec)
            || ZL_CodecInfo_getCodecID(codec)
                    != ZL_StandardTransformID_bitunpack) {
            continue;
        }
        // ZL_CodecInfo_getHeaderPtr uses frameHeaderSize without
        // chunkHeaderSize on chunked frames, so read the exact transform header
        // from DCTX_prepareFrameChunk (matching GPU planning).
        FrameInfo frameInfo{ std::string_view{ frame } };
        const ZL_Report headerSizeReport =
                ZL_getHeaderSize(frame.data(), frame.size());
        EXPECT_FALSE(ZL_isError(headerSizeReport));
        if (!ZL_isError(headerSizeReport)) {
            DCtx dctx;
            EXPECT_FALSE(ZL_isError(ZL_DCtx_setParameter(
                    dctx.get(),
                    ZL_DParam_enableCodecFusion,
                    ZL_TernaryParam_disable)));
            EXPECT_FALSE(ZL_isError(
                    DCTX_initFromFrameInfo(dctx.get(), frameInfo.get())));
            size_t offset = ZL_validResult(headerSizeReport);
            while (offset < frame.size()
                   && static_cast<unsigned char>(frame[offset]) != 0) {
                const ZL_RESULT_OF(DCTX_FrameChunkInfo) chunkRes =
                        DCTX_prepareFrameChunk(
                                dctx.get(), frame.data(), frame.size(), offset);
                EXPECT_FALSE(ZL_RES_isError(chunkRes));
                if (ZL_RES_isError(chunkRes)) {
                    break;
                }
                const DCTX_FrameChunkInfo chunk = ZL_RES_value(chunkRes);
                const DFH_Struct* const dfh = DCtx_getFrameHeader(dctx.get());
                if (dfh != nullptr) {
                    const size_t thBase = offset + chunk.chunkHeaderSize;
                    for (size_t n = 0; n < VECTOR_SIZE(dfh->nodes); ++n) {
                        const DFH_NodeInfo& node = VECTOR_AT(dfh->nodes, n);
                        if (node.trpid.trt == trt_standard
                            && node.trpid.trid
                                    == ZL_StandardTransformID_bitunpack) {
                            const auto* const thPtr =
                                    reinterpret_cast<const std::byte*>(
                                            frame.data() + thBase
                                            + node.trhStart);
                            out.codecHeader.assign(thPtr, thPtr + node.trhSize);
                            break;
                        }
                    }
                }
                offset += chunk.chunkSize;
            }
        }
        EXPECT_EQ(ZL_CodecInfo_getNumOutputs(codec), 1u);
        const ZL_DataInfo* const stream = ZL_CodecInfo_getOutput(codec, 0);
        EXPECT_EQ(ZL_DataInfo_getType(stream), ZL_Type_numeric);
        out.numElts        = ZL_DataInfo_getNumElts(stream);
        out.eltWidth       = ZL_DataInfo_getEltWidth(stream);
        const size_t bytes = ZL_DataInfo_getContentSize(stream);
        const auto* const ptr =
                static_cast<const std::byte*>(ZL_DataInfo_getDataPtr(stream));
        if (bytes > 0 && ptr != nullptr) {
            out.numericBytes.assign(ptr, ptr + bytes);
        }
        return out;
    }
    ADD_FAILURE() << "bitunpack codec (34) not found in reflected frame";
    return out;
}

} // namespace openzl::gpu::test
