// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <cstdint>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#define HUF_STATIC_LINKING_ONLY
#include "openzl/fse/huf.h"

#include "openzl/codecs/entropy/encode_entropy_binding.h"
#include "openzl/codecs/zl_entropy.h"
#include "openzl/compress/private_nodes.h"
#include "openzl/shared/histogram.h"
#include "openzl/zl_compress.h"
#include "openzl/zl_compressor.h"
#include "openzl/zl_compressor_serialization.h"
#include "openzl/zl_decompress.h"

namespace {

// Copy params of the full size of what these ids carry, with content that
// disagrees with the input. A node that took them would encode with them, so
// a fix that only checks the size still fails the round trip below.
struct BogusParams {
    ZL_Histogram8 histogram;
    HUF_CElt ctable[HUF_CTABLE_SIZE_ST(HUF_SYMBOLVALUE_MAX)];

    BogusParams() : histogram{}, ctable{}
    {
        // Two symbols, ten elements: the input has seven symbols and 4096.
        histogram.base.total        = 10;
        histogram.base.maxSymbol    = 1;
        histogram.base.largestCount = 5;
        histogram.base.elementSize  = 1;
        histogram.base.cardinality  = 2;
        histogram.base.count[0]     = 5;
        histogram._count[0]         = 5;
        // A plausible header -- table log 11 over the whole byte alphabet --
        // over codes that are all empty.
        uint8_t* const header = (uint8_t*)&ctable[0];
        header[0]             = 11;
        header[1]             = 255;
    }
};

ZL_NodeID const kHuffmanNode =
        ZL_MAKE_NODE_ID(ZL_PrivateStandardNodeID_huffman_v2);
ZL_NodeID const kPivcoNode = ZL_NODE_PIVCO_HUFFMAN;

ZL_GraphID
graphWithCopyParam(ZL_Compressor* compressor, int paramId, ZL_NodeID codec)
{
    static BogusParams const bogus;
    bool const isHistogram = paramId == ENTROPY_HISTORAM_PID;

    ZL_CopyParam const copyParam = {
        .paramId  = paramId,
        .paramPtr = isHistogram ? (const void*)&bogus.histogram
                                : (const void*)bogus.ctable,
        .paramSize =
                isHistogram ? sizeof(bogus.histogram) : sizeof(bogus.ctable),
    };
    ZL_LocalParams localParams          = {};
    localParams.copyParams.copyParams   = &copyParam;
    localParams.copyParams.nbCopyParams = 1;
    ZL_NodeParameters params            = {};
    params.localParams                  = &localParams;

    ZL_RESULT_OF(ZL_NodeID)
    const node = ZL_Compressor_parameterizeNode(compressor, codec, &params);
    EXPECT_FALSE(ZL_RES_isError(node));
    ZL_GraphID const successors[2] = { ZL_GRAPH_STORE, ZL_GRAPH_STORE };
    return ZL_Compressor_registerStaticGraph_fromNode(
            compressor, ZL_RES_value(node), successors, 2);
}

/// Serializes @p compressor and loads the blob into @p loaded, so that the
/// copy parameter reaches the node from a serialized compressor rather than
/// from direct parameterization. That is the route the graded finding rests
/// on: a deserialized compressor carries the blob as a copy parameter.
void roundTripCompressor(ZL_Compressor* compressor, ZL_Compressor* loaded)
{
    std::unique_ptr<ZL_CompressorSerializer, void (*)(ZL_CompressorSerializer*)>
            serializer(
                    ZL_CompressorSerializer_create(),
                    ZL_CompressorSerializer_free);
    ASSERT_NE(serializer.get(), nullptr);
    void* blob  = nullptr;
    size_t size = 0;
    ASSERT_FALSE(ZL_isError(ZL_CompressorSerializer_serialize(
            serializer.get(), compressor, &blob, &size)));
    ASSERT_GT(size, 0u);

    std::unique_ptr<
            ZL_CompressorDeserializer,
            void (*)(ZL_CompressorDeserializer*)>
            deserializer(
                    ZL_CompressorDeserializer_create(),
                    ZL_CompressorDeserializer_free);
    ASSERT_NE(deserializer.get(), nullptr);
    ASSERT_FALSE(ZL_isError(ZL_CompressorDeserializer_deserialize(
            deserializer.get(), loaded, blob, size, nullptr, 0)));
}

/// Compresses with a node carrying a full-size bogus copy parameter under
/// @p paramId and requires the frame to decompress back to the input, which
/// it can only do if the node ignored the parameter. With @p serialized, the
/// compressor is serialized and loaded back first.
void compressWithCopyParam(
        int paramId,
        ZL_NodeID codec = kHuffmanNode,
        bool serialized = false)
{
    std::unique_ptr<ZL_Compressor, void (*)(ZL_Compressor*)> compressor(
            ZL_Compressor_create(), ZL_Compressor_free);
    ASSERT_NE(compressor.get(), nullptr);

    ZL_GraphID const graph =
            graphWithCopyParam(compressor.get(), paramId, codec);
    ASSERT_NE(graph.gid, ZL_GRAPH_ILLEGAL.gid);
    ASSERT_FALSE(ZL_isError(
            ZL_Compressor_selectStartingGraphID(compressor.get(), graph)));

    std::unique_ptr<ZL_Compressor, void (*)(ZL_Compressor*)> loaded(
            ZL_Compressor_create(), ZL_Compressor_free);
    ZL_Compressor* used = compressor.get();
    if (serialized) {
        ASSERT_NE(loaded.get(), nullptr);
        ASSERT_NO_FATAL_FAILURE(
                roundTripCompressor(compressor.get(), loaded.get()));
        used = loaded.get();
    }

    // Skewed enough that the Huffman node is worth running.
    std::vector<uint8_t> src(4096);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = (uint8_t)(i % 7);
    }
    std::vector<uint8_t> dst(ZL_compressBound(src.size()));

    std::unique_ptr<ZL_CCtx, void (*)(ZL_CCtx*)> cctx(
            ZL_CCtx_create(), ZL_CCtx_free);
    ASSERT_NE(cctx.get(), nullptr);
    ASSERT_FALSE(ZL_isError(ZL_CCtx_setParameter(
            cctx.get(), ZL_CParam_formatVersion, ZL_MAX_FORMAT_VERSION)));
    ASSERT_FALSE(ZL_isError(ZL_CCtx_refCompressor(cctx.get(), used)));

    ZL_Report const report = ZL_CCtx_compress(
            cctx.get(), dst.data(), dst.size(), src.data(), src.size());
    ASSERT_FALSE(ZL_isError(report));

    std::vector<uint8_t> out(src.size());
    ZL_Report const dReport = ZL_decompress(
            out.data(), out.size(), dst.data(), ZL_validResult(report));
    ASSERT_FALSE(ZL_isError(dReport));
    EXPECT_EQ(out, src);
}

TEST(EntropyParamsReferenceTest, IgnoresHistogramCopyParam)
{
    compressWithCopyParam(ENTROPY_HISTORAM_PID);
}

TEST(EntropyParamsReferenceTest, IgnoresHufCTableCopyParam)
{
    compressWithCopyParam(ENTROPY_HUF_CTABLE_PID);
}

// The pivco Huffman node reads the same two parameters.
TEST(EntropyParamsReferenceTest, PivcoIgnoresHistogramCopyParam)
{
    compressWithCopyParam(ENTROPY_HISTORAM_PID, kPivcoNode);
}

TEST(EntropyParamsReferenceTest, PivcoIgnoresHufCTableCopyParam)
{
    compressWithCopyParam(ENTROPY_HUF_CTABLE_PID, kPivcoNode);
}

// The same four cases through serialize and deserialize: the route the
// graded finding rests on, where the blob becomes a copy parameter.
TEST(EntropyParamsReferenceTest, SerializedIgnoresHistogramCopyParam)
{
    compressWithCopyParam(ENTROPY_HISTORAM_PID, kHuffmanNode, true);
}

TEST(EntropyParamsReferenceTest, SerializedIgnoresHufCTableCopyParam)
{
    compressWithCopyParam(ENTROPY_HUF_CTABLE_PID, kHuffmanNode, true);
}

TEST(EntropyParamsReferenceTest, SerializedPivcoIgnoresHistogramCopyParam)
{
    compressWithCopyParam(ENTROPY_HISTORAM_PID, kPivcoNode, true);
}

TEST(EntropyParamsReferenceTest, SerializedPivcoIgnoresHufCTableCopyParam)
{
    compressWithCopyParam(ENTROPY_HUF_CTABLE_PID, kPivcoNode, true);
}

// The entropy graph hands both parameters down as ref params; this is the
// path the copy-param cases must leave untouched.
TEST(EntropyParamsReferenceTest, UsesRefParamsFromTheEntropyGraph)
{
    std::unique_ptr<ZL_Compressor, void (*)(ZL_Compressor*)> compressor(
            ZL_Compressor_create(), ZL_Compressor_free);
    ASSERT_NE(compressor.get(), nullptr);
    ASSERT_FALSE(ZL_isError(ZL_Compressor_selectStartingGraphID(
            compressor.get(), ZL_GRAPH_HUFFMAN_PIVCO)));

    std::vector<uint8_t> src(4096);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = (uint8_t)(i % 7);
    }
    std::vector<uint8_t> dst(ZL_compressBound(src.size()));

    std::unique_ptr<ZL_CCtx, void (*)(ZL_CCtx*)> cctx(
            ZL_CCtx_create(), ZL_CCtx_free);
    ASSERT_NE(cctx.get(), nullptr);
    ASSERT_FALSE(ZL_isError(ZL_CCtx_setParameter(
            cctx.get(), ZL_CParam_formatVersion, ZL_MAX_FORMAT_VERSION)));
    ASSERT_FALSE(
            ZL_isError(ZL_CCtx_refCompressor(cctx.get(), compressor.get())));

    ZL_Report const report = ZL_CCtx_compress(
            cctx.get(), dst.data(), dst.size(), src.data(), src.size());
    ASSERT_FALSE(ZL_isError(report));

    std::vector<uint8_t> out(src.size());
    ZL_Report const dReport = ZL_decompress(
            out.data(), out.size(), dst.data(), ZL_validResult(report));
    ASSERT_FALSE(ZL_isError(dReport));
    EXPECT_EQ(out, src);
}

} // namespace
