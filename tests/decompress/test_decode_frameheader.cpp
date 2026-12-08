// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>
#include <stdio.h>
#include <initializer_list>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "openzl/common/assertion.h"
#include "openzl/common/errors_internal.h"
#include "openzl/common/logging.h"
#include "openzl/decompress/dctx2.h"
#include "openzl/decompress/decode_frameheader.h"
#include "openzl/zl_common_types.h"
#include "openzl/zl_compress.h"
#include "openzl/zl_compressor.h"
#include "openzl/zl_data.h"
#include "openzl/zl_decompress.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_opaque_types.h"
#include "openzl/zl_public_nodes.h"
#include "openzl/zl_version.h"
#include "tests/utils.h" // @manual

using namespace ::testing;

// push @nbInputs random serial strings of size @inputSizeEach through a concat
// + zstd graph
static std::string randomCompress(
        size_t nbInputs,
        size_t inputSizeEach,
        std::string_view comment = {})
{
    // TODO(T210132483): use generalized rand input generator
    const auto genRand = [](size_t size, long seed) -> std::string {
        std::mt19937 gen(seed);
        std::uniform_int_distribution<> dis(0, 255);
        std::string s(size, 0);
        for (size_t i = 0; i < size; ++i) {
            s[i] = (char)dis(gen);
        }
        return s;
    };

    std::vector<std::string> inputs;
    long seed = 142;
    for (size_t i = 0; i < nbInputs; ++i) {
        inputs.push_back(genRand(inputSizeEach, seed++));
    }
    std::vector<ZL_TypedRef*> inputRefs;
    for (auto& s : inputs) {
        inputRefs.push_back(ZL_TypedRef_createSerial(s.data(), s.size()));
    }
    std::vector<const ZL_TypedRef*> constInputRefs;
    for (auto& ref : inputRefs) {
        constInputRefs.push_back(ref);
    }

    size_t const totalInputSize = std::accumulate(
            inputs.begin(), inputs.end(), 0ul, [](auto acc, const auto& s) {
                return acc + s.size();
            });
    size_t dstCap = ZL_COMPRESSBOUND_UNGUARDED(totalInputSize);
    std::string dst(dstCap, 0);

    ZL_CCtx* cctx = ZL_CCtx_create();
    ZL_REQUIRE_NN(cctx);
    ZL_Compressor* cgraph = ZL_Compressor_create();
    ZL_REQUIRE_NN(cgraph);
    ZL_REQUIRE_SUCCESS(ZL_Compressor_setParameter(
            cgraph, ZL_CParam_formatVersion, ZL_MAX_FORMAT_VERSION));

    const ZL_GraphID successors[2] = { ZL_GRAPH_COMPRESS_GENERIC,
                                       ZL_GRAPH_COMPRESS_GENERIC };
    const auto gid                 = ZL_Compressor_registerStaticGraph_fromNode(
            cgraph, ZL_NODE_CONCAT_SERIAL, successors, 2);

    ZL_REQUIRE_SUCCESS(ZL_Compressor_selectStartingGraphID(cgraph, gid));
    ZL_REQUIRE_SUCCESS(ZL_CCtx_refCompressor(cctx, cgraph));
    if (!comment.empty()) {
        ZL_REQUIRE_SUCCESS(
                ZL_CCtx_addHeaderComment(cctx, comment.data(), comment.size()));
    }

    // TODO(T210132483): add to ZStrongTest fixture
    ZL_Report const r = ZL_CCtx_compressMultiTypedRef(
            cctx,
            dst.data(),
            dst.size(),
            constInputRefs.data(),
            constInputRefs.size());

    printf("%s\n", ZL_ErrorCode_toString(ZL_errorCode(r)));
    fflush(stdout);
    ZL_REQUIRE(!ZL_isError(r));

    for (auto ref : inputRefs) {
        ZL_TypedRef_free(ref);
    }
    ZL_Compressor_free(cgraph);
    ZL_CCtx_free(cctx);
    return dst;
}

TEST(DecodeFrameheaderTest, NbOutputsTest)
{
    std::string c1 = randomCompress(1, 1000);
    auto rep       = ZL_getNumOutputs(c1.data(), c1.size());
    EXPECT_EQ(ZL_isError(rep), false);
    ASSERT_EQ(ZL_validResult(rep), 1ul);

    std::string c3 = randomCompress(3, 4000);
    rep            = ZL_getNumOutputs(c3.data(), c3.size());
    EXPECT_EQ(ZL_isError(rep), false);
    ASSERT_EQ(ZL_validResult(rep), 3ul);

    std::string c5 = randomCompress(5, 2000);
    rep            = ZL_getNumOutputs(c5.data(), c5.size());
    EXPECT_EQ(ZL_isError(rep), false);
    ASSERT_EQ(ZL_validResult(rep), 5ul);

    std::string c10 = randomCompress(10, 1000);
    rep             = ZL_getNumOutputs(c10.data(), c10.size());
    EXPECT_EQ(ZL_isError(rep), false);
    ASSERT_EQ(ZL_validResult(rep), 10ul);
}

TEST(DecodeFrameheaderTest, FrameInfoNeedsOnlyTheFrameHeader)
{
    // A caller can read the frame header alone, for example from device
    // memory. This fails if decoding the header reads past its end.
    for (size_t const nbOutputs : { 1, 3, 15 }) {
        std::string const compressed = randomCompress(nbOutputs, 100);
        ZL_Report const headerSize =
                ZL_getHeaderSize(compressed.data(), compressed.size());
        ASSERT_FALSE(ZL_isError(headerSize));

        ZL_FrameInfo* const exact = ZL_FrameInfo_create(
                compressed.data(), ZL_validResult(headerSize));
        ZL_FrameInfo* const truncated = ZL_FrameInfo_create(
                compressed.data(), ZL_validResult(headerSize) - 1);

        EXPECT_NE(exact, nullptr) << nbOutputs << " outputs";
        EXPECT_EQ(truncated, nullptr) << nbOutputs << " outputs";
        ZL_FrameInfo_free(exact);
        ZL_FrameInfo_free(truncated);
    }
}

TEST(DecodeFrameheaderTest, InitDCtxOwnsIndependentFrameMetadataCopy)
{
    constexpr size_t kNumOutputs        = 3;
    constexpr size_t kOutputSize        = 4000;
    constexpr std::string_view kComment = "copied frame metadata";
    std::string compressed = randomCompress(kNumOutputs, kOutputSize, kComment);
    ZL_FrameInfo* frameInfo =
            ZL_FrameInfo_create(compressed.data(), compressed.size());
    ASSERT_NE(frameInfo, nullptr);

    ZL_DCtx* dctx = ZL_DCtx_create();
    ASSERT_NE(dctx, nullptr);
    ZL_Report const setResult = DCTX_initFromFrameInfo(dctx, frameInfo);
    ZL_FrameInfo_free(frameInfo);

    // This fails under ASAN if DCTX_initFromFrameInfo borrows or shallow-copies
    // dynamically allocated frame metadata from the now-freed source.
    EXPECT_FALSE(ZL_isError(setResult));
    if (!ZL_isError(setResult)) {
        DFH_Struct const* dfh = DCtx_getFrameHeader(dctx);
        ASSERT_NE(dfh, nullptr);
        EXPECT_EQ(dfh->formatVersion, ZL_MAX_FORMAT_VERSION);
        EXPECT_EQ(
                ZL_validResult(ZL_FrameInfo_getNumOutputs(dfh->frameinfo)),
                kNumOutputs);
        for (size_t output = 0; output < kNumOutputs; ++output) {
            EXPECT_EQ(
                    ZL_validResult(ZL_FrameInfo_getOutputType(
                            dfh->frameinfo, static_cast<int>(output))),
                    ZL_Type_serial);
            EXPECT_EQ(
                    ZL_validResult(ZL_FrameInfo_getDecompressedSize(
                            dfh->frameinfo, static_cast<int>(output))),
                    kOutputSize);
            EXPECT_EQ(
                    ZL_validResult(ZL_FrameInfo_getNumElts(
                            dfh->frameinfo, static_cast<int>(output))),
                    kOutputSize);
        }
        ZL_Comment const comment =
                ZL_RES_value(ZL_FrameInfo_getComment(dfh->frameinfo));
        EXPECT_EQ(
                std::string_view(
                        static_cast<const char*>(comment.data), comment.size),
                kComment);
    }
    ZL_DCtx_free(dctx);
}
