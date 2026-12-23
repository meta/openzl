// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <stddef.h>
#include <stdint.h>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "openzl/codecs/lz/common_lz_dict.h"
#include "openzl/codecs/zl_lz.h"
#include "openzl/codecs/zl_store.h"
#include "openzl/common/wire_format.h"
#include "openzl/dict/bundle.h"
#include "openzl/dict/dict.h"
#include "openzl/dict/dict_constants.h"
#include "openzl/zl_compress.h"
#include "openzl/zl_compressor.h"
#include "openzl/zl_decompress.h"
#include "openzl/zl_dictloader.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_opaque_types.h"
#include "openzl/zl_version.h"

#include "openzl/cpp/CCtx.hpp"
#include "openzl/cpp/CParam.hpp"
#include "openzl/cpp/Compressor.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl {
namespace {

using DCtxPtr   = std::unique_ptr<ZL_DCtx, decltype(&ZL_DCtx_free)>;
using LoaderPtr = std::unique_ptr<
        ZL_FatBundleDictLoader,
        decltype(&ZL_FatBundleDictLoader_free)>;

std::string randomBytes(std::mt19937& rng, size_t size)
{
    std::uniform_int_distribution<int> byte(0, 255);
    std::string out(size, '\0');
    for (auto& c : out) {
        c = static_cast<char>(byte(rng));
    }
    return out;
}

/// Builds an input out of chunks of @p history, so it is only compressible by
/// referencing the history.
std::string
inputFromHistory(std::mt19937& rng, const std::string& history, size_t size)
{
    constexpr size_t kChunkSize = 48;
    std::uniform_int_distribution<size_t> start(0, history.size() - kChunkSize);
    std::string out;
    while (out.size() < size) {
        out += history.substr(start(rng), kChunkSize);
    }
    out.resize(size);
    return out;
}

std::vector<uint8_t> packLzDict(ZL_DictID dictID, const std::string& history)
{
    std::vector<uint8_t> content(ZL_LzDictContent_packedSize(history.size()));
    EXPECT_EQ(
            ZL_LzDictContent_pack(
                    content.data(),
                    content.size(),
                    history.data(),
                    history.size()),
            content.size());

    std::vector<uint8_t> packed(ZL_DICT_HEADER_SIZE + content.size());
    ZL_Report const report = Dict_pack(
            packed.data(),
            packed.size(),
            dictID,
            ZL_StandardTransformID_lz,
            /* isCustomCodec */ false,
            content.data(),
            content.size());
    EXPECT_FALSE(ZL_isError(report));
    packed.resize(ZL_validResult(report));
    return packed;
}

std::vector<uint8_t> packFatBundle(const std::vector<uint8_t>& packedDict)
{
    const void* dictPtr = packedDict.data();
    size_t dictSize     = packedDict.size();
    std::vector<uint8_t> fatBundle(
            ZL_BUNDLE_HEADER_SIZE + ZL_UNIQUE_ID_SIZE + dictSize);
    ZL_Report const report = ZL_DictBundle_packFatBundle(
            fatBundle.data(), fatBundle.size(), &dictPtr, &dictSize, 1);
    EXPECT_FALSE(ZL_isError(report));
    fatBundle.resize(ZL_validResult(report));
    return fatBundle;
}

class LzDictIntegrationTest : public testing::Test {
   protected:
    void SetUp() override
    {
        std::mt19937 rng(0x12D1C7);
        history_ = randomBytes(rng, 16 << 10);
        input_   = inputFromHistory(rng, history_, 12 << 10);

        ZL_DictID dictID   = {};
        dictID.id.bytes[0] = 0x1D;
        fatBundle_         = packFatBundle(packLzDict(dictID, history_));

        ZL_NodeParameters const params = { .dictID = dictID };
        auto const node                = ZL_Compressor_parameterizeNode(
                dictCompressor_.get(), ZL_NODE_LZ, &params);
        ASSERT_FALSE(ZL_RES_isError(node));
        // Validating the starting graph requires the bundle to be loaded.
        ASSERT_FALSE(ZL_isError(ZL_Compressor_loadDictBundle(
                dictCompressor_.get(), fatBundle_.data(), fatBundle_.size())));
        selectLzGraph(dictCompressor_, ZL_RES_value(node));

        selectLzGraph(noDictCompressor_, ZL_NODE_LZ);
    }

    static void selectLzGraph(Compressor& compressor, ZL_NodeID lzNode)
    {
        ZL_GraphID const graph = compressor.buildStaticGraph(
                lzNode,
                { ZL_GRAPH_STORE,
                  ZL_GRAPH_STORE,
                  ZL_GRAPH_STORE,
                  ZL_GRAPH_STORE });
        compressor.selectStartingGraph(graph);
    }

    std::string compress(
            Compressor& compressor,
            const std::string& input,
            int formatVersion = ZL_MAX_FORMAT_VERSION)
    {
        CCtx cctx;
        cctx.refCompressor(compressor);
        cctx.setParameter(CParam::FormatVersion, formatVersion);
        std::string compressed(ZL_COMPRESSBOUND(input.size()), '\0');
        compressed.resize(cctx.compressSerial(
                poly::span<char>(compressed.data(), compressed.size()), input));
        return compressed;
    }

    ZL_Report decompress(
            ZL_DCtx* dctx,
            const std::string& compressed,
            std::string& output)
    {
        return ZL_DCtx_decompress(
                dctx,
                output.data(),
                output.size(),
                compressed.data(),
                compressed.size());
    }

    LoaderPtr createLoader()
    {
        LoaderPtr loader(
                ZL_FatBundleDictLoader_create(), &ZL_FatBundleDictLoader_free);
        EXPECT_NE(loader, nullptr);
        EXPECT_FALSE(ZL_isError(ZL_FatBundleDictLoader_loadFatBundle(
                loader.get(), fatBundle_.data(), fatBundle_.size())));
        return loader;
    }

    std::string history_;
    std::string input_;
    std::vector<uint8_t> fatBundle_;
    Compressor dictCompressor_;
    Compressor noDictCompressor_;
};

TEST_F(LzDictIntegrationTest, RoundTripsWithStandardLoader)
{
    std::string const compressed = compress(dictCompressor_, input_);

    // The standard LZ materializer is registered by default, so no custom
    // materializer is needed on the loader.
    LoaderPtr loader = createLoader();
    DCtxPtr dctx(ZL_DCtx_create(), &ZL_DCtx_free);
    ZL_DCtx_refDictLoader(
            dctx.get(), ZL_FatBundleDictLoader_getDictLoader(loader.get()));

    std::string decompressed(input_.size(), '\0');
    ZL_Report const report = decompress(dctx.get(), compressed, decompressed);
    ASSERT_FALSE(ZL_isError(report))
            << ZL_ErrorCode_toString(ZL_errorCode(report));
    EXPECT_EQ(ZL_validResult(report), input_.size());
    EXPECT_EQ(decompressed, input_);
}

TEST_F(LzDictIntegrationTest, DictImprovesCompression)
{
    size_t const withDict = compress(dictCompressor_, input_).size();
    size_t const noDict   = compress(noDictCompressor_, input_).size();
    EXPECT_LT(withDict * 2, noDict);
}

TEST_F(LzDictIntegrationTest, DecompressWithoutDictLoaderFails)
{
    std::string const compressed = compress(dictCompressor_, input_);

    DCtxPtr dctx(ZL_DCtx_create(), &ZL_DCtx_free);
    std::string decompressed(input_.size(), '\0');
    EXPECT_TRUE(ZL_isError(decompress(dctx.get(), compressed, decompressed)));
}

TEST_F(LzDictIntegrationTest, InputStartingWithHistorySuffixRoundTrips)
{
    // The first match reaches back from the start of the input into the end of
    // the history, and continues into the input.
    std::string input = history_.substr(history_.size() - 100);
    input += input;
    input += input_;
    std::string const compressed = compress(dictCompressor_, input);

    LoaderPtr loader = createLoader();
    DCtxPtr dctx(ZL_DCtx_create(), &ZL_DCtx_free);
    ZL_DCtx_refDictLoader(
            dctx.get(), ZL_FatBundleDictLoader_getDictLoader(loader.get()));

    std::string decompressed(input.size(), '\0');
    ASSERT_FALSE(ZL_isError(decompress(dctx.get(), compressed, decompressed)));
    EXPECT_EQ(decompressed, input);
}

TEST_F(LzDictIntegrationTest, DictRequiresLzDictFormatVersion)
{
    EXPECT_ANY_THROW(
            compress(dictCompressor_, input_, ZL_LZ_DICT_VERSION_MIN - 1));
    EXPECT_NO_THROW(
            compress(noDictCompressor_, input_, ZL_LZ_DICT_VERSION_MIN - 1));
}

TEST(LzDictContentTest, RejectsInvalidContent)
{
    ZL_LzDict dict;
    uint8_t const tooShort[2] = {};
    EXPECT_FALSE(ZL_LzDictContent_parse(tooShort, sizeof(tooShort), &dict));

    uint8_t badVersion[ZL_LZ_DICT_CONTENT_HEADER_SIZE + 1] = { 0xFF };
    EXPECT_FALSE(ZL_LzDictContent_parse(badVersion, sizeof(badVersion), &dict));
}

TEST(LzDictContentTest, PackParseRoundTrips)
{
    std::string const history = "some history bytes";
    std::vector<uint8_t> content(ZL_LzDictContent_packedSize(history.size()));
    ASSERT_EQ(
            ZL_LzDictContent_pack(
                    content.data(),
                    content.size(),
                    history.data(),
                    history.size()),
            content.size());

    ZL_LzDict dict;
    ASSERT_TRUE(ZL_LzDictContent_parse(content.data(), content.size(), &dict));
    EXPECT_EQ(
            std::string(
                    reinterpret_cast<const char*>(dict.history),
                    dict.historySize),
            history);
}

} // namespace
} // namespace openzl
