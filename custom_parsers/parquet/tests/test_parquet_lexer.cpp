// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <arrow/api.h>    // @manual
#include <arrow/io/api.h> // @manual
#include <parquet/arrow/writer.h>
#include <parquet/exception.h>
#include <stdint.h>

#include <vector>

#include <gtest/gtest.h>

#include <string>
#include "custom_parsers/parquet/parquet_graph.h"
#include "custom_parsers/parquet/parquet_lexer.h"
#include "custom_parsers/parquet/tests/test_utils.h"
#include "openzl/common/errors_internal.h"
#include "openzl/shared/mem.h"
#include "openzl/shared/xxhash.h"
#include "openzl/zl_compress.h"
#include "openzl/zl_compressor.h"
#include "openzl/zl_decompress.h"

namespace zstrong {
namespace parquet {
namespace testing {

namespace {
std::shared_ptr<arrow::Table> generate_table(bool nullable = true)
{
    auto i64array = to_arrow_array<int64_t>({ 100, 200, 300, 400, 500 });
    auto strarray = to_arrow_array<std::string>(
            { "hello", "world", "my", "name", "is" });

    std::shared_ptr<arrow::Schema> schema = arrow::schema(
            { arrow::field("int", arrow::int64(), nullable),
              arrow::field("str", arrow::utf8(), nullable) });

    return arrow::Table::Make(schema, { i64array, strarray });
}

std::shared_ptr<arrow::Table> generate_nested_table()
{
    // Top-Level Int Column
    auto i64array = to_arrow_array<int64_t>({ 100, 200, 300, 400, 500 });

    // Nested Struct Column
    auto i128 = arrow::fixed_size_binary(16);
    auto level2_t =
            arrow::struct_({ { "int", arrow::int32() }, { "struct", i128 } });
    auto level1_t =
            arrow::struct_({ { "str", arrow::utf8() }, { "2", level2_t } });
    std::shared_ptr<arrow::Schema> schema = arrow::schema(
            { arrow::field("int", arrow::int64()),
              arrow::field("1", level1_t) });

    // Fill in level 2
    auto i32array = to_arrow_array<int32_t>({ 1, 2, 3, 4, 5 });
    std::string i128data(16, 'a');
    auto i128array = to_arrow_array(
            { i128data, i128data, i128data, i128data, i128data }, 16);

    auto level2 = std::make_shared<arrow::StructArray>(arrow::StructArray(
            level2_t, 5, { i32array, i128array }, nullptr, 0, 0));

    // Fill in level 1
    auto strarray = to_arrow_array<std::string>(
            { "hello", "world", "my", "name", "is" });
    auto level1 = std::make_shared<arrow::StructArray>(arrow::StructArray(
            level1_t, 5, { strarray, level2 }, nullptr, 0, 0));

    // Create table from top-level columns
    return arrow::Table::Make(schema, { i64array, level1 });
}

struct Column {
    std::vector<std::string> path;
    ZL_Type dataType;
    size_t dataWidth;
};

uint32_t getTag(const std::vector<std::string>& path)
{
    XXH3_state_t state;
    XXH3_64bits_reset(&state);
    for (const auto& str : path) {
        size_t len = str.size();
        XXH3_64bits_update(&state, str.data(), len);
        XXH3_64bits_update(&state, &len, sizeof(size_t));
    }
    XXH64_hash_t result = XXH3_64bits_digest(&state);
    return (uint32_t)result;
}

void validateTokens(
        const std::vector<ZL_ParquetToken>& tokens,
        const std::string& input,
        const std::vector<Column>& columns,
        size_t num_row_groups)
{
    int i = 0;
    // Magic
    EXPECT_EQ(tokens.at(i).type, ZL_ParquetTokenType_Magic);

    // Data Headers + Pages
    for (size_t rg = 0; rg < num_row_groups; rg++) {
        for (size_t j = 0; j < columns.size(); j++) {
            i++;
            EXPECT_EQ(tokens.at(i).type, ZL_ParquetTokenType_PageHeader);
            i++;
            auto& token    = tokens.at(i);
            auto& expected = columns.at(j);
            EXPECT_EQ(token.type, ZL_ParquetTokenType_DataPage);
            EXPECT_EQ(token.tag, getTag(expected.path));
            EXPECT_EQ(token.dataType, expected.dataType);
            EXPECT_EQ(token.dataWidth, expected.dataWidth);
            EXPECT_EQ(token.size % token.dataWidth, 0);
        }
    }
    // Footer
    i++;
    EXPECT_EQ(tokens.at(i).type, ZL_ParquetTokenType_Footer);

    // Token sizes should add up to the input size
    auto sum = 0;
    for (auto const& token : tokens) {
        sum += token.size;
        EXPECT_NE(token.ptr, nullptr);
    }
    EXPECT_EQ(sum, input.size());
}
} // namespace

TEST(ParquetLexerTest, TestInitValidParquet)
{
    auto lexer = ZL_ParquetLexer_create();
    EXPECT_NE(lexer, nullptr);

    auto input = to_canonical_parquet(generate_table(), 3);

    ZL_REQUIRE_SUCCESS(
            ZL_ParquetLexer_init(lexer, input.data(), input.size(), nullptr));

    ZL_ParquetLexer_free(lexer);
}

TEST(ParquetLexerTest, TestInitNonParquet)
{
    auto lexer = ZL_ParquetLexer_create();
    EXPECT_NE(lexer, nullptr);
    std::string input = "hello world";

    EXPECT_TRUE(ZL_isError(
            ZL_ParquetLexer_init(lexer, input.data(), input.size(), nullptr)));

    ZL_ParquetLexer_free(lexer);
}

TEST(ParquetLexerTest, TestInitInvalidMetadataSize)
{
    auto lexer = ZL_ParquetLexer_create();
    EXPECT_NE(lexer, nullptr);

    auto input = to_canonical_parquet(generate_table(), 3);

    ZL_writeLE32(
            input.data() + (input.size() - 8),
            std::numeric_limits<uint32_t>::max());

    EXPECT_TRUE(ZL_isError(
            ZL_ParquetLexer_init(lexer, input.data(), input.size(), nullptr)));

    ZL_ParquetLexer_free(lexer);
}

TEST(ParquetLexerTest, TestLexValidParquet)
{
    auto lexer = ZL_ParquetLexer_create();
    EXPECT_NE(lexer, nullptr);

    auto input = to_canonical_parquet(generate_table(), 3);

    ZL_REQUIRE_SUCCESS(
            ZL_ParquetLexer_init(lexer, input.data(), input.size(), nullptr));

    auto tokens = std::vector<ZL_ParquetToken>(15);

    auto const res =
            ZL_ParquetLexer_lex(lexer, tokens.data(), tokens.size(), nullptr);
    EXPECT_FALSE(ZL_isError(res));
    EXPECT_TRUE(ZL_ParquetLexer_finished(lexer));
    auto const numTokens = ZL_validResult(res);
    EXPECT_LT(numTokens, tokens.size());
    tokens.resize(numTokens);

    std::vector<Column> columns = { { { "int" }, ZL_Type_numeric, 8 },
                                    { { "str" }, ZL_Type_serial, 1 } };

    validateTokens(tokens, input, columns, 2);

    ZL_ParquetLexer_free(lexer);
}

TEST(ParquetLexerTest, TestLexRequiredParquet)
{
    auto lexer = ZL_ParquetLexer_create();
    EXPECT_NE(lexer, nullptr);

    auto input = to_canonical_parquet(generate_table(false /* nullable */), 3);

    ZL_REQUIRE_SUCCESS(
            ZL_ParquetLexer_init(lexer, input.data(), input.size(), nullptr));

    auto tokens = std::vector<ZL_ParquetToken>(15);

    auto const res =
            ZL_ParquetLexer_lex(lexer, tokens.data(), tokens.size(), nullptr);
    EXPECT_FALSE(ZL_isError(res));
    EXPECT_TRUE(ZL_ParquetLexer_finished(lexer));
    auto const numTokens = ZL_validResult(res);
    EXPECT_LT(numTokens, tokens.size());
    tokens.resize(numTokens);

    std::vector<Column> columns = { { { "int" }, ZL_Type_numeric, 8 },
                                    { { "str" }, ZL_Type_serial, 1 } };

    validateTokens(tokens, input, columns, 2);

    ZL_ParquetLexer_free(lexer);
}

TEST(ParquetLexerTest, TestLexNestedParquet)
{
    auto lexer = ZL_ParquetLexer_create();
    EXPECT_NE(lexer, nullptr);

    auto input = to_canonical_parquet(generate_nested_table(), 3);

    ZL_REQUIRE_SUCCESS(
            ZL_ParquetLexer_init(lexer, input.data(), input.size(), nullptr));

    auto tokens = std::vector<ZL_ParquetToken>(20);

    auto const res =
            ZL_ParquetLexer_lex(lexer, tokens.data(), tokens.size(), nullptr);
    EXPECT_FALSE(ZL_isError(res));
    EXPECT_TRUE(ZL_ParquetLexer_finished(lexer));
    auto const numTokens = ZL_validResult(res);
    EXPECT_LT(numTokens, tokens.size());
    tokens.resize(numTokens);

    std::vector<Column> columns = {
        { { "int" }, ZL_Type_numeric, 8 },
        { { "1", "str" }, ZL_Type_serial, 1 },
        { { "1", "2", "int" }, ZL_Type_numeric, 4 },
        { { "1", "2", "struct" }, ZL_Type_struct, 16 }
    };

    validateTokens(tokens, input, columns, 2);

    ZL_ParquetLexer_free(lexer);
}
/**
 * The parquet graph compresses a real file end to end. The chunk size is
 * small enough to force several chunks, so the segmenter hands the graph a
 * token list per chunk through the reference parameter the graph accepts.
 */
TEST(ParquetGraphParamTest, RoundTripsThroughTheRegisteredGraph)
{
    const auto input = to_canonical_parquet(generate_table(), 3);

    ZL_Compressor* const compressor = ZL_Compressor_create();
    ASSERT_NE(compressor, nullptr);
    const ZL_GraphID graph = ZL_Parquet_registerGraph_withChunkSize(
            compressor, ZL_GRAPH_STORE, 1024);
    ASSERT_NE(graph.gid, ZL_GRAPH_ILLEGAL.gid);
    ASSERT_FALSE(
            ZL_isError(ZL_Compressor_selectStartingGraphID(compressor, graph)));
    ASSERT_FALSE(ZL_isError(ZL_Compressor_setParameter(
            compressor, ZL_CParam_formatVersion, ZL_MAX_FORMAT_VERSION)));

    std::string compressed(ZL_compressBound(input.size()) + 4096, '\0');
    ZL_CCtx* const cctx = ZL_CCtx_create();
    ASSERT_NE(cctx, nullptr);
    ASSERT_FALSE(ZL_isError(ZL_CCtx_refCompressor(cctx, compressor)));
    ASSERT_FALSE(ZL_isError(ZL_CCtx_setParameter(
            cctx, ZL_CParam_formatVersion, ZL_MAX_FORMAT_VERSION)));
    const ZL_Report cReport = ZL_CCtx_compress(
            cctx,
            compressed.data(),
            compressed.size(),
            input.data(),
            input.size());
    ASSERT_FALSE(ZL_isError(cReport)) << "compression through the graph failed";
    compressed.resize(ZL_validResult(cReport));

    std::string decompressed(input.size(), '\0');
    const ZL_Report dReport = ZL_decompress(
            decompressed.data(),
            decompressed.size(),
            compressed.data(),
            compressed.size());
    ASSERT_FALSE(ZL_isError(dReport));
    EXPECT_EQ(ZL_validResult(dReport), input.size());
    EXPECT_EQ(decompressed, input);

    ZL_CCtx_free(cctx);
    ZL_Compressor_free(compressor);
}

/**
 * A chunk size of 1 byte puts each token in its own segment, including
 * segments that hold only a data page. The graph's metadata arrays need
 * nbTokens + 1 entries for those segments: index 0 is the header stream
 * and each data page takes the next index.
 */
TEST(ParquetGraphParamTest, RoundTripsWithDataPageOnlySegments)
{
    const auto input = to_canonical_parquet(generate_table(), 3);

    ZL_Compressor* const compressor = ZL_Compressor_create();
    ASSERT_NE(compressor, nullptr);
    const ZL_GraphID graph = ZL_Parquet_registerGraph_withChunkSize(
            compressor, ZL_GRAPH_STORE, 1);
    ASSERT_NE(graph.gid, ZL_GRAPH_ILLEGAL.gid);
    ASSERT_FALSE(
            ZL_isError(ZL_Compressor_selectStartingGraphID(compressor, graph)));
    ASSERT_FALSE(ZL_isError(ZL_Compressor_setParameter(
            compressor, ZL_CParam_formatVersion, ZL_MAX_FORMAT_VERSION)));

    std::string compressed(ZL_compressBound(input.size()) + 4096, '\0');
    ZL_CCtx* const cctx = ZL_CCtx_create();
    ASSERT_NE(cctx, nullptr);
    ASSERT_FALSE(ZL_isError(ZL_CCtx_refCompressor(cctx, compressor)));
    ASSERT_FALSE(ZL_isError(ZL_CCtx_setParameter(
            cctx, ZL_CParam_formatVersion, ZL_MAX_FORMAT_VERSION)));
    const ZL_Report cReport = ZL_CCtx_compress(
            cctx,
            compressed.data(),
            compressed.size(),
            input.data(),
            input.size());
    ASSERT_FALSE(ZL_isError(cReport)) << "compression through the graph failed";
    compressed.resize(ZL_validResult(cReport));

    std::string decompressed(input.size(), '\0');
    const ZL_Report dReport = ZL_decompress(
            decompressed.data(),
            decompressed.size(),
            compressed.data(),
            compressed.size());
    ASSERT_FALSE(ZL_isError(dReport));
    EXPECT_EQ(ZL_validResult(dReport), input.size());
    EXPECT_EQ(decompressed, input);

    ZL_CCtx_free(cctx);
    ZL_Compressor_free(compressor);
}

/**
 * The parquet graph's token list points into the input buffer, so only a
 * reference parameter can supply it. A copy parameter's payload is bytes
 * from whoever built the compressor, including one rebuilt from a blob.
 */
TEST(ParquetGraphParamTest, TokensFromCopyParamAreRefused)
{
    // A plausible lexed token list: one data page.
    // A pointer the graph must never follow: one byte of heap, so reading
    // the 64-byte token through it over-reads the allocation.
    const std::vector<char> scratch(1, 'z');
    ZL_ParquetToken token{};
    token.ptr       = scratch.data();
    token.size      = 64;
    token.type      = ZL_ParquetTokenType_DataPage;
    token.tag       = 0;
    token.dataType  = ZL_Type_serial;
    token.dataWidth = 1;

    ZL_Compressor* const compressor = ZL_Compressor_create();
    ASSERT_NE(compressor, nullptr);
    const ZL_GraphID parquetGraph =
            ZL_Parquet_registerGraph(compressor, ZL_GRAPH_STORE);
    ASSERT_NE(parquetGraph.gid, ZL_GRAPH_ILLEGAL.gid);

    // Parameterize the inner graph directly with the tokens as a COPY
    // parameter, the shape a serialized compressor carries.
    const ZL_GraphID inner =
            ZL_Compressor_getGraph(compressor, "Parquet Graph");
    ASSERT_NE(inner.gid, ZL_GRAPH_ILLEGAL.gid);
    // ZL_PARQUET_TOKENS_PID, private to parquet_graph.c:14.
    const ZL_CopyParam copyParam     = { .paramId   = 1,
                                         .paramPtr  = &token,
                                         .paramSize = sizeof(token) };
    const ZL_LocalParams localParams = {
        .copyParams = { .copyParams = &copyParam, .nbCopyParams = 1 }
    };
    const ZL_GraphID clustering          = ZL_GRAPH_STORE;
    const ZL_ParameterizedGraphDesc desc = { .graph          = inner,
                                             .customGraphs   = &clustering,
                                             .nbCustomGraphs = 1,
                                             .localParams    = &localParams };
    const ZL_GraphID parameterized =
            ZL_Compressor_registerParameterizedGraph(compressor, &desc);
    ASSERT_NE(parameterized.gid, ZL_GRAPH_ILLEGAL.gid);
    ASSERT_FALSE(ZL_isError(
            ZL_Compressor_selectStartingGraphID(compressor, parameterized)));
    ASSERT_FALSE(ZL_isError(ZL_Compressor_setParameter(
            compressor, ZL_CParam_formatVersion, ZL_MAX_FORMAT_VERSION)));

    const std::string input(64, 'p');
    std::string output(ZL_compressBound(input.size()) + 4096, '\0');
    ZL_CCtx* const cctx = ZL_CCtx_create();
    ASSERT_NE(cctx, nullptr);
    ASSERT_FALSE(ZL_isError(ZL_CCtx_refCompressor(cctx, compressor)));
    ASSERT_FALSE(ZL_isError(ZL_CCtx_setParameter(
            cctx, ZL_CParam_formatVersion, ZL_MAX_FORMAT_VERSION)));
    const ZL_Report report = ZL_CCtx_compress(
            cctx, output.data(), output.size(), input.data(), input.size());

    // The graph must refuse the parameter, not merely fail somewhere.
    ASSERT_TRUE(ZL_isError(report));
    EXPECT_EQ(ZL_errorCode(report), ZL_ErrorCode_graphParameter_invalid);

    ZL_CCtx_free(cctx);
    ZL_Compressor_free(compressor);
}

} // namespace testing
} // namespace parquet
} // namespace zstrong
