// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <stdint.h>
#include <stdlib.h>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "openzl/codecs/zl_conversion.h"
#include "openzl/codecs/zl_dispatch.h"
#include "openzl/codecs/zl_store.h"
#include "openzl/codecs/zl_tokenize.h"
#include "openzl/common/errors_internal.h"
#include "openzl/shared/a1cbor.h"
#include "openzl/zl_compress.h"
#include "openzl/zl_compressor.h"
#include "openzl/zl_compressor_serialization.h"
#include "openzl/zl_data.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_errors_types.h"
#include "openzl/zl_graph_api.h"
#include "openzl/zl_localParams.h"
#include "openzl/zl_opaque_types.h"
#include "openzl/zl_public_nodes.h"
#include "openzl/zl_selector.h"
#include "openzl/zl_unique_id.h"
#include "openzl/zl_version.h"

#include "openzl/common/a1cbor_helpers.h"
#include "openzl/common/allocation.h"
#include "openzl/common/logging.h"
#include "openzl/compress/private_nodes.h"
#include "openzl/cpp/Compressor.hpp"
#include "openzl/cpp/Exception.hpp"

#include "tests/datagen/random_producer/PRNGWrapper.h"
#include "tests/datagen/structures/CompressorProducer.h"

using namespace ::testing;

namespace openzl {
namespace tests {

namespace {

datagen::CompressorProducer makeCompressorProducer()
{
    auto gen = std::make_shared<std::mt19937>(0xdeadbeef);
    auto rw  = std::make_shared<datagen::PRNGWrapper>(gen);
    return datagen::CompressorProducer{ rw };
}

struct ZS2_Compressor_Deleter {
    void operator()(ZL_Compressor* compressor)
    {
        ZL_Compressor_free(compressor);
    }
};

/**
 * Custom deleter for buffers allocated with malloc.
 *
 * This deleter is used with smart pointers to properly free memory that was
 * allocated with malloc or similar C allocation functions. The default deleter
 * would call delete, which is incorrect for malloc'd memory and would cause
 * undefined behavior. This deleter ensures free() is called instead.
 */
struct MallocedBuffer_Deleter {
    void operator()(const char* buf)
    {
        free((void*)(uintptr_t)buf);
    }
};

struct ZL_CompressorSerializer_Deleter {
    void operator()(ZL_CompressorSerializer* serializer)
    {
        ZL_CompressorSerializer_free(serializer);
    }
};

struct ZS2_TypedRef_Deleter {
    void operator()(ZL_TypedRef* ref)
    {
        ZL_TypedRef_free(ref);
    }
};

struct ZS2_CCtx_Deleter {
    void operator()(ZL_CCtx* cctx)
    {
        ZL_CCtx_free(cctx);
    }
};

struct ZL_CompressorDeserializer_Deleter {
    void operator()(ZL_CompressorDeserializer* deserializer)
    {
        ZL_CompressorDeserializer_free(deserializer);
    }
};

class CompressorSerializationTest : public Test {
   protected:
    void SetUp() override
    {
        compressor_ = std::unique_ptr<ZL_Compressor, ZS2_Compressor_Deleter>{
            ZL_Compressor_create()
        };
        materialized_ = std::unique_ptr<ZL_Compressor, ZS2_Compressor_Deleter>{
            ZL_Compressor_create()
        };
    }

    std::unique_ptr<ZL_Compressor, ZS2_Compressor_Deleter> compressor_;
    std::unique_ptr<ZL_Compressor, ZS2_Compressor_Deleter> materialized_;
};

struct SerialiedGraphBundle {
    std::unique_ptr<ZL_CompressorSerializer, ZL_CompressorSerializer_Deleter>
            serializer;
    std::string_view serialized;
};

std::shared_ptr<const std::string_view> serialize(
        const ZL_Compressor* const compressor)
{
    std::unique_ptr<ZL_CompressorSerializer, ZL_CompressorSerializer_Deleter>
            serializer{ ZL_CompressorSerializer_create() };
    void* ser_ptr   = NULL;
    size_t ser_size = 0;
    auto ser_res    = ZL_CompressorSerializer_serialize(
            serializer.get(), compressor, &ser_ptr, &ser_size);
    if (ZL_RES_isError(ser_res)) {
        const auto msg = ZL_CompressorSerializer_getErrorContextString(
                serializer.get(), ser_res);
        std::cerr << msg << std::endl;
    }
    ZL_REQUIRE_SUCCESS(ser_res);
    auto bundle = std::make_shared<std::pair<
            std::unique_ptr<
                    ZL_CompressorSerializer,
                    ZL_CompressorSerializer_Deleter>,
            std::string_view>>(
            std::move(serializer),
            std::string_view(static_cast<const char*>(ser_ptr), ser_size));
    auto str_view_ptr = &bundle->second;
    return std::shared_ptr<const std::string_view>(
            std::move(bundle), str_view_ptr);
}

std::shared_ptr<const std::string_view> serialize_to_json(
        const ZL_Compressor* const compressor)
{
    std::unique_ptr<ZL_CompressorSerializer, ZL_CompressorSerializer_Deleter>
            serializer{ ZL_CompressorSerializer_create() };
    void* ser_ptr   = NULL;
    size_t ser_size = 0;
    auto ser_res    = ZL_CompressorSerializer_serializeToJson(
            serializer.get(), compressor, &ser_ptr, &ser_size);
    if (ZL_RES_isError(ser_res)) {
        const auto msg = ZL_CompressorSerializer_getErrorContextString(
                serializer.get(), ser_res);
        std::cerr << msg << std::endl;
    }
    ZL_REQUIRE_SUCCESS(ser_res);
    auto bundle = std::make_shared<std::pair<
            std::unique_ptr<
                    ZL_CompressorSerializer,
                    ZL_CompressorSerializer_Deleter>,
            std::string_view>>(
            std::move(serializer),
            std::string_view(static_cast<const char*>(ser_ptr), ser_size));
    auto str_view_ptr = &bundle->second;
    return std::shared_ptr<const std::string_view>(
            std::move(bundle), str_view_ptr);
}

std::shared_ptr<const std::string_view> convert_to_json(
        const std::shared_ptr<const std::string_view>& serialized)
{
    std::unique_ptr<ZL_CompressorSerializer, ZL_CompressorSerializer_Deleter>
            serializer{ ZL_CompressorSerializer_create() };
    void* dst      = nullptr;
    size_t dstSize = 0;
    ZL_REQUIRE_SUCCESS(ZL_CompressorSerializer_convertToJson(
            serializer.get(),
            &dst,
            &dstSize,
            serialized->data(),
            serialized->size()));

    auto bundle = std::make_shared<std::pair<
            std::unique_ptr<
                    ZL_CompressorSerializer,
                    ZL_CompressorSerializer_Deleter>,
            std::string_view>>(
            std::move(serializer),
            std::string_view(static_cast<const char*>(dst), dstSize));
    auto str_view_ptr = &bundle->second;
    return std::shared_ptr<const std::string_view>(
            std::move(bundle), str_view_ptr);
}

void deserialize(
        const std::shared_ptr<const std::string_view>& serialized,
        ZL_Compressor* const materialized,
        const std::vector<uint8_t>& fatBundle = {})
{
    std::unique_ptr<
            ZL_CompressorDeserializer,
            ZL_CompressorDeserializer_Deleter>
            deserializer{ ZL_CompressorDeserializer_create() };
    auto des_res = ZL_CompressorDeserializer_deserialize(
            deserializer.get(),
            materialized,
            serialized->data(),
            serialized->size(),
            fatBundle.empty() ? nullptr : fatBundle.data(),
            fatBundle.size());
    if (ZL_RES_isError(des_res)) {
        const auto msg = ZL_CompressorDeserializer_getErrorContextString(
                deserializer.get(), des_res);
        std::cerr << msg << std::endl;
    }
    ZL_REQUIRE_SUCCESS(des_res);
}

ZL_CompressorDeserializer_Dependencies get_deps(
        const std::shared_ptr<const std::string_view>& serialized,
        const ZL_Compressor* const materialized)
{
    std::unique_ptr<
            ZL_CompressorDeserializer,
            ZL_CompressorDeserializer_Deleter>
            deserializer{ ZL_CompressorDeserializer_create() };
    auto des_res = ZL_CompressorDeserializer_getDependencies(
            deserializer.get(),
            materialized,
            serialized->data(),
            serialized->size());
    if (ZL_RES_isError(des_res)) {
        const auto msg =
                ZL_CompressorDeserializer_getErrorContextString_fromError(
                        deserializer.get(), ZL_RES_error(des_res));
        std::cerr << msg << std::endl;
    }
    ZL_REQUIRE_SUCCESS(des_res);
    auto deps = ZL_RES_value(des_res);
    // std::cerr << deps.num_graphs << " graphs:" << std::endl;
    // for (size_t j = 0; j < deps.num_graphs; j++) {
    //     std::cerr << "  " << deps.graph_names[j] << std::endl;
    // }
    // std::cerr << deps.num_nodes << " nodes:" << std::endl;
    // for (size_t j = 0; j < deps.num_nodes; j++) {
    //     std::cerr << "  " << deps.node_names[j] << std::endl;
    // }
    return deps;
}

std::string roundtrip(
        const ZL_Compressor* const compressor,
        ZL_Compressor* const materialized,
        const std::vector<uint8_t>& fatBundle = {})
{
    auto ser      = serialize(compressor);
    auto ser_json = serialize_to_json(compressor);
    auto json     = convert_to_json(ser);
    // std::cerr << *json << std::endl;

    EXPECT_EQ(*ser_json, *json);

    deserialize(ser, materialized, fatBundle);
    return std::string{ *json };
}

} // anonymous namespace

TEST_F(CompressorSerializationTest, CustomZstd)
{
    auto compressor = compressor_.get();
    auto zstd_gid   = ZL_Compressor_registerZstdGraph_withLevel(compressor, 1);
    ZL_REQUIRE_SUCCESS(
            ZL_Compressor_selectStartingGraphID(compressor, zstd_gid));

    roundtrip(compressor, materialized_.get());
}

TEST_F(CompressorSerializationTest, Roundtrip)
{
    auto compressor = compressor_.get();
    auto zstd_gid   = ZL_Compressor_registerZstdGraph_withLevel(compressor, 1);

    std::vector<ZL_IntParam> ips;
    std::vector<ZL_CopyParam> cps;
    cps.push_back((ZL_CopyParam){
            .paramId   = 1234,
            .paramPtr  = "foo\0bar",
            .paramSize = 7,
    });
    const auto make_lp = [&]() {
        return (ZL_LocalParams){
            .intParams =
                    (ZL_LocalIntParams){
                            .intParams   = ips.data(),
                            .nbIntParams = ips.size(),
                    },
            .copyParams =
                    (ZL_LocalCopyParams){
                            .copyParams   = cps.data(),
                            .nbCopyParams = cps.size(),
                    },
        };
    };
    auto lp                               = make_lp();
    const ZL_ParameterizedNodeDesc pndesc = {
        .node        = ZL_NODE_ZIGZAG,
        .localParams = &lp,
    };
    auto cp_nid = ZL_Compressor_registerParameterizedNode(compressor, &pndesc);
    EXPECT_NE(cp_nid, ZL_NODE_ILLEGAL);

    ips.push_back((ZL_IntParam){
            .paramId    = 123,
            .paramValue = 5678,
    });
    lp                                     = make_lp();
    const ZL_ParameterizedNodeDesc pndesc2 = {
        .node        = cp_nid,
        .localParams = &lp,
    };
    auto cp_cp_nid =
            ZL_Compressor_registerParameterizedNode(compressor, &pndesc2);
    EXPECT_NE(cp_cp_nid, ZL_NODE_ILLEGAL);

    ZL_REQUIRE_SUCCESS(
            ZL_Compressor_selectStartingGraphID(compressor, zstd_gid));

    roundtrip(compressor, materialized_.get());
}

TEST_F(CompressorSerializationTest,
       DependenciesUseNullBundleIDWhenNoBundleRequired)
{
    auto compressor = compressor_.get();
    auto zstd_gid   = ZL_Compressor_registerZstdGraph_withLevel(compressor, 1);
    ZL_REQUIRE_SUCCESS(
            ZL_Compressor_selectStartingGraphID(compressor, zstd_gid));

    auto deps = get_deps(serialize(compressor), nullptr);

    EXPECT_FALSE(ZL_UniqueID_isValid(&deps.bundle_id.id));
}

TEST_F(CompressorSerializationTest,
       DeserializationRejectsCompressorFromNewerLibraryVersion)
{
    auto compressor = compressor_.get();
    auto zstd_gid   = ZL_Compressor_registerZstdGraph_withLevel(compressor, 1);
    ZL_REQUIRE_SUCCESS(
            ZL_Compressor_selectStartingGraphID(compressor, zstd_gid));
    auto ser = serialize(compressor);

    std::unique_ptr<Arena, decltype(&ALLOC_Arena_freeArena)> arena{
        ALLOC_HeapArena_create(), ALLOC_Arena_freeArena
    };
    A1C_Decoder decoder;
    A1C_Decoder_init(&decoder, A1C_Arena_wrap(arena.get()), {});
    A1C_Item* root = A1C_Decoder_decode(
            &decoder,
            reinterpret_cast<const uint8_t*>(ser->data()),
            ser->size());
    ASSERT_NE(root, nullptr);
    A1C_Item* version = A1C_Map_get_cstr(&root->map, "version");
    ASSERT_NE(version, nullptr);
    // Edit version of serialized compressor in CBOR
    A1C_Item_int64(version, ZL_LIBRARY_VERSION_NUMBER + 1);
    std::string newer(A1C_Item_encodedSize(root), '\0');
    ASSERT_EQ(
            A1C_Item_encode(
                    root,
                    reinterpret_cast<uint8_t*>(newer.data()),
                    newer.size(),
                    nullptr),
            newer.size());

    std::unique_ptr<
            ZL_CompressorDeserializer,
            ZL_CompressorDeserializer_Deleter>
            deserializer{ ZL_CompressorDeserializer_create() };
    auto report = ZL_CompressorDeserializer_deserialize(
            deserializer.get(),
            materialized_.get(),
            newer.data(),
            newer.size(),
            nullptr,
            0);

    ASSERT_TRUE(ZL_isError(report));
    EXPECT_EQ(ZL_RES_code(report), ZL_ErrorCode_formatVersion_unsupported);
    const std::string errorContext =
            ZL_CompressorDeserializer_getErrorContextString(
                    deserializer.get(), report);
    EXPECT_NE(errorContext.find("requires library version"), std::string::npos)
            << errorContext;
}

TEST_F(CompressorSerializationTest, RejectsMismatchedFatBundle)
{
    auto compressorProducer = makeCompressorProducer();
    for (uint32_t i = 0; i < 1000; i++) {
        auto result = compressorProducer.make_multi(1, 1);
        if (result.fatBundle.empty()) {
            continue;
        }

        auto serialized  = serialize(result.full[0].get());
        auto wrongBundle = result.fatBundle;
        wrongBundle[4] ^= 0xff;

        std::unique_ptr<
                ZL_CompressorDeserializer,
                ZL_CompressorDeserializer_Deleter>
                deserializer{ ZL_CompressorDeserializer_create() };
        ZL_Report report = ZL_CompressorDeserializer_deserialize(
                deserializer.get(),
                materialized_.get(),
                serialized->data(),
                serialized->size(),
                wrongBundle.data(),
                wrongBundle.size());

        EXPECT_TRUE(ZL_isError(report));
        EXPECT_EQ(ZL_Compressor_getDictBundleID(materialized_.get()), nullptr);
        return;
    }

    FAIL() << "CompressorProducer did not generate a dict-backed compressor";
}

TEST_F(CompressorSerializationTest, RoundtripRandomGraphs)
{
    auto compressorProducer = makeCompressorProducer();
    for (uint32_t i = 0; i < 1000; i++) {
        auto result        = compressorProducer.make_multi(1, 3);
        auto original      = std::move(result.full[0]);
        auto intermediate1 = std::move(result.base[0]);
        auto intermediate2 = std::move(result.base[1]);
        auto final         = std::move(result.base[2]);
        const auto& fb     = result.fatBundle;

        auto json1 = roundtrip(original.get(), intermediate1.get(), fb);
        auto json2 = roundtrip(intermediate1.get(), intermediate2.get(), fb);
        auto json3 = roundtrip(intermediate2.get(), final.get(), fb);
        (void)json1;
        (void)json2;
        (void)json3;
        // ASSERT_EQ(json2, json3);
        // std::cerr << std::endl;
    }
}

TEST_F(CompressorSerializationTest, GetDepsWithNULL)
{
    auto compressorProducer = makeCompressorProducer();
    for (uint32_t i = 0; i < 1000; i++) {
        auto compressor = compressorProducer.make();
        auto ser        = serialize(compressor.get());
        auto json       = convert_to_json(ser);
        (void)json;
        auto deps = get_deps(ser, NULL);
        (void)deps;
    }
}

TEST_F(CompressorSerializationTest, GetDepsWithCompressor)
{
    auto compressorProducer = makeCompressorProducer();
    for (uint32_t i = 0; i < 1000; i++) {
        auto compressor = compressorProducer.make();
        auto ser        = serialize(compressor.get());
        auto json       = convert_to_json(ser);
        (void)json;
        auto deps = get_deps(ser, compressor_.get());
        (void)deps;
    }
}

TEST_F(CompressorSerializationTest, RejectPrivateStoreAsParameterizedBase)
{
    //     openzl::Compressor compressor;
    //     // Create a parameterize the private serial_store graph and register
    //     it. const ZL_GraphID serialStoreGraph = {
    //         ZL_PrivateStandardGraphID_serial_store
    //     };
    //     const ZL_ParameterizedGraphDesc desc = {
    //         .name           = NULL,
    //         .graph          = serialStoreGraph,
    //         .customGraphs   = NULL,
    //         .nbCustomGraphs = 0,
    //         .customNodes    = NULL,
    //         .nbCustomNodes  = 0,
    //         .localParams    = NULL,
    //     };
    //     auto paramGid =
    //             ZL_Compressor_registerParameterizedGraph(compressor.get(),
    //             &desc);
    //     ASSERT_NE(paramGid.gid, ZL_GRAPH_ILLEGAL.gid);
    //     compressor.selectStartingGraph(paramGid);

    // Deserializing a parameterized private graph should fail. The bytes come
    // from a parameterized serial store graph if successfully executed.
    const unsigned char serializedBytes[] = {
        0xa6, 0x67, 0x76, 0x65, 0x72, 0x73, 0x69, 0x6f, 0x6e, 0x18, 0x68, 0x66,
        0x70, 0x61, 0x72, 0x61, 0x6d, 0x73, 0xa1, 0x70, 0x37, 0x34, 0x33, 0x64,
        0x66, 0x39, 0x34, 0x65, 0x65, 0x34, 0x63, 0x37, 0x38, 0x61, 0x32, 0x61,
        0xa2, 0x64, 0x69, 0x6e, 0x74, 0x73, 0xa0, 0x65, 0x62, 0x6c, 0x6f, 0x62,
        0x73, 0xa0, 0x65, 0x6e, 0x6f, 0x64, 0x65, 0x73, 0xa0, 0x66, 0x67, 0x72,
        0x61, 0x70, 0x68, 0x73, 0xa1, 0x78, 0x19, 0x7a, 0x6c, 0x2e, 0x70, 0x72,
        0x69, 0x76, 0x61, 0x74, 0x65, 0x2e, 0x73, 0x65, 0x72, 0x69, 0x61, 0x6c,
        0x5f, 0x73, 0x74, 0x6f, 0x72, 0x65, 0x23, 0x30, 0xa5, 0x64, 0x74, 0x79,
        0x70, 0x65, 0x6d, 0x70, 0x61, 0x72, 0x61, 0x6d, 0x65, 0x74, 0x65, 0x72,
        0x69, 0x7a, 0x65, 0x64, 0x64, 0x62, 0x61, 0x73, 0x65, 0x77, 0x7a, 0x6c,
        0x2e, 0x70, 0x72, 0x69, 0x76, 0x61, 0x74, 0x65, 0x2e, 0x73, 0x65, 0x72,
        0x69, 0x61, 0x6c, 0x5f, 0x73, 0x74, 0x6f, 0x72, 0x65, 0x66, 0x67, 0x72,
        0x61, 0x70, 0x68, 0x73, 0x80, 0x65, 0x6e, 0x6f, 0x64, 0x65, 0x73, 0x80,
        0x66, 0x70, 0x61, 0x72, 0x61, 0x6d, 0x73, 0x70, 0x37, 0x34, 0x33, 0x64,
        0x66, 0x39, 0x34, 0x65, 0x65, 0x34, 0x63, 0x37, 0x38, 0x61, 0x32, 0x61,
        0x65, 0x73, 0x74, 0x61, 0x72, 0x74, 0x78, 0x19, 0x7a, 0x6c, 0x2e, 0x70,
        0x72, 0x69, 0x76, 0x61, 0x74, 0x65, 0x2e, 0x73, 0x65, 0x72, 0x69, 0x61,
        0x6c, 0x5f, 0x73, 0x74, 0x6f, 0x72, 0x65, 0x23, 0x30, 0x6d, 0x67, 0x6c,
        0x6f, 0x62, 0x61, 0x6c, 0x5f, 0x70, 0x61, 0x72, 0x61, 0x6d, 0x73, 0x70,
        0x37, 0x34, 0x33, 0x64, 0x66, 0x39, 0x34, 0x65, 0x65, 0x34, 0x63, 0x37,
        0x38, 0x61, 0x32, 0x61
    };
    std::string serialized(
            reinterpret_cast<const char*>(serializedBytes),
            sizeof(serializedBytes));

    openzl::Compressor deserializedCompressor;
    EXPECT_THROW(
            {
                try {
                    deserializedCompressor.deserialize(serialized);
                } catch (const openzl::Exception& e) {
                    std::string msg = e.what();
                    EXPECT_NE(
                            msg.find(
                                    "The private store graph cannot be used as a base graph and parameterized"),
                            std::string::npos);
                    throw;
                }
            },
            openzl::Exception);
}

/**
 * External parsers and tokenizers are function pointers, which are only
 * meaningful within the process that registered them. The nodes that take one
 * must therefore keep it in a reference parameter, which makes the compressor
 * unserializable, rather than in a copy parameter, which would be written into
 * the serialized form and read back as a pointer in another process.
 */
TEST_F(CompressorSerializationTest, ExternalParserNodesAreNotSerializable)
{
    const auto expectUnserializable = [](ZL_Compressor* compressor,
                                         ZL_GraphID graph) {
        ASSERT_FALSE(ZL_isError(
                ZL_Compressor_selectStartingGraphID(compressor, graph)));
        std::unique_ptr<
                ZL_CompressorSerializer,
                ZL_CompressorSerializer_Deleter>
                serializer{ ZL_CompressorSerializer_create() };
        void* ptr         = nullptr;
        size_t size       = 0;
        const auto report = ZL_CompressorSerializer_serialize(
                serializer.get(), compressor, &ptr, &size);
        ASSERT_TRUE(ZL_isError(report));
        EXPECT_EQ(ZL_errorCode(report), ZL_ErrorCode_graph_nonserializable);
    };

    {
        const ZL_NodeID node = ZL_Compressor_registerDispatchNode(
                compressor_.get(),
                [](ZL_DispatchState*, const ZL_Input*) {
                    return ZL_DispatchInstructions{};
                },
                nullptr);
        const ZL_GraphID successors[] = { ZL_GRAPH_STORE,
                                          ZL_GRAPH_STORE,
                                          ZL_GRAPH_STORE };
        expectUnserializable(
                compressor_.get(),
                ZL_Compressor_registerStaticGraph_fromNode(
                        compressor_.get(), node, successors, 3));
    }
    {
        auto compressor =
                std::unique_ptr<ZL_Compressor, ZS2_Compressor_Deleter>{
                    ZL_Compressor_create()
                };
        expectUnserializable(
                compressor.get(),
                ZL_Compressor_registerCustomTokenizeGraph(
                        compressor.get(),
                        ZL_Type_struct,
                        [](ZL_CustomTokenizeState*, const ZL_Input*) {
                            return ZL_returnSuccess();
                        },
                        nullptr,
                        ZL_GRAPH_STORE,
                        ZL_GRAPH_STORE));
    }
    {
        const ZL_NodeID node = ZL_Compressor_registerConvertSerialToStringNode(
                materialized_.get(),
                [](ZL_SetStringLensState*, const ZL_Input*) {
                    return ZL_SetStringLensInstructions{ nullptr, 0 };
                },
                nullptr);
        expectUnserializable(
                materialized_.get(),
                ZL_Compressor_registerStaticGraph_fromNode1o(
                        materialized_.get(), node, ZL_GRAPH_STORE));
    }
}

/**
 * A compressor serialized before these callbacks moved to reference
 * parameters carries them as copy parameters, and a caller can set a copy
 * parameter of the same ID directly. Neither may be read back as a pointer:
 * the component must ignore it rather than cast and dereference it.
 */
TEST_F(CompressorSerializationTest, LegacyCopyParamIsNotReadAsPointer)
{
    struct Case {
        const char* name;
        ZL_NodeID node;
        int paramId;
        size_t nbSuccessors;
        // Sized as the descriptor this component used to cast the parameter
        // to, so that a size check alone would still admit the parameter and
        // hand its contents to the component.
        std::vector<uint8_t> param;
        bool compressMustFail;
    };

    // A parser or tokenizer descriptor: a function pointer and an opaque
    // pointer, both pointing nowhere valid.
    const auto parserDescriptor = [] {
        const uint64_t words[] = { 0x4141414141414141ULL,
                                   0x4242424242424242ULL };
        const auto* bytes      = reinterpret_cast<const uint8_t*>(words);
        return std::vector<uint8_t>(bytes, bytes + sizeof(words));
    };
    // A ZL_DispatchInstructions: two array pointers, then the counts those
    // arrays are read with.
    const auto dispatchInstructions = [] {
        ZL_DispatchInstructions instructions;
        memset(&instructions, 0, sizeof(instructions));
        const uintptr_t segmentSizes = 0x4141414141414141ULL;
        const uintptr_t tags         = 0x4242424242424242ULL;
        memcpy(&instructions.segmentSizes, &segmentSizes, sizeof(segmentSizes));
        memcpy(&instructions.tags, &tags, sizeof(tags));
        instructions.nbSegments = 4;
        instructions.nbTags     = 4;
        const auto* bytes = reinterpret_cast<const uint8_t*>(&instructions);
        return std::vector<uint8_t>(bytes, bytes + sizeof(instructions));
    };

    // The tokenize node falls back to its built-in tokenizer, so compression
    // succeeds; the parser nodes have no fallback and report the error.
    const Case cases[] = {
        { "setStringLens parser",
          ZL_NODE_SETSTRINGLENS,
          520,
          1,
          parserDescriptor(),
          true },
        { "dispatchN parser",
          ZL_NODE_DISPATCH,
          519,
          3,
          parserDescriptor(),
          true },
        { "dispatchN instructions",
          ZL_NODE_DISPATCH,
          520,
          3,
          dispatchInstructions(),
          true },
        { "tokenize tokenizer",
          ZL_NODE_TOKENIZE_STRUCT,
          1,
          2,
          parserDescriptor(),
          false },
        { "splitN parser",
          ZL_MAKE_NODE_ID(ZL_PrivateStandardNodeID_splitN),
          436,
          1,
          parserDescriptor(),
          true },
    };

    for (const auto& testCase : cases) {
        SCOPED_TRACE(testCase.name);
        // Build the node as a compressor serialized before these callbacks
        // moved would carry it: the standard node holding only the copy
        // parameter, with no reference parameter to recover it from.
        std::unique_ptr<ZL_Compressor, ZS2_Compressor_Deleter> compressor{
            ZL_Compressor_create()
        };

        const ZL_CopyParam copyParam     = { .paramId   = testCase.paramId,
                                             .paramPtr  = testCase.param.data(),
                                             .paramSize = testCase.param.size() };
        const ZL_LocalParams localParams = {
            .copyParams = { .copyParams = &copyParam, .nbCopyParams = 1 }
        };
        const ZL_ParameterizedNodeDesc desc = { .node        = testCase.node,
                                                .localParams = &localParams };
        const ZL_NodeID node = ZL_Compressor_registerParameterizedNode(
                compressor.get(), &desc);
        ASSERT_NE(node.nid, ZL_NODE_ILLEGAL.nid);
        const std::vector<ZL_GraphID> successors(
                testCase.nbSuccessors, ZL_GRAPH_STORE);
        ASSERT_FALSE(ZL_isError(ZL_Compressor_selectStartingGraphID(
                compressor.get(),
                ZL_Compressor_registerStaticGraph_fromNode(
                        compressor.get(),
                        node,
                        successors.data(),
                        successors.size()))));

        // Round-trip it, so the parameter reaches the component from a blob
        // rather than through direct parameterization.
        const auto serialized = serialize(compressor.get());
        std::unique_ptr<ZL_Compressor, ZS2_Compressor_Deleter> loaded{
            ZL_Compressor_create()
        };
        deserialize(serialized, loaded.get());
        ASSERT_FALSE(ZL_isError(ZL_Compressor_setParameter(
                loaded.get(), ZL_CParam_formatVersion, ZL_MAX_FORMAT_VERSION)));

        const std::string input(512, 'x');
        std::string output(ZL_compressBound(input.size()) + 4096, '\0');
        std::unique_ptr<ZL_CCtx, ZS2_CCtx_Deleter> cctx{ ZL_CCtx_create() };
        ASSERT_FALSE(
                ZL_isError(ZL_CCtx_refCompressor(cctx.get(), loaded.get())));
        ASSERT_FALSE(ZL_isError(ZL_CCtx_setParameter(
                cctx.get(), ZL_CParam_formatVersion, ZL_MAX_FORMAT_VERSION)));
        // The tokenize node takes struct input; the others take serial.
        std::unique_ptr<ZL_TypedRef, ZS2_TypedRef_Deleter> typedRef{
            testCase.node.nid == ZL_NODE_TOKENIZE_STRUCT.nid
                    ? ZL_TypedRef_createStruct(
                              input.data(), 2, input.size() / 2)
                    : ZL_TypedRef_createSerial(input.data(), input.size())
        };
        ASSERT_NE(typedRef.get(), nullptr);
        const auto report = ZL_CCtx_compressTypedRef(
                cctx.get(), output.data(), output.size(), typedRef.get());
        if (testCase.compressMustFail) {
            ASSERT_TRUE(ZL_isError(report));
            EXPECT_EQ(ZL_errorCode(report), ZL_ErrorCode_nodeParameter_invalid);
        } else {
            EXPECT_FALSE(ZL_isError(report));
        }
    }
}

namespace {
ZL_GraphID
customSerialSelector(const void*, size_t, const ZL_GraphID*, size_t) noexcept
{
    return ZL_GRAPH_STORE;
}
} // namespace

/**
 * A serial selector's function pointer must not reach the serialized form,
 * and must not be read back out of a copy parameter. A custom selector graph
 * stays serializable: the deserializing compressor re-registers the selector
 * by name, so the graph refers to a live function rather than to bytes from
 * the blob.
 */
TEST_F(CompressorSerializationTest, SerialSelectorPointerIsNotTakenFromParams)
{
    const auto registerSelector = [](ZL_Compressor* compressor) {
        const ZL_SerialSelectorDesc desc = {
            .selector_f = customSerialSelector,
            .name       = "custom_serial_selector",
        };
        return ZL_Compressor_registerSerialSelectorGraph(compressor, &desc);
    };

    const ZL_GraphID base = registerSelector(compressor_.get());
    ASSERT_TRUE(ZL_GraphID_isValid(base));

    // Derive a graph so the selector's own parameters are serialized with it.
    const ZL_GraphID successors[]               = { ZL_GRAPH_STORE };
    const ZL_ParameterizedGraphDesc derivedDesc = { .graph        = base,
                                                    .customGraphs = successors,
                                                    .nbCustomGraphs = 1 };
    const ZL_GraphID derived = ZL_Compressor_registerParameterizedGraph(
            compressor_.get(), &derivedDesc);
    ASSERT_TRUE(ZL_GraphID_isValid(derived));
    ASSERT_FALSE(ZL_isError(
            ZL_Compressor_selectStartingGraphID(compressor_.get(), derived)));

    const auto serialized = serialize(compressor_.get());
    uintptr_t pointerValue;
    const ZL_SerialSelectorFn fn = customSerialSelector;
    memcpy(&pointerValue, &fn, sizeof(pointerValue));
    const std::string_view pointerBytes(
            reinterpret_cast<const char*>(&pointerValue), sizeof(pointerValue));
    EXPECT_EQ(serialized->find(pointerBytes), std::string_view::npos);

    // The derived graph round-trips into a compressor that has the selector
    // registered under the same name, and compresses.
    ASSERT_TRUE(ZL_GraphID_isValid(registerSelector(materialized_.get())));
    std::unique_ptr<
            ZL_CompressorDeserializer,
            ZL_CompressorDeserializer_Deleter>
            deserializer{ ZL_CompressorDeserializer_create() };
    ASSERT_FALSE(ZL_isError(ZL_CompressorDeserializer_deserialize(
            deserializer.get(),
            materialized_.get(),
            serialized->data(),
            serialized->size(),
            nullptr,
            0)));
    ASSERT_FALSE(ZL_isError(ZL_Compressor_setParameter(
            materialized_.get(),
            ZL_CParam_formatVersion,
            ZL_MAX_FORMAT_VERSION)));
    const std::string input(512, 'q');
    std::string output(ZL_compressBound(input.size()) + 4096, '\0');
    std::unique_ptr<ZL_CCtx, ZS2_CCtx_Deleter> cctx{ ZL_CCtx_create() };
    ASSERT_FALSE(
            ZL_isError(ZL_CCtx_refCompressor(cctx.get(), materialized_.get())));
    ASSERT_FALSE(ZL_isError(ZL_CCtx_setParameter(
            cctx.get(), ZL_CParam_formatVersion, ZL_MAX_FORMAT_VERSION)));
    EXPECT_FALSE(ZL_isError(ZL_CCtx_compress(
            cctx.get(),
            output.data(),
            output.size(),
            input.data(),
            input.size())));

    // A copy parameter under the selector's own ID must not be used as the
    // selector function.
    std::unique_ptr<ZL_Compressor, ZS2_Compressor_Deleter> third{
        ZL_Compressor_create()
    };
    ASSERT_FALSE(ZL_isError(ZL_Compressor_setParameter(
            third.get(), ZL_CParam_formatVersion, ZL_MAX_FORMAT_VERSION)));
    const ZL_GraphID thirdBase       = registerSelector(third.get());
    uint64_t foreign[4]              = { 0x4141414141414141ULL, 0, 0, 0 };
    const ZL_CopyParam copyParam     = { .paramId   = 33011,
                                         .paramPtr  = foreign,
                                         .paramSize = sizeof(foreign) };
    const ZL_LocalParams localParams = {
        .copyParams = { .copyParams = &copyParam, .nbCopyParams = 1 }
    };
    const ZL_ParameterizedGraphDesc foreignDesc = { .graph = thirdBase,
                                                    .localParams =
                                                            &localParams };
    const ZL_GraphID parameterized =
            ZL_Compressor_registerParameterizedGraph(third.get(), &foreignDesc);
    ASSERT_TRUE(ZL_GraphID_isValid(parameterized));
    ASSERT_FALSE(ZL_isError(
            ZL_Compressor_selectStartingGraphID(third.get(), parameterized)));
    std::unique_ptr<ZL_CCtx, ZS2_CCtx_Deleter> thirdCctx{ ZL_CCtx_create() };
    ASSERT_FALSE(
            ZL_isError(ZL_CCtx_refCompressor(thirdCctx.get(), third.get())));
    ASSERT_FALSE(ZL_isError(ZL_CCtx_setParameter(
            thirdCctx.get(), ZL_CParam_formatVersion, ZL_MAX_FORMAT_VERSION)));
    // Overriding the selector's parameters drops the reference parameter that
    // carries the function, so the graph reports an error instead of calling
    // anything the copy parameter points at.
    const auto foreignReport = ZL_CCtx_compress(
            thirdCctx.get(),
            output.data(),
            output.size(),
            input.data(),
            input.size());
    ASSERT_TRUE(ZL_isError(foreignReport));
    EXPECT_EQ(ZL_errorCode(foreignReport), ZL_ErrorCode_graph_invalid);
}

/**
 * The blob path for the selector: a derived graph keeps the base's reference
 * parameter, which is not serialized, and the blob supplies only int and copy
 * parameters. A legacy copy parameter under the selector's ID must therefore
 * be ignored in favour of the selector the loading compressor registered
 * under the same name.
 */
TEST_F(CompressorSerializationTest,
       SerialSelectorFromBlobRunsRegisteredSelector)
{
    const auto registerSelector = [](ZL_Compressor* compressor) {
        const ZL_SerialSelectorDesc desc = {
            .selector_f = customSerialSelector,
            .name       = "custom_serial_selector",
        };
        return ZL_Compressor_registerSerialSelectorGraph(compressor, &desc);
    };

    const ZL_GraphID base = registerSelector(compressor_.get());
    ASSERT_TRUE(ZL_GraphID_isValid(base));

    // The derived graph keeps the base's reference parameter, which is how
    // the loading compressor resolves the selector, and adds a legacy copy
    // parameter under the same ID, which is what a blob carries.
    uint64_t foreign[4]          = { 0x4141414141414141ULL, 0, 0, 0 };
    const ZL_CopyParam copyParam = { .paramId   = 33011,
                                     .paramPtr  = foreign,
                                     .paramSize = sizeof(foreign) };
    const ZL_RefParam refParam   = {
          .paramId  = 33011,
          .paramRef = (void const*)customSerialSelector,
    };
    const ZL_LocalParams localParams = {
        .copyParams = { .copyParams = &copyParam, .nbCopyParams = 1 },
        .refParams  = { .refParams = &refParam, .nbRefParams = 1 },
    };
    const ZL_GraphID successors[]               = { ZL_GRAPH_STORE };
    const ZL_ParameterizedGraphDesc derivedDesc = {
        .graph          = base,
        .customGraphs   = successors,
        .nbCustomGraphs = 1,
        .localParams    = &localParams,
    };
    const ZL_GraphID derived = ZL_Compressor_registerParameterizedGraph(
            compressor_.get(), &derivedDesc);
    ASSERT_TRUE(ZL_GraphID_isValid(derived));
    ASSERT_FALSE(ZL_isError(
            ZL_Compressor_selectStartingGraphID(compressor_.get(), derived)));

    const auto serialized = serialize(compressor_.get());

    // The loading compressor has the selector under the same name, so the
    // graph resolves to a live function; the blob's copy parameter must not
    // be used in its place.
    ASSERT_TRUE(ZL_GraphID_isValid(registerSelector(materialized_.get())));
    deserialize(serialized, materialized_.get());
    ASSERT_FALSE(ZL_isError(ZL_Compressor_setParameter(
            materialized_.get(),
            ZL_CParam_formatVersion,
            ZL_MAX_FORMAT_VERSION)));

    const std::string input(512, 'q');
    std::string output(ZL_compressBound(input.size()) + 4096, '\0');
    std::unique_ptr<ZL_CCtx, ZS2_CCtx_Deleter> cctx{ ZL_CCtx_create() };
    ASSERT_FALSE(
            ZL_isError(ZL_CCtx_refCompressor(cctx.get(), materialized_.get())));
    ASSERT_FALSE(ZL_isError(ZL_CCtx_setParameter(
            cctx.get(), ZL_CParam_formatVersion, ZL_MAX_FORMAT_VERSION)));
    EXPECT_FALSE(ZL_isError(ZL_CCtx_compress(
            cctx.get(),
            output.data(),
            output.size(),
            input.data(),
            input.size())));
}

} // namespace tests
} // namespace openzl
