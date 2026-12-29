// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <google/protobuf/util/message_differencer.h>
#include <gtest/gtest.h>
#if defined(ZL_IS_FBCODE) && (ZL_IS_FBCODE == 1)
#    if ZL_FBCODE_IS_RELEASE
#        include "openzl/prod/tools/protobuf/tests/test_schema.pb.h"
#    else
#        include "openzl/dev/tools/protobuf/tests/test_schema.pb.h"
#    endif
#else
#    include "tools/protobuf/tests/test_schema.pb.h"
#endif
#include <unordered_map>
#include "openzl/codecs/zl_clustering.h"
#include "openzl/cpp/Compressor.hpp"
#include "openzl/cpp/codecs/Conversion.hpp"
#include "openzl/cpp/codecs/Delta.hpp"
#include "openzl/cpp/codecs/Tokenize.hpp"
#include "tools/protobuf/ProtoDeserializer.h"
#include "tools/protobuf/ProtoSerializer.h"

using namespace ::testing;
using namespace openzl::protobuf;

namespace {
TestSchema genTestSchema()
{
    TestSchema obj;
    obj.set_optional_int32(1);
    obj.set_optional_int64(2);
    obj.set_optional_uint32(3);
    obj.set_optional_uint64(4);
    obj.set_optional_sint32(5);
    obj.set_optional_sint64(6);
    obj.set_optional_fixed32(7);
    obj.set_optional_fixed64(8);
    obj.set_optional_sfixed32(9);
    obj.set_optional_sfixed64(10);
    obj.set_optional_float(11);
    obj.set_optional_double(12);
    obj.set_optional_bool(true);
    obj.set_optional_string("string");
    obj.set_optional_bytes("bytes");

    // Nested Message
    obj.mutable_optional_nested()->set_optional_int32(13);

    // Enum
    obj.set_optional_enum(EnumSchema::ONE);

    // Repeated Fields
    obj.add_repeated_int32(1);
    obj.add_repeated_int32(2);
    obj.add_repeated_int32(3);

    obj.add_repeated_nested()->set_optional_int32(1);
    obj.add_repeated_nested()->set_optional_int32(2);
    obj.add_repeated_nested()->set_optional_int32(3);
    obj.add_repeated_nested()->set_optional_int32(4);

    obj.add_repeated_enum(EnumSchema::ZERO);
    obj.add_repeated_enum(EnumSchema::ONE);
    return obj;
}
} // namespace

TEST(TestProtoSerializer, BasicRoundTrip)
{
    auto obj = genTestSchema();

    // Serialize
    auto serializer = ProtoSerializer();
    auto serialized = serializer.serialize(obj);

    // Deserialize
    auto deserializer = ProtoDeserializer();
    auto deserialized = deserializer.deserialize<TestSchema>(serialized);

    // Check Round Trip
    EXPECT_TRUE(
            google::protobuf::util::MessageDifferencer::Equivalent(
                    obj, deserialized));
}

TEST(TestProtoSerializer, CustomCompressor)
{
    ProtoSerializer serializer;

    openzl::Compressor compressor;
    compressor.selectStartingGraph(ZL_GRAPH_COMPRESS_GENERIC);
    // disable anti-inflation guard so compressed output differs from STORE
    compressor.setParameter(
            openzl::CParam::StoreOnExpansion, ZL_TernaryParam_disable);
    serializer.setCompressor(std::move(compressor));
    ProtoDeserializer deserializer;

    auto obj          = genTestSchema();
    auto serialized   = serializer.serialize(obj);
    auto deserialized = deserializer.deserialize<TestSchema>(serialized);

    EXPECT_TRUE(
            google::protobuf::util::MessageDifferencer::Equivalent(
                    obj, deserialized));

    openzl::Compressor store;
    store.selectStartingGraph(ZL_GRAPH_STORE);
    serializer.setCompressor(std::move(store));
    auto stored   = serializer.serialize(obj);
    auto destored = deserializer.deserialize<TestSchema>(serialized);

    EXPECT_TRUE(
            google::protobuf::util::MessageDifferencer::Equivalent(
                    obj, destored));
    EXPECT_NE(stored.size(), serialized.size());
}

TEST(TestProtoSerializer, EmptyMessageRoundTrip)
{
    TestSchema empty;
    ProtoSerializer serializer;
    ProtoDeserializer deserializer;

    auto serialized   = serializer.serialize(empty);
    auto deserialized = deserializer.deserialize<TestSchema>(serialized);
    EXPECT_TRUE(
            google::protobuf::util::MessageDifferencer::Equals(
                    empty, deserialized));
}

TEST(TestProtoSerializer, NestedEmptyAndPopulatedMessagesRoundTrip)
{
    TestSchema obj;
    obj.mutable_optional_nested(); // explicitly present empty submessage
    obj.add_repeated_nested();     // empty element 0
    obj.add_repeated_nested()->set_optional_int32(42);
    obj.add_repeated_nested(); // empty element 2
    obj.add_repeated_nested()->set_optional_int32(-7);

    ProtoSerializer serializer;
    ProtoDeserializer deserializer;

    auto serialized   = serializer.serialize(obj);
    auto deserialized = deserializer.deserialize<TestSchema>(serialized);
    EXPECT_TRUE(
            google::protobuf::util::MessageDifferencer::Equals(
                    obj, deserialized));
}

TEST(TestProtoSerializer, TrainingInputsEmitStopSentinelInFieldIdStream)
{
    auto obj = genTestSchema();
    ProtoSerializer serializer;
    auto inputs = serializer.getTrainingInputs(obj);

    ASSERT_GT(inputs.size(), kFirstValueStreamIdx);
    const auto& fieldIds = inputs.at(kFieldIdStreamIdx);
    ASSERT_EQ(fieldIds.type(), openzl::Type::Numeric);
    ASSERT_EQ(fieldIds.eltWidth(), sizeof(uint32_t));
    ASSERT_GT(fieldIds.numElts(), 0u);

    const auto* ids = static_cast<const uint32_t*>(fieldIds.ptr());
    // Root message + 1 optional nested + 4 repeated nested = 6 kStop sentinels.
    size_t stopCount = 0;
    for (size_t i = 0; i < fieldIds.numElts(); ++i) {
        if (ids[i] == kStop) {
            ++stopCount;
        }
    }
    EXPECT_EQ(stopCount, 6u);
    EXPECT_EQ(ids[fieldIds.numElts() - 1], kStop);
}

TEST(TestProtoSerializer, UnknownFieldIdThrows)
{
    TestSchema obj;
    obj.set_optional_int32(123); // field number 1, absent from NestedSchema

    ProtoSerializer serializer;
    ProtoDeserializer deserializer;
    auto serialized = serializer.serialize(obj);

    NestedSchema wrongSchema;
    EXPECT_THROW(
            deserializer.deserialize(serialized, wrongSchema),
            std::runtime_error);
}

TEST(TestProtoSerializer, TrainingInputsUseNativeStringTypePerPath)
{
    auto obj = genTestSchema();
    obj.add_repeated_string("alpha");
    obj.add_repeated_string("");
    obj.add_repeated_string("beta");

    ProtoSerializer serializer;
    auto inputs = serializer.getTrainingInputs(obj);

    std::unordered_map<int, const openzl::Input*> byTag;
    for (const auto& in : inputs) {
        auto tag = in.getIntMetadata(ZL_CLUSTERING_TAG_METADATA_ID);
        ASSERT_TRUE(tag.has_value());
        byTag[*tag] = &in;
    }

    // optional_string (field 14), optional_bytes (field 15), and
    // repeated_string (field 21) each get their own ZL_Type_string stream.
    const auto* optStr = byTag.at(fieldPathClusteringTag({ 14 }));
    ASSERT_EQ(optStr->type(), openzl::Type::String);
    ASSERT_EQ(optStr->numElts(), 1u);
    EXPECT_EQ(optStr->stringLens()[0], 6u);

    const auto* optBytes = byTag.at(fieldPathClusteringTag({ 15 }));
    ASSERT_EQ(optBytes->type(), openzl::Type::String);
    ASSERT_EQ(optBytes->numElts(), 1u);
    EXPECT_EQ(optBytes->stringLens()[0], 5u);

    const auto* repStr = byTag.at(fieldPathClusteringTag({ 21 }));
    ASSERT_EQ(repStr->type(), openzl::Type::String);
    ASSERT_EQ(repStr->numElts(), 3u);
    EXPECT_EQ(repStr->stringLens()[0], 5u);
    EXPECT_EQ(repStr->stringLens()[1], 0u);
    EXPECT_EQ(repStr->stringLens()[2], 4u);

    // FIELD_LENGTH should hold only the 4 repeated field counts.
    const auto& lengths = inputs.at(kFieldLengthStreamIdx);
    ASSERT_EQ(lengths.type(), openzl::Type::Numeric);
    EXPECT_EQ(lengths.numElts(), 4u);
}

TEST(TestProtoSerializer, StringEdgeCasesRoundTrip)
{
    ProtoSerializer serializer;
    ProtoDeserializer deserializer;

    // Message with zero strings.
    {
        TestSchema noStrings;
        noStrings.set_optional_int32(42);
        auto serialized   = serializer.serialize(noStrings);
        auto deserialized = deserializer.deserialize<TestSchema>(serialized);
        EXPECT_TRUE(
                google::protobuf::util::MessageDifferencer::Equals(
                        noStrings, deserialized));
    }

    // Empty strings, embedded null bytes, and repeated duplicate strings.
    {
        TestSchema edge;
        edge.set_optional_string("");
        edge.set_optional_bytes(std::string("a\0b\0\xff", 5));
        edge.add_repeated_string("");
        edge.add_repeated_string("repeated-token");
        edge.add_repeated_string("repeated-token");
        edge.add_repeated_string("");
        edge.add_repeated_string("tail");

        auto serialized   = serializer.serialize(edge);
        auto deserialized = deserializer.deserialize<TestSchema>(serialized);
        EXPECT_TRUE(
                google::protobuf::util::MessageDifferencer::Equals(
                        edge, deserialized));
    }
}

TEST(TestProtoSerializer, PathSplittingSeparatesSameTypeFieldsAndSparseTags)
{
    ProtoSerializer serializer;

    // Empty message emits only the two metadata streams (FIELD_ID,
    // FIELD_LENGTH).
    {
        TestSchema empty;
        auto emptyInputs = serializer.getTrainingInputs(empty);
        EXPECT_EQ(emptyInputs.size(), kFirstValueStreamIdx);
    }

    // Four distinct int32 paths in TestSchema: [1], [16, 22], [18], [19, 22].
    auto full       = genTestSchema();
    auto fullInputs = serializer.getTrainingInputs(full);
    std::unordered_map<int, const openzl::Input*> byTag;
    for (const auto& in : fullInputs) {
        auto tag = in.getIntMetadata(ZL_CLUSTERING_TAG_METADATA_ID);
        ASSERT_TRUE(tag.has_value());
        byTag[*tag] = &in;
    }

    ASSERT_NE(byTag.find(fieldPathClusteringTag({ 1 })), byTag.end());
    ASSERT_NE(byTag.find(fieldPathClusteringTag({ 16, 22 })), byTag.end());
    ASSERT_NE(byTag.find(fieldPathClusteringTag({ 18 })), byTag.end());
    ASSERT_NE(byTag.find(fieldPathClusteringTag({ 19, 22 })), byTag.end());
    EXPECT_EQ(byTag.at(fieldPathClusteringTag({ 1 }))->numElts(), 1u);
    EXPECT_EQ(byTag.at(fieldPathClusteringTag({ 16, 22 }))->numElts(), 1u);
    EXPECT_EQ(byTag.at(fieldPathClusteringTag({ 18 }))->numElts(), 3u);
    EXPECT_EQ(byTag.at(fieldPathClusteringTag({ 19, 22 }))->numElts(), 4u);

    // Sparse messages with different field subsets assign identical clustering
    // tags to shared field paths even when stream indices differ.
    TestSchema msgA;
    msgA.set_optional_int32(10);
    msgA.set_optional_double(3.5);

    TestSchema msgB;
    msgB.set_optional_double(7.5);
    msgB.set_optional_string("hello");

    auto inputsA = serializer.getTrainingInputs(msgA);
    auto inputsB = serializer.getTrainingInputs(msgB);
    // In msgA: [FIELD_ID, FIELD_LENGTH, field 1, field 12] -> double at idx 3.
    // In msgB: [FIELD_ID, FIELD_LENGTH, field 12, field 14] -> double at idx 2.
    ASSERT_EQ(inputsA.size(), 4u);
    ASSERT_EQ(inputsB.size(), 4u);
    EXPECT_EQ(
            inputsA[3].getIntMetadata(ZL_CLUSTERING_TAG_METADATA_ID),
            inputsB[2].getIntMetadata(ZL_CLUSTERING_TAG_METADATA_ID));
    EXPECT_EQ(
            inputsA[3].getIntMetadata(ZL_CLUSTERING_TAG_METADATA_ID).value(),
            fieldPathClusteringTag({ 12 }));
}

TEST(TestProtoSerializer, RecursiveMessageCollapsesCycleToBoundedColumns)
{
    RecursiveNode root;
    root.set_value(0);
    RecursiveNode* cur = &root;
    for (int depth = 1; depth <= 6; ++depth) {
        auto* branch = cur->add_children();
        branch->set_value(depth * 10);
        auto* leaf = cur->add_children();
        leaf->set_value(depth * 10 + 1);
        cur = branch;
    }

    ProtoSerializer serializer;
    auto inputs = serializer.getTrainingInputs(root);
    // Cycle collapsing maps every RecursiveNode.value to the same canonical
    // column path {1}: [FIELD_ID, FIELD_LENGTH, value].
    ASSERT_EQ(inputs.size(), 3u);
    EXPECT_EQ(inputs[2].numElts(), 13u);

    ProtoDeserializer deserializer;
    auto serialized   = serializer.serialize(root);
    auto deserialized = deserializer.deserialize<RecursiveNode>(serialized);
    EXPECT_TRUE(
            google::protobuf::util::MessageDifferencer::Equals(
                    root, deserialized));
}

TEST(TestProtoSerializer, PathSpecificClusteringRoutesColumnsIndependently)
{
    openzl::Compressor compressor;
    compressor.setParameter(
            openzl::CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);

    auto deltaInt =
            openzl::nodes::DeltaInt{}(compressor, ZL_GRAPH_COMPRESS_GENERIC);
    auto separated = openzl::nodes::SeparateStringComponents{}(
            compressor, ZL_GRAPH_COMPRESS_GENERIC, ZL_GRAPH_COMPRESS_GENERIC);
    auto tokenized = openzl::nodes::TokenizeString{ /*sort=*/false }(
            compressor, separated, ZL_GRAPH_COMPRESS_GENERIC);

    int repIntTag = fieldPathClusteringTag({ 18 });
    int repStrTag = fieldPathClusteringTag({ 21 });

    ZL_GraphID successors[2]                = { deltaInt, tokenized };
    ZL_ClusteringConfig_Cluster clusters[2] = {};
    clusters[0].typeSuccessor               = { ZL_Type_numeric, 4, 0, 2 };
    clusters[0].memberTags                  = &repIntTag;
    clusters[0].nbMemberTags                = 1;
    clusters[1].typeSuccessor               = { ZL_Type_string, 1, 1, 3 };
    clusters[1].memberTags                  = &repStrTag;
    clusters[1].nbMemberTags                = 1;

    ZL_ClusteringConfig config = {};
    config.clusters            = clusters;
    config.nbClusters          = 2;
    compressor.selectStartingGraph(ZL_Clustering_registerGraph(
            compressor.get(), &config, successors, 2));

    ProtoSerializer serializer;
    serializer.setCompressor(std::move(compressor));
    ProtoDeserializer deserializer;

    TestSchema obj = genTestSchema();
    for (int i = 0; i < 64; ++i) {
        obj.add_repeated_int32(1000 + i * 5);
        obj.add_repeated_string(
                (i % 4 == 0) ? "common_key_alpha" : "common_key_beta");
    }

    auto serialized   = serializer.serialize(obj);
    auto deserialized = deserializer.deserialize<TestSchema>(serialized);
    EXPECT_TRUE(
            google::protobuf::util::MessageDifferencer::Equals(
                    obj, deserialized));
}
