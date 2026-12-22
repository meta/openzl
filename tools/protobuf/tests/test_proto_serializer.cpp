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
#include "openzl/codecs/zl_clustering.h"
#include "openzl/cpp/Compressor.hpp"
#include "openzl/cpp/codecs/Conversion.hpp"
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

    ASSERT_EQ(inputs.size(), kNumInputs);
    const auto& fieldIds = inputs.at(static_cast<size_t>(InputType::FIELD_ID));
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

TEST(TestProtoSerializer, TrainingInputsUseNativeStringType)
{
    auto obj = genTestSchema();
    obj.add_repeated_string("alpha");
    obj.add_repeated_string("");
    obj.add_repeated_string("beta");

    ProtoSerializer serializer;
    auto inputs = serializer.getTrainingInputs(obj);

    ASSERT_EQ(inputs.size(), kNumInputs);
    const auto& strings = inputs.at(static_cast<size_t>(InputType::STRING));
    ASSERT_EQ(strings.type(), openzl::Type::String);
    // optional_string("string") + optional_bytes("bytes") + 3 repeated_string
    ASSERT_EQ(strings.numElts(), 5u);
    const uint32_t* lens = strings.stringLens();
    ASSERT_NE(lens, nullptr);
    EXPECT_EQ(lens[0], 6u);
    EXPECT_EQ(lens[1], 5u);
    EXPECT_EQ(lens[2], 5u);
    EXPECT_EQ(lens[3], 0u);
    EXPECT_EQ(lens[4], 4u);

    // FIELD_LENGTH should hold only the 4 repeated field counts (no string
    // lengths).
    const auto& lengths =
            inputs.at(static_cast<size_t>(InputType::FIELD_LENGTH));
    ASSERT_EQ(lengths.type(), openzl::Type::Numeric);
    EXPECT_EQ(lengths.numElts(), 4u);
}

TEST(TestProtoSerializer, StringEdgeCasesRoundTrip)
{
    ProtoSerializer serializer;
    ProtoDeserializer deserializer;

    // Message with zero strings (empty ZL_Type_string stream).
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

TEST(TestProtoSerializer, StringCodecGraphRoundTrip)
{
    // Verify that OpenZL string-typed codecs (TokenizeString +
    // SeparateStringComponents) can now compress InputType::STRING directly.
    openzl::Compressor compressor;
    compressor.setParameter(
            openzl::CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    auto separated = openzl::nodes::SeparateStringComponents{}(
            compressor, ZL_GRAPH_COMPRESS_GENERIC, ZL_GRAPH_COMPRESS_GENERIC);
    auto tokenized = openzl::nodes::TokenizeString{ /*sort=*/false }(
            compressor, separated, ZL_GRAPH_COMPRESS_GENERIC);

    int tag                             = static_cast<int>(InputType::STRING);
    ZL_ClusteringConfig_Cluster cluster = {};
    cluster.typeSuccessor               = { ZL_Type_string, 1, 0, 3 };
    cluster.memberTags                  = &tag;
    cluster.nbMemberTags                = 1;
    ZL_ClusteringConfig config          = {};
    config.clusters                     = &cluster;
    config.nbClusters                   = 1;
    compressor.selectStartingGraph(ZL_Clustering_registerGraph(
            compressor.get(), &config, &tokenized, 1));

    ProtoSerializer serializer;
    serializer.setCompressor(std::move(compressor));
    ProtoDeserializer deserializer;

    TestSchema obj = genTestSchema();
    for (int i = 0; i < 64; ++i) {
        obj.add_repeated_string(
                (i % 4 == 0) ? "common_key_alpha" : "common_key_beta");
    }

    auto serialized   = serializer.serialize(obj);
    auto deserialized = deserializer.deserialize<TestSchema>(serialized);
    EXPECT_TRUE(
            google::protobuf::util::MessageDifferencer::Equals(
                    obj, deserialized));
}
