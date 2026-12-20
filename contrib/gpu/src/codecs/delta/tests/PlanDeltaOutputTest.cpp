// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <limits>

#include "contrib/gpu/src/codecs/delta/decode_delta_binding.hpp"
#include "contrib/gpu/src/codecs/delta/plan_delta_output.hpp"
#include "contrib/gpu/src/codecs/delta/tests/delta_test_frames.hpp"
#include "contrib/gpu/src/planning/codec_decode_registry.hpp"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

constexpr PublicTransformInfo kDelta{ trt_standard,
                                      ZL_StandardTransformID_delta_int };
static_assert(kDelta.trid == 1);

TEST(PlanDeltaOutputTest, RegistryUsesTheDeltaPlanner)
{
    EXPECT_EQ(
            findDecodeCodecPlanner(kDelta, kDeltaMinFormatVersion - 1),
            nullptr);
    const auto* planner =
            findDecodeCodecPlanner(kDelta, kDeltaMinFormatVersion);
    ASSERT_NE(planner, nullptr);
    EXPECT_EQ(planner->planOutputs, planDeltaOutputs);
}

TEST(PlanDeltaOutputTest, SizesCpuEncodedStreams)
{
    for (const auto version : test::kDeltaTestVersions) {
        for (const auto width : test::kDeltaTestWidths) {
            for (size_t count : { 0, 1, 129 }) {
                SCOPED_TRACE(
                        testing::Message() << "format " << version << ", width "
                                           << width << ", count " << count);
                test::DeltaTestRun encoded{ .version = version,
                                            .width   = width };
                ASSERT_NO_FATAL_FAILURE(
                        test::encodeDeltaTestRun(encoded, count));
                const bool hasSeed = version >= 13 && count != 0;
                ASSERT_EQ(encoded.header.size(), hasSeed ? width : 0);
                for (size_t i = 0; i < encoded.header.size(); ++i) {
                    EXPECT_EQ(
                            std::to_integer<uint8_t>(encoded.header[i]),
                            encoded.original[i]);
                }
                ASSERT_EQ(encoded.encoded.size(), (count - hasSeed) * width);
                const StreamPlanningInput input{
                    .shape            = { ZL_Type_numeric,
                                          encoded.encoded.size() / width,
                                          width },
                    .availableStorage = { encoded.encoded.size(), 0 },
                };
                CodecDecodeOutputPlan output;
                const ZL_Report report = planDeltaOutputs(
                        { kDelta, version, encoded.header },
                        { &input, 1 },
                        { &output, 1 },
                        nullptr);
                ASSERT_FALSE(ZL_isError(report));
                EXPECT_EQ(ZL_validResult(report), 1);
                EXPECT_EQ(output.shape.type, ZL_Type_numeric);
                EXPECT_EQ(output.shape.numElts, count);
                EXPECT_EQ(output.shape.eltWidth, width);
                EXPECT_EQ(output.storageSize.dataBytes, count * width);
                EXPECT_EQ(output.storageSize.stringLengthsBytes, 0);
                EXPECT_FALSE(output.alias.has_value());
            }
        }
    }
}

TEST(PlanDeltaOutputTest, LegacyHeaderDoesNotSupplyASeed)
{
    const std::array<std::byte, 1> unusedHeader{};
    const StreamPlanningInput input{ { ZL_Type_numeric, 2, 4 }, { 8, 0 } };
    CodecDecodeOutputPlan output;
    const auto report = planDeltaOutputs(
            { kDelta, kDeltaMinFormatVersion, unusedHeader },
            { &input, 1 },
            { &output, 1 },
            nullptr);
    ASSERT_FALSE(ZL_isError(report));
    EXPECT_EQ(output.shape.numElts, 2);
    EXPECT_EQ(output.storageSize.dataBytes, 8);
}

TEST(PlanDeltaOutputTest, RejectsBadTransformAndArity)
{
    const StreamPlanningInput input{ { ZL_Type_numeric, 2, 1 }, { 2, 0 } };
    CodecDecodeOutputPlan output;
    for (const PublicTransformInfo transform :
         { PublicTransformInfo{ trt_custom, kDelta.trid },
           PublicTransformInfo{ trt_standard,
                                ZL_StandardTransformID_zigzag } }) {
        EXPECT_EQ(
                ZL_errorCode(planDeltaOutputs(
                        { transform, 12, {} },
                        { &input, 1 },
                        { &output, 1 },
                        nullptr)),
                ZL_ErrorCode_invalidTransform);
    }
    EXPECT_EQ(
            ZL_errorCode(planDeltaOutputs(
                    { kDelta, kDeltaMinFormatVersion - 1, {} },
                    { &input, 1 },
                    { &output, 1 },
                    nullptr)),
            ZL_ErrorCode_invalidTransform);
    EXPECT_EQ(
            ZL_errorCode(planDeltaOutputs(
                    { kDelta, 12, {} }, {}, { &output, 1 }, nullptr)),
            ZL_ErrorCode_corruption);
    EXPECT_EQ(
            ZL_errorCode(planDeltaOutputs(
                    { kDelta, 12, {} }, { &input, 1 }, {}, nullptr)),
            ZL_ErrorCode_corruption);
}

TEST(PlanDeltaOutputTest, RejectsInvalidMetadataWithoutWritingOutput)
{
    const std::array<std::byte, 8> header{};
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    struct Case {
        StreamPlanningInput input;
        size_t headerBytes;
        ZL_ErrorCode error;
    };
    const Case cases[] = {
        { { { ZL_Type_serial, 2, 1 }, { 2, 0 } }, 1, ZL_ErrorCode_corruption },
        { { { ZL_Type_numeric, 2, 0 }, { 0, 0 } }, 0, ZL_ErrorCode_corruption },
        { { { ZL_Type_numeric, 2, 3 }, { 6, 0 } }, 3, ZL_ErrorCode_corruption },
        { { { ZL_Type_numeric, 2, 4 }, { 8, 0 } }, 0, ZL_ErrorCode_corruption },
        { { { ZL_Type_numeric, 2, 4 }, { 8, 0 } }, 2, ZL_ErrorCode_corruption },
        { { { ZL_Type_numeric, 0, 4 }, { 0, 0 } }, 8, ZL_ErrorCode_corruption },
        { { { ZL_Type_numeric, 2, 4 }, { 7, 0 } }, 4, ZL_ErrorCode_corruption },
        { { { ZL_Type_numeric, kMax / 2 + 1, 2 }, { kMax, 0 } },
          2,
          ZL_ErrorCode_integerOverflow },
        { { { ZL_Type_numeric, kMax, 1 }, { kMax, 0 } },
          1,
          ZL_ErrorCode_integerOverflow },
        { { { ZL_Type_numeric, kMax / 2, 2 }, { kMax, 0 } },
          2,
          ZL_ErrorCode_integerOverflow },
    };
    for (const auto& tc : cases) {
        SCOPED_TRACE(&tc - cases);
        CodecDecodeOutputPlan output{
            .shape       = { ZL_Type_struct, 17, 3 },
            .storageSize = { 51, 0 },
            .alias       = StreamInputAlias{ 0, 1 },
        };
        EXPECT_EQ(
                ZL_errorCode(planDeltaOutputs(
                        { kDelta,
                          ZL_MAX_FORMAT_VERSION,
                          { header.data(), tc.headerBytes } },
                        { &tc.input, 1 },
                        { &output, 1 },
                        nullptr)),
                tc.error);
        EXPECT_EQ(output.shape.type, ZL_Type_struct);
        EXPECT_EQ(output.shape.numElts, 17);
        EXPECT_EQ(output.shape.eltWidth, 3);
        EXPECT_EQ(output.storageSize.dataBytes, 51);
        EXPECT_TRUE(output.alias.has_value());
    }
}

TEST(PlanDeltaOutputTest, BindingChecksOutputAndReadsAnUnalignedSeed)
{
    const std::array header{ std::byte{ 0xff },
                             std::byte{ 0x78 },
                             std::byte{ 0x56 },
                             std::byte{ 0x34 },
                             std::byte{ 0x12 } };
    const InputStreamInfo input{ { ZL_Type_numeric, 1, 4 }, { 4, 0 } };
    OutputStreamInfo output{ { ZL_Type_numeric, 2, 4 }, { 8, 0 } };
    const CodecRunInfo info{ kDelta,
                             ZL_MAX_FORMAT_VERSION,
                             { header.data() + 1, 4 },
                             { &input, 1 },
                             { &output, 1 } };
    alignas(8) std::array<uint8_t, 5> src{};
    alignas(8) std::array<uint8_t, 9> dst{};
    BoundInputStream boundInput{ .data_d = src.data() + 1 };
    BoundOutputStream boundOutput{ .data_d = dst.data() + 1 };
    const BoundCodecRun bound{ info, { &boundInput, 1 }, { &boundOutput, 1 } };
    const auto range = asDeltaRange(bound);
    ASSERT_TRUE(range);
    EXPECT_TRUE(range->firstInHeader);
    EXPECT_EQ(range->firstValue, uint64_t{ 0x12345678 });
    EXPECT_EQ(range->src_d, src.data() + 1);
    EXPECT_EQ(range->dst_d, dst.data() + 1);
    EXPECT_EQ(range->nbElts, 2);
    EXPECT_EQ(range->eltWidth, 4);

    boundInput.data_d = nullptr;
    EXPECT_FALSE(asDeltaRange(bound));
    boundInput.data_d  = src.data() + 1;
    boundOutput.data_d = nullptr;
    EXPECT_FALSE(asDeltaRange(bound));
    boundOutput.data_d = dst.data() + 1;
    EXPECT_FALSE(asDeltaRange({ info, {}, { &boundOutput, 1 } }));
    EXPECT_FALSE(asDeltaRange({ info, { &boundInput, 1 }, {} }));
    --output.storageSize.dataBytes;
    EXPECT_FALSE(asDeltaRange(bound));
    ++output.storageSize.dataBytes;
    --output.shape.numElts;
    EXPECT_FALSE(asDeltaRange(bound));
    ++output.shape.numElts;
    output.shape.eltWidth = 2;
    EXPECT_FALSE(asDeltaRange(bound));
    output.shape.eltWidth = 4;
    output.shape.type     = ZL_Type_struct;
    EXPECT_FALSE(asDeltaRange(bound));
}

TEST(PlanDeltaOutputTest, BindingAllowsNullForEmptyStreams)
{
    constexpr size_t kWidth = 2;
    const InputStreamInfo input{ { ZL_Type_numeric, 0, kWidth }, {} };
    OutputStreamInfo output{ { ZL_Type_numeric, 0, kWidth }, {} };
    const BoundInputStream boundInput{};
    BoundOutputStream boundOutput{};
    CodecRunInfo info{ kDelta, 12, {}, { &input, 1 }, { &output, 1 } };
    const auto bind = [&] {
        return asDeltaRange({ info, { &boundInput, 1 }, { &boundOutput, 1 } });
    };
    ASSERT_TRUE(bind());
    info.frameFormatVersion = 13;
    ASSERT_TRUE(bind());

    // A header-only singleton has no input address but must have a destination.
    const std::array<std::byte, kWidth> header{ std::byte{ 1 },
                                                std::byte{ 2 } };
    info.codecHeader_h = header;
    output             = { { ZL_Type_numeric, 1, kWidth }, { kWidth, 0 } };
    EXPECT_FALSE(bind());
    std::array<std::byte, kWidth> dst{};
    boundOutput.data_d = dst.data();
    const auto range   = bind();
    ASSERT_TRUE(range);
    EXPECT_EQ(range->src_d, nullptr);
    EXPECT_EQ(range->nbElts, 1);
    EXPECT_EQ(range->firstValue, uint64_t{ 0x0201 });
}

} // namespace
} // namespace openzl::gpu
