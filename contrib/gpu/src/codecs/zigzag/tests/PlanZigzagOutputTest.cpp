// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>

#include "contrib/gpu/src/codecs/zigzag/plan_zigzag_output.hpp"
#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "contrib/gpu/src/planning/codec_decode_registry.hpp"
#include "openzl/common/assertion.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/zl_data.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_errors_types.h"

namespace openzl::gpu {
namespace {

constexpr PublicTransformInfo kZigzagTransform{
    .trt  = trt_standard,
    .trid = ZL_StandardTransformID_zigzag,
};

CodecDecodeOutputPlan makeSentinelOutput()
{
    return {
        .shape = {
                .type     = ZL_Type_string,
                .numElts  = 9,
                .eltWidth = 1,
        },
        .storageSize = {
                .dataBytes          = 63,
                .stringLengthsBytes = 36,
        },
        .alias = StreamInputAlias{
                .inputIndex  = 7,
                .offsetBytes = 11,
        },
    };
}

void expectUnchanged(
        const CodecDecodeOutputPlan& actual,
        const CodecDecodeOutputPlan& expected)
{
    EXPECT_EQ(actual.shape.type, expected.shape.type);
    EXPECT_EQ(actual.shape.numElts, expected.shape.numElts);
    EXPECT_EQ(actual.shape.eltWidth, expected.shape.eltWidth);
    EXPECT_EQ(actual.storageSize.dataBytes, expected.storageSize.dataBytes);
    EXPECT_EQ(
            actual.storageSize.stringLengthsBytes,
            expected.storageSize.stringLengthsBytes);
    ASSERT_TRUE(actual.alias.has_value());
    EXPECT_EQ(actual.alias->inputIndex, expected.alias->inputIndex);
    EXPECT_EQ(actual.alias->offsetBytes, expected.alias->offsetBytes);
}

TEST(PlanZigzagOutputTest, SizesAllNumericWidthsAndEmptyStreams)
{
    // Protects output sizing across every CPU-supported numeric width (1, 2, 4,
    // 8 bytes), empty streams, and ignored codec headers matching core's
    // DI_zigzag_num. Fails if any width or count computes the wrong output
    // shape, byte size, or mistakenly aliases the input stream.
    constexpr std::array<size_t, 4> kWidths{ 1, 2, 4, 8 };
    constexpr std::array<size_t, 2> kCounts{ 0, 19 };
    const std::array<std::byte, 2> ignoredHeader_h{ std::byte{ 0x12 },
                                                    std::byte{ 0x34 } };

    for (const size_t width : kWidths) {
        for (const size_t numElts : kCounts) {
            const std::array<StreamPlanningInput, 1> inputs{
                StreamPlanningInput{
                        .shape = {
                                .type     = ZL_Type_numeric,
                                .numElts  = numElts,
                                .eltWidth = width,
                        },
                        .availableStorage = {
                                .dataBytes          = numElts * width,
                                .stringLengthsBytes = 0,
                        },
                },
            };
            const CodecDecodePlanningContext codec{
                .transform          = kZigzagTransform,
                .frameFormatVersion = 21,
                .codecHeader_h      = numElts == 0
                             ? poly::span<const std::byte>{}
                             : poly::span<const std::byte>{ ignoredHeader_h },
            };
            std::array<CodecDecodeOutputPlan, 1> outputs{};

            const ZL_Report result =
                    planZigzagOutputs(codec, inputs, outputs, nullptr);

            ASSERT_FALSE(ZL_isError(result))
                    << "width=" << width << " numElts=" << numElts;
            EXPECT_EQ(ZL_validResult(result), 1u);
            EXPECT_EQ(outputs[0].shape.type, ZL_Type_numeric);
            EXPECT_EQ(outputs[0].shape.numElts, numElts);
            EXPECT_EQ(outputs[0].shape.eltWidth, width);
            EXPECT_EQ(outputs[0].storageSize.dataBytes, numElts * width);
            EXPECT_EQ(outputs[0].storageSize.stringLengthsBytes, 0u);
            EXPECT_FALSE(outputs[0].alias.has_value());
        }
    }
}

TEST(PlanZigzagOutputTest,
     RejectsInvalidShapesAndCapacitiesWithoutMutatingOutput)
{
    // Protects input validation against non-numeric streams, unsupported
    // widths, wrong stream arity, and undersized input storage. Fails if any
    // malformed input plans successfully or mutates caller output metadata.
    const CodecDecodePlanningContext codec{
        .transform          = kZigzagTransform,
        .frameFormatVersion = 21,
        .codecHeader_h      = {},
    };
    const CodecDecodeOutputPlan sentinel = makeSentinelOutput();

    // Non-numeric input type.
    {
        const std::array<StreamPlanningInput, 1> inputs{
            StreamPlanningInput{
                    .shape            = { ZL_Type_serial, 4, 1 },
                    .availableStorage = { 4, 0 },
            },
        };
        std::array<CodecDecodeOutputPlan, 1> outputs{ sentinel };
        EXPECT_EQ(
                ZL_errorCode(
                        planZigzagOutputs(codec, inputs, outputs, nullptr)),
                ZL_ErrorCode_corruption);
        expectUnchanged(outputs[0], sentinel);
    }

    // Unsupported element widths.
    for (const size_t badWidth :
         { size_t{ 0 }, size_t{ 3 }, size_t{ 5 }, size_t{ 16 } }) {
        const std::array<StreamPlanningInput, 1> inputs{
            StreamPlanningInput{
                    .shape            = { ZL_Type_numeric, 4, badWidth },
                    .availableStorage = { 4 * badWidth, 0 },
            },
        };
        std::array<CodecDecodeOutputPlan, 1> outputs{ sentinel };
        EXPECT_EQ(
                ZL_errorCode(
                        planZigzagOutputs(codec, inputs, outputs, nullptr)),
                ZL_ErrorCode_corruption)
                << "width=" << badWidth;
        expectUnchanged(outputs[0], sentinel);
    }

    // Undersized input storage.
    {
        const std::array<StreamPlanningInput, 1> inputs{
            StreamPlanningInput{
                    .shape            = { ZL_Type_numeric, 4, 4 },
                    .availableStorage = { 15, 0 },
            },
        };
        std::array<CodecDecodeOutputPlan, 1> outputs{ sentinel };
        EXPECT_EQ(
                ZL_errorCode(
                        planZigzagOutputs(codec, inputs, outputs, nullptr)),
                ZL_ErrorCode_corruption);
        expectUnchanged(outputs[0], sentinel);
    }

    // Wrong input count and wrong output count.
    {
        const std::array<StreamPlanningInput, 2> twoInputs{
            StreamPlanningInput{
                    .shape            = { ZL_Type_numeric, 4, 4 },
                    .availableStorage = { 16, 0 },
            },
            StreamPlanningInput{
                    .shape            = { ZL_Type_numeric, 4, 4 },
                    .availableStorage = { 16, 0 },
            },
        };
        std::array<CodecDecodeOutputPlan, 1> outputs{ sentinel };
        EXPECT_EQ(
                ZL_errorCode(
                        planZigzagOutputs(codec, twoInputs, outputs, nullptr)),
                ZL_ErrorCode_corruption);
        expectUnchanged(outputs[0], sentinel);

        const std::array<StreamPlanningInput, 1> oneInput{ twoInputs[0] };
        std::array<CodecDecodeOutputPlan, 2> twoOutputs{ sentinel, sentinel };
        EXPECT_EQ(
                ZL_errorCode(planZigzagOutputs(
                        codec, oneInput, twoOutputs, nullptr)),
                ZL_ErrorCode_corruption);
        expectUnchanged(twoOutputs[0], sentinel);
        expectUnchanged(twoOutputs[1], sentinel);
    }
}

TEST(PlanZigzagOutputTest, RejectsByteSizeOverflow)
{
    // Protects checked multiplication for input/output byte counts. Fails if
    // numElts * eltWidth wraps around size_t or mutates outputs on error.
    constexpr size_t kOverflowElts = std::numeric_limits<size_t>::max() / 4 + 1;
    const std::array<StreamPlanningInput, 1> inputs{
        StreamPlanningInput{
                .shape = {
                        .type     = ZL_Type_numeric,
                        .numElts  = kOverflowElts,
                        .eltWidth = 4,
                },
                .availableStorage = {
                        .dataBytes          = std::numeric_limits<size_t>::max(),
                        .stringLengthsBytes = 0,
                },
        },
    };
    const CodecDecodePlanningContext codec{
        .transform          = kZigzagTransform,
        .frameFormatVersion = 21,
        .codecHeader_h      = {},
    };
    const CodecDecodeOutputPlan sentinel = makeSentinelOutput();
    std::array<CodecDecodeOutputPlan, 1> outputs{ sentinel };

    const ZL_Report result = planZigzagOutputs(codec, inputs, outputs, nullptr);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_integerOverflow);
    expectUnchanged(outputs[0], sentinel);
}

TEST(PlanZigzagOutputTest, RejectsNonZigzagTransformAsLogicError)
{
    // Protects the internal invariant that only zigzag routes to
    // planZigzagOutputs. Fails if a misrouted transform is silently accepted.
    const std::array<StreamPlanningInput, 1> inputs{
        StreamPlanningInput{
                .shape            = { ZL_Type_numeric, 4, 4 },
                .availableStorage = { 16, 0 },
        },
    };
    const CodecDecodePlanningContext wrongTransform{
        .transform = {
                .trt  = trt_standard,
                .trid = ZL_StandardTransformID_delta_int,
        },
        .frameFormatVersion = 21,
        .codecHeader_h      = {},
    };
    std::array<CodecDecodeOutputPlan, 1> outputs{};

#if ZL_ENABLE_ASSERT
    EXPECT_DEATH(
            (void)planZigzagOutputs(wrongTransform, inputs, outputs, nullptr),
            "");
#else
    EXPECT_EQ(
            ZL_errorCode(planZigzagOutputs(
                    wrongTransform, inputs, outputs, nullptr)),
            ZL_ErrorCode_logicError);
#endif
}

TEST(PlanZigzagOutputTest, RegistryEnforcesZigzagMinFormatVersion)
{
    // Protects the format version gate (min version 3) in
    // findDecodeCodecPlanner. Fails if versions below 3 find the zigzag planner
    // or if version 3 and newer fail to look it up.
    EXPECT_EQ(findDecodeCodecPlanner(kZigzagTransform, 2), nullptr);
    EXPECT_EQ(
            findDecodeCodecPlanner(
                    { trt_custom, ZL_StandardTransformID_zigzag }, 21),
            nullptr);
    for (const uint32_t version : { uint32_t{ 3 }, uint32_t{ 21 } }) {
        const DecodeCodecPlanner* const planner =
                findDecodeCodecPlanner(kZigzagTransform, version);
        ASSERT_NE(planner, nullptr) << "version=" << version;
        EXPECT_EQ(planner->minFormatVersion, 3u);
        EXPECT_EQ(planner->planOutputs, &planZigzagOutputs);
    }
}

} // namespace
} // namespace openzl::gpu
