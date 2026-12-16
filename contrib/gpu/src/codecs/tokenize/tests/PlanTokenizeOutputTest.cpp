// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <initializer_list>

#include "contrib/gpu/src/codecs/tokenize/plan_tokenize_output.hpp"
#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "openzl/common/wire_format.h"
#include "openzl/zl_data.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_errors_types.h"

namespace openzl::gpu {
namespace {

/// The shapes of one tokenize run's alphabet and indices.
struct Shapes {
    ZL_Type alphabetType;
    size_t alphabetSize;
    size_t eltWidth;
    size_t numIndices;
    size_t idxWidth;
};

/// Plans one tokenize run of @p shapes with @p planner, with storage that
/// holds every element.
ZL_Report plan(
        CodecDecodePlanningFn* planner,
        const Shapes& shapes,
        CodecDecodeOutputPlan& output)
{
    const std::array<StreamPlanningInput, 2> inputs{
        StreamPlanningInput{
                .shape = {
                        .type     = shapes.alphabetType,
                        .numElts  = shapes.alphabetSize,
                        .eltWidth = shapes.eltWidth,
                },
                .availableStorage = {
                        .dataBytes = shapes.alphabetSize * shapes.eltWidth,
                        .stringLengthsBytes = 0,
                },
        },
        StreamPlanningInput{
                .shape = {
                        .type     = ZL_Type_numeric,
                        .numElts  = shapes.numIndices,
                        .eltWidth = shapes.idxWidth,
                },
                .availableStorage = {
                        .dataBytes = shapes.numIndices * shapes.idxWidth,
                        .stringLengthsBytes = 0,
                },
        },
    };
    const CodecDecodePlanningContext codec{
        .transform          = { .trt  = trt_standard,
                                .trid = ZL_StandardTransformID_tokenize_fixed },
        .frameFormatVersion = 21,
        .codecHeader_h      = {},
    };
    return planner(codec, inputs, { &output, 1 }, nullptr);
}

TEST(PlanTokenizeOutputTest, SizesFixedOutputsFromTheAlphabetAndIndices)
{
    // Core's DI_tokenize writes one element of the alphabet's width for each
    // index. tokenize_fixed writes structs of any width. This fails if the
    // planner sizes the output from the index width or the alphabet size, or
    // aliases an input.
    for (const Shapes& shapes : { Shapes{ ZL_Type_struct, 200, 2, 1001, 1 },
                                  Shapes{ ZL_Type_struct, 300, 3, 7, 2 },
                                  Shapes{ ZL_Type_struct, 0, 12, 0, 1 } }) {
        CodecDecodeOutputPlan output{};

        const ZL_Report result = plan(planTokenizeFixedOutputs, shapes, output);

        ASSERT_FALSE(ZL_isError(result)) << shapes.eltWidth;
        EXPECT_EQ(ZL_validResult(result), 1);
        EXPECT_EQ(output.shape.type, ZL_Type_struct);
        EXPECT_EQ(output.shape.numElts, shapes.numIndices);
        EXPECT_EQ(output.shape.eltWidth, shapes.eltWidth);
        EXPECT_EQ(
                output.storageSize.dataBytes,
                shapes.numIndices * shapes.eltWidth);
        EXPECT_EQ(output.storageSize.stringLengthsBytes, 0);
        EXPECT_FALSE(output.alias.has_value());
    }
}

TEST(PlanTokenizeOutputTest, RejectsRunsThatCoreRejects)
{
    // Core's DI_tokenize rejects indices into an empty alphabet, and core's
    // graph gives tokenize_fixed a struct alphabet and tokenize_numeric a
    // numeric one. This fails if a planner sizes an output for a run that
    // core would not decode.
    struct TestCase {
        CodecDecodePlanningFn* planner;
        Shapes shapes;
    };
    for (const TestCase& testCase :
         { TestCase{ planTokenizeFixedOutputs,
                     Shapes{ ZL_Type_struct, 0, 2, 5, 1 } },
           TestCase{ planTokenizeFixedOutputs,
                     Shapes{ ZL_Type_numeric, 10, 2, 5, 1 } },
           TestCase{ planTokenizeNumericOutputs,
                     Shapes{ ZL_Type_struct, 10, 2, 5, 1 } } }) {
        CodecDecodeOutputPlan output{};

        const ZL_Report result =
                plan(testCase.planner, testCase.shapes, output);

        EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_corruption)
                << testCase.shapes.alphabetSize << " alphabet elements";
    }
}

} // namespace
} // namespace openzl::gpu
