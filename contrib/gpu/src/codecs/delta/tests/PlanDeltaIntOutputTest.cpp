// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <vector>

#include "contrib/gpu/src/codecs/delta/plan_delta_int_output.hpp"
#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "openzl/common/wire_format.h"
#include "openzl/zl_data.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_errors_types.h"

namespace openzl::gpu {
namespace {

/// Plans one delta_int run of @p numDeltas deltas of @p eltWidth bytes, whose
/// storage lacks @p missingBytes of the deltas.
ZL_Report plan(
        size_t eltWidth,
        size_t numDeltas,
        const std::vector<std::byte>& header,
        CodecDecodeOutputPlan& output,
        size_t missingBytes = 0)
{
    const StreamPlanningInput input{
        .shape = {
                .type     = ZL_Type_numeric,
                .numElts  = numDeltas,
                .eltWidth = eltWidth,
        },
        .availableStorage = {
                .dataBytes          = numDeltas * eltWidth - missingBytes,
                .stringLengthsBytes = 0,
        },
    };
    const CodecDecodePlanningContext codec{
        .transform          = { .trt  = trt_standard,
                                .trid = ZL_StandardTransformID_delta_int },
        .frameFormatVersion = 21,
        .codecHeader_h      = header,
    };
    return planDeltaIntOutputs(codec, { &input, 1 }, { &output, 1 }, nullptr);
}

TEST(PlanDeltaIntOutputTest, SizesTheOutputFromTheDeltasAndTheHeader)
{
    // From format 13 on, the header holds the first value, so the output has
    // one element more than the input, and an empty header means an empty
    // output. This fails if the planner sizes the output like the input, or
    // gives a run without deltas no output when its header has a value.
    struct TestCase {
        size_t eltWidth;
        size_t numDeltas;
        std::vector<std::byte> header;
        size_t numInts;
    };
    const std::array testCases{
        TestCase{ 4, 1000, std::vector<std::byte>(4), 1001 },
        TestCase{ 8, 0, std::vector<std::byte>(8), 1 },
        TestCase{ 2, 0, {}, 0 },
    };

    for (const TestCase& testCase : testCases) {
        CodecDecodeOutputPlan output{};

        const ZL_Report result = plan(
                testCase.eltWidth, testCase.numDeltas, testCase.header, output);

        ASSERT_FALSE(ZL_isError(result)) << testCase.numInts;
        EXPECT_EQ(ZL_validResult(result), 1);
        EXPECT_EQ(output.shape.type, ZL_Type_numeric);
        EXPECT_EQ(output.shape.numElts, testCase.numInts);
        EXPECT_EQ(output.shape.eltWidth, testCase.eltWidth);
        EXPECT_EQ(
                output.storageSize.dataBytes,
                testCase.numInts * testCase.eltWidth);
        EXPECT_EQ(output.storageSize.stringLengthsBytes, 0);
        EXPECT_FALSE(output.alias.has_value());
    }
}

TEST(PlanDeltaIntOutputTest, RejectsHeadersThatCoreRejects)
{
    // Core's DI_delta_int rejects an empty header with deltas, and a header
    // that is not one element wide. The storage must also hold every delta.
    // This fails if the planner sizes an output for a run that core would not
    // decode.
    struct TestCase {
        size_t numDeltas;
        std::vector<std::byte> header;
        size_t missingBytes;
    };
    const std::array testCases{
        TestCase{ 10, {}, 0 },
        TestCase{ 10, std::vector<std::byte>(2), 0 },
        TestCase{ 0, std::vector<std::byte>(8), 0 },
        TestCase{ 10, std::vector<std::byte>(4), 1 },
    };

    for (const TestCase& testCase : testCases) {
        CodecDecodeOutputPlan output{};

        const ZL_Report result =
                plan(4,
                     testCase.numDeltas,
                     testCase.header,
                     output,
                     testCase.missingBytes);

        EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_corruption)
                << testCase.header.size() << " header bytes, "
                << testCase.missingBytes << " bytes missing";
    }
}

} // namespace
} // namespace openzl::gpu
