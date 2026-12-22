// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "contrib/gpu/src/codecs/bitunpack/plan_bitunpack_output.hpp"
#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "contrib/gpu/src/planning/codec_decode_registry.hpp"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/zl_data.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_errors_types.h"

namespace openzl::gpu {
namespace {

constexpr PublicTransformInfo kBitunpackTransform{
    .trt  = trt_standard,
    .trid = ZL_StandardTransformID_bitunpack,
};

CodecDecodeOutputPlan sentinelOutput()
{
    return {
        .shape = {
                .type     = ZL_Type_string,
                .numElts  = 9,
                .eltWidth = 4,
        },
        .storageSize = {
                .dataBytes          = 63,
                .stringLengthsBytes = 36,
        },
        .alias = StreamInputAlias{
                .inputIndex  = 3,
                .offsetBytes = 7,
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
    ASSERT_EQ(actual.alias.has_value(), expected.alias.has_value());
    if (expected.alias.has_value()) {
        EXPECT_EQ(actual.alias->inputIndex, expected.alias->inputIndex);
        EXPECT_EQ(actual.alias->offsetBytes, expected.alias->offsetBytes);
    }
}

TEST(PlanBitunpackOutputTest, RegistryEnforcesFormatVersionSix)
{
    // Core registers bitunpack starting at format version 6. This fails if the
    // registry exposes bitunpack for older format versions or omits it at 6+.
    EXPECT_EQ(findDecodeCodecPlanner(kBitunpackTransform, 5), nullptr);
    const DecodeCodecPlanner* const planner =
            findDecodeCodecPlanner(kBitunpackTransform, 6);
    ASSERT_NE(planner, nullptr);
    EXPECT_EQ(planner->minFormatVersion, 6u);
    EXPECT_EQ(planner->planOutputs, &planBitunpackOutputs);
    EXPECT_EQ(planner->planningPrefixBytes, 0u);
    EXPECT_EQ(planner->planningSuffixBytes, 0u);
}

TEST(PlanBitunpackOutputTest, SizesAllNumericWidthsAndHeaderVariants)
{
    // Verifies exact serial byte sizing across all four numeric widths, 1-byte
    // and 2-byte headers, zero elements, and nbBits == 0 (accepted by core).
    // Fails if rounding, width checks, or materialized output shape diverge.
    struct Case {
        size_t numElts;
        size_t eltWidth;
        uint8_t nbBits;
        bool hasTailByte;
        size_t expectedBytes;
    };
    constexpr std::array<Case, 12> kCases{ {
            { 0, 1, 1, false, 0 },
            { 17, 1, 0, false, 0 },
            { 1, 1, 1, true, 1 },
            { 8, 1, 3, false, 3 },
            { 7, 1, 3, true, 3 },
            { 10, 1, 8, false, 10 },
            { 5, 2, 13, true, 9 },
            { 8, 2, 16, false, 16 },
            { 3, 4, 5, true, 2 },
            { 7, 4, 27, true, 24 },
            { 4, 8, 32, false, 16 },
            { 3, 8, 63, true, 24 },
    } };

    for (const Case& c : kCases) {
        const std::array<StreamPlanningInput, 1> inputs{ {
                {
                        .shape = { ZL_Type_numeric, c.numElts, c.eltWidth },
                        .availableStorage = { c.numElts * c.eltWidth, 0 },
                },
        } };
        const std::array<std::byte, 2> headerStorage{ std::byte{ c.nbBits },
                                                      std::byte{ 0x55 } };
        const poly::span<const std::byte> header_h{
            headerStorage.data(), c.hasTailByte ? size_t{ 2 } : size_t{ 1 }
        };
        const CodecDecodePlanningContext codec{
            .transform          = kBitunpackTransform,
            .frameFormatVersion = 21,
            .codecHeader_h      = header_h,
        };
        std::array<CodecDecodeOutputPlan, 1> outputs{};

        const ZL_Report result =
                planBitunpackOutputs(codec, inputs, outputs, nullptr);

        ASSERT_FALSE(ZL_isError(result))
                << "eltWidth=" << c.eltWidth << " nbBits=" << int(c.nbBits);
        EXPECT_EQ(ZL_validResult(result), 1u);
        EXPECT_EQ(outputs[0].shape.type, ZL_Type_serial);
        EXPECT_EQ(outputs[0].shape.numElts, c.expectedBytes);
        EXPECT_EQ(outputs[0].shape.eltWidth, 1u);
        EXPECT_EQ(outputs[0].storageSize.dataBytes, c.expectedBytes);
        EXPECT_EQ(outputs[0].storageSize.stringLengthsBytes, 0u);
        EXPECT_FALSE(outputs[0].alias.has_value());
    }
}

TEST(PlanBitunpackOutputTest, RejectsInvalidHeaderSizesAsHeaderUnknown)
{
    // DI_bitunpack returns header_unknown for 0-byte or >=3-byte headers.
    // Fails if an invalid header size is accepted, mapped to another code, or
    // modifies the caller's output slot.
    const std::array<StreamPlanningInput, 1> inputs{ {
            {
                    .shape            = { ZL_Type_numeric, 4, 2 },
                    .availableStorage = { 8, 0 },
            },
    } };
    const std::array<std::byte, 3> threeBytes{ std::byte{ 9 },
                                               std::byte{ 1 },
                                               std::byte{ 0 } };
    const std::array<poly::span<const std::byte>, 2> badHeaders{
        poly::span<const std::byte>{},
        poly::span<const std::byte>{ threeBytes.data(), threeBytes.size() },
    };

    for (const poly::span<const std::byte> header_h : badHeaders) {
        const CodecDecodePlanningContext codec{
            .transform          = kBitunpackTransform,
            .frameFormatVersion = 21,
            .codecHeader_h      = header_h,
        };
        const CodecDecodeOutputPlan original = sentinelOutput();
        std::array<CodecDecodeOutputPlan, 1> outputs{ original };

        const ZL_Report result =
                planBitunpackOutputs(codec, inputs, outputs, nullptr);

        EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_header_unknown);
        expectUnchanged(outputs[0], original);
    }
}

TEST(PlanBitunpackOutputTest,
     RejectsInvalidBitWidthsAndTrailingBitsAsCorruption)
{
    // Protects DI_bitunpack corruption rules: nbBits > 8*eltWidth and 2-byte
    // headers when remNbBits == 0 (including nbElts == 0 and nbBits == 0).
    // Fails if any invalid case plans or mutates the output slot.
    struct BadCase {
        const char* name;
        ZL_Type type;
        size_t numElts;
        size_t eltWidth;
        size_t dataBytes;
        uint8_t nbBits;
        bool twoByteHeader;
    };
    constexpr std::array<BadCase, 9> kCases{ {
            { "nbBits > 8*1", ZL_Type_numeric, 4, 1, 4, 9, false },
            { "nbBits > 8*2", ZL_Type_numeric, 4, 2, 8, 17, false },
            { "nbBits > 8*4", ZL_Type_numeric, 4, 4, 16, 33, false },
            { "nbBits > 8*8", ZL_Type_numeric, 4, 8, 32, 65, false },
            { "2-byte header with exact byte multiple",
              ZL_Type_numeric,
              8,
              1,
              8,
              3,
              true },
            { "2-byte header with empty input",
              ZL_Type_numeric,
              0,
              2,
              0,
              9,
              true },
            { "2-byte header with nbBits == 0",
              ZL_Type_numeric,
              5,
              1,
              5,
              0,
              true },
            { "non-numeric input", ZL_Type_serial, 4, 1, 4, 3, false },
            { "invalid numeric width 3", ZL_Type_numeric, 4, 3, 12, 8, false },
    } };

    for (const BadCase& c : kCases) {
        const std::array<StreamPlanningInput, 1> inputs{ {
                {
                        .shape            = { c.type, c.numElts, c.eltWidth },
                        .availableStorage = { c.dataBytes, 0 },
                },
        } };
        const std::array<std::byte, 2> headerStorage{ std::byte{ c.nbBits },
                                                      std::byte{ 1 } };
        const CodecDecodePlanningContext codec{
            .transform          = kBitunpackTransform,
            .frameFormatVersion = 21,
            .codecHeader_h      = { headerStorage.data(),
                               c.twoByteHeader ? size_t{ 2 } : size_t{ 1 } },
        };
        const CodecDecodeOutputPlan original = sentinelOutput();
        std::array<CodecDecodeOutputPlan, 1> outputs{ original };

        const ZL_Report result =
                planBitunpackOutputs(codec, inputs, outputs, nullptr);

        EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_corruption) << c.name;
        expectUnchanged(outputs[0], original);
    }
}

TEST(PlanBitunpackOutputTest, RejectsUndersizedStorageAndArithmeticOverflow)
{
    // Guards against out-of-bounds reads from undersized inputs and size_t
    // wraparound in inputBytes or totalBits. Fails if either check is skipped
    // or modifies the output slot.
    const std::array<std::byte, 1> header8{ std::byte{ 8 } };
    const CodecDecodePlanningContext codec{
        .transform          = kBitunpackTransform,
        .frameFormatVersion = 21,
        .codecHeader_h      = header8,
    };

    // Undersized input storage.
    {
        const std::array<StreamPlanningInput, 1> inputs{ {
                {
                        .shape            = { ZL_Type_numeric, 4, 2 },
                        .availableStorage = { 7, 0 },
                },
        } };
        const CodecDecodeOutputPlan original = sentinelOutput();
        std::array<CodecDecodeOutputPlan, 1> outputs{ original };

        EXPECT_EQ(
                ZL_errorCode(
                        planBitunpackOutputs(codec, inputs, outputs, nullptr)),
                ZL_ErrorCode_corruption);
        expectUnchanged(outputs[0], original);
    }

    // Input byte count overflow (numElts * eltWidth) while numElts * nbBits
    // fits (nbBits = 1 < eltWidth = 2).
    {
        const std::array<std::byte, 1> header1{ std::byte{ 1 } };
        const CodecDecodePlanningContext codec1{
            .transform          = kBitunpackTransform,
            .frameFormatVersion = 21,
            .codecHeader_h      = header1,
        };
        const std::array<StreamPlanningInput, 1> inputs{ {
                {
                        .shape            = { ZL_Type_numeric,
                                              std::numeric_limits<size_t>::max() / 2 + 1,
                                              2 },
                        .availableStorage = { std::numeric_limits<
                                                      size_t>::max(),
                                              0 },
                },
        } };
        const CodecDecodeOutputPlan original = sentinelOutput();
        std::array<CodecDecodeOutputPlan, 1> outputs{ original };

        EXPECT_EQ(
                ZL_errorCode(
                        planBitunpackOutputs(codec1, inputs, outputs, nullptr)),
                ZL_ErrorCode_integerOverflow);
        expectUnchanged(outputs[0], original);
    }

    // Total bit count overflow (numElts * nbBits) while numElts * eltWidth
    // fits.
    {
        const std::array<StreamPlanningInput, 1> inputs{ {
                {
                        .shape            = { ZL_Type_numeric,
                                              std::numeric_limits<size_t>::max() / 4 + 1,
                                              1 },
                        .availableStorage = { std::numeric_limits<
                                                      size_t>::max(),
                                              0 },
                },
        } };
        const CodecDecodeOutputPlan original = sentinelOutput();
        std::array<CodecDecodeOutputPlan, 1> outputs{ original };

        EXPECT_EQ(
                ZL_errorCode(
                        planBitunpackOutputs(codec, inputs, outputs, nullptr)),
                ZL_ErrorCode_integerOverflow);
        expectUnchanged(outputs[0], original);
    }
}

} // namespace
} // namespace openzl::gpu
