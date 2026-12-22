// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <vector>

#include "contrib/gpu/src/codecs/bitpack/plan_bitpack_output.hpp"
#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "contrib/gpu/src/planning/codec_decode_registry.hpp"
#include "openzl/common/assertion.h"
#include "openzl/common/wire_format.h"
#include "openzl/zl_data.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_errors_types.h"

namespace openzl::gpu {
namespace {

constexpr PublicTransformInfo kBitpackIntTransform{
    .trt  = trt_standard,
    .trid = ZL_StandardTransformID_bitpack_int,
};

constexpr PublicTransformInfo kBitpackSerialTransform{
    .trt  = trt_standard,
    .trid = ZL_StandardTransformID_bitpack_serial,
};

constexpr std::byte encodeHeaderByte0(uint8_t log2Width, uint8_t nbBits)
{
    return std::byte{ static_cast<uint8_t>(
            (log2Width << 6) | static_cast<uint8_t>(nbBits - 1u)) };
}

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

TEST(PlanBitpackOutputTest, RegistryEnforcesBitpackIntMinFormatVersion)
{
    EXPECT_EQ(findDecodeCodecPlanner(kBitpackIntTransform, 2), nullptr);
    EXPECT_EQ(
            findDecodeCodecPlanner(
                    { trt_custom, ZL_StandardTransformID_bitpack_int }, 21),
            nullptr);
    for (const uint32_t version : { uint32_t{ 3 }, uint32_t{ 21 } }) {
        const DecodeCodecPlanner* const planner =
                findDecodeCodecPlanner(kBitpackIntTransform, version);
        ASSERT_NE(planner, nullptr) << "version=" << version;
        EXPECT_EQ(planner->minFormatVersion, 3u);
        EXPECT_EQ(planner->planOutputs, &planBitpackIntOutputs);
        EXPECT_EQ(planner->planningPrefixBytes, 0u);
        EXPECT_EQ(planner->planningSuffixBytes, 0u);
    }
}

TEST(PlanBitpackOutputTest, SizesAllNumericWidthsAndHeaderVariants)
{
    struct Case {
        size_t packedSize;
        uint8_t log2Width;
        uint8_t nbBits;
        bool twoByteHeader;
        uint8_t extraElts;
        size_t expectedElts;
        size_t expectedWidth;
    };
    constexpr std::array<Case, 11> kCases{ {
            { 0, 0, 1, false, 0, 0, 1 },
            { 0, 3, 64, true, 0, 0, 8 },
            { 1, 0, 1, true, 7, 1, 1 },
            { 3, 0, 3, false, 0, 8, 1 },
            { 3, 0, 3, true, 1, 7, 1 },
            { 10, 0, 8, true, 0, 10, 1 },
            { 9, 1, 13, false, 0, 5, 2 },
            { 16, 1, 16, false, 0, 8, 2 },
            { 24, 2, 27, false, 0, 7, 4 },
            { 24, 3, 63, false, 0, 3, 8 },
            { 40, 3, 64, false, 0, 5, 8 },
    } };

    for (const Case& c : kCases) {
        const std::array<StreamPlanningInput, 1> inputs{ {
                {
                        .shape            = { ZL_Type_serial, c.packedSize, 1 },
                        .availableStorage = { c.packedSize, 0 },
                },
        } };
        const std::array<std::byte, 2> headerStorage{
            encodeHeaderByte0(c.log2Width, c.nbBits),
            std::byte{ c.extraElts },
        };
        const CodecDecodePlanningContext codec{
            .transform          = kBitpackIntTransform,
            .frameFormatVersion = 21,
            .codecHeader_h      = { headerStorage.data(),
                               c.twoByteHeader ? size_t{ 2 } : size_t{ 1 } },
        };
        std::array<CodecDecodeOutputPlan, 1> outputs{};

        const ZL_Report result =
                planBitpackIntOutputs(codec, inputs, outputs, nullptr);

        ASSERT_FALSE(ZL_isError(result)) << "width=" << c.expectedWidth
                                         << " nbBits=" << unsigned{ c.nbBits };
        EXPECT_EQ(ZL_validResult(result), 1u);
        EXPECT_EQ(outputs[0].shape.type, ZL_Type_numeric);
        EXPECT_EQ(outputs[0].shape.numElts, c.expectedElts);
        EXPECT_EQ(outputs[0].shape.eltWidth, c.expectedWidth);
        EXPECT_EQ(
                outputs[0].storageSize.dataBytes,
                c.expectedElts * c.expectedWidth);
        EXPECT_EQ(outputs[0].storageSize.stringLengthsBytes, 0u);
        EXPECT_FALSE(outputs[0].alias.has_value());
    }
}

TEST(PlanBitpackOutputTest, RejectsInvalidHeaderSizesAsHeaderUnknown)
{
    const std::array<StreamPlanningInput, 1> inputs{ {
            {
                    .shape            = { ZL_Type_serial, 8, 1 },
                    .availableStorage = { 8, 0 },
            },
    } };
    const std::array<std::vector<std::byte>, 2> badHeaders{ {
            {},
            { encodeHeaderByte0(0, 8), std::byte{ 0 }, std::byte{ 0 } },
    } };

    for (const std::vector<std::byte>& header_h : badHeaders) {
        const CodecDecodePlanningContext codec{
            .transform          = kBitpackIntTransform,
            .frameFormatVersion = 21,
            .codecHeader_h      = { header_h.data(), header_h.size() },
        };
        const CodecDecodeOutputPlan original = sentinelOutput();
        std::array<CodecDecodeOutputPlan, 1> outputs{ original };

        EXPECT_EQ(
                ZL_errorCode(
                        planBitpackIntOutputs(codec, inputs, outputs, nullptr)),
                ZL_ErrorCode_header_unknown);
        expectUnchanged(outputs[0], original);
    }
}

TEST(PlanBitpackOutputTest,
     RejectsInvalidHeadersFillMismatchesAndShapesAsCorruption)
{
    struct BadCase {
        const char* name;
        ZL_Type type;
        size_t eltWidth;
        size_t packedSize;
        size_t dataBytes;
        uint8_t log2Width;
        uint8_t nbBits;
        bool twoByteHeader;
        uint8_t extraElts;
    };
    constexpr std::array<BadCase, 11> kCases{ {
            { "nbBits > 8*1", ZL_Type_serial, 1, 9, 9, 0, 9, false, 0 },
            { "nbBits > 8*2", ZL_Type_serial, 1, 17, 17, 1, 17, false, 0 },
            { "nbBits > 8*4", ZL_Type_serial, 1, 33, 33, 2, 33, false, 0 },
            { "nbBits == 64 in width 1",
              ZL_Type_serial,
              1,
              8,
              8,
              0,
              64,
              false,
              0 },
            { "extraElts > maxNbElts", ZL_Type_serial, 1, 1, 1, 0, 3, true, 3 },
            { "empty input with nonzero extraElts",
              ZL_Type_serial,
              1,
              0,
              0,
              0,
              1,
              true,
              1 },
            { "too many omitted elements leave trailing byte unfilled",
              ZL_Type_serial,
              1,
              7,
              7,
              0,
              6,
              true,
              1 },
            { "1-byte packed stream cannot hold one 9-bit element",
              ZL_Type_serial,
              1,
              1,
              1,
              1,
              9,
              false,
              0 },
            { "non-serial input", ZL_Type_numeric, 1, 8, 8, 0, 8, false, 0 },
            { "serial input width != 1",
              ZL_Type_serial,
              2,
              8,
              16,
              0,
              8,
              false,
              0 },
            { "undersized input storage",
              ZL_Type_serial,
              1,
              8,
              7,
              0,
              8,
              false,
              0 },
    } };

    for (const BadCase& c : kCases) {
        const std::array<StreamPlanningInput, 1> inputs{ {
                {
                        .shape = { c.type, c.packedSize, c.eltWidth },
                        .availableStorage = { c.dataBytes, 0 },
                },
        } };
        const std::array<std::byte, 2> headerStorage{
            encodeHeaderByte0(c.log2Width, c.nbBits),
            std::byte{ c.extraElts },
        };
        const CodecDecodePlanningContext codec{
            .transform          = kBitpackIntTransform,
            .frameFormatVersion = 21,
            .codecHeader_h      = { headerStorage.data(),
                               c.twoByteHeader ? size_t{ 2 } : size_t{ 1 } },
        };
        const CodecDecodeOutputPlan original = sentinelOutput();
        std::array<CodecDecodeOutputPlan, 1> outputs{ original };

        EXPECT_EQ(
                ZL_errorCode(
                        planBitpackIntOutputs(codec, inputs, outputs, nullptr)),
                ZL_ErrorCode_corruption)
                << c.name;
        expectUnchanged(outputs[0], original);
    }
}

TEST(PlanBitpackOutputTest, RejectsBitAndOutputByteOverflows)
{
    // packedSize > SIZE_MAX / 8 overflows packedSize * 8 in header parsing.
    {
        const std::array<std::byte, 1> header{ encodeHeaderByte0(0, 8) };
        const CodecDecodePlanningContext codec{
            .transform          = kBitpackIntTransform,
            .frameFormatVersion = 21,
            .codecHeader_h      = header,
        };
        const std::array<StreamPlanningInput, 1> inputs{ {
                {
                        .shape            = { ZL_Type_serial,
                                              std::numeric_limits<size_t>::max() / 8 + 1,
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
                        planBitpackIntOutputs(codec, inputs, outputs, nullptr)),
                ZL_ErrorCode_integerOverflow);
        expectUnchanged(outputs[0], original);
    }

    // 1-bit packing of 8-byte elements expands 64x, so numElts * eltWidth can
    // overflow size_t even when packedSize * 8 fits.
    {
        const std::array<std::byte, 1> header{ encodeHeaderByte0(3, 1) };
        const CodecDecodePlanningContext codec{
            .transform          = kBitpackIntTransform,
            .frameFormatVersion = 21,
            .codecHeader_h      = header,
        };
        const size_t packed = std::numeric_limits<size_t>::max() / 64 + 1;
        const std::array<StreamPlanningInput, 1> inputs{ {
                {
                        .shape            = { ZL_Type_serial, packed, 1 },
                        .availableStorage = { packed, 0 },
                },
        } };
        const CodecDecodeOutputPlan original = sentinelOutput();
        std::array<CodecDecodeOutputPlan, 1> outputs{ original };

        EXPECT_EQ(
                ZL_errorCode(
                        planBitpackIntOutputs(codec, inputs, outputs, nullptr)),
                ZL_ErrorCode_integerOverflow);
        expectUnchanged(outputs[0], original);
    }
}

TEST(PlanBitpackOutputTest, RejectsOldFormatVersionAndWrongTransform)
{
    const std::array<std::byte, 1> header{ encodeHeaderByte0(0, 8) };
    const std::array<StreamPlanningInput, 1> inputs{ {
            {
                    .shape            = { ZL_Type_serial, 4, 1 },
                    .availableStorage = { 4, 0 },
            },
    } };
    const CodecDecodeOutputPlan original = sentinelOutput();
    std::array<CodecDecodeOutputPlan, 1> outputs{ original };

    const CodecDecodePlanningContext oldVersion{
        .transform          = kBitpackIntTransform,
        .frameFormatVersion = 2,
        .codecHeader_h      = header,
    };
    EXPECT_EQ(
            ZL_errorCode(planBitpackIntOutputs(
                    oldVersion, inputs, outputs, nullptr)),
            ZL_ErrorCode_formatVersion_unsupported);
    expectUnchanged(outputs[0], original);

    const CodecDecodePlanningContext wrongTransform{
        .transform          = { trt_standard, ZL_StandardTransformID_zigzag },
        .frameFormatVersion = 21,
        .codecHeader_h      = header,
    };
#if ZL_ENABLE_ASSERT
    EXPECT_DEATH(
            (void)planBitpackIntOutputs(
                    wrongTransform, inputs, outputs, nullptr),
            "");
#else
    EXPECT_EQ(
            ZL_errorCode(planBitpackIntOutputs(
                    wrongTransform, inputs, outputs, nullptr)),
            ZL_ErrorCode_logicError);
    expectUnchanged(outputs[0], original);
#endif
}

TEST(PlanBitpackOutputTest, RegistryEnforcesBitpackSerialMinFormatVersion)
{
    EXPECT_EQ(findDecodeCodecPlanner(kBitpackSerialTransform, 2), nullptr);
    EXPECT_EQ(
            findDecodeCodecPlanner(
                    { trt_custom, ZL_StandardTransformID_bitpack_serial }, 21),
            nullptr);
    for (const uint32_t version : { uint32_t{ 3 }, uint32_t{ 21 } }) {
        const DecodeCodecPlanner* const planner =
                findDecodeCodecPlanner(kBitpackSerialTransform, version);
        ASSERT_NE(planner, nullptr) << "version=" << version;
        EXPECT_EQ(planner->minFormatVersion, 3u);
        EXPECT_EQ(planner->planOutputs, &planBitpackSerialOutputs);
        EXPECT_EQ(planner->planningPrefixBytes, 0u);
        EXPECT_EQ(planner->planningSuffixBytes, 0u);
    }
}

TEST(PlanBitpackOutputTest, SizesBitpackSerialAndRejectsNonUnitElementWidth)
{
    struct SerialCase {
        size_t packedSize;
        uint8_t nbBits;
        bool twoByteHeader;
        uint8_t extraElts;
        size_t expectedElts;
    };
    constexpr std::array<SerialCase, 10> kValid{ {
            { 0, 1, false, 0, 0 },
            { 1, 1, true, 7, 1 },
            { 2, 2, false, 0, 8 },
            { 3, 3, false, 0, 8 },
            { 3, 3, true, 1, 7 },
            { 4, 4, false, 0, 8 },
            { 5, 5, false, 0, 8 },
            { 6, 6, false, 0, 8 },
            { 7, 7, false, 0, 8 },
            { 10, 8, false, 0, 10 },
    } };
    for (const SerialCase& c : kValid) {
        const std::array<StreamPlanningInput, 1> inputs{ {
                {
                        .shape            = { ZL_Type_serial, c.packedSize, 1 },
                        .availableStorage = { c.packedSize, 0 },
                },
        } };
        const std::array<std::byte, 2> headerStorage{
            encodeHeaderByte0(0, c.nbBits),
            std::byte{ c.extraElts },
        };
        const CodecDecodePlanningContext codec{
            .transform          = kBitpackSerialTransform,
            .frameFormatVersion = 21,
            .codecHeader_h      = { headerStorage.data(),
                               c.twoByteHeader ? size_t{ 2 } : size_t{ 1 } },
        };
        std::array<CodecDecodeOutputPlan, 1> outputs{};

        const ZL_Report result =
                planBitpackSerialOutputs(codec, inputs, outputs, nullptr);
        ASSERT_FALSE(ZL_isError(result)) << "nbBits=" << unsigned{ c.nbBits };
        EXPECT_EQ(ZL_validResult(result), 1u);
        EXPECT_EQ(outputs[0].shape.type, ZL_Type_serial);
        EXPECT_EQ(outputs[0].shape.numElts, c.expectedElts);
        EXPECT_EQ(outputs[0].shape.eltWidth, 1u);
        EXPECT_EQ(outputs[0].storageSize.dataBytes, c.expectedElts);
        EXPECT_EQ(outputs[0].storageSize.stringLengthsBytes, 0u);
        EXPECT_FALSE(outputs[0].alias.has_value());
    }

    // Core's DI_bitpack_serialized rejects eltWidth != 1 with header_unknown.
    const std::array<StreamPlanningInput, 1> inputs8{ {
            {
                    .shape            = { ZL_Type_serial, 8, 1 },
                    .availableStorage = { 8, 0 },
            },
    } };
    for (const uint8_t log2W : { uint8_t{ 1 }, uint8_t{ 2 }, uint8_t{ 3 } }) {
        const std::array<std::byte, 1> header{ encodeHeaderByte0(log2W, 8) };
        const CodecDecodePlanningContext codec{
            .transform          = kBitpackSerialTransform,
            .frameFormatVersion = 21,
            .codecHeader_h      = header,
        };
        const CodecDecodeOutputPlan original = sentinelOutput();
        std::array<CodecDecodeOutputPlan, 1> outputs{ original };

        EXPECT_EQ(
                ZL_errorCode(planBitpackSerialOutputs(
                        codec, inputs8, outputs, nullptr)),
                ZL_ErrorCode_header_unknown)
                << "log2Width=" << unsigned{ log2W };
        expectUnchanged(outputs[0], original);
    }

    // Rejects fill mismatch, nbBits > 8, bit-count overflow, and wrong
    // transform.
    {
        const std::array<std::byte, 2> badFill{ encodeHeaderByte0(0, 6),
                                                std::byte{ 1 } };
        const std::array<StreamPlanningInput, 1> inputs7{ {
                {
                        .shape            = { ZL_Type_serial, 7, 1 },
                        .availableStorage = { 7, 0 },
                },
        } };
        const CodecDecodePlanningContext codec{
            .transform          = kBitpackSerialTransform,
            .frameFormatVersion = 21,
            .codecHeader_h      = badFill,
        };
        const CodecDecodeOutputPlan original = sentinelOutput();
        std::array<CodecDecodeOutputPlan, 1> outputs{ original };
        EXPECT_EQ(
                ZL_errorCode(planBitpackSerialOutputs(
                        codec, inputs7, outputs, nullptr)),
                ZL_ErrorCode_corruption);
        expectUnchanged(outputs[0], original);
    }
    {
        // 8 elements * 9 bits = 9 packed bytes (exact fill), isolating
        // nbBits > 8 on 1-byte serial output.
        const std::array<std::byte, 1> wideBits{ encodeHeaderByte0(0, 9) };
        const std::array<StreamPlanningInput, 1> inputs9{ {
                {
                        .shape            = { ZL_Type_serial, 9, 1 },
                        .availableStorage = { 9, 0 },
                },
        } };
        const CodecDecodePlanningContext codec{
            .transform          = kBitpackSerialTransform,
            .frameFormatVersion = 21,
            .codecHeader_h      = wideBits,
        };
        const CodecDecodeOutputPlan original = sentinelOutput();
        std::array<CodecDecodeOutputPlan, 1> outputs{ original };
        EXPECT_EQ(
                ZL_errorCode(planBitpackSerialOutputs(
                        codec, inputs9, outputs, nullptr)),
                ZL_ErrorCode_corruption);
        expectUnchanged(outputs[0], original);
    }
    {
        const std::array<std::byte, 1> header{ encodeHeaderByte0(0, 8) };
        const std::array<StreamPlanningInput, 1> overflowIn{ {
                {
                        .shape            = { ZL_Type_serial,
                                              std::numeric_limits<size_t>::max() / 8 + 1,
                                              1 },
                        .availableStorage = { std::numeric_limits<
                                                      size_t>::max(),
                                              0 },
                },
        } };
        const CodecDecodePlanningContext codec{
            .transform          = kBitpackSerialTransform,
            .frameFormatVersion = 21,
            .codecHeader_h      = header,
        };
        const CodecDecodeOutputPlan original = sentinelOutput();
        std::array<CodecDecodeOutputPlan, 1> outputs{ original };
        EXPECT_EQ(
                ZL_errorCode(planBitpackSerialOutputs(
                        codec, overflowIn, outputs, nullptr)),
                ZL_ErrorCode_integerOverflow);
        expectUnchanged(outputs[0], original);
    }
    {
        const std::array<std::byte, 1> header{ encodeHeaderByte0(0, 8) };
        const CodecDecodePlanningContext wrongTransform{
            .transform          = kBitpackIntTransform,
            .frameFormatVersion = 21,
            .codecHeader_h      = header,
        };
        const CodecDecodeOutputPlan original = sentinelOutput();
        std::array<CodecDecodeOutputPlan, 1> outputs{ original };
#if ZL_ENABLE_ASSERT
        EXPECT_DEATH(
                (void)planBitpackSerialOutputs(
                        wrongTransform, inputs8, outputs, nullptr),
                "");
#else
        EXPECT_EQ(
                ZL_errorCode(planBitpackSerialOutputs(
                        wrongTransform, inputs8, outputs, nullptr)),
                ZL_ErrorCode_logicError);
        expectUnchanged(outputs[0], original);
#endif
    }
}

} // namespace
} // namespace openzl::gpu
