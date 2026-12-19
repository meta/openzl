// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <vector>

#include "contrib/gpu/src/codecs/divide_by/plan_divide_by_output.hpp"
#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "openzl/common/wire_format.h"
#include "openzl/shared/varint.h"
#include "openzl/zl_data.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_errors_types.h"

namespace openzl::gpu {
namespace {

constexpr PublicTransformInfo kDivideByTransform{
    .trt  = trt_standard,
    .trid = ZL_StandardTransformID_divide_by,
};

std::vector<std::byte> encodeVarint(uint64_t value)
{
    uint8_t buf[ZL_VARINT_LENGTH_64]{};
    const size_t size = ZL_varintEncode(value, buf);
    std::vector<std::byte> out(size);
    for (size_t i = 0; i < size; ++i) {
        out[i] = std::byte{ buf[i] };
    }
    return out;
}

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

void expectOutputUnchanged(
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

TEST(PlanDivideByOutputTest, SizesAllSupportedWidthsAndEdgeHeaders)
{
    // Protects output sizing across widths 1, 2, 4, and 8 bytes, empty streams,
    // max-width varint divisors (including 10-byte UINT64_MAX), and core's
    // lenient varint parsing (non-canonical and trailing header bytes). Fails
    // if any valid divide_by run is rejected or produces the wrong shape,
    // storage size, or alias.
    struct Case {
        size_t eltWidth;
        size_t numElts;
        std::vector<std::byte> header;
    };
    std::vector<std::byte> trailingHeader = encodeVarint(7);
    trailingHeader.push_back(std::byte{ 0xAB });
    const std::vector<Case> cases{
        { 1, 17, encodeVarint(1) },
        { 1, 19, encodeVarint(UINT8_MAX) },
        { 1, 0, encodeVarint(3) },
        { 2, 23, encodeVarint(UINT16_MAX) },
        { 4, 29, encodeVarint(UINT32_MAX) },
        { 8, 31, encodeVarint(UINT64_MAX) },
        { 4, 5, { std::byte{ 0x85 }, std::byte{ 0x00 } } },
        { 2, 11, trailingHeader },
    };

    for (const Case& c : cases) {
        const StreamPlanningInput input{
            .shape = {
                    .type     = ZL_Type_numeric,
                    .numElts  = c.numElts,
                    .eltWidth = c.eltWidth,
            },
            .availableStorage = {
                    .dataBytes          = c.numElts * c.eltWidth,
                    .stringLengthsBytes = 0,
            },
        };
        const CodecDecodePlanningContext codec{
            .transform          = kDivideByTransform,
            .frameFormatVersion = 16,
            .codecHeader_h      = c.header,
        };
        std::array<CodecDecodeOutputPlan, 1> outputs{ makeSentinelOutput() };

        const ZL_Report result =
                planDivideByOutputs(codec, { &input, 1 }, outputs, nullptr);

        ASSERT_FALSE(ZL_isError(result))
                << "width=" << c.eltWidth << " numElts=" << c.numElts;
        EXPECT_EQ(ZL_validResult(result), 1u);
        EXPECT_EQ(outputs[0].shape.type, ZL_Type_numeric);
        EXPECT_EQ(outputs[0].shape.numElts, c.numElts);
        EXPECT_EQ(outputs[0].shape.eltWidth, c.eltWidth);
        EXPECT_EQ(outputs[0].storageSize.dataBytes, c.numElts * c.eltWidth);
        EXPECT_EQ(outputs[0].storageSize.stringLengthsBytes, 0u);
        EXPECT_FALSE(outputs[0].alias.has_value());
    }
}

TEST(PlanDivideByOutputTest, RejectsMalformedHeadersAsCorruption)
{
    // Protects core header validation parity: empty headers, truncated varints,
    // over-10-byte varints, zero divisors (including on empty inputs), and
    // divisors exceeding the width maximum must fail planning as corruption
    // (broken frame, not CPU fallback) without modifying outputs.
    std::vector<std::byte> tooLongVarint(11, std::byte{ 0x81 });
    tooLongVarint.back() = std::byte{ 0x01 };
    struct Case {
        const char* name;
        size_t eltWidth;
        size_t numElts;
        std::vector<std::byte> header;
    };
    const std::vector<Case> cases{
        { "empty header", 4, 8, {} },
        { "truncated varint", 4, 8, { std::byte{ 0x80 } } },
        { "over-10-byte varint", 8, 8, tooLongVarint },
        { "divisor zero", 4, 8, encodeVarint(0) },
        { "divisor zero on empty input", 4, 0, encodeVarint(0) },
        { "non-canonical zero",
          4,
          8,
          { std::byte{ 0x80 }, std::byte{ 0x00 } } },
        { "u8 divisor > 255", 1, 8, encodeVarint(256) },
        { "u16 divisor > 65535", 2, 8, encodeVarint(65536) },
        { "u32 divisor > UINT32_MAX", 4, 8, encodeVarint(uint64_t{ 1 } << 32) },
    };

    for (const Case& c : cases) {
        const StreamPlanningInput input{
            .shape = {
                    .type     = ZL_Type_numeric,
                    .numElts  = c.numElts,
                    .eltWidth = c.eltWidth,
            },
            .availableStorage = {
                    .dataBytes          = c.numElts * c.eltWidth,
                    .stringLengthsBytes = 0,
            },
        };
        const CodecDecodePlanningContext codec{
            .transform          = kDivideByTransform,
            .frameFormatVersion = 21,
            .codecHeader_h      = c.header,
        };
        const CodecDecodeOutputPlan sentinel = makeSentinelOutput();
        std::array<CodecDecodeOutputPlan, 1> outputs{ sentinel };

        const ZL_Report result =
                planDivideByOutputs(codec, { &input, 1 }, outputs, nullptr);

        EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_corruption) << c.name;
        expectOutputUnchanged(outputs[0], sentinel);
    }
}

TEST(PlanDivideByOutputTest, RejectsInvalidShapesStorageVersionAndOverflow)
{
    // Protects version gates, stream type/width checks, storage bounds, and
    // checked byte-size multiplication. Fails if an unsupported version,
    // invalid width, undersized input, or overflowing size is accepted or
    // mutates caller outputs.
    const std::vector<std::byte> header = encodeVarint(5);
    const StreamPlanningInput validInput{
        .shape            = { ZL_Type_numeric, 4, 4 },
        .availableStorage = { 16, 0 },
    };
    const CodecDecodeOutputPlan sentinel = makeSentinelOutput();

    // Format version below 16 is rejected with formatVersion_unsupported.
    {
        const CodecDecodePlanningContext codec{
            .transform          = kDivideByTransform,
            .frameFormatVersion = 15,
            .codecHeader_h      = header,
        };
        std::array<CodecDecodeOutputPlan, 1> outputs{ sentinel };
        EXPECT_EQ(
                ZL_errorCode(planDivideByOutputs(
                        codec, { &validInput, 1 }, outputs, nullptr)),
                ZL_ErrorCode_formatVersion_unsupported);
        expectOutputUnchanged(outputs[0], sentinel);
    }

    // Wrong input/output count, non-numeric type, unsupported widths, and
    // undersized input storage are rejected as corruption.
    const CodecDecodePlanningContext codec{
        .transform          = kDivideByTransform,
        .frameFormatVersion = 21,
        .codecHeader_h      = header,
    };
    {
        std::array<CodecDecodeOutputPlan, 1> outputs{ sentinel };
        EXPECT_EQ(
                ZL_errorCode(planDivideByOutputs(codec, {}, outputs, nullptr)),
                ZL_ErrorCode_corruption);
        expectOutputUnchanged(outputs[0], sentinel);
    }
    {
        const std::array<StreamPlanningInput, 2> twoInputs{ validInput,
                                                            validInput };
        std::array<CodecDecodeOutputPlan, 1> outputs{ sentinel };
        EXPECT_EQ(
                ZL_errorCode(planDivideByOutputs(
                        codec, twoInputs, outputs, nullptr)),
                ZL_ErrorCode_corruption);
        expectOutputUnchanged(outputs[0], sentinel);
    }
    {
        std::array<CodecDecodeOutputPlan, 2> twoOutputs{ sentinel, sentinel };
        EXPECT_EQ(
                ZL_errorCode(planDivideByOutputs(
                        codec, { &validInput, 1 }, twoOutputs, nullptr)),
                ZL_ErrorCode_corruption);
        expectOutputUnchanged(twoOutputs[0], sentinel);
        expectOutputUnchanged(twoOutputs[1], sentinel);
    }
    for (const ZL_Type badType :
         { ZL_Type_serial, ZL_Type_struct, ZL_Type_string }) {
        StreamPlanningInput input = validInput;
        input.shape.type          = badType;
        std::array<CodecDecodeOutputPlan, 1> outputs{ sentinel };
        EXPECT_EQ(
                ZL_errorCode(planDivideByOutputs(
                        codec, { &input, 1 }, outputs, nullptr)),
                ZL_ErrorCode_corruption);
        expectOutputUnchanged(outputs[0], sentinel);
    }
    for (const size_t badWidth : { size_t{ 0 }, size_t{ 3 }, size_t{ 16 } }) {
        StreamPlanningInput input        = validInput;
        input.shape.eltWidth             = badWidth;
        input.availableStorage.dataBytes = 64;
        std::array<CodecDecodeOutputPlan, 1> outputs{ sentinel };
        EXPECT_EQ(
                ZL_errorCode(planDivideByOutputs(
                        codec, { &input, 1 }, outputs, nullptr)),
                ZL_ErrorCode_corruption);
        expectOutputUnchanged(outputs[0], sentinel);
    }
    {
        StreamPlanningInput shortInput        = validInput;
        shortInput.availableStorage.dataBytes = 15;
        std::array<CodecDecodeOutputPlan, 1> outputs{ sentinel };
        EXPECT_EQ(
                ZL_errorCode(planDivideByOutputs(
                        codec, { &shortInput, 1 }, outputs, nullptr)),
                ZL_ErrorCode_corruption);
        expectOutputUnchanged(outputs[0], sentinel);
    }
    {
        const StreamPlanningInput overflowInput{
            .shape = {
                    .type     = ZL_Type_numeric,
                    .numElts  = std::numeric_limits<size_t>::max() / 4 + 1,
                    .eltWidth = 4,
            },
            .availableStorage = { std::numeric_limits<size_t>::max(), 0 },
        };
        std::array<CodecDecodeOutputPlan, 1> outputs{ sentinel };
        EXPECT_EQ(
                ZL_errorCode(planDivideByOutputs(
                        codec, { &overflowInput, 1 }, outputs, nullptr)),
                ZL_ErrorCode_integerOverflow);
        expectOutputUnchanged(outputs[0], sentinel);
    }
}

} // namespace
} // namespace openzl::gpu
