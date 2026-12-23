// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "contrib/gpu/src/codecs/split_n/decode_split_n_binding.hpp"
#include "contrib/gpu/src/codecs/split_n/plan_split_n_output.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "contrib/gpu/src/planning/codec_decode_registry.hpp"
#include "openzl/common/wire_format.h"
#include "openzl/shared/varint.h"
#include "openzl/zl_data.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

constexpr PublicTransformInfo kSerial{ trt_standard,
                                       ZL_StandardTransformID_splitn };
constexpr PublicTransformInfo kStruct{ trt_standard,
                                       ZL_StandardTransformID_splitn_struct };
constexpr PublicTransformInfo kNumeric{ trt_standard,
                                        ZL_StandardTransformID_splitn_num };
constexpr CodecDecodePlanningContext kSerialCodec{ kSerial,
                                                   ZL_MAX_FORMAT_VERSION,
                                                   {} };

StreamPlanningInput segment(ZL_Type type, size_t width, size_t count)
{
    return { { type, count, width }, { width * count, 0 }, {}, {} };
}

TEST(PlanSplitNOutputTest, RegistersAllThreeWireIdsAtCpuDecoderVersions)
{
    for (const auto transform : { kSerial, kStruct, kNumeric }) {
        SCOPED_TRACE(transform.trid);
        const uint32_t introduced =
                transform.trid == ZL_StandardTransformID_splitn ? 9 : 14;
        EXPECT_EQ(findDecodeCodecPlanner(transform, introduced - 1), nullptr);
        const auto* const planner =
                findDecodeCodecPlanner(transform, introduced);
        ASSERT_NE(planner, nullptr);
        EXPECT_EQ(planner->planOutputs, planSplitNOutputs);
    }
}

TEST(PlanSplitNOutputTest, AddsJaggedSegmentsAndIgnoresUnusedHeader)
{
    struct TestCase {
        PublicTransformInfo transform;
        ZL_Type type;
        size_t width;
    };
    for (const auto& test : { TestCase{ kSerial, ZL_Type_serial, 1 },
                              TestCase{ kStruct, ZL_Type_struct, 3 },
                              TestCase{ kStruct, ZL_Type_struct, 257 },
                              TestCase{ kNumeric, ZL_Type_numeric, 8 } }) {
        SCOPED_TRACE(test.transform.trid);
        const std::array header{ std::byte{ 0xff } };
        const CodecDecodePlanningContext codec{ test.transform,
                                                ZL_MAX_FORMAT_VERSION,
                                                header };
        std::array inputs{ segment(test.type, test.width, 3),
                           segment(test.type, test.width, 0),
                           segment(test.type, test.width, 17) };
        ++inputs.back().availableStorage.dataBytes;
        std::array<CodecDecodeOutputPlan, 1> outputs;
        const auto report = planSplitNOutputs(codec, inputs, outputs, nullptr);
        ASSERT_FALSE(ZL_isError(report));
        EXPECT_EQ(ZL_validResult(report), 1u);
        EXPECT_EQ(outputs[0].shape.type, test.type);
        EXPECT_EQ(outputs[0].shape.eltWidth, test.width);
        EXPECT_EQ(outputs[0].shape.numElts, 20u);
        EXPECT_EQ(outputs[0].storageSize.dataBytes, 20 * test.width);
        EXPECT_EQ(outputs[0].storageSize.stringLengthsBytes, 0u);
        EXPECT_FALSE(outputs[0].alias.has_value());
    }
}

TEST(PlanSplitNOutputTest, MatchesCpuZeroInputWidthAndVarintSemantics)
{
    std::array<CodecDecodeOutputPlan, 1> outputs;
    ASSERT_FALSE(
            ZL_isError(planSplitNOutputs(kSerialCodec, {}, outputs, nullptr)));
    EXPECT_EQ(outputs[0].shape.type, ZL_Type_serial);
    EXPECT_EQ(outputs[0].shape.eltWidth, 1u);
    EXPECT_EQ(outputs[0].shape.numElts, 0u);
    EXPECT_EQ(outputs[0].storageSize.dataBytes, 0u);

    uint8_t header_h[ZL_VARINT_LENGTH_64 + 1]{};
    const size_t widthBytes = ZL_varintEncode(257, header_h);
    header_h[widthBytes]    = 0xff; // CPU ignores bytes after the width.
    const auto* bytes_h     = reinterpret_cast<const std::byte*>(header_h);
    CodecDecodePlanningContext codec{ kStruct,
                                      ZL_MAX_FORMAT_VERSION,
                                      { bytes_h, widthBytes + 1 } };
    ASSERT_FALSE(ZL_isError(planSplitNOutputs(codec, {}, outputs, nullptr)));
    EXPECT_EQ(outputs[0].shape.type, ZL_Type_struct);
    EXPECT_EQ(outputs[0].shape.eltWidth, 257u);
    EXPECT_EQ(outputs[0].shape.numElts, 0u);
    EXPECT_EQ(outputs[0].storageSize.dataBytes, 0u);
    EXPECT_FALSE(outputs[0].alias.has_value());

    ASSERT_GT(widthBytes, 1u);
    codec.codecHeader_h  = { bytes_h, widthBytes - 1 };
    const uint8_t* ptr_h = header_h;
    const auto cpuWidth  = ZL_varintDecode(&ptr_h, header_h + widthBytes - 1);
    ASSERT_TRUE(ZL_RES_isError(cpuWidth));
    EXPECT_EQ(
            ZL_errorCode(planSplitNOutputs(codec, {}, outputs, nullptr)),
            ZL_RES_code(cpuWidth));

    codec.codecHeader_h = { bytes_h, ZL_varintEncode(0, header_h) };
    EXPECT_EQ(
            ZL_errorCode(planSplitNOutputs(codec, {}, outputs, nullptr)),
            ZL_ErrorCode_corruption);
}

TEST(PlanSplitNOutputTest, AliasesTheOnlyNonemptySegmentAfterValidation)
{
    std::array inputs{ segment(ZL_Type_serial, 1, 0),
                       segment(ZL_Type_serial, 1, 23),
                       segment(ZL_Type_serial, 1, 0) };
    std::array<CodecDecodeOutputPlan, 1> outputs;
    ASSERT_FALSE(ZL_isError(
            planSplitNOutputs(kSerialCodec, inputs, outputs, nullptr)));
    ASSERT_TRUE(outputs[0].alias.has_value());
    EXPECT_EQ(outputs[0].alias->inputIndex, 1u);
    EXPECT_EQ(outputs[0].alias->offsetBytes, 0u);
    EXPECT_EQ(outputs[0].storageSize.dataBytes, 23u);

    // A zero-length segment still has to satisfy the transform signature.
    inputs.back().shape.type = ZL_Type_struct;
    EXPECT_EQ(
            ZL_errorCode(
                    planSplitNOutputs(kSerialCodec, inputs, outputs, nullptr)),
            ZL_ErrorCode_graph_invalid);

    inputs = { segment(ZL_Type_serial, 1, 0),
               segment(ZL_Type_serial, 1, 0),
               segment(ZL_Type_serial, 1, 0) };
    ASSERT_FALSE(ZL_isError(
            planSplitNOutputs(kSerialCodec, inputs, outputs, nullptr)));
    EXPECT_FALSE(outputs[0].alias.has_value());
    EXPECT_EQ(outputs[0].storageSize.dataBytes, 0u);
}

TEST(PlanSplitNOutputTest, RejectsInconsistentWidthsStorageAndCountOverflow)
{
    const CodecDecodePlanningContext codec{ kStruct,
                                            ZL_MAX_FORMAT_VERSION,
                                            {} };
    std::array inputs{ segment(ZL_Type_struct, 3, 9),
                       segment(ZL_Type_struct, 2, 0) };
    std::array<CodecDecodeOutputPlan, 1> outputs;
    EXPECT_EQ(
            ZL_errorCode(planSplitNOutputs(codec, inputs, outputs, nullptr)),
            ZL_ErrorCode_node_unexpected_input_type);
    // Core validates all input types before the decoder checks widths.
    const std::array wrongType{ inputs[0],
                                inputs[1],
                                segment(ZL_Type_serial, 1, 7) };
    EXPECT_EQ(
            ZL_errorCode(planSplitNOutputs(codec, wrongType, outputs, nullptr)),
            ZL_ErrorCode_graph_invalid);

    inputs[1] = segment(ZL_Type_struct, 3, 7);
    --inputs[1].availableStorage.dataBytes;
    EXPECT_EQ(
            ZL_errorCode(planSplitNOutputs(codec, inputs, outputs, nullptr)),
            ZL_ErrorCode_corruption);

    const size_t max = std::numeric_limits<size_t>::max();
    const std::array overflowingSum{ segment(ZL_Type_serial, 1, max),
                                     segment(ZL_Type_serial, 1, 1) };
    EXPECT_EQ(
            ZL_errorCode(planSplitNOutputs(
                    kSerialCodec, overflowingSum, outputs, nullptr)),
            ZL_ErrorCode_integerOverflow);
}

TEST(DecodeSplitNBindingTest, ChecksAddressesAndPreservesSegmentOrder)
{
    const std::array inputs{
        InputStreamInfo{ { ZL_Type_serial, 7, 1 }, { 7, 0 }, {}, {} },
        InputStreamInfo{ { ZL_Type_serial, 0, 1 }, { 0, 0 }, {}, {} },
        InputStreamInfo{ { ZL_Type_serial, 3, 1 }, { 3, 0 }, {}, {} },
    };
    const std::array outputs{
        OutputStreamInfo{ { ZL_Type_serial, 10, 1 }, { 10, 0 } },
    };
    std::array<std::byte, 16> src{};
    std::array<std::byte, 12> dst{};
    std::array addresses{ BoundInputStream{ src.data() + 1 },
                          BoundInputStream{},
                          BoundInputStream{ src.data() + 8 } };
    std::array destinations{ BoundOutputStream{ dst.data() + 1 } };
    const BoundCodecRun run{
        { kSerial, ZL_MAX_FORMAT_VERSION, {}, inputs, outputs },
        addresses,
        destinations
    };
    ASSERT_TRUE(isSplitNRun(run.info));
    EXPECT_TRUE(isBoundSplitNRun(run));
    addresses.back().data_d = nullptr;
    EXPECT_FALSE(isBoundSplitNRun(run));
    addresses.back().data_d     = src.data() + 8;
    destinations.front().data_d = nullptr;
    EXPECT_FALSE(isBoundSplitNRun(run));

    auto malformed   = run;
    malformed.inputs = {};
    EXPECT_FALSE(isBoundSplitNRun(malformed));
    auto wrongOutputs                     = outputs;
    wrongOutputs[0].storageSize.dataBytes = 9;
    malformed.info.outputs                = wrongOutputs;
    EXPECT_FALSE(isSplitNRun(malformed.info));
}

} // namespace
} // namespace openzl::gpu
