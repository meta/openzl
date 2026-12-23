// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "contrib/gpu/src/codecs/partition/plan_partition_output.hpp"
#include "contrib/gpu/src/codecs/partition/tests/partition_test_frames.h"
#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "contrib/gpu/src/planning/codec_decode_registry.hpp"
#include "openzl/codecs/zl_partition.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/codecs/Partition.hpp"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/zl_data.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_errors_types.h"

namespace openzl::gpu {
namespace {

constexpr PublicTransformInfo kPartitionTransform{
    .trt  = trt_standard,
    .trid = ZL_StandardTransformID_partition,
};

CodecDecodeOutputPlan sentinelOutput()
{
    return CodecDecodeOutputPlan{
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

TEST(PlanPartitionOutputTest, RegistryEnforcesFormatVersionGate)
{
    // Protects the wire-format compatibility floor for partition (format 24).
    // Fails if planning accepts format < 24 or omits partition at >= 24.
    EXPECT_EQ(findDecodeCodecPlanner(kPartitionTransform, 23), nullptr);
    const DecodeCodecPlanner* const planner =
            findDecodeCodecPlanner(kPartitionTransform, 24);
    ASSERT_NE(planner, nullptr);
    EXPECT_EQ(planner->minFormatVersion, 24u);
    EXPECT_EQ(planner->planOutputs, &planPartitionOutputs);
    EXPECT_EQ(planner->planningPrefixBytes, 0u);
    EXPECT_EQ(planner->planningSuffixBytes, 0u);
}

TEST(PlanPartitionOutputTest, SizesAllHeaderModesAndWidths)
{
    // Verifies that real preset, power-of-2 custom, and general varint custom
    // headers size 1-, 2-, 4-, and 8-byte numeric outputs without aliasing.
    // Fails if any header mode or width computes the wrong output shape or
    // size.
    struct Case {
        const char* name;
        test::PartitionStreams streams;
    };
    const std::vector<Case> cases{
        { "u8_custom_varint",
          test::encodePartition(
                  test::makePartitionValues<uint8_t>(29, 0, 255, 1),
                  nodes::Partition{ 0, { 16, 112, 128 } }) },
        { "u16_preset_varbyte16",
          test::encodePartition(
                  test::makePartitionValues<uint16_t>(37, 0, 65535, 2),
                  nodes::Partition{ ZL_PartitionParamsPreset_varbyte16 }) },
        { "u32_preset_offsets",
          test::encodePartition(
                  test::makePartitionValues<uint32_t>(41, 1, 1000000, 3),
                  nodes::Partition{
                          ZL_PartitionParamsPreset_quantizeOffsets }) },
        { "u32_preset_lengths",
          test::encodePartition(
                  test::makePartitionValues<uint32_t>(43, 0, 1000000, 4),
                  nodes::Partition{
                          ZL_PartitionParamsPreset_quantizeLengths }) },
        { "u64_custom_pow2",
          test::encodePartition(
                  test::makePartitionValues<uint64_t>(
                          19, 100, (uint64_t{ 1 } << 40), 5),
                  nodes::Partition{ 100,
                                    { 1ULL << 16, 1ULL << 32, 1ULL << 40 } }) },
    };

    for (const Case& tc : cases) {
        SCOPED_TRACE(tc.name);
        const std::array<StreamPlanningInput, 2> inputs{
            StreamPlanningInput{
                    .shape = { ZL_Type_numeric, tc.streams.buckets.size(), 1 },
                    .availableStorage = { tc.streams.buckets.size(), 0 },
            },
            StreamPlanningInput{
                    .shape = { ZL_Type_serial, tc.streams.offsets.size(), 1 },
                    .availableStorage = { tc.streams.offsets.size(), 0 },
            },
        };
        const CodecDecodePlanningContext codec{
            .transform          = kPartitionTransform,
            .frameFormatVersion = 24,
            .codecHeader_h      = tc.streams.codecHeader_h,
        };
        std::array<CodecDecodeOutputPlan, 1> outputs{};

        const ZL_Report result =
                planPartitionOutputs(codec, inputs, outputs, nullptr);

        ASSERT_FALSE(ZL_isError(result));
        EXPECT_EQ(ZL_validResult(result), 1u);
        EXPECT_EQ(outputs[0].shape.type, ZL_Type_numeric);
        EXPECT_EQ(outputs[0].shape.numElts, tc.streams.buckets.size());
        EXPECT_EQ(outputs[0].shape.eltWidth, tc.streams.eltWidth);
        EXPECT_EQ(
                outputs[0].storageSize.dataBytes,
                tc.streams.buckets.size() * tc.streams.eltWidth);
        EXPECT_EQ(outputs[0].storageSize.stringLengthsBytes, 0u);
        EXPECT_FALSE(outputs[0].alias.has_value());
    }
}

TEST(PlanPartitionOutputTest, RejectsMalformedHeadersWithoutMutatingOutput)
{
    // Protects header validation against truncated, unknown-preset, and
    // no-op partition headers. Fails if any corrupt header plans or mutates
    // the caller's output plan.
    const std::array<StreamPlanningInput, 2> inputs{
        StreamPlanningInput{
                .shape            = { ZL_Type_numeric, 4, 1 },
                .availableStorage = { 4, 0 },
        },
        StreamPlanningInput{
                .shape            = { ZL_Type_serial, 8, 1 },
                .availableStorage = { 8, 0 },
        },
    };
    const std::vector<std::vector<std::byte>> badHeaders{
        {},                                // empty header
        { std::byte{ 0x04 | (3u << 3) } }, // invalid preset ID 3
        { std::byte{ 0x08 } },             // startValue=0, 0 partitions
        { std::byte{ 0x08 },
          std::byte{ 0x08 },
          std::byte{ 0x00 } }, // 2 partitions with size 0 in partition 1
        { std::byte{ 0x08 }, std::byte{ 0x08 } }, // no-op: 1 partition at 0
        { std::byte{ 0x28 },
          std::byte{ 0x00 } }, // pow2 bitstream zero sentinel
    };

    for (size_t i = 0; i < badHeaders.size(); ++i) {
        SCOPED_TRACE(i);
        const CodecDecodePlanningContext codec{
            .transform          = kPartitionTransform,
            .frameFormatVersion = 24,
            .codecHeader_h      = badHeaders[i],
        };
        const CodecDecodeOutputPlan orig = sentinelOutput();
        std::array<CodecDecodeOutputPlan, 1> outputs{ orig };

        const ZL_Report result =
                planPartitionOutputs(codec, inputs, outputs, nullptr);

        EXPECT_TRUE(ZL_isError(result));
        expectOutputUnchanged(outputs[0], orig);
    }
}

TEST(PlanPartitionOutputTest, RejectsBadInputShapesAndUndersizedStorage)
{
    // Protects stream type, bucket width, and storage checks before allocation.
    // Fails if a malformed stream descriptor is accepted or mutates output.
    const std::array<std::byte, 1> presetHeader{
        std::byte{ 0x02 | 0x04 } // u32 + preset 0 (quantizeOffsets)
    };
    const CodecDecodePlanningContext codec{
        .transform          = kPartitionTransform,
        .frameFormatVersion = 24,
        .codecHeader_h      = presetHeader,
    };
    const std::array<StreamPlanningInput, 2> validInputs{
        StreamPlanningInput{
                .shape            = { ZL_Type_numeric, 4, 1 },
                .availableStorage = { 4, 0 },
        },
        StreamPlanningInput{
                .shape            = { ZL_Type_serial, 8, 1 },
                .availableStorage = { 8, 0 },
        },
    };

    auto checkRejected = [&](poly::span<const StreamPlanningInput> in,
                             ZL_ErrorCode expectedCode) {
        const CodecDecodeOutputPlan orig = sentinelOutput();
        std::array<CodecDecodeOutputPlan, 1> outputs{ orig };
        const ZL_Report result =
                planPartitionOutputs(codec, in, outputs, nullptr);
        EXPECT_EQ(ZL_errorCode(result), expectedCode);
        expectOutputUnchanged(outputs[0], orig);
    };

    {
        auto in              = validInputs;
        in[0].shape.eltWidth = 2;
        checkRejected(in, ZL_ErrorCode_corruption);
    }
    {
        auto in          = validInputs;
        in[0].shape.type = ZL_Type_serial;
        checkRejected(in, ZL_ErrorCode_corruption);
    }
    {
        auto in          = validInputs;
        in[1].shape.type = ZL_Type_numeric;
        checkRejected(in, ZL_ErrorCode_corruption);
    }
    {
        auto in                          = validInputs;
        in[0].availableStorage.dataBytes = 3;
        checkRejected(in, ZL_ErrorCode_corruption);
    }
    {
        auto in                          = validInputs;
        in[1].availableStorage.dataBytes = 7;
        checkRejected(in, ZL_ErrorCode_corruption);
    }
    {
        const std::array<StreamPlanningInput, 1> oneInput{ validInputs[0] };
        checkRejected(oneInput, ZL_ErrorCode_corruption);
    }
}

TEST(PlanPartitionOutputTest, RejectsOutputByteCapacityOverflow)
{
    // Protects output size multiplication against size_t wraparound. Fails if
    // numElts * eltWidth wraps to a small byte count or mutates output.
    constexpr size_t kNumElts = std::numeric_limits<size_t>::max() / 4 + 1;
    const std::array<StreamPlanningInput, 2> inputs{
        StreamPlanningInput{
                .shape            = { ZL_Type_numeric, kNumElts, 1 },
                .availableStorage = { kNumElts, 0 },
        },
        StreamPlanningInput{
                .shape            = { ZL_Type_serial, 0, 1 },
                .availableStorage = { 0, 0 },
        },
    };
    const std::array<std::byte, 1> u32PresetHeader{
        std::byte{ 0x02 | 0x04 } // u32 + preset 0
    };
    const CodecDecodePlanningContext codec{
        .transform          = kPartitionTransform,
        .frameFormatVersion = 24,
        .codecHeader_h      = u32PresetHeader,
    };
    const CodecDecodeOutputPlan orig = sentinelOutput();
    std::array<CodecDecodeOutputPlan, 1> outputs{ orig };

    const ZL_Report result =
            planPartitionOutputs(codec, inputs, outputs, nullptr);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_integerOverflow);
    expectOutputUnchanged(outputs[0], orig);
}

} // namespace
} // namespace openzl::gpu
