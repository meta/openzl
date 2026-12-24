// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "contrib/gpu/src/codecs/bitpack/decode_bitpack_binding.hpp"
#include "contrib/gpu/src/codecs/bitpack/plan_bitpack_output.hpp"
#include "contrib/gpu/src/codecs/bitpack/tests/bitpack_test_frames.hpp"
#include "contrib/gpu/src/planning/codec_decode_registry.hpp"

namespace openzl::gpu {
namespace {

constexpr PublicTransformInfo kInt{ trt_standard,
                                    ZL_StandardTransformID_bitpack_int };
constexpr PublicTransformInfo kSerial{ trt_standard,
                                       ZL_StandardTransformID_bitpack_serial };

TEST(BitpackPlanningBindingTest,
     RegistryEnforcesTheMinimumVersionForBothVariants)
{
    for (const auto transform : { kInt, kSerial }) {
        SCOPED_TRACE(transform.trid);
        EXPECT_EQ(findDecodeCodecPlanner(transform, 2), nullptr);
        EXPECT_EQ(
                findDecodeCodecPlanner({ trt_custom, transform.trid }, 3),
                nullptr);
        const auto* planner = findDecodeCodecPlanner(transform, 3);
        ASSERT_NE(planner, nullptr);
        EXPECT_EQ(planner->minFormatVersion, 3u);
        EXPECT_EQ(planner->planOutputs, planBitpackOutputs);
        EXPECT_EQ(planner->planningPrefixBytes, 0u);
        EXPECT_EQ(planner->planningSuffixBytes, 0u);
    }
}

TEST(BitpackPlanningBindingTest,
     AcceptsHeadersThatExplicitlyDescribeTailPadding)
{
    struct Case {
        PublicTransformInfo transform;
        std::array<std::byte, 2> header;
        size_t bytes;
        size_t elts;
        size_t width;
    };
    const Case cases[]{
        { kSerial, { std::byte{ 0x00 }, std::byte{ 7 } }, 1, 1, 1 },
        { kSerial, { std::byte{ 0x02 }, std::byte{ 1 } }, 3, 7, 1 },
        { kInt, { std::byte{ 0x02 }, std::byte{ 1 } }, 3, 7, 1 },
        { kInt, { std::byte{ 0x8c }, std::byte{ 0 } }, 5, 3, 4 },
        { kInt, { std::byte{ 0xff }, std::byte{ 0 } }, 0, 0, 8 },
    };
    for (const auto& c : cases) {
        SCOPED_TRACE(c.transform.trid);
        const StreamPlanningInput input{
            .shape            = { ZL_Type_serial, c.bytes, 1 },
            .availableStorage = { c.bytes, 0 },
        };
        CodecDecodeOutputPlan output;
        const auto report = planBitpackOutputs(
                { c.transform, 3, c.header },
                { &input, 1 },
                { &output, 1 },
                nullptr);
        ASSERT_FALSE(ZL_isError(report)) << ZL_errorCode(report);
        EXPECT_EQ(output.shape.numElts, c.elts);
        EXPECT_EQ(output.shape.eltWidth, c.width);
        EXPECT_EQ(
                output.shape.type,
                c.transform.trid == kSerial.trid ? ZL_Type_serial
                                                 : ZL_Type_numeric);
        EXPECT_EQ(output.storageSize.dataBytes, c.elts * c.width);
    }
}

TEST(BitpackPlanningBindingTest, MatchesCpuPlanAndBindsAllBitWidths)
{
    const auto fixtures = test::makeBitpackCpuFixtures();
    ASSERT_FALSE(fixtures.empty());
    for (const auto& fixture : fixtures) {
        SCOPED_TRACE(
                testing::Message() << "id=" << fixture.transform.trid
                                   << " elts=" << fixture.output.numElts
                                   << " width=" << fixture.output.eltWidth
                                   << " bits=" << fixture.nbBits);
        const StreamPlanningInput input{
            .shape            = { ZL_Type_serial, fixture.packed.size(), 1 },
            .availableStorage = { fixture.packed.size(), 0 },
        };
        CodecDecodeOutputPlan output;
        const auto* planner = findDecodeCodecPlanner(
                fixture.transform, fixture.formatVersion);
        ASSERT_NE(planner, nullptr);
        const ZL_Report plan = planner->planOutputs(
                fixture.context(), { &input, 1 }, { &output, 1 }, nullptr);
        ASSERT_FALSE(ZL_isError(plan));
        EXPECT_EQ(ZL_validResult(plan), 1u);
        EXPECT_EQ(output.shape.type, fixture.output.type);
        EXPECT_EQ(output.shape.numElts, fixture.output.numElts);
        EXPECT_EQ(output.shape.eltWidth, fixture.output.eltWidth);
        EXPECT_EQ(output.storageSize.dataBytes, fixture.decoded.size());
        EXPECT_EQ(output.storageSize.stringLengthsBytes, 0u);
        EXPECT_FALSE(output.alias);

        // Binding may have more storage than the stream's logical extent.
        const InputStreamInfo inputInfo{ input.shape,
                                         { fixture.packed.size() + 1, 0 } };
        const OutputStreamInfo outputInfo{ output.shape, output.storageSize };
        std::vector<uint8_t> dst(fixture.decoded.size());
        const BoundInputStream src{ fixture.packed.data() };
        const BoundOutputStream out{ dst.data() };
        const BoundCodecRun run{
            { fixture.transform,
              fixture.formatVersion,
              fixture.header,
              { &inputInfo, 1 },
              { &outputInfo, 1 } },
            { &src, 1 },
            { &out, 1 },
        };
        EXPECT_TRUE(isBitpackRun(run.info));
        const auto range = asBitpackRange(run);
        ASSERT_TRUE(range);
        EXPECT_EQ(range->src_d, src.data_d);
        EXPECT_EQ(range->dst_d, out.data_d);
        EXPECT_EQ(range->srcBytes, fixture.packed.size());
        EXPECT_EQ(range->nbElts, fixture.output.numElts);
        EXPECT_EQ(range->eltWidth, fixture.output.eltWidth);
        EXPECT_EQ(range->nbBits, fixture.nbBits);
    }
}

TEST(BitpackPlanningBindingTest, BenchmarkPlanReachesExactWireBudgets)
{
    constexpr size_t kBudget = size_t{ 128 } << 20;
    for (const unsigned bits : { 1, 3, 5, 8, 17, 31, 32, 33, 63, 64 }) {
        SCOPED_TRACE(bits);
        size_t total = 0;
        for (const auto& chunk :
             test::bitpackBenchChunks(kBudget, 512, 16384, bits)) {
            EXPECT_GE(chunk.encodedBytes, 512u);
            EXPECT_LE(chunk.encodedBytes, 16384u);
            EXPECT_EQ(chunk.encodedBytes, (chunk.numElts * bits + 7) / 8);
            total += chunk.encodedBytes;
        }
        EXPECT_EQ(total, kBudget);
    }
    // A byte-aligned 24-bit field cannot fill a byte budget not divisible by 3.
    size_t total = 0;
    for (const auto& chunk :
         test::bitpackBenchChunks(kBudget, 512, 16384, 24)) {
        total += chunk.encodedBytes;
    }
    EXPECT_EQ(total, kBudget - kBudget % 3);
    EXPECT_THROW(
            test::bitpackBenchChunks(1024, 1024, 1024, 17),
            std::invalid_argument);
}

TEST(BitpackPlanningBindingTest, PlansEmptyStreamAtMinimumFormat)
{
    // A one-bit header with an explicit zero tail is also valid.
    const std::array header{ std::byte{ 0 }, std::byte{ 0 } };
    const StreamPlanningInput input{ .shape = { ZL_Type_serial, 0, 1 } };
    for (const auto transform : { kInt, kSerial }) {
        CodecDecodeOutputPlan output;
        const ZL_Report plan = planBitpackOutputs(
                { transform, 3, header },
                { &input, 1 },
                { &output, 1 },
                nullptr);
        ASSERT_FALSE(ZL_isError(plan));
        EXPECT_EQ(output.shape.numElts, 0u);
        EXPECT_EQ(output.shape.eltWidth, 1u);
        EXPECT_EQ(output.storageSize.dataBytes, 0u);
        EXPECT_FALSE(output.alias);
        const InputStreamInfo inputInfo{ input.shape, input.availableStorage };
        const OutputStreamInfo outputInfo{ output.shape, output.storageSize };
        const BoundInputStream packed{};
        const BoundOutputStream decoded{};
        const BoundCodecRun run{
            { transform, 3, header, { &inputInfo, 1 }, { &outputInfo, 1 } },
            { &packed, 1 },
            { &decoded, 1 },
        };
        ASSERT_TRUE(asBitpackRange(run));
        EXPECT_EQ(asBitpackRange(run)->nbElts, 0u);
    }
}

TEST(BitpackPlanningBindingTest, RejectsMalformedWireMetadata)
{
    struct Invalid {
        PublicTransformInfo transform;
        size_t packedBytes;
        std::vector<std::byte> header;
        ZL_ErrorCode error;
    };
    const Invalid cases[]{
        { kInt, 1, {}, ZL_ErrorCode_header_unknown },
        { kInt,
          1,
          { std::byte{}, std::byte{}, std::byte{} },
          ZL_ErrorCode_header_unknown },
        { kInt,
          1,
          { std::byte{ 8 } },
          ZL_ErrorCode_corruption }, // nine bits for width 1
        { kSerial, 1, { std::byte{ 0x40 } }, ZL_ErrorCode_header_unknown },
        { kInt, 1, { std::byte{}, std::byte{ 9 } }, ZL_ErrorCode_corruption },
        { kInt, 1, { std::byte{}, std::byte{ 8 } }, ZL_ErrorCode_corruption },
        { kInt, 2, { std::byte{}, std::byte{ 8 } }, ZL_ErrorCode_corruption },
        { kInt,
          3,
          { std::byte{ 0x4f } },
          ZL_ErrorCode_corruption }, // incomplete 16-bit value
    };
    for (const auto& bad : cases) {
        SCOPED_TRACE(
                testing::Message() << "bytes=" << bad.packedBytes
                                   << " header size=" << bad.header.size());
        const StreamPlanningInput input{
            .shape            = { ZL_Type_serial, bad.packedBytes, 1 },
            .availableStorage = { bad.packedBytes, 0 },
        };
        CodecDecodeOutputPlan output{
            .shape       = { ZL_Type_struct, 4, 3 },
            .storageSize = { 12, 0 },
        };
        EXPECT_EQ(
                ZL_errorCode(planBitpackOutputs(
                        { bad.transform, 28, bad.header },
                        { &input, 1 },
                        { &output, 1 },
                        nullptr)),
                bad.error);
        EXPECT_EQ(output.shape.type, ZL_Type_struct);
        EXPECT_EQ(output.shape.numElts, 4u);
        EXPECT_EQ(output.storageSize.dataBytes, 12u);
    }
}

TEST(BitpackPlanningBindingTest, RejectsInvalidPlanningShapesAndOverflow)
{
    const std::array header{ std::byte{ 0xc0 } }; // 1 bit per 8-byte output
    const CodecDecodePlanningContext codec{ kInt, 3, header };
    StreamPlanningInput input{
        .shape            = { ZL_Type_serial, 1, 1 },
        .availableStorage = { 1, 0 },
    };
    CodecDecodeOutputPlan output;
    const auto plan = [&](const CodecDecodePlanningContext& context) {
        return planBitpackOutputs(
                context, { &input, 1 }, { &output, 1 }, nullptr);
    };
    EXPECT_EQ(
            ZL_errorCode(plan({ kInt, 2, header })),
            ZL_ErrorCode_invalidTransform);
    EXPECT_EQ(
            ZL_errorCode(plan({ { trt_custom, kInt.trid }, 3, header })),
            ZL_ErrorCode_invalidTransform);
    EXPECT_EQ(
            ZL_errorCode(
                    planBitpackOutputs(codec, {}, { &output, 1 }, nullptr)),
            ZL_ErrorCode_corruption);
    EXPECT_EQ(
            ZL_errorCode(planBitpackOutputs(codec, { &input, 1 }, {}, nullptr)),
            ZL_ErrorCode_corruption);
    input.shape.type = ZL_Type_numeric;
    EXPECT_EQ(ZL_errorCode(plan(codec)), ZL_ErrorCode_corruption);
    input.shape.type     = ZL_Type_serial;
    input.shape.eltWidth = 2;
    EXPECT_EQ(ZL_errorCode(plan(codec)), ZL_ErrorCode_corruption);
    input.shape.eltWidth             = 1;
    input.availableStorage.dataBytes = 0;
    EXPECT_EQ(ZL_errorCode(plan(codec)), ZL_ErrorCode_corruption);

    const size_t maxPackedBytes = std::numeric_limits<size_t>::max() / 8;
    // First overflow the output allocation, then the input bit count.
    for (size_t bytes : { maxPackedBytes, maxPackedBytes + 1 }) {
        input.shape.numElts = input.availableStorage.dataBytes = bytes;
        EXPECT_EQ(ZL_errorCode(plan(codec)), ZL_ErrorCode_integerOverflow);
    }
}

TEST(BitpackPlanningBindingTest, RejectsMismatchedBoundShapesAndAddresses)
{
    const std::array header{ std::byte{ 0x48 },
                             std::byte{ 0 } }; // 9 bits, width 2
    std::array<uint8_t, 2> data{};
    std::array<uint8_t, 2> dst{};
    InputStreamInfo input{ { ZL_Type_serial, 2, 1 }, { 2, 0 } };
    OutputStreamInfo output{ { ZL_Type_numeric, 1, 2 }, { 2, 0 } };
    BoundInputStream src{ data.data() };
    BoundOutputStream out{ dst.data() };
    BoundCodecRun run{
        { kInt, 3, header, { &input, 1 }, { &output, 1 } },
        { &src, 1 },
        { &out, 1 },
    };
    ASSERT_TRUE(asBitpackRange(run));
    output.shape.type = ZL_Type_serial;
    EXPECT_FALSE(isBitpackRun(run.info));
    output.shape.type     = ZL_Type_numeric;
    output.shape.eltWidth = 1;
    EXPECT_FALSE(isBitpackRun(run.info));
    output.shape.eltWidth = 2;
    output.shape.numElts  = 2;
    EXPECT_FALSE(isBitpackRun(run.info));
    output.shape.numElts         = 1;
    output.storageSize.dataBytes = 1;
    EXPECT_FALSE(isBitpackRun(run.info));
    output.storageSize.dataBytes     = 2;
    input.availableStorage.dataBytes = 1;
    EXPECT_FALSE(isBitpackRun(run.info));
    input.availableStorage.dataBytes = 2;
    src.data_d                       = nullptr;
    EXPECT_FALSE(asBitpackRange(run));
    src.data_d = data.data();
    out.data_d = nullptr;
    EXPECT_FALSE(asBitpackRange(run));
    out.data_d = data.data() + 1;
    EXPECT_FALSE(asBitpackRange(run)); // overlaps one source byte
    out.data_d = reinterpret_cast<void*>(std::numeric_limits<uintptr_t>::max());
    EXPECT_FALSE(asBitpackRange(run));
    out.data_d  = dst.data();
    run.outputs = {};
    EXPECT_FALSE(asBitpackRange(run));
}

} // namespace
} // namespace openzl::gpu
