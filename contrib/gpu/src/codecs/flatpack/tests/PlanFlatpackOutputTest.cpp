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

#include "contrib/gpu/src/codecs/flatpack/decode_flatpack_binding.hpp"
#include "contrib/gpu/src/codecs/flatpack/plan_flatpack_output.hpp"
#include "contrib/gpu/src/codecs/flatpack/tests/flatpack_test_data.hpp"
#include "contrib/gpu/src/planning/codec_decode_registry.hpp"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

constexpr CodecDecodePlanningContext kCodec{
    { trt_standard, ZL_StandardTransformID_flatpack },
    kFlatpackMinFormatVersion,
    {},
};
static_assert(ZL_StandardTransformID_flatpack == 29);

StreamPlanningInput serialInput(
        size_t bytes,
        poly::span<const std::byte> suffix_h = {})
{
    return { { ZL_Type_serial, bytes, 1 }, { bytes, 0 }, {}, suffix_h };
}

void expectPlan(
        const CodecDecodePlanningContext& codec,
        poly::span<const StreamPlanningInput> inputs_h,
        size_t count)
{
    CodecDecodeOutputPlan output;
    const ZL_Report result =
            planFlatpackOutputs(codec, inputs_h, { &output, 1 }, nullptr);
    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), 1u);
    EXPECT_EQ(output.shape.type, ZL_Type_serial);
    EXPECT_EQ(output.shape.eltWidth, 1u);
    EXPECT_EQ(output.shape.numElts, count);
    EXPECT_EQ(output.storageSize.dataBytes, count);
    EXPECT_EQ(output.storageSize.stringLengthsBytes, 0u);
    EXPECT_FALSE(output.alias.has_value());
}

TEST(PlanFlatpackOutputTest, PlansActualCpuStreamsAtEveryBitWidth)
{
    const auto* planner_h =
            findDecodeCodecPlanner(kCodec.transform, kCodec.frameFormatVersion);
    ASSERT_NE(planner_h, nullptr);
    EXPECT_EQ(planner_h->planOutputs, planFlatpackOutputs);
    EXPECT_EQ(planner_h->planningSuffixBytes, 1u);
    EXPECT_EQ(planner_h->planningPrefixBytes, 0u);

    for (size_t entries : { 1, 2, 3, 5, 9, 17, 33, 65, 129, 256 }) {
        for (size_t extra = 0; extra < 8; ++extra) {
            SCOPED_TRACE(testing::Message() << entries << " + " << extra);
            const size_t count  = entries + extra;
            const auto encoded  = test::encodeFlatpack(count, entries);
            const auto alphabet = serialInput(encoded.alphabet.size());
            const auto packed   = serialInput(
                    encoded.packed.size(),
                    { reinterpret_cast<const std::byte*>(
                              &encoded.packed.back()),
                        1 });
            expectPlan(kCodec, std::array{ alphabet, packed }, count);
        }
    }
}

TEST(PlanFlatpackOutputTest, SizesFromStoredPackedTrailer)
{
    const struct {
        size_t alphabetSize;
        size_t packedSize;
        std::byte trailer;
        size_t count;
    } cases[]{
        { 1, 2, std::byte{ 0x20 }, 13 }, // Singleton still uses one index bit.
        { 3, 1, std::byte{ 0x61 }, 3 },
        { 5, 2, std::byte{ 0x1f }, 4 },
        { 17, 4, std::byte{ 0x55 }, 6 },
        { 129, 257, std::byte{ 0x01 }, 256 },
        { 256, 1025, std::byte{ 0x01 }, 1024 },
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(test.alphabetSize);
        const std::array inputs{
            serialInput(test.alphabetSize),
            serialInput(test.packedSize, { &test.trailer, 1 }),
        };
        expectPlan(kCodec, inputs, test.count);
    }
}

TEST(PlanFlatpackOutputTest, InfersCountOnlyWhenPackedLengthDeterminesIt)
{
    const struct {
        size_t alphabetSize;
        size_t packedSize;
        size_t count; // Zero in this table means the count is ambiguous.
    } cases[]{
        { 1, 2, 0 },  // 1-bit: 8..15
        { 3, 3, 0 },  // 2-bit: 8..11
        { 5, 2, 0 },  // 3-bit: 3..5
        { 9, 2, 0 },  // 4-bit: 2..3
        { 17, 2, 0 }, // 5-bit: 2 or 3
        { 17, 3, 4 }, // 5-bit: only 4
        { 33, 4, 0 }, // 6-bit: 4 or 5
        { 33, 2, 2 }, // 6-bit: only 2
        { 65, 8, 0 }, // 7-bit: 8 or 9
        { 65, 2, 2 }, // 7-bit: only 2
        { 129, 1025, 1024 }, { 256, 513, 512 },
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(
                testing::Message() << test.alphabetSize << " alphabet entries, "
                                   << test.packedSize << " packed bytes");
        const std::byte ignored{ 0 };
        const std::array inputs{
            serialInput(test.alphabetSize, { &ignored, 1 }),
            serialInput(test.packedSize),
        };
        if (test.count != 0) {
            expectPlan(kCodec, inputs, test.count);
        } else {
            CodecDecodeOutputPlan output;
            const ZL_Report result = planFlatpackOutputs(
                    kCodec, inputs, { &output, 1 }, nullptr);
            EXPECT_EQ(
                    ZL_errorCode(result),
                    ZL_ErrorCode_temporaryLibraryLimitation);
        }
    }
}

TEST(PlanFlatpackOutputTest, HandlesEmptyAlphabetOrPackedStreamWithoutTrailer)
{
    for (const auto& inputs :
         { std::array{ serialInput(0), serialInput(0) },
           std::array{ serialInput(0), serialInput(57) },
           std::array{ serialInput(1), serialInput(0) },
           std::array{ serialInput(256), serialInput(0) } }) {
        expectPlan(kCodec, inputs, 0);
    }
    const std::byte marker{ 1 };
    const std::array inputs{ serialInput(3), serialInput(1, { &marker, 1 }) };
    expectPlan(kCodec, inputs, 0);
}

TEST(PlanFlatpackOutputTest, ChecksTransformIdentityAndVersion)
{
    const std::byte trailer{ 1 };
    const std::array inputs{ serialInput(256),
                             serialInput(4, { &trailer, 1 }) };
    auto codec = kCodec;
    for (uint32_t version : { 3u,
                              uint32_t{ ZL_MIN_FORMAT_VERSION },
                              uint32_t{ ZL_MAX_FORMAT_VERSION } }) {
        codec.frameFormatVersion = version;
        expectPlan(codec, inputs, 3);
    }
    CodecDecodeOutputPlan output;
    codec.frameFormatVersion = 2;
    EXPECT_EQ(
            ZL_errorCode(planFlatpackOutputs(
                    codec, inputs, { &output, 1 }, nullptr)),
            ZL_ErrorCode_invalidTransform);
    codec               = kCodec;
    codec.transform.trt = trt_custom;
    EXPECT_EQ(
            ZL_errorCode(planFlatpackOutputs(
                    codec, inputs, { &output, 1 }, nullptr)),
            ZL_ErrorCode_invalidTransform);
}

TEST(PlanFlatpackOutputTest, RejectsMalformedMetadataAndTrailers)
{
    const std::byte trailer{ 0x40 };
    const std::array valid{ serialInput(5), serialInput(4, { &trailer, 1 }) };
    CodecDecodeOutputPlan output;
    const auto report = [&](const auto& inputs, const auto& codec) {
        return planFlatpackOutputs(codec, inputs, { &output, 1 }, nullptr);
    };
    const auto expectCorruption = [&](const auto& inputs, const auto& codec) {
        EXPECT_EQ(ZL_errorCode(report(inputs, codec)), ZL_ErrorCode_corruption);
    };
    expectCorruption(
            poly::span<const StreamPlanningInput>{ valid }.first(1), kCodec);
    EXPECT_EQ(
            ZL_errorCode(planFlatpackOutputs(kCodec, valid, {}, nullptr)),
            ZL_ErrorCode_corruption);

    auto codec          = kCodec;
    codec.codecHeader_h = { &trailer, 1 };
    expectCorruption(valid, codec);
    auto inputs          = valid;
    inputs[0].shape.type = ZL_Type_numeric;
    expectCorruption(inputs, kCodec);
    inputs                   = valid;
    inputs[1].shape.eltWidth = 2;
    expectCorruption(inputs, kCodec);
    inputs                     = valid;
    inputs[1].availableStorage = { 3, 0 };
    expectCorruption(inputs, kCodec);
    inputs[0] = serialInput(257);
    inputs[1] = valid[1];
    expectCorruption(inputs, kCodec);

    const std::array invalidTrailers{ std::byte{ 0 }, std::byte{ 0x08 } };
    inputs = valid;
    for (const auto& invalid : invalidTrailers) {
        // The nonzero trailer would declare 24 + 3 bits, which does not
        // hold a whole number of 4-bit indices.
        inputs[0] = serialInput(9);
        inputs[1] = serialInput(4, { &invalid, 1 });
        expectCorruption(inputs, kCodec);
    }
    inputs[1] = serialInput(4, invalidTrailers);
    expectCorruption(inputs, kCodec);
    inputs[1] = serialInput(0, { &trailer, 1 });
    expectCorruption(inputs, kCodec);
    inputs[1] = serialInput(std::numeric_limits<size_t>::max() / 8 + 2);
    EXPECT_EQ(
            ZL_errorCode(report(inputs, kCodec)), ZL_ErrorCode_integerOverflow);
}

TEST(PlanFlatpackOutputTest, BinderChecksExtentAndNonemptyAddresses)
{
    std::array<InputStreamInfo, 2> inputs{
        InputStreamInfo{ { ZL_Type_serial, 3, 1 }, { 3, 0 } },
        InputStreamInfo{ { ZL_Type_serial, 2, 1 }, { 2, 0 } },
    };
    OutputStreamInfo output{ { ZL_Type_serial, 7, 1 }, { 7, 0 } };
    CodecRunInfo info{
        kCodec.transform, kCodec.frameFormatVersion, {}, inputs, { &output, 1 }
    };
    std::array<uint8_t, 3> alphabet_h{};
    std::array<uint8_t, 2> packed_h{};
    std::array<uint8_t, 7> dst_h{};
    std::array boundInputs{ BoundInputStream{ alphabet_h.data() },
                            BoundInputStream{ packed_h.data() } };
    BoundOutputStream boundOutput{ dst_h.data() };
    const BoundCodecRun bound{ info, boundInputs, { &boundOutput, 1 } };

    ASSERT_TRUE(isFlatpackRun(info));
    const auto range = asFlatpackRange(bound);
    ASSERT_TRUE(range.has_value());
    EXPECT_EQ(range->alphabet_d, alphabet_h.data());
    EXPECT_EQ(range->alphabetSize, 3u);
    EXPECT_EQ(range->packed_d, packed_h.data());
    EXPECT_EQ(range->packedBytes, 2u);
    EXPECT_EQ(range->dst_d, dst_h.data());
    EXPECT_EQ(range->numElts, 7u);
    EXPECT_EQ(range->bitsPerIndex, 2u);

    info.frameFormatVersion = 2;
    EXPECT_FALSE(isFlatpackRun(info));
    info.frameFormatVersion = kCodec.frameFormatVersion;
    output.shape.numElts    = 3; // Would place the marker in the first byte.
    EXPECT_FALSE(isFlatpackRun(info));
    output.shape.numElts         = 7;
    output.storageSize.dataBytes = 6;
    EXPECT_FALSE(isFlatpackRun(info));
    output.storageSize.dataBytes = 7;
    boundInputs[1].data_d        = nullptr;
    EXPECT_FALSE(asFlatpackRange(bound).has_value());

    inputs[0]             = { { ZL_Type_serial, 0, 1 }, { 0, 0 } };
    output                = { { ZL_Type_serial, 0, 1 }, { 0, 0 } };
    boundInputs[0].data_d = nullptr;
    boundOutput.data_d    = nullptr;
    EXPECT_TRUE(asFlatpackRange(bound).has_value());
}

} // namespace
} // namespace openzl::gpu
