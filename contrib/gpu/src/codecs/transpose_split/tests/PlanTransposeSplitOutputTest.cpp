// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <vector>

#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_binding.hpp"
#include "contrib/gpu/src/codecs/transpose_split/plan_transpose_split_output.hpp"
#include "contrib/gpu/src/codecs/transpose_split/tests/transpose_split_test_frames.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "contrib/gpu/src/planning/codec_decode_registry.hpp"
#include "openzl/common/wire_format.h"
#include "openzl/zl_data.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_errors_types.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

constexpr PublicTransformInfo kTransform = {
    trt_standard,
    ZL_StandardTransformID_transpose_split
};
constexpr CodecDecodePlanningContext kCodec{ kTransform,
                                             ZL_MAX_FORMAT_VERSION,
                                             {} };

StreamPlanningInput plane(size_t numElts)
{
    return { { ZL_Type_serial, numElts, 1 }, { numElts, 0 }, {}, {} };
}

TEST(PlanTransposeSplitOutputTest, RegistersTheExistingWireTransform)
{
    EXPECT_EQ(
            findDecodeCodecPlanner(
                    kTransform, kTransposeSplitMinFormatVersion - 1),
            nullptr);
    const auto* const planner =
            findDecodeCodecPlanner(kTransform, kTransposeSplitMinFormatVersion);
    ASSERT_NE(planner, nullptr);
    EXPECT_EQ(planner->planOutputs, planTransposeSplitOutputs);
}

TEST(PlanTransposeSplitOutputTest, PlansStructsForAnyPositiveWidth)
{
    for (size_t width : { 1, 2, 3, 4, 5, 8, 11, 16, 33, 257 }) {
        for (size_t numElts : { 0, 1, 257 }) {
            SCOPED_TRACE(
                    testing::Message()
                    << "width=" << width << ", count=" << numElts);
            auto codec               = kCodec;
            codec.frameFormatVersion = 11;
            std::vector<StreamPlanningInput> inputs(width, plane(numElts));
            // More than the required readable storage is legal.
            ++inputs.back().availableStorage.dataBytes;
            std::array<CodecDecodeOutputPlan, 1> outputs;
            const auto result =
                    planTransposeSplitOutputs(codec, inputs, outputs, nullptr);
            ASSERT_FALSE(ZL_isError(result));
            EXPECT_EQ(ZL_validResult(result), 1u);
            EXPECT_EQ(outputs[0].shape.type, ZL_Type_struct);
            EXPECT_EQ(outputs[0].shape.eltWidth, width);
            EXPECT_EQ(outputs[0].shape.numElts, numElts);
            EXPECT_EQ(outputs[0].storageSize.dataBytes, width * numElts);
            EXPECT_EQ(outputs[0].storageSize.stringLengthsBytes, 0u);
            EXPECT_FALSE(outputs[0].alias.has_value());
        }
    }
}

TEST(PlanTransposeSplitOutputTest, EnforcesVersionSpecificWireWidthLimit)
{
    for (uint32_t version : { 11, 15, 16, ZL_MAX_FORMAT_VERSION }) {
        SCOPED_TRACE(version);
        auto codec               = kCodec;
        codec.frameFormatVersion = version;
        const size_t maxWidth    = version < 16 ? 1024 : 100000;
        std::vector<StreamPlanningInput> inputs(maxWidth, plane(1));
        std::array<CodecDecodeOutputPlan, 1> outputs;
        ASSERT_FALSE(ZL_isError(
                planTransposeSplitOutputs(codec, inputs, outputs, nullptr)));
        EXPECT_EQ(outputs.front().shape.eltWidth, maxWidth);
        inputs.push_back(plane(1));
        EXPECT_EQ(
                ZL_errorCode(planTransposeSplitOutputs(
                        codec, inputs, outputs, nullptr)),
                ZL_ErrorCode_corruption);
        EXPECT_EQ(outputs.front().shape.eltWidth, maxWidth);
    }
}

TEST(PlanTransposeSplitOutputTest, RejectsOtherTransformsAndVersions)
{
    const std::array inputs{ plane(17), plane(17) };
    std::array<CodecDecodeOutputPlan, 1> outputs;
    auto codec = kCodec;

    codec.transform.trt = trt_custom;
    EXPECT_EQ(
            ZL_errorCode(
                    planTransposeSplitOutputs(codec, inputs, outputs, nullptr)),
            ZL_ErrorCode_invalidTransform);
    codec.transform = { trt_standard, ZL_StandardTransformID_transpose_split2 };
    EXPECT_EQ(
            ZL_errorCode(
                    planTransposeSplitOutputs(codec, inputs, outputs, nullptr)),
            ZL_ErrorCode_invalidTransform);
    codec                    = kCodec;
    codec.frameFormatVersion = 10;
    EXPECT_EQ(
            ZL_errorCode(
                    planTransposeSplitOutputs(codec, inputs, outputs, nullptr)),
            ZL_ErrorCode_formatVersion_unsupported);
}

TEST(PlanTransposeSplitOutputTest, IgnoresUnusedCodecHeader)
{
    const std::array inputs{ plane(17), plane(17) };
    std::array<CodecDecodeOutputPlan, 1> outputs;
    const std::array header{ std::byte{ 0 } };
    auto codec          = kCodec;
    codec.codecHeader_h = header;
    const auto result =
            planTransposeSplitOutputs(codec, inputs, outputs, nullptr);
    ASSERT_FALSE(ZL_isError(result));
    EXPECT_EQ(ZL_validResult(result), 1u);
    EXPECT_EQ(outputs.front().shape.type, ZL_Type_struct);
    EXPECT_EQ(outputs.front().shape.numElts, 17u);
    EXPECT_EQ(outputs.front().shape.eltWidth, 2u);
}

TEST(PlanTransposeSplitOutputTest, RejectsBadPlaneShapesAndStorage)
{
    const auto valid = plane(7);
    std::array inputs{ valid, valid, valid };
    std::array<CodecDecodeOutputPlan, 1> outputs;
    EXPECT_EQ(
            ZL_errorCode(
                    planTransposeSplitOutputs(kCodec, {}, outputs, nullptr)),
            ZL_ErrorCode_corruption);
    EXPECT_EQ(
            ZL_errorCode(
                    planTransposeSplitOutputs(kCodec, inputs, {}, nullptr)),
            ZL_ErrorCode_corruption);

    const auto expectCorruption = [&] {
        EXPECT_EQ(
                ZL_errorCode(planTransposeSplitOutputs(
                        kCodec, inputs, outputs, nullptr)),
                ZL_ErrorCode_corruption);
    };
    inputs[1].shape.type = ZL_Type_struct;
    expectCorruption();
    inputs[1]                = valid;
    inputs[1].shape.eltWidth = 2;
    expectCorruption();
    inputs[1] = plane(6);
    expectCorruption();
    inputs[1] = valid;
    --inputs[1].availableStorage.dataBytes;
    expectCorruption();
}

TEST(PlanTransposeSplitOutputTest, RejectsOutputSizeOverflow)
{
    constexpr size_t count = std::numeric_limits<size_t>::max() / 2 + 1;
    const std::array inputs{ plane(count), plane(count) };
    std::array<CodecDecodeOutputPlan, 1> outputs;
    EXPECT_EQ(
            ZL_errorCode(planTransposeSplitOutputs(
                    kCodec, inputs, outputs, nullptr)),
            ZL_ErrorCode_integerOverflow);
}

TEST(DecodeTransposeSplitBindingTest, ValidatesBoundShapeAndBufferExtents)
{
    // Binding preserves byte addresses without imposing payload alignment.
    std::array<uint8_t, 12> inputA{};
    std::array<uint8_t, 12> inputB{};
    std::array<uint8_t, 16> dst{};
    std::array<InputStreamInfo, 2> inputs{
        InputStreamInfo{ { ZL_Type_serial, 7, 1 }, { 7, 0 }, {}, {} },
        InputStreamInfo{ { ZL_Type_serial, 7, 1 }, { 7, 0 }, {}, {} },
    };
    std::array<OutputStreamInfo, 1> outputs{
        OutputStreamInfo{ { ZL_Type_struct, 7, 2 }, { 14, 0 } },
    };
    std::array boundInputs{ BoundInputStream{ inputA.data() + 1 },
                            BoundInputStream{ inputB.data() + 3 } };
    std::array boundOutputs{ BoundOutputStream{ dst.data() + 1 } };
    const std::array header{ std::byte{ 1 } };
    BoundCodecRun run{ { kTransform, 11, header, inputs, outputs },
                       boundInputs,
                       boundOutputs };
    ASSERT_TRUE(isTransposeSplitRun(run.info));
    const auto range = asTransposeSplitRange(run);
    ASSERT_TRUE(range.has_value());
    EXPECT_EQ(range->dst_d, dst.data() + 1);
    EXPECT_EQ(range->numElts, 7u);
    EXPECT_EQ(range->eltWidth, 2u);
    EXPECT_EQ(range->planes_d, nullptr);

    const auto expectBadMetadata = [&] {
        EXPECT_FALSE(isTransposeSplitRun(run.info));
        EXPECT_FALSE(asTransposeSplitRange(run).has_value());
    };
    outputs[0].shape.type = ZL_Type_numeric;
    expectBadMetadata();
    outputs[0].shape.type = ZL_Type_struct;
    --outputs[0].shape.numElts;
    expectBadMetadata();
    ++outputs[0].shape.numElts;
    ++outputs[0].shape.eltWidth;
    expectBadMetadata();
    --outputs[0].shape.eltWidth;
    --outputs[0].storageSize.dataBytes;
    expectBadMetadata();
    ++outputs[0].storageSize.dataBytes;
    --inputs[1].availableStorage.dataBytes;
    expectBadMetadata();
    ++inputs[1].availableStorage.dataBytes;
    run.info.frameFormatVersion = 10;
    expectBadMetadata();
    run.info.frameFormatVersion = 11;
    ASSERT_TRUE(isTransposeSplitRun(run.info));
    run.inputs = { boundInputs.data(), 1 };
    EXPECT_FALSE(asTransposeSplitRange(run).has_value());
    run.inputs            = boundInputs;
    const auto address_d  = boundInputs[1].data_d;
    boundInputs[1].data_d = nullptr;
    EXPECT_FALSE(asTransposeSplitRange(run).has_value());
    boundInputs[1].data_d  = address_d;
    boundOutputs[0].data_d = nullptr;
    EXPECT_FALSE(asTransposeSplitRange(run).has_value());
}

TEST(DecodeTransposeSplitBindingTest, AllowsNullBuffersForZeroFields)
{
    std::array<InputStreamInfo, 3> inputs;
    for (auto& input : inputs) {
        input.shape = { ZL_Type_serial, 0, 1 };
    }
    const std::array outputs{ OutputStreamInfo{ { ZL_Type_struct, 0, 3 },
                                                {} } };
    const std::array<BoundInputStream, 3> boundInputs{};
    const std::array<BoundOutputStream, 1> boundOutputs{};
    const BoundCodecRun run{ { kTransform, 11, {}, inputs, outputs },
                             boundInputs,
                             boundOutputs };
    const auto range = asTransposeSplitRange(run);
    ASSERT_TRUE(range.has_value());
    EXPECT_EQ(range->numElts, 0u);
    EXPECT_EQ(range->eltWidth, 3u);
    EXPECT_EQ(range->dst_d, nullptr);
}

TEST(PlanTransposeSplitOutputTest, MatchesCpuEncoderPlaneOrderAndShapes)
{
    for (const auto& encoded : {
                 test::encodeTransposeSplit(5, 17, 11, 1),
                 test::encodeTransposeSplit(1024, 17, 11, 2),
                 test::encodeTransposeSplit(1025, 17, 16, 3),
                 test::encodeTransposeSplit(8, 0, ZL_MAX_FORMAT_VERSION, 4),
         }) {
        SCOPED_TRACE(encoded.eltWidth);
        ASSERT_EQ(encoded.planes.size(), encoded.eltWidth);
        std::vector<StreamPlanningInput> inputs;
        for (size_t pos = 0; pos < encoded.planes.size(); ++pos) {
            const auto& bytes = encoded.planes[pos];
            ASSERT_EQ(bytes.size(), encoded.numElts);
            for (size_t i = 0; i < bytes.size(); ++i) {
                ASSERT_EQ(
                        bytes[i], encoded.original[i * encoded.eltWidth + pos]);
            }
            inputs.push_back(plane(bytes.size()));
        }
        const CodecDecodePlanningContext codec{ kTransform,
                                                encoded.formatVersion,
                                                {} };
        std::array<CodecDecodeOutputPlan, 1> outputs;
        ASSERT_FALSE(ZL_isError(
                planTransposeSplitOutputs(codec, inputs, outputs, nullptr)));
        EXPECT_EQ(outputs.front().shape.eltWidth, encoded.eltWidth);
        EXPECT_EQ(outputs.front().shape.numElts, encoded.numElts);
        EXPECT_EQ(
                outputs.front().storageSize.dataBytes, encoded.original.size());
    }
}

} // namespace
} // namespace openzl::gpu
