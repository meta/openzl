// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <limits>

#include "contrib/gpu/src/codecs/tokenize/decode_tokenize_binding.hpp"
#include "contrib/gpu/src/codecs/tokenize/plan_tokenize_output.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "openzl/common/wire_format.h"
#include "openzl/zl_data.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_errors_types.h"
#include "openzl/zl_opaque_types.h"

namespace openzl::gpu {
namespace {

std::array<StreamPlanningInput, 2> numericInputs()
{
    return {
        StreamPlanningInput{ .shape            = { ZL_Type_numeric, 2, 8 },
                             .availableStorage = { 16, 0 } },
        StreamPlanningInput{ .shape            = { ZL_Type_numeric, 3, 1 },
                             .availableStorage = { 3, 0 } },
    };
}

TEST(PlanTokenizeOutputTest, IgnoresUnusedHeadersLikeCpu)
{
    // Protects CPU parity with core DI_tokenize when a tokenize_numeric or
    // tokenize_fixed node carries a non-empty codec header. Fails if planning
    // or binding rejects a non-empty codecHeader_h.
    const std::array ignoredHeader_h{ std::byte{ 0x12 }, std::byte{ 0x34 } };
    for (const bool fixed : std::array{ false, true }) {
        const PublicTransformInfo transform{
            trt_standard,
            static_cast<ZL_IDType>(
                    fixed ? ZL_StandardTransformID_tokenize_fixed
                          : ZL_StandardTransformID_tokenize_numeric),
        };
        const CodecDecodePlanningContext codec{
            .transform          = transform,
            .frameFormatVersion = kTokenizeMinFormatVersion,
            .codecHeader_h      = ignoredHeader_h,
        };
        auto inputs = numericInputs();
        if (fixed) {
            inputs[0].shape.type = ZL_Type_struct;
        }
        std::array<CodecDecodeOutputPlan, 1> outputs{};
        const auto result =
                planTokenizeOutputs(codec, inputs, outputs, nullptr);
        ASSERT_FALSE(ZL_isError(result));
        EXPECT_EQ(ZL_validResult(result), 1u);
        EXPECT_EQ(outputs[0].shape.type, inputs[0].shape.type);
        EXPECT_EQ(outputs[0].shape.numElts, 3u);
        EXPECT_EQ(outputs[0].shape.eltWidth, 8u);
        EXPECT_EQ(outputs[0].storageSize.dataBytes, 24u);
        EXPECT_FALSE(outputs[0].alias.has_value());

        const std::array bindingInputs{
            InputStreamInfo{ .shape            = inputs[0].shape,
                             .availableStorage = inputs[0].availableStorage },
            InputStreamInfo{ .shape            = inputs[1].shape,
                             .availableStorage = inputs[1].availableStorage },
        };
        const OutputStreamInfo bindingOutput{
            .shape       = outputs[0].shape,
            .storageSize = outputs[0].storageSize,
        };
        const CodecRunInfo info{
            .transform          = codec.transform,
            .frameFormatVersion = codec.frameFormatVersion,
            .codecHeader_h      = ignoredHeader_h,
            .inputs             = bindingInputs,
            .outputs            = { &bindingOutput, 1 },
        };
        EXPECT_TRUE(isTokenizeRun(info));

        std::byte alphabetTag{};
        std::byte indicesTag{};
        std::byte outputTag{};
        const std::array boundInputs{
            BoundInputStream{ .data_d = &alphabetTag },
            BoundInputStream{ .data_d = &indicesTag },
        };
        const BoundOutputStream boundOutput{ .data_d = &outputTag };
        const auto range = asTokenizeRange(
                BoundCodecRun{
                        .info    = info,
                        .inputs  = boundInputs,
                        .outputs = { &boundOutput, 1 },
                });
        ASSERT_TRUE(range.has_value());
        EXPECT_EQ(range->alphabetSize, 2u);
        EXPECT_EQ(range->nbElts, 3u);
        EXPECT_EQ(range->eltWidth, 8u);
        EXPECT_EQ(range->indexWidth, 1u);
    }
}

TEST(PlanTokenizeOutputTest, RejectsTruncationAndOutputSizeOverflow)
{
    // Protects error reporting and the contract that outputs[0] remains
    // unchanged on error. Non-zero sentinels distinguish an untouched slot from
    // a wrapped zero overflow product (count * 8 == 0 mod 2^W).
    const CodecDecodePlanningContext codec{
        .transform = { trt_standard, ZL_StandardTransformID_tokenize_numeric },
        .frameFormatVersion = kTokenizeMinFormatVersion,
    };
    auto inputs = numericInputs();
    std::array<CodecDecodeOutputPlan, 1> outputs{};
    outputs[0].shape.numElts         = 7;
    outputs[0].storageSize.dataBytes = 123;

    inputs[1].availableStorage.dataBytes = 2;
    EXPECT_EQ(
            ZL_errorCode(planTokenizeOutputs(codec, inputs, outputs, nullptr)),
            ZL_ErrorCode_corruption);
    EXPECT_EQ(outputs[0].shape.numElts, 7u);
    EXPECT_EQ(outputs[0].storageSize.dataBytes, 123u);

    const size_t count      = std::numeric_limits<size_t>::max() / 8 + 1;
    inputs[1].shape.numElts = count;
    inputs[1].availableStorage.dataBytes = count;
    EXPECT_EQ(
            ZL_errorCode(planTokenizeOutputs(codec, inputs, outputs, nullptr)),
            ZL_ErrorCode_integerOverflow);
    EXPECT_EQ(outputs[0].shape.numElts, 7u);
    EXPECT_EQ(outputs[0].storageSize.dataBytes, 123u);
}

} // namespace
} // namespace openzl::gpu
