// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "contrib/gpu/src/codecs/zstd/plan_zstd_output.hpp"
#include "contrib/gpu/src/codecs/zstd/tests/zstd_test_frames.h"
#include "openzl/common/errors_internal.h"
#include "openzl/common/wire_format.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

const CodecDecodePlanningContext kZstdCodec{
    .transform          = { trt_standard, ZL_StandardTransformID_zstd },
    .frameFormatVersion = ZL_MAX_FORMAT_VERSION,
};

/// A planning input for @p stream, with its first @p numPlanningBytes bytes as
/// planning bytes.
StreamPlanningInput inputOf(
        const std::vector<uint8_t>& stream,
        size_t numPlanningBytes)
{
    return {
        .shape            = { .type     = ZL_Type_serial,
                              .numElts  = stream.size(),
                              .eltWidth = 1 },
        .availableStorage = { .dataBytes = stream.size() },
        .planningPrefix_h = { reinterpret_cast<const std::byte*>(stream.data()),
                              std::min(numPlanningBytes, stream.size()) },
    };
}

ZL_Report plan(const StreamPlanningInput& input, CodecDecodeOutputPlan& output)
{
    return planZstdOutputs(
            kZstdCodec,
            poly::span<const StreamPlanningInput>{ &input, 1 },
            poly::span<CodecDecodeOutputPlan>{ &output, 1 },
            nullptr);
}

TEST(PlanZstdOutputTest, PlansTheContentSizeFromTheStagedFrameHeader)
{
    // This fails if the planner does not read the size from the zstd frame
    // header in the input's first bytes.
    const std::string values          = test::makeCompressibleBytes(100000, 1);
    const std::vector<uint8_t> stream = test::encodeZstdStream(values);
    CodecDecodeOutputPlan output{};

    ZL_Report const result = plan(inputOf(stream, zstdPlanningBytes()), output);

    ASSERT_FALSE(ZL_isError(result)) << ZL_E_str(ZL_RES_error(result));
    EXPECT_EQ(output.shape.type, ZL_Type_serial);
    EXPECT_EQ(output.shape.numElts, values.size());
    EXPECT_EQ(output.shape.eltWidth, 1);
    EXPECT_EQ(output.storageSize.dataBytes, values.size());
    EXPECT_FALSE(output.alias.has_value());
}

TEST(PlanZstdOutputTest, NeedsThePlanningBytesOnTheHost)
{
    // An input that another codec produces has no staged bytes. This fails if
    // the planner reads past what was staged instead of reporting it.
    const std::vector<uint8_t> stream =
            test::encodeZstdStream(test::makeCompressibleBytes(5000, 2));
    CodecDecodeOutputPlan output{};

    ZL_Report const result = plan(inputOf(stream, 0), output);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_temporaryLibraryLimitation);
}

TEST(PlanZstdOutputTest, RejectsAZeroElementWidthAsCoreDoes)
{
    // This fails if the planner and the core decoder disagree on the error.
    std::vector<uint8_t> stream =
            test::encodeZstdStream(test::makeCompressibleBytes(5000, 3));
    ASSERT_FALSE(stream.empty());
    stream.front() = 0; // the element-width varint
    CodecDecodeOutputPlan output{};

    ZL_Report const result = plan(inputOf(stream, zstdPlanningBytes()), output);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_corruption);
}

TEST(PlanZstdOutputTest, RejectsAnInputShorterThanItsFrameHeader)
{
    // This fails if a truncated stream is accepted instead of reporting the
    // incomplete frame header, as the core decoder does.
    std::vector<uint8_t> stream =
            test::encodeZstdStream(test::makeCompressibleBytes(5000, 4));
    stream.resize(3);
    CodecDecodeOutputPlan output{};

    ZL_Report const result = plan(inputOf(stream, zstdPlanningBytes()), output);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_srcSize_tooSmall);
}

} // namespace
} // namespace openzl::gpu
