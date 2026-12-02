// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "contrib/gpu/src/codecs/zstd/decode_zstd_binding.hpp"
#include "contrib/gpu/src/codecs/zstd/plan_zstd_output.hpp"
#include "contrib/gpu/src/codecs/zstd/tests/zstd_test_frames.h"
#include "openzl/common/wire_format.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

/// A zstd run over host memory, which tests can break one field at a time.
struct ZstdRunFixture {
    explicit ZstdRunFixture(std::vector<uint8_t> encoded, size_t dstSize)
            : stream(std::move(encoded)), output(dstSize)
    {
        inputInfo = {
            .shape            = { .type     = ZL_Type_serial,
                                  .numElts  = stream.size(),
                                  .eltWidth = 1 },
            .availableStorage = { .dataBytes = stream.size() },
            .planningPrefix_h = { reinterpret_cast<const std::byte*>(
                                          stream.data()),
                                  std::min(
                                          stream.size(), zstdPlanningBytes()) },
        };
        outputInfo = {
            .shape       = { .type     = ZL_Type_serial,
                             .numElts  = output.size(),
                             .eltWidth = 1 },
            .storageSize = { .dataBytes = output.size() },
        };
        input = { .data_d = stream.data() };
        bound = { .data_d = output.data() };
        run   = {
              .info    = { .transform          = { trt_standard,
                                                   ZL_StandardTransformID_zstd },
                           .frameFormatVersion = ZL_MAX_FORMAT_VERSION,
                           .inputs             = { &inputInfo, 1 },
                           .outputs            = { &outputInfo, 1 } },
              .inputs  = { &input, 1 },
              .outputs = { &bound, 1 },
        };
    }

    std::vector<uint8_t> stream;
    std::vector<uint8_t> output;
    InputStreamInfo inputInfo{};
    OutputStreamInfo outputInfo{};
    BoundInputStream input{};
    BoundOutputStream bound{};
    BoundCodecRun run{};
};

TEST(DecodeZstdBindingTest, FindsTheFrameAfterTheWidthVarint)
{
    // The element-width varint of a serial stream is one byte. This fails if
    // the frame does not start after it, or its sizes do not match the run.
    const std::string values = test::makeCompressibleBytes(20000, 6);
    ZstdRunFixture fixture{ test::encodeZstdStream(values), values.size() };

    const std::optional<ZstdFrame> frame = asZstdFrame(fixture.run);

    ASSERT_TRUE(frame.has_value());
    EXPECT_EQ(frame->src_d, fixture.stream.data() + 1);
    EXPECT_EQ(frame->srcSize, fixture.stream.size() - 1);
    EXPECT_EQ(frame->dst_d, fixture.output.data());
    EXPECT_EQ(frame->dstSize, values.size());
    EXPECT_TRUE(frame->magicless);
}

TEST(DecodeZstdBindingTest, RejectsRunsItCannotDescribe)
{
    // Each case breaks one property. This fails if a run that a kernel cannot
    // decode safely is described as a frame.
    const std::string values           = test::makeCompressibleBytes(20000, 7);
    const std::vector<uint8_t> encoded = test::encodeZstdStream(values);
    const std::vector<
            std::pair<const char*, std::function<void(ZstdRunFixture&)>>>
            cases{
                { "other transform",
                  [](ZstdRunFixture& f) {
                      f.run.info.transform.trid = ZL_StandardTransformID_lz4;
                  } },
                { "no staged bytes",
                  [](ZstdRunFixture& f) {
                      f.inputInfo.planningPrefix_h = {};
                  } },
                { "staged bytes past the input",
                  [](ZstdRunFixture& f) {
                      f.inputInfo.availableStorage.dataBytes =
                              f.inputInfo.planningPrefix_h.size() - 1;
                  } },
                { "output smaller than the content",
                  [](ZstdRunFixture& f) {
                      f.outputInfo.shape.numElts -= 1;
                      f.outputInfo.storageSize.dataBytes -= 1;
                  } },
                { "output storage smaller than the output",
                  [](ZstdRunFixture& f) {
                      f.outputInfo.storageSize.dataBytes -= 1;
                  } },
                { "null input",
                  [](ZstdRunFixture& f) { f.input.data_d = nullptr; } },
                { "null output",
                  [](ZstdRunFixture& f) { f.bound.data_d = nullptr; } },
            };

    for (const auto& [name, breakRun] : cases) {
        ZstdRunFixture fixture{ encoded, values.size() };
        breakRun(fixture);
        EXPECT_FALSE(asZstdFrame(fixture.run).has_value()) << name;
    }
}

} // namespace
} // namespace openzl::gpu
