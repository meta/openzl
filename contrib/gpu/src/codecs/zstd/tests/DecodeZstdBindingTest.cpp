// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <tuple>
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
    ZstdRunFixture(const ZstdRunFixture&)            = delete;
    ZstdRunFixture& operator=(const ZstdRunFixture&) = delete;
    ZstdRunFixture(ZstdRunFixture&&)                 = delete;
    ZstdRunFixture& operator=(ZstdRunFixture&&)      = delete;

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
    // The element-width varint of a serial stream is one byte.
    const std::string values = test::makeCompressibleBytes(20000, 6);
    ZstdRunFixture fixture{ test::encodeZstdStream(values), values.size() };
    // Extra storage past numElts must not enter srcSize.
    fixture.inputInfo.availableStorage.dataBytes += 64;
    fixture.run.info.frameIndex = 5;
    fixture.run.info.reportRank = 9;

    const std::optional<ZstdFrame> frame = asZstdFrame(fixture.run);

    ASSERT_TRUE(frame.has_value());
    EXPECT_EQ(frame->src_d, fixture.stream.data() + 1);
    EXPECT_EQ(frame->srcSize, fixture.stream.size() - 1);
    EXPECT_EQ(frame->dst_d, fixture.output.data());
    EXPECT_EQ(frame->dstSize, values.size());
    EXPECT_TRUE(frame->magicless);
    EXPECT_EQ(frame->frameIndex, 5u);
    EXPECT_EQ(frame->reportRank, 9u);
}

TEST(DecodeZstdBindingTest, RejectsRunsItCannotDescribe)
{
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
                { "input storage smaller than numElts",
                  [](ZstdRunFixture& f) {
                      f.inputInfo.availableStorage.dataBytes -= 1;
                  } },
                { "staged bytes past numElts",
                  [](ZstdRunFixture& f) {
                      f.inputInfo.shape.numElts =
                              f.inputInfo.planningPrefix_h.size() - 1;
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

TEST(DecodeZstdBindingTest, RejectsFramesThatTheKernelReportsAsUnsupported)
{
    // The kernel reports these frames with an unsupported status, but a
    // kernel report says corruption. So planning must reject them first. This
    // fails if zstdFrameInfoOf accepts one of them. Each stream starts with
    // the element-width varint 1. The output size of each case equals the
    // content size that core reads, so only core's checks and the skippable
    // check can reject the frame. Without a content size, core reads
    // ZSTD_CONTENTSIZE_UNKNOWN, which is SIZE_MAX on a 64-bit host.
    const std::vector<
            std::tuple<const char*, std::vector<uint8_t>, uint32_t, size_t>>
            cases{
                // A frame with a magic number, as format versions below 9
                // write: a skippable frame of 4 bytes, which core reads as
                // a content size of 4.
                { "skippable frame",
                  { 1, 0x50, 0x2A, 0x4D, 0x18, 4, 0, 0, 0, 1, 2, 3, 4 },
                  8,
                  4 },
                // A magicless header without a content size: window log 10,
                // then an empty last raw block.
                { "unknown content size",
                  { 1, 0x00, 0x00, 0x01, 0x00, 0x00 },
                  ZL_MAX_FORMAT_VERSION,
                  SIZE_MAX },
                // Window log 32 and a content size of 256.
                { "window log above 31",
                  { 1, 0x40, 22 << 3, 0x00, 0x00, 0x01, 0x00, 0x00 },
                  ZL_MAX_FORMAT_VERSION,
                  256 },
            };

    for (const auto& [name, stream, formatVersion, dstSize] : cases) {
        // The fixture allocates its output, so the run info takes a size of
        // SIZE_MAX only after construction.
        ZstdRunFixture fixture{ stream, dstSize == SIZE_MAX ? 0 : dstSize };
        fixture.outputInfo.shape.numElts         = dstSize;
        fixture.outputInfo.storageSize.dataBytes = dstSize;
        fixture.run.info.frameFormatVersion      = formatVersion;
        EXPECT_FALSE(zstdFrameInfoOf(fixture.run.info).has_value()) << name;
    }
}

} // namespace
} // namespace openzl::gpu
