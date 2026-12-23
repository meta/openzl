// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "contrib/gpu/src/codecs/partition/decode_partition_binding.hpp"
#include "contrib/gpu/src/codecs/partition/tests/partition_test_frames.h"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/codecs/zl_partition.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/codecs/Partition.hpp"
#include "openzl/zl_data.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

struct PartitionRunFixture {
    PartitionRunFixture(
            const std::vector<uint32_t>& values,
            const nodes::Partition& node)
    {
        streams = test::encodePartition(values, node);
        output.resize(values.size());
        bind();
    }

    PartitionRunFixture(const PartitionRunFixture&)            = delete;
    PartitionRunFixture& operator=(const PartitionRunFixture&) = delete;

    void bind()
    {
        const size_t numElts = streams.buckets.size();
        inputInfo[0]         = {
                    .shape            = { ZL_Type_numeric, numElts, 1 },
                    .availableStorage = { streams.buckets.size(), 0 },
        };
        inputInfo[1] = {
            .shape            = { ZL_Type_serial, streams.offsets.size(), 1 },
            .availableStorage = { streams.offsets.size(), 0 },
        };
        outputInfo[0] = {
            .shape       = { ZL_Type_numeric, numElts, streams.eltWidth },
            .storageSize = { numElts * streams.eltWidth, 0 },
        };
        inputs[0]  = { .data_d = streams.buckets.data() };
        inputs[1]  = { .data_d = streams.offsets.data() };
        outputs[0] = { .data_d = output.data() };
        run        = {
                   .info    = { .transform          = { trt_standard,
                                                        ZL_StandardTransformID_partition },
                                .frameFormatVersion = ZL_MAX_FORMAT_VERSION,
                                .codecHeader_h      = streams.codecHeader_h,
                                .inputs             = inputInfo,
                                .outputs            = outputInfo,
                                .frameIndex         = 3,
                                .reportRank         = 42 },
                   .inputs  = inputs,
                   .outputs = outputs,
        };
    }

    test::PartitionStreams streams;
    std::vector<uint32_t> output;
    std::array<InputStreamInfo, 2> inputInfo{};
    std::array<OutputStreamInfo, 1> outputInfo{};
    std::array<BoundInputStream, 2> inputs{};
    std::array<BoundOutputStream, 1> outputs{};
    BoundCodecRun run{};
};

TEST(DecodePartitionBindingTest, BindsValidPresetAndCustomRuns)
{
    // Protects binding of real reflected preset and custom partition runs.
    // Fails if valid run metadata, header tables, or rank fields do not
    // round-trip.
    const std::vector<uint32_t> values =
            test::makePartitionValues<uint32_t>(128, 1, 50000, 7);
    PartitionRunFixture presetFixture{
        values, nodes::Partition{ ZL_PartitionParamsPreset_quantizeOffsets }
    };
    presetFixture.run.info.frameFormatVersion = kPartitionMinFormatVersion;
    EXPECT_TRUE(isPartitionCodecRun(presetFixture.run.info));
    const std::optional<PartitionCodecRun> presetBound =
            asPartitionCodecRun(presetFixture.run);
    ASSERT_TRUE(presetBound.has_value());
    EXPECT_EQ(presetBound->buckets_d, presetFixture.streams.buckets.data());
    EXPECT_EQ(presetBound->offsets_d, presetFixture.streams.offsets.data());
    EXPECT_EQ(
            presetBound->dst_d,
            static_cast<void*>(presetFixture.output.data()));
    EXPECT_EQ(presetBound->numElts, values.size());
    EXPECT_EQ(presetBound->offsetsSize, presetFixture.streams.offsets.size());
    EXPECT_EQ(presetBound->header.eltWidth, size_t{ 4 });
    EXPECT_EQ(
            presetBound->header.preset,
            static_cast<int>(ZL_PartitionParamsPreset_quantizeOffsets));
    EXPECT_EQ(presetBound->header.numPartitions, size_t{ 32 });
    EXPECT_EQ(presetBound->header.bases[0], 1u);
    EXPECT_EQ(presetBound->header.bases[10], uint64_t{ 1 } << 10);
    EXPECT_EQ(presetBound->header.bits[0], 0u);
    EXPECT_EQ(presetBound->header.bits[10], 10u);
    EXPECT_EQ(presetBound->header.bits[31], 31u);
    EXPECT_EQ(presetBound->frameIndex, 3u);
    EXPECT_EQ(presetBound->reportRank, 42u);

    PartitionRunFixture customFixture{
        values, nodes::Partition{ 1, { 100, 900, 49000 } }
    };
    const std::optional<PartitionCodecRun> customBound =
            asPartitionCodecRun(customFixture.run);
    ASSERT_TRUE(customBound.has_value());
    EXPECT_EQ(customBound->header.preset, -1);
    EXPECT_EQ(customBound->header.numPartitions, size_t{ 3 });
    EXPECT_EQ(customBound->header.bases[0], 1u);
    EXPECT_EQ(customBound->header.bases[1], 101u);
    EXPECT_EQ(customBound->header.bases[2], 1001u);
    EXPECT_EQ(customBound->header.bits[0], 7u);
    EXPECT_EQ(customBound->header.bits[1], 10u);
    EXPECT_EQ(customBound->header.bits[2], 16u);

    // Reusing PartitionHeaderInfo must zero unused tail entries on success and
    // leave the struct untouched on error.
    PartitionHeaderInfo reused = presetBound->header;
    ASSERT_FALSE(ZL_isError(
            parsePartitionHeader(customFixture.streams.codecHeader_h, reused)));
    EXPECT_EQ(reused.numPartitions, size_t{ 3 });
    EXPECT_EQ(reused.bases[10], 0u);
    EXPECT_EQ(reused.bits[10], 0u);
    const std::array<std::byte, 1> badHdr{ std::byte{ 0x02 | 0x04
                                                      | (7u << 3) } };
    EXPECT_TRUE(ZL_isError(parsePartitionHeader(badHdr, reused)));
    EXPECT_EQ(reused.numPartitions, size_t{ 3 });
    EXPECT_EQ(reused.bases[2], 1001u);
    EXPECT_EQ(reused.bits[2], 16u);
}

TEST(DecodePartitionBindingTest, AcceptsZeroOffsetsStreamWithNullPointer)
{
    // Protects zero-extra-bit partition runs (such as quantizeLengths values in
    // [0, 15]) where the serial offsets stream has 0 bytes and a null address.
    // Fails if binding rejects a valid 0-byte offsets input.
    const std::vector<uint32_t> smallValues(64, 7u);
    PartitionRunFixture fixture{
        smallValues,
        nodes::Partition{ ZL_PartitionParamsPreset_quantizeLengths }
    };
    ASSERT_EQ(fixture.streams.offsets.size(), size_t{ 0 });
    fixture.inputs[1].data_d = nullptr;

    const std::optional<PartitionCodecRun> bound =
            asPartitionCodecRun(fixture.run);

    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(bound->offsetsSize, 0u);
    EXPECT_EQ(bound->offsets_d, nullptr);
}

TEST(DecodePartitionBindingTest, AcceptsEmptyRunWithNullAddresses)
{
    // Empty streams may carry null device pointers. Fails if binding rejects
    // a zero-element run because its pointers are null.
    const std::vector<uint32_t> values =
            test::makePartitionValues<uint32_t>(16, 1, 1000, 8);
    PartitionRunFixture fixture{
        values, nodes::Partition{ ZL_PartitionParamsPreset_quantizeOffsets }
    };
    fixture.inputInfo[0].shape.numElts              = 0;
    fixture.inputInfo[0].availableStorage.dataBytes = 0;
    fixture.inputInfo[1].shape.numElts              = 0;
    fixture.inputInfo[1].availableStorage.dataBytes = 0;
    fixture.outputInfo[0].shape.numElts             = 0;
    fixture.outputInfo[0].storageSize.dataBytes     = 0;
    fixture.inputs[0].data_d                        = nullptr;
    fixture.inputs[1].data_d                        = nullptr;
    fixture.outputs[0].data_d                       = nullptr;

    const std::optional<PartitionCodecRun> bound =
            asPartitionCodecRun(fixture.run);

    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(bound->numElts, 0u);
}

TEST(DecodePartitionBindingTest, RejectsInvalidRunsAndVersionGate)
{
    // Protects every binding invariant (transform ID, format version >= 24,
    // header validity, shapes, storage, null pointers, and bit-offset bounds).
    // Fails if any malformed run passes binding.
    const std::vector<uint32_t> values =
            test::makePartitionValues<uint32_t>(64, 1, 10000, 9);
    const std::array<std::byte, 1> badHeader{
        std::byte{ 0x02 | 0x04 | (7u << 3) } // u32 width + invalid preset ID 7
    };

    const std::vector<
            std::pair<const char*, std::function<void(PartitionRunFixture&)>>>
            cases{
                { "non-standard transform namespace",
                  [](PartitionRunFixture& f) {
                      f.run.info.transform.trt = trt_custom;
                  } },
                { "wrong transform",
                  [](PartitionRunFixture& f) {
                      f.run.info.transform.trid = ZL_StandardTransformID_zstd;
                  } },
                { "format below 24",
                  [](PartitionRunFixture& f) {
                      f.run.info.frameFormatVersion = 23;
                  } },
                { "bad header",
                  [&](PartitionRunFixture& f) {
                      f.run.info.codecHeader_h = badHeader;
                  } },
                { "wrong metadata input count",
                  [](PartitionRunFixture& f) {
                      f.run.info.inputs = f.run.info.inputs.subspan(0, 1);
                  } },
                { "wrong metadata output count",
                  [](PartitionRunFixture& f) { f.run.info.outputs = {}; } },
                { "wrong bound input count",
                  [](PartitionRunFixture& f) {
                      f.run.inputs = f.run.inputs.subspan(0, 1);
                  } },
                { "wrong bound output count",
                  [](PartitionRunFixture& f) { f.run.outputs = {}; } },
                { "wrong bucket width",
                  [](PartitionRunFixture& f) {
                      f.inputInfo[0].shape.eltWidth = 2;
                  } },
                { "wrong bucket type",
                  [](PartitionRunFixture& f) {
                      f.inputInfo[0].shape.type = ZL_Type_serial;
                  } },
                { "wrong offsets width",
                  [](PartitionRunFixture& f) {
                      f.inputInfo[1].shape.eltWidth = 2;
                  } },
                { "wrong offsets type",
                  [](PartitionRunFixture& f) {
                      f.inputInfo[1].shape.type = ZL_Type_numeric;
                  } },
                { "wrong output type",
                  [](PartitionRunFixture& f) {
                      f.outputInfo[0].shape.type = ZL_Type_serial;
                  } },
                { "mismatched output width",
                  [](PartitionRunFixture& f) {
                      f.outputInfo[0].shape.eltWidth = 2;
                  } },
                { "mismatched element count",
                  [](PartitionRunFixture& f) {
                      f.outputInfo[0].shape.numElts -= 1;
                  } },
                { "undersized buckets storage",
                  [](PartitionRunFixture& f) {
                      f.inputInfo[0].availableStorage.dataBytes -= 1;
                  } },
                { "undersized offsets storage",
                  [](PartitionRunFixture& f) {
                      f.inputInfo[1].availableStorage.dataBytes -= 1;
                  } },
                { "undersized output storage",
                  [](PartitionRunFixture& f) {
                      f.outputInfo[0].storageSize.dataBytes -= 1;
                  } },
                { "null buckets",
                  [](PartitionRunFixture& f) {
                      f.inputs[0].data_d = nullptr;
                  } },
                { "null non-empty offsets",
                  [](PartitionRunFixture& f) {
                      f.inputs[1].data_d = nullptr;
                  } },
                { "null output",
                  [](PartitionRunFixture& f) {
                      f.outputs[0].data_d = nullptr;
                  } },
                { "64-bit bit offset overflow bound",
                  [](PartitionRunFixture& f) {
                      const size_t huge =
                              std::numeric_limits<uint64_t>::max() / 64 + 1;
                      f.inputInfo[0].shape.numElts              = huge;
                      f.inputInfo[0].availableStorage.dataBytes = SIZE_MAX;
                      f.outputInfo[0].shape.numElts             = huge;
                      f.outputInfo[0].storageSize.dataBytes     = SIZE_MAX;
                  } },
            };

    for (const auto& [name, mutate] : cases) {
        PartitionRunFixture fixture{
            values, nodes::Partition{ ZL_PartitionParamsPreset_quantizeOffsets }
        };
        mutate(fixture);
        EXPECT_FALSE(asPartitionCodecRun(fixture.run).has_value()) << name;
    }
}

} // namespace
} // namespace openzl::gpu
