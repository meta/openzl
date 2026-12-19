// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "contrib/gpu/src/codecs/divide_by/decode_divide_by_binding.hpp"
#include "contrib/gpu/src/codecs/divide_by/divide_by.hpp"
#include "contrib/gpu/src/codecs/divide_by/tests/divide_by_test_frames.h"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/common/wire_format.h"
#include "openzl/shared/varint.h"
#include "openzl/zl_data.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

std::vector<std::byte> encodeVarint(uint64_t value)
{
    uint8_t buf[ZL_VARINT_LENGTH_64]{};
    const size_t size = ZL_varintEncode(value, buf);
    std::vector<std::byte> out(size);
    for (size_t i = 0; i < size; ++i) {
        out[i] = std::byte{ buf[i] };
    }
    return out;
}

/// Real reflected divide_by stream and output buffer bound into a codec run.
/// Non-movable because the spans inside @c run point into its own members.
struct DivideByRunFixture {
    template <typename T>
    explicit DivideByRunFixture(
            const std::vector<T>& values,
            uint64_t divisor,
            uint32_t frameIndex = 3,
            uint64_t reportRank = 42)
    {
        const std::string frame =
                test::encodeDivideBySerialFrame<T>(values, divisor);
        test::DivideByStreams streams = test::reflectDivideByRun(frame);
        quotients                     = std::move(streams.quotients);
        codecHeader                   = std::move(streams.codecHeader);
        output.resize(values.size() * sizeof(T));
        bind(sizeof(T), values.size(), frameIndex, reportRank);
    }

    DivideByRunFixture(const DivideByRunFixture&)            = delete;
    DivideByRunFixture& operator=(const DivideByRunFixture&) = delete;

    void bind(
            size_t eltWidth,
            size_t numElts,
            uint32_t frameIndex,
            uint64_t reportRank)
    {
        inputInfo[0] = {
            .shape            = { ZL_Type_numeric, numElts, eltWidth },
            .availableStorage = { quotients.size(), 0 },
        };
        outputInfo[0] = {
            .shape       = { ZL_Type_numeric, numElts, eltWidth },
            .storageSize = { output.size(), 0 },
        };
        inputs[0]  = { .data_d = quotients.data() };
        outputs[0] = { .data_d = output.data() };
        run        = {
                   .info    = { .transform          = { trt_standard,
                                                        ZL_StandardTransformID_divide_by },
                                .frameFormatVersion = ZL_MAX_FORMAT_VERSION,
                                .codecHeader_h      = codecHeader,
                                .inputs             = inputInfo,
                                .outputs            = outputInfo,
                                .frameIndex         = frameIndex,
                                .reportRank         = reportRank },
                   .inputs  = inputs,
                   .outputs = outputs,
        };
    }

    std::vector<uint8_t> quotients;
    std::vector<std::byte> codecHeader;
    std::vector<std::byte> output;
    std::array<InputStreamInfo, 1> inputInfo{};
    std::array<OutputStreamInfo, 1> outputInfo{};
    std::array<BoundInputStream, 1> inputs{};
    std::array<BoundOutputStream, 1> outputs{};
    BoundCodecRun run{};
};

template <typename T>
void checkBoundWidth(T divisor)
{
    const std::vector<T> values = test::makeDivisibleValues<T>(64, divisor, 11);
    DivideByRunFixture fixture{ values, divisor, 7, 99 };

    const std::optional<DivideByElementRange> range =
            asDivideByCodecRun(fixture.run);

    ASSERT_TRUE(range.has_value()) << "width=" << sizeof(T);
    EXPECT_EQ(
            range->src_d,
            reinterpret_cast<const std::byte*>(fixture.quotients.data()));
    EXPECT_EQ(range->dst_d, fixture.output.data());
    EXPECT_EQ(range->nbElts, values.size());
    EXPECT_EQ(range->multiplier, static_cast<uint64_t>(divisor));
    EXPECT_EQ(
            range->maxQuotient,
            static_cast<uint64_t>(std::numeric_limits<T>::max() / divisor));
    EXPECT_EQ(range->eltWidth, sizeof(T));
    EXPECT_EQ(range->frameIndex, 7u);
    EXPECT_EQ(range->reportRank, 99u);
}

TEST(DecodeDivideByBindingTest, DescribesRealReflectedRunsForAllWidths)
{
    // Protects descriptor construction across widths 1, 2, 4, and 8 bytes from
    // real OpenZL-reflected divide_by frames. Fails if multiplier, maxQuotient,
    // pointers, width, frameIndex, or reportRank are miscomputed.
    checkBoundWidth<uint8_t>(13);
    checkBoundWidth<uint16_t>(300);
    checkBoundWidth<uint32_t>(70000);
    checkBoundWidth<uint64_t>(uint64_t{ 1 } << 40);
}

TEST(DecodeDivideByBindingTest, RejectsInvalidRuns)
{
    // Protects runtime-neutral binding validation: every malformed property
    // (transform, version, stream count, stream type/width/count, storage,
    // overflow, invalid header, null address) must be rejected. Fails if any
    // broken run produces a descriptor.
    const std::vector<uint32_t> values =
            test::makeDivisibleValues<uint32_t>(32, 7, 2);
    const std::vector<std::byte> zeroHeader  = encodeVarint(0);
    const std::vector<std::byte> truncHeader = { std::byte{ 0x81 } };
    const std::vector<std::byte> hugeDiv = encodeVarint(uint64_t{ 1 } << 32);

    const std::vector<
            std::pair<const char*, std::function<void(DivideByRunFixture&)>>>
            cases{
                { "wrong transform",
                  [](DivideByRunFixture& f) {
                      f.run.info.transform.trid += 1;
                  } },
                { "custom transform",
                  [](DivideByRunFixture& f) {
                      f.run.info.transform.trt = trt_custom;
                  } },
                { "format version 15",
                  [](DivideByRunFixture& f) {
                      f.run.info.frameFormatVersion = 15;
                  } },
                { "zero inputs",
                  [](DivideByRunFixture& f) { f.run.info.inputs  = {}; } },
                { "zero outputs",
                  [](DivideByRunFixture& f) { f.run.info.outputs = {}; } },
                { "serial input",
                  [](DivideByRunFixture& f) {
                      f.inputInfo[0].shape.type = ZL_Type_serial;
                  } },
                { "struct output",
                  [](DivideByRunFixture& f) {
                      f.outputInfo[0].shape.type = ZL_Type_struct;
                  } },
                { "width mismatch",
                  [](DivideByRunFixture& f) {
                      f.outputInfo[0].shape.eltWidth = 2;
                  } },
                { "unsupported width 3",
                  [](DivideByRunFixture& f) {
                      f.inputInfo[0].shape.eltWidth  = 3;
                      f.outputInfo[0].shape.eltWidth = 3;
                  } },
                { "count mismatch",
                  [](DivideByRunFixture& f) {
                      f.outputInfo[0].shape.numElts -= 1;
                  } },
                { "short input storage",
                  [](DivideByRunFixture& f) {
                      f.inputInfo[0].availableStorage.dataBytes -= 1;
                  } },
                { "short output storage",
                  [](DivideByRunFixture& f) {
                      f.outputInfo[0].storageSize.dataBytes -= 1;
                  } },
                { "byte size overflow",
                  [](DivideByRunFixture& f) {
                      const size_t huge =
                              std::numeric_limits<size_t>::max() / 4 + 1;
                      f.inputInfo[0].shape.numElts  = huge;
                      f.outputInfo[0].shape.numElts = huge;
                      f.inputInfo[0].availableStorage.dataBytes =
                              std::numeric_limits<size_t>::max();
                      f.outputInfo[0].storageSize.dataBytes =
                              std::numeric_limits<size_t>::max();
                  } },
                { "empty header",
                  [](DivideByRunFixture& f) {
                      f.run.info.codecHeader_h = {};
                  } },
                { "truncated varint header",
                  [&](DivideByRunFixture& f) {
                      f.run.info.codecHeader_h = truncHeader;
                  } },
                { "zero divisor",
                  [&](DivideByRunFixture& f) {
                      f.run.info.codecHeader_h = zeroHeader;
                  } },
                { "divisor above width max",
                  [&](DivideByRunFixture& f) {
                      f.run.info.codecHeader_h = hugeDiv;
                  } },
                { "null input address",
                  [](DivideByRunFixture& f) { f.inputs[0].data_d = nullptr; } },
                { "null output address",
                  [](DivideByRunFixture& f) {
                      f.outputs[0].data_d = nullptr;
                  } },
            };

    for (const auto& [name, mutate] : cases) {
        DivideByRunFixture fixture{ values, 7 };
        mutate(fixture);
        EXPECT_FALSE(asDivideByCodecRun(fixture.run).has_value()) << name;
    }
}

TEST(DecodeDivideByBindingTest, ChecksRunInfoWithoutAddressesAndAcceptsEmpty)
{
    // Protects address-free planning checks (isDivideByCodecRun ignores bound
    // pointers) and empty-stream handling (0-element runs may have null device
    // buffers). Fails if binding requires non-null addresses during planning or
    // rejects empty runs.
    const std::vector<uint16_t> values =
            test::makeDivisibleValues<uint16_t>(16, 5, 3);
    DivideByRunFixture fixture{ values, 5 };
    fixture.inputs[0].data_d  = nullptr;
    fixture.outputs[0].data_d = nullptr;
    EXPECT_TRUE(isDivideByCodecRun(fixture.run.info));
    EXPECT_FALSE(asDivideByCodecRun(fixture.run).has_value());

    fixture.inputInfo[0].shape.numElts    = 0;
    fixture.inputInfo[0].availableStorage = {};
    fixture.outputInfo[0].shape.numElts   = 0;
    fixture.outputInfo[0].storageSize     = {};
    const std::optional<DivideByElementRange> emptyRange =
            asDivideByCodecRun(fixture.run);
    ASSERT_TRUE(emptyRange.has_value());
    EXPECT_EQ(emptyRange->nbElts, 0u);
    EXPECT_EQ(emptyRange->multiplier, 5u);

    // Mismatched bound stream counts must be rejected even when run.info is
    // valid (isDivideByCodecRun accepts metadata, asDivideByCodecRun rejects).
    {
        DivideByRunFixture missingIn{ values, 5 };
        missingIn.run.inputs = {};
        EXPECT_TRUE(isDivideByCodecRun(missingIn.run.info));
        EXPECT_FALSE(asDivideByCodecRun(missingIn.run).has_value());
    }
    {
        DivideByRunFixture missingOut{ values, 5 };
        missingOut.run.outputs = {};
        EXPECT_TRUE(isDivideByCodecRun(missingOut.run.info));
        EXPECT_FALSE(asDivideByCodecRun(missingOut.run).has_value());
    }
}

TEST(DecodeDivideByBindingTest, PackedWordHelpersMatchScalarElementDecode)
{
    // Protects the register-level SWAR helpers decodeDivideByWordU8 and
    // decodeDivideByWordU16 against bit mismatches or missed lane overflows at
    // exact maxQuotient / maxQuotient + 1 boundaries across every lane and
    // divisor extreme (1 and max(T)). Fails if any lane overflows silently,
    // carries into a neighbor lane, or disagrees with decodeDivideByElt.
    for (const uint8_t div :
         { uint8_t{ 1 }, uint8_t{ 2 }, uint8_t{ 7 }, uint8_t{ 255 } }) {
        const uint8_t maxQ = static_cast<uint8_t>(255u / div);
        for (unsigned lane = 0; lane < 4u; ++lane) {
            for (const uint8_t ovQ : { maxQ,
                                       static_cast<uint8_t>(maxQ + 1u),
                                       std::numeric_limits<uint8_t>::max() }) {
                const bool triggerOv = ovQ > maxQ;
                if (triggerOv && maxQ == 255u) {
                    continue;
                }
                uint32_t word = 0;
                for (unsigned k = 0; k < 4u; ++k) {
                    const uint8_t q = (k == lane) ? ovQ : maxQ;
                    word |= static_cast<uint32_t>(q) << (8u * k);
                }
                uint32_t swarOv = 0;
                const uint32_t swarOut =
                        decodeDivideByWordU8(word, div, swarOv);
                uint32_t refOv  = 0;
                uint32_t refOut = 0;
                for (unsigned k = 0; k < 4u; ++k) {
                    const uint8_t q =
                            static_cast<uint8_t>((word >> (8u * k)) & 0xFFu);
                    const uint8_t r =
                            decodeDivideByElt<uint8_t>(q, div, maxQ, refOv);
                    refOut |= static_cast<uint32_t>(r) << (8u * k);
                }
                EXPECT_EQ(swarOut, refOut);
                EXPECT_EQ(swarOv != 0u, refOv != 0u);
                EXPECT_EQ(swarOv != 0u, triggerOv);
            }
        }
    }
    {
        uint32_t swarOv = 0;
        const uint32_t swarOut =
                decodeDivideByWordU8(0xFFFFFFFFu, 255u, swarOv);
        EXPECT_NE(swarOv, 0u);
        EXPECT_EQ(swarOut, 0x01010101u);
    }

    for (const uint16_t div :
         { uint16_t{ 1 }, uint16_t{ 2 }, uint16_t{ 257 }, uint16_t{ 65535 } }) {
        const uint16_t maxQ = static_cast<uint16_t>(65535u / div);
        for (unsigned lane = 0; lane < 2u; ++lane) {
            for (const uint16_t ovQ :
                 { maxQ,
                   static_cast<uint16_t>(maxQ + 1u),
                   std::numeric_limits<uint16_t>::max() }) {
                const bool triggerOv = ovQ > maxQ;
                if (triggerOv && maxQ == 65535u) {
                    continue;
                }
                uint32_t word = 0;
                for (unsigned k = 0; k < 2u; ++k) {
                    const uint16_t q = (k == lane) ? ovQ : maxQ;
                    word |= static_cast<uint32_t>(q) << (16u * k);
                }
                uint32_t swarOv = 0;
                const uint32_t swarOut =
                        decodeDivideByWordU16(word, div, swarOv);
                uint32_t refOv  = 0;
                uint32_t refOut = 0;
                for (unsigned k = 0; k < 2u; ++k) {
                    const uint16_t q = static_cast<uint16_t>(
                            (word >> (16u * k)) & 0xFFFFu);
                    const uint16_t r =
                            decodeDivideByElt<uint16_t>(q, div, maxQ, refOv);
                    refOut |= static_cast<uint32_t>(r) << (16u * k);
                }
                EXPECT_EQ(swarOut, refOut);
                EXPECT_EQ(swarOv != 0u, refOv != 0u);
                EXPECT_EQ(swarOv != 0u, triggerOv);
            }
        }
    }
    {
        uint32_t swarOv = 0;
        const uint32_t swarOut =
                decodeDivideByWordU16(0xFFFFFFFFu, 65535u, swarOv);
        EXPECT_NE(swarOv, 0u);
        EXPECT_EQ(swarOut, 0x00010001u);
    }
}

} // namespace
} // namespace openzl::gpu
