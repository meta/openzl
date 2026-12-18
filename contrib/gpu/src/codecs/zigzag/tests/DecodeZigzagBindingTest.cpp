// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <ios>
#include <limits>
#include <optional>
#include <vector>

#include "contrib/gpu/src/codecs/zigzag/decode_zigzag_binding.hpp"
#include "contrib/gpu/src/codecs/zigzag/tests/zigzag_test_frames.h"
#include "contrib/gpu/src/codecs/zigzag/zigzag.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/common/wire_format.h"
#include "openzl/zl_data.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

/**
 * Encoded stream of one real zigzag frame and an output buffer bound into a
 * BoundCodecRun. Non-movable because the run spans point into members.
 */
struct ZigzagRunFixture {
    ZigzagRunFixture(size_t width, size_t count, unsigned seed)
            : eltWidth{ width },
              numElts{ count },
              rawValues{ test::makeZigzagValues(width, count, seed) },
              encoded{ test::encodeZigzagStream(rawValues, width) },
              output(rawValues.size())
    {
        bind();
    }

    ZigzagRunFixture(const ZigzagRunFixture&)            = delete;
    ZigzagRunFixture& operator=(const ZigzagRunFixture&) = delete;

    void bind()
    {
        inputInfo[0] = {
            .shape            = { ZL_Type_numeric, numElts, eltWidth },
            .availableStorage = { encoded.size(), 0 },
        };
        outputInfo[0] = {
            .shape       = { ZL_Type_numeric, numElts, eltWidth },
            .storageSize = { output.size(), 0 },
        };
        inputs[0]  = { .data_d = encoded.data() };
        outputs[0] = { .data_d = output.data() };
        run        = {
                   .info    = { .transform          = { trt_standard,
                                                        ZL_StandardTransformID_zigzag },
                                .frameFormatVersion = ZL_MAX_FORMAT_VERSION,
                                .codecHeader_h      = {},
                                .inputs             = inputInfo,
                                .outputs            = outputInfo },
                   .inputs  = inputs,
                   .outputs = outputs,
        };
    }

    size_t eltWidth;
    size_t numElts;
    std::vector<std::byte> rawValues;
    std::vector<std::byte> encoded;
    std::vector<std::byte> output;
    std::array<InputStreamInfo, 1> inputInfo{};
    std::array<OutputStreamInfo, 1> outputInfo{};
    std::array<BoundInputStream, 1> inputs{};
    std::array<BoundOutputStream, 1> outputs{};
    BoundCodecRun run{};
};

TEST(DecodeZigzagBindingTest, DescribesAllWidthsAndArbitraryOffsets)
{
    // Protects binding acceptance for all 4 zigzag widths (1, 2, 4, 8 bytes),
    // including odd byte offsets on both input and output pointers. Fails if a
    // valid run is rejected or if addresses or element counts are altered.
    for (const size_t width :
         { size_t{ 1 }, size_t{ 2 }, size_t{ 4 }, size_t{ 8 } }) {
        ZigzagRunFixture fixture{ width, 128, static_cast<unsigned>(width) };
        ASSERT_EQ(fixture.encoded.size(), 128 * width);

        // Shift both pointers by 1 byte into padded storage to verify that
        // binding imposes no alignment restriction on inputs or outputs.
        std::vector<std::byte> paddedIn(fixture.encoded.size() + 1);
        std::vector<std::byte> paddedOut(fixture.output.size() + 1);
        fixture.inputs[0].data_d  = paddedIn.data() + 1;
        fixture.outputs[0].data_d = paddedOut.data() + 1;

        const std::optional<ZigzagElementRange> range =
                asZigzagCodecRun(fixture.run, width);

        ASSERT_TRUE(range.has_value()) << "width=" << width;
        EXPECT_EQ(range->src_d, paddedIn.data() + 1);
        EXPECT_EQ(range->dst_d, paddedOut.data() + 1);
        EXPECT_EQ(range->nbElts, 128u);
    }
}

TEST(DecodeZigzagBindingTest, RejectsRunsItCannotDecode)
{
    // Protects binding guards against wrong transform, old format version,
    // mismatched widths or counts, non-numeric types, undersized buffers,
    // byte-size overflow, and null addresses. Fails if any broken run is
    // accepted.
    struct BrokenRunCase {
        const char* name;
        std::function<void(ZigzagRunFixture&)> breakRun;
    };
    const std::vector<BrokenRunCase> cases{
        { "custom transform",
          [](ZigzagRunFixture& f) { f.run.info.transform.trt = trt_custom; } },
        { "other transform id",
          [](ZigzagRunFixture& f) {
              f.run.info.transform.trid = ZL_StandardTransformID_delta_int;
          } },
        { "format version below min",
          [](ZigzagRunFixture& f) { f.run.info.frameFormatVersion    = 2; } },
        { "no inputs", [](ZigzagRunFixture& f) { f.run.info.inputs   = {}; } },
        { "no outputs", [](ZigzagRunFixture& f) { f.run.info.outputs = {}; } },
        { "serial input",
          [](ZigzagRunFixture& f) {
              f.inputInfo[0].shape.type = ZL_Type_serial;
          } },
        { "struct output",
          [](ZigzagRunFixture& f) {
              f.outputInfo[0].shape.type = ZL_Type_struct;
          } },
        { "input width mismatch",
          [](ZigzagRunFixture& f) { f.inputInfo[0].shape.eltWidth  = 2; } },
        { "output width mismatch",
          [](ZigzagRunFixture& f) { f.outputInfo[0].shape.eltWidth = 8; } },
        { "count mismatch",
          [](ZigzagRunFixture& f) { f.outputInfo[0].shape.numElts -= 1; } },
        { "short input storage",
          [](ZigzagRunFixture& f) {
              f.inputInfo[0].availableStorage.dataBytes -= 1;
          } },
        { "short output storage",
          [](ZigzagRunFixture& f) {
              f.outputInfo[0].storageSize.dataBytes -= 1;
          } },
        { "null input address",
          [](ZigzagRunFixture& f) { f.inputs[0].data_d  = nullptr; } },
        { "null output address",
          [](ZigzagRunFixture& f) { f.outputs[0].data_d = nullptr; } },
        { "byte size overflow",
          [](ZigzagRunFixture& f) {
              const size_t overflow =
                      std::numeric_limits<size_t>::max() / 4 + 1;
              f.inputInfo[0].shape.numElts              = overflow;
              f.outputInfo[0].shape.numElts             = overflow;
              f.inputInfo[0].availableStorage.dataBytes = SIZE_MAX;
              f.outputInfo[0].storageSize.dataBytes     = SIZE_MAX;
          } },
    };

    for (const auto& [name, breakRun] : cases) {
        ZigzagRunFixture fixture{ 4, 64, 7 };
        breakRun(fixture);
        EXPECT_FALSE(asZigzagCodecRun(fixture.run, 4).has_value()) << name;
    }

    ZigzagRunFixture valid{ 4, 64, 9 };
    EXPECT_FALSE(isZigzagCodecRun(valid.run.info, 2));

    // Set both stream widths to unsupported width 3 with matching storage so
    // only the supported-width guard rejects the run.
    valid.inputInfo[0].shape.eltWidth  = 3;
    valid.outputInfo[0].shape.eltWidth = 3;
    EXPECT_FALSE(isZigzagCodecRun(valid.run.info, 3));
}

TEST(DecodeZigzagBindingTest, ChecksRunInfoWithoutAddressesAndAcceptsEmptyRuns)
{
    // Protects planning-time checks (no device addresses exist yet) and empty
    // streams with null addresses. Fails if isZigzagCodecRun requires addresses
    // or if an empty bound run is rejected for null pointers.
    ZigzagRunFixture fixture{ 8, 32, 11 };
    fixture.inputs[0].data_d  = nullptr;
    fixture.outputs[0].data_d = nullptr;

    EXPECT_TRUE(isZigzagCodecRun(fixture.run.info, 8));
    EXPECT_FALSE(asZigzagCodecRun(fixture.run, 8).has_value());

    fixture.inputInfo[0].shape.numElts    = 0;
    fixture.inputInfo[0].availableStorage = {};
    fixture.outputInfo[0].shape.numElts   = 0;
    fixture.outputInfo[0].storageSize     = {};

    const std::optional<ZigzagElementRange> range =
            asZigzagCodecRun(fixture.run, 8);
    ASSERT_TRUE(range.has_value());
    EXPECT_EQ(range->nbElts, 0u);
}

TEST(DecodeZigzagBindingTest,
     DecodeZigzagPackedMatchesScalarWithoutCrossLaneBleed)
{
    // Protects the production packed SWAR zigzag transforms (decodeZigzagU8x4
    // and decodeZigzagU16x2) against inter-lane bit bleed and sign-extension
    // errors across all 8-bit pairs and all 16-bit values with boundary
    // neighbors, plus scalar signed boundaries for 32- and 64-bit elements.
    // Fails if any lane's decoded bits diverge from scalar decodeZigzagElt.
    for (uint32_t hi = 0; hi < 256u; ++hi) {
        for (uint32_t lo = 0; lo < 256u; ++lo) {
            const uint32_t word = lo | (hi << 8) | ((lo ^ 0xFFu) << 16)
                    | ((hi ^ 0x55u) << 24);
            const uint32_t expected =
                    static_cast<uint32_t>(
                            decodeZigzagElt<uint8_t>(static_cast<uint8_t>(lo)))
                    | (static_cast<uint32_t>(decodeZigzagElt<uint8_t>(
                               static_cast<uint8_t>(hi)))
                       << 8)
                    | (static_cast<uint32_t>(decodeZigzagElt<uint8_t>(
                               static_cast<uint8_t>(lo ^ 0xFFu)))
                       << 16)
                    | (static_cast<uint32_t>(decodeZigzagElt<uint8_t>(
                               static_cast<uint8_t>(hi ^ 0x55u)))
                       << 24);
            ASSERT_EQ(decodeZigzagU8x4(word), expected)
                    << "word=0x" << std::hex << word;
        }
    }

    constexpr std::array<uint16_t, 6> kU16Neighbors{
        0x0000u, 0x0001u, 0x7FFFu, 0x8000u, 0xFFFEu, 0xFFFFu,
    };
    for (uint32_t v = 0; v < 65536u; ++v) {
        const auto lane = static_cast<uint16_t>(v);
        for (const uint16_t neighbor : kU16Neighbors) {
            const uint32_t loWord =
                    uint32_t{ lane } | (uint32_t{ neighbor } << 16);
            const uint32_t loExpected =
                    uint32_t{ decodeZigzagElt<uint16_t>(lane) }
                    | (uint32_t{ decodeZigzagElt<uint16_t>(neighbor) } << 16);
            ASSERT_EQ(decodeZigzagU16x2(loWord), loExpected)
                    << "loWord=0x" << std::hex << loWord;

            const uint32_t hiWord =
                    uint32_t{ neighbor } | (uint32_t{ lane } << 16);
            const uint32_t hiExpected =
                    uint32_t{ decodeZigzagElt<uint16_t>(neighbor) }
                    | (uint32_t{ decodeZigzagElt<uint16_t>(lane) } << 16);
            ASSERT_EQ(decodeZigzagU16x2(hiWord), hiExpected)
                    << "hiWord=0x" << std::hex << hiWord;
        }
    }

    EXPECT_EQ(decodeZigzagElt<uint32_t>(0x00000000u), 0x00000000u);
    EXPECT_EQ(decodeZigzagElt<uint32_t>(0x00000001u), 0xFFFFFFFFu);
    EXPECT_EQ(decodeZigzagElt<uint32_t>(0xFFFFFFFEu), 0x7FFFFFFFu);
    EXPECT_EQ(decodeZigzagElt<uint32_t>(0xFFFFFFFFu), 0x80000000u);

    EXPECT_EQ(decodeZigzagElt<uint64_t>(0x0000000000000000ULL), 0ULL);
    EXPECT_EQ(
            decodeZigzagElt<uint64_t>(0x0000000000000001ULL),
            0xFFFFFFFFFFFFFFFFULL);
    EXPECT_EQ(
            decodeZigzagElt<uint64_t>(0xFFFFFFFFFFFFFFFEULL),
            0x7FFFFFFFFFFFFFFFULL);
    EXPECT_EQ(
            decodeZigzagElt<uint64_t>(0xFFFFFFFFFFFFFFFFULL),
            0x8000000000000000ULL);
}

} // namespace
} // namespace openzl::gpu
