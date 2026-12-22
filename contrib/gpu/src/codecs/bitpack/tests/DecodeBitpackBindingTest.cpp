// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include "contrib/gpu/src/codecs/bitpack/bitpack.hpp"
#include "contrib/gpu/src/codecs/bitpack/decode_bitpack_binding.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/codecs/bitpack/common_bitpack_kernel.h"
#include "openzl/common/wire_format.h"
#include "openzl/zl_data.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

uint8_t log2OfWidth(size_t eltWidth)
{
    switch (eltWidth) {
        case 1:
            return 0;
        case 2:
            return 1;
        case 4:
            return 2;
        case 8:
            return 3;
        default:
            return 0;
    }
}

struct BitpackIntRunFixture {
    BitpackIntRunFixture(size_t width, int bits, size_t count)
            : eltWidth(width),
              nbBits(bits),
              numElts(count),
              raw(count * width),
              output(count * width)
    {
        std::mt19937_64 rng{ static_cast<uint64_t>(bits) * 1009 + width * 37
                             + count };
        const uint64_t mask = bitpackLowMask64(static_cast<uint32_t>(bits));
        for (size_t i = 0; i < count; ++i) {
            const uint64_t v = (i == count / 2) ? mask : (rng() & mask);
            std::memcpy(raw.data() + i * width, &v, width);
        }
        packed.resize(ZS_bitpackEncodeBound(count, bits));
        const size_t written = ZS_bitpackEncode(
                packed.data(), packed.size(), raw.data(), count, width, bits);
        packed.resize(written);
        header.push_back(
                std::byte{ static_cast<uint8_t>(
                        (log2OfWidth(width) << 6)
                        | static_cast<uint8_t>(bits - 1)) });
        const size_t extra =
                (packed.size() * 8u) / static_cast<size_t>(bits) - count;
        if (extra != 0) {
            header.push_back(std::byte{ static_cast<uint8_t>(extra) });
        }
        bind();
    }

    BitpackIntRunFixture(const BitpackIntRunFixture&)            = delete;
    BitpackIntRunFixture& operator=(const BitpackIntRunFixture&) = delete;

    void bind()
    {
        inputInfo[0] = {
            .shape            = { ZL_Type_serial, packed.size(), 1 },
            .availableStorage = { packed.size(), 0 },
        };
        outputInfo[0] = {
            .shape       = { ZL_Type_numeric, numElts, eltWidth },
            .storageSize = { output.size(), 0 },
        };
        inputs[0]  = { .data_d = packed.data() };
        outputs[0] = { .data_d = output.data() };
        run        = {
                   .info    = { .transform          = { trt_standard,
                                                        ZL_StandardTransformID_bitpack_int },
                                .frameFormatVersion = ZL_MAX_FORMAT_VERSION,
                                .codecHeader_h      = header,
                                .inputs             = inputInfo,
                                .outputs            = outputInfo },
                   .inputs  = inputs,
                   .outputs = outputs,
        };
    }

    size_t eltWidth;
    int nbBits;
    size_t numElts;
    std::vector<uint8_t> raw;
    std::vector<uint8_t> packed;
    std::vector<std::byte> header;
    std::vector<uint8_t> output;
    std::array<InputStreamInfo, 1> inputInfo{};
    std::array<OutputStreamInfo, 1> outputInfo{};
    std::array<BoundInputStream, 1> inputs{};
    std::array<BoundOutputStream, 1> outputs{};
    BoundCodecRun run{};
};

/// Host equivalent of `loadBitpackWordClamped`: checks every byte address as
/// `uintptr_t` and indexes @p lo only at offsets within `[@p lo, @p hi)`.
uint64_t
readClampedHostWord(uintptr_t wordAddr, const uint8_t* lo, const uint8_t* hi)
{
    const uintptr_t loAddr = reinterpret_cast<uintptr_t>(lo);
    const uintptr_t hiAddr = reinterpret_cast<uintptr_t>(hi);
    uint64_t value         = 0;
    for (uintptr_t k = 0; k < uintptr_t{ 8 }; ++k) {
        const uintptr_t addr = wordAddr + k;
        if (addr >= loAddr && addr < hiAddr) {
            value |= static_cast<uint64_t>(lo[addr - loAddr])
                    << (8u * static_cast<uint32_t>(k));
        }
    }
    return value;
}

TEST(DecodeBitpackBindingTest, DescribesAllWidthsAndArbitraryOffsets)
{
    for (const auto& [width, bits] : std::array<std::pair<size_t, int>, 5>{ {
                 { 1, 5 },
                 { 2, 13 },
                 { 4, 27 },
                 { 8, 57 },
                 { 8, 64 },
         } }) {
        BitpackIntRunFixture fixture{ width, bits, 19 };
        std::vector<uint8_t> paddedIn(fixture.packed.size() + 3);
        std::vector<uint8_t> paddedOut(fixture.output.size() + 3);
        fixture.inputs[0].data_d  = paddedIn.data() + 1;
        fixture.outputs[0].data_d = paddedOut.data() + 1;

        const std::optional<BitpackRange> range =
                asBitpackIntCodecRun(fixture.run);

        ASSERT_TRUE(range.has_value()) << "width=" << width << " bits=" << bits;
        EXPECT_EQ(range->src_d, paddedIn.data() + 1);
        EXPECT_EQ(range->srcEnd_d, paddedIn.data() + 1 + fixture.packed.size());
        EXPECT_EQ(range->dst_d, paddedOut.data() + 1);
        EXPECT_EQ(range->bitOffset, 0u);
        EXPECT_EQ(range->nbBits, static_cast<uint32_t>(bits));
        EXPECT_EQ(range->eltWidth, static_cast<uint32_t>(width));
        EXPECT_EQ(range->nbElts, 19u);
    }
}

TEST(DecodeBitpackBindingTest, AcceptsEmptyRunWithNullAddresses)
{
    BitpackIntRunFixture fixture{ 4, 17, 0 };
    fixture.inputs[0].data_d  = nullptr;
    fixture.outputs[0].data_d = nullptr;

    EXPECT_TRUE(isBitpackIntCodecRun(fixture.run.info));
    const std::optional<BitpackRange> range = asBitpackIntCodecRun(fixture.run);
    ASSERT_TRUE(range.has_value());
    EXPECT_EQ(range->src_d, nullptr);
    EXPECT_EQ(range->srcEnd_d, nullptr);
    EXPECT_EQ(range->dst_d, nullptr);
    EXPECT_EQ(range->nbElts, 0u);
}

TEST(DecodeBitpackBindingTest, RejectsInvalidOrMismatchedRuns)
{
    const std::array<std::byte, 3> longHeader{ std::byte{ 0x4C },
                                               std::byte{ 0 },
                                               std::byte{ 0 } };
    const std::array<std::byte, 1> badBitsHeader{ std::byte{ 0x50 } };
    const std::vector<
            std::pair<const char*, std::function<void(BitpackIntRunFixture&)>>>
            cases{
                { "custom transform",
                  [](BitpackIntRunFixture& f) {
                      f.run.info.transform.trt = trt_custom;
                  } },
                { "other transform id",
                  [](BitpackIntRunFixture& f) {
                      f.run.info.transform.trid =
                              ZL_StandardTransformID_bitpack_serial;
                  } },
                { "format version below 3",
                  [](BitpackIntRunFixture& f) {
                      f.run.info.frameFormatVersion = 2;
                  } },
                { "empty header",
                  [](BitpackIntRunFixture& f) {
                      f.run.info.codecHeader_h = {};
                  } },
                { "3-byte header",
                  [&](BitpackIntRunFixture& f) {
                      f.run.info.codecHeader_h = longHeader;
                  } },
                { "nbBits > 8 * eltWidth",
                  [&](BitpackIntRunFixture& f) {
                      // 8 elements * 17 bits = 17 packed bytes (exact fill),
                      // so every check except nbBits > 8 * eltWidth passes.
                      f.packed.assign(17, 0);
                      f.output.assign(16, 0);
                      f.numElts  = 8;
                      f.eltWidth = 2;
                      f.bind();
                      f.run.info.codecHeader_h = badBitsHeader;
                  } },
                { "numeric input",
                  [](BitpackIntRunFixture& f) {
                      f.inputInfo[0].shape.type = ZL_Type_numeric;
                  } },
                { "input eltWidth != 1",
                  [](BitpackIntRunFixture& f) {
                      f.inputInfo[0].shape.eltWidth = 2;
                  } },
                { "short input storage",
                  [](BitpackIntRunFixture& f) {
                      f.inputInfo[0].availableStorage.dataBytes -= 1;
                  } },
                { "serial output",
                  [](BitpackIntRunFixture& f) {
                      f.outputInfo[0].shape.type = ZL_Type_serial;
                  } },
                { "mismatched output eltWidth",
                  [](BitpackIntRunFixture& f) {
                      f.outputInfo[0].shape.eltWidth = 4;
                  } },
                { "mismatched output numElts",
                  [](BitpackIntRunFixture& f) {
                      f.outputInfo[0].shape.numElts -= 1;
                  } },
                { "short output storage",
                  [](BitpackIntRunFixture& f) {
                      f.outputInfo[0].storageSize.dataBytes -= 1;
                  } },
                { "null input address",
                  [](BitpackIntRunFixture& f) {
                      f.inputs[0].data_d = nullptr;
                  } },
                { "null output address",
                  [](BitpackIntRunFixture& f) {
                      f.outputs[0].data_d = nullptr;
                  } },
                { "wrong bound input count",
                  [](BitpackIntRunFixture& f) { f.run.inputs  = {}; } },
                { "wrong bound output count",
                  [](BitpackIntRunFixture& f) { f.run.outputs = {}; } },
            };

    for (const auto& [name, breakRun] : cases) {
        BitpackIntRunFixture fixture{ 2, 13, 11 };
        breakRun(fixture);
        EXPECT_FALSE(asBitpackIntCodecRun(fixture.run).has_value()) << name;
    }
}

TEST(DecodeBitpackBindingTest, PeelsAndDecodesBitstreamsOnHostAcrossSkews)
{
    // Exercises bitpack.hpp's standalone bit extraction, peel(), and
    // alignment-safe storeBitpackElt() across aligned and unaligned addresses,
    // non-zero bitOffset slices, and full 64-bit width.
    for (const auto& [width, bits] : std::array<std::pair<size_t, int>, 6>{ {
                 { 1, 3 },
                 { 1, 8 },
                 { 2, 13 },
                 { 4, 27 },
                 { 8, 57 },
                 { 8, 64 },
         } }) {
        BitpackIntRunFixture fixture{ width, bits, 29 };
        for (const size_t skew : { size_t{ 0 }, size_t{ 1 }, size_t{ 7 } }) {
            std::vector<uint8_t> guardedIn(fixture.packed.size() + 16, 0xFF);
            std::memcpy(
                    guardedIn.data() + 8 + skew,
                    fixture.packed.data(),
                    fixture.packed.size());
            std::vector<uint8_t> guardedOut(fixture.output.size() + 16, 0xA5);

            BitpackRange rest{
                .src_d    = guardedIn.data() + 8 + skew,
                .srcEnd_d = guardedIn.data() + 8 + skew + fixture.packed.size(),
                .dst_d    = guardedOut.data() + 8 + skew,
                .bitOffset = 0,
                .nbBits    = static_cast<uint32_t>(bits),
                .eltWidth  = static_cast<uint32_t>(width),
                .reserved  = 0,
                .nbElts    = fixture.numElts,
            };
            // Peel non-multiple-of-8 slice sizes so slices start at non-zero
            // bitOffset.
            while (rest.nbElts > 0) {
                const BitpackRange slice = rest.peel(7);
                for (size_t i = 0; i < slice.nbElts; ++i) {
                    const uint64_t val = decodeBitpackEltFrom(
                            slice.src_d,
                            slice.srcEnd_d,
                            slice.bitOffset,
                            slice.nbBits,
                            i,
                            readClampedHostWord);
                    storeBitpackElt(
                            slice.dst_d + i * slice.eltWidth,
                            slice.eltWidth,
                            val);
                }
            }

            std::vector<uint8_t> expectedOut(fixture.output.size() + 16, 0xA5);
            std::memcpy(
                    expectedOut.data() + 8 + skew,
                    fixture.raw.data(),
                    fixture.raw.size());
            EXPECT_EQ(guardedOut, expectedOut)
                    << "width=" << width << " bits=" << bits
                    << " skew=" << skew;
        }
    }
}

TEST(DecodeBitpackBindingTest, DescribesBitpackSerialAndRejectsNonUnitWidth)
{
    for (int bits = 1; bits <= 8; ++bits) {
        BitpackIntRunFixture fixture{ 1, bits, 19 };
        fixture.run.info.transform.trid = ZL_StandardTransformID_bitpack_serial;
        fixture.outputInfo[0].shape.type = ZL_Type_serial;

        std::vector<uint8_t> paddedIn(fixture.packed.size() + 3);
        std::vector<uint8_t> paddedOut(fixture.output.size() + 3);
        fixture.inputs[0].data_d  = paddedIn.data() + 1;
        fixture.outputs[0].data_d = paddedOut.data() + 1;

        EXPECT_TRUE(isBitpackSerialCodecRun(fixture.run.info));
        EXPECT_FALSE(isBitpackIntCodecRun(fixture.run.info));
        const std::optional<BitpackRange> range =
                asBitpackSerialCodecRun(fixture.run);
        ASSERT_TRUE(range.has_value()) << "bits=" << bits;
        EXPECT_EQ(range->src_d, paddedIn.data() + 1);
        EXPECT_EQ(range->srcEnd_d, paddedIn.data() + 1 + fixture.packed.size());
        EXPECT_EQ(range->dst_d, paddedOut.data() + 1);
        EXPECT_EQ(range->nbBits, static_cast<uint32_t>(bits));
        EXPECT_EQ(range->eltWidth, 1u);
        EXPECT_EQ(range->nbElts, 19u);
    }

    // Empty serial run accepts null pointers.
    {
        BitpackIntRunFixture empty{ 1, 5, 0 };
        empty.run.info.transform.trid  = ZL_StandardTransformID_bitpack_serial;
        empty.outputInfo[0].shape.type = ZL_Type_serial;
        empty.inputs[0].data_d         = nullptr;
        empty.outputs[0].data_d        = nullptr;
        const std::optional<BitpackRange> range =
                asBitpackSerialCodecRun(empty.run);
        ASSERT_TRUE(range.has_value());
        EXPECT_EQ(range->nbElts, 0u);
    }

    // Rejects header element width > 1, numeric output type, bitpack_int
    // transform, and format version < 3.
    {
        BitpackIntRunFixture wide{ 2, 8, 16 };
        wide.run.info.transform.trid  = ZL_StandardTransformID_bitpack_serial;
        wide.outputInfo[0].shape.type = ZL_Type_serial;
        EXPECT_FALSE(isBitpackSerialCodecRun(wide.run.info));
        EXPECT_FALSE(asBitpackSerialCodecRun(wide.run).has_value());
    }
    {
        BitpackIntRunFixture numOut{ 1, 5, 16 };
        numOut.run.info.transform.trid = ZL_StandardTransformID_bitpack_serial;
        EXPECT_FALSE(isBitpackSerialCodecRun(numOut.run.info));
        EXPECT_FALSE(asBitpackSerialCodecRun(numOut.run).has_value());
    }
    {
        BitpackIntRunFixture wrongId{ 1, 5, 16 };
        wrongId.outputInfo[0].shape.type = ZL_Type_serial;
        EXPECT_FALSE(isBitpackSerialCodecRun(wrongId.run.info));
    }
    {
        BitpackIntRunFixture oldVer{ 1, 5, 16 };
        oldVer.run.info.transform.trid = ZL_StandardTransformID_bitpack_serial;
        oldVer.run.info.frameFormatVersion = 2;
        oldVer.outputInfo[0].shape.type    = ZL_Type_serial;
        EXPECT_FALSE(isBitpackSerialCodecRun(oldVer.run.info));
    }
}

} // namespace
} // namespace openzl::gpu
