// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "contrib/gpu/src/codecs/bitunpack/bitunpack.hpp"
#include "contrib/gpu/src/codecs/bitunpack/decode_bitunpack_binding.hpp"
#include "contrib/gpu/src/codecs/bitunpack/tests/bitunpack_test_frames.h"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/common/wire_format.h"
#include "openzl/zl_data.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

struct BitunpackRunFixture {
    BitunpackRunFixture(size_t nbElts, int nbBits, bool nonZeroTailBits)
    {
        original = test::makeBitunpackInputBytes(
                nbElts, nbBits, 17, nonZeroTailBits);
        const std::string frame = test::mintBitunpackFrame(original, nbBits);
        encoded                 = test::extractBitunpackRun(frame);
        output.resize(original.size());
        bind();
    }

    BitunpackRunFixture(const BitunpackRunFixture&)            = delete;
    BitunpackRunFixture& operator=(const BitunpackRunFixture&) = delete;

    void bind()
    {
        inputInfo[0] = {
            .shape = { ZL_Type_numeric, encoded.numElts, encoded.eltWidth },
            .availableStorage = { encoded.numericBytes.size(), 0 },
        };
        outputInfo[0] = {
            .shape       = { ZL_Type_serial, output.size(), 1 },
            .storageSize = { output.size(), 0 },
        };
        inputs[0]  = { .data_d = encoded.numericBytes.data() };
        outputs[0] = { .data_d = output.data() };
        run        = {
                   .info    = { .transform          = { trt_standard,
                                                        ZL_StandardTransformID_bitunpack },
                                .frameFormatVersion = ZL_MAX_FORMAT_VERSION,
                                .codecHeader_h      = encoded.codecHeader,
                                .inputs             = inputInfo,
                                .outputs            = outputInfo },
                   .inputs  = inputs,
                   .outputs = outputs,
        };
    }

    std::string original;
    test::BitunpackEncodedRun encoded;
    std::vector<std::byte> output;
    std::array<InputStreamInfo, 1> inputInfo{};
    std::array<OutputStreamInfo, 1> outputInfo{};
    std::array<BoundInputStream, 1> inputs{};
    std::array<BoundOutputStream, 1> outputs{};
    BoundCodecRun run{};
};

TEST(DecodeBitunpackBindingTest, DescribesReflectedRunsWithAndWithoutTailByte)
{
    // Verifies that binding builds exact descriptors from real encoded streams
    // for both 1-byte and 2-byte headers, including tailOrMask shift math.
    // Fails if header parsing, element width, byte size, or tail mask diverges.
    {
        BitunpackRunFixture fixture{ 11, 13, true };
        ASSERT_EQ(fixture.encoded.codecHeader.size(), 2u);
        const std::optional<BitunpackRange> range =
                asBitunpackCodecRun(fixture.run);

        ASSERT_TRUE(range.has_value());
        EXPECT_EQ(
                range->src_d,
                reinterpret_cast<const uint8_t*>(
                        fixture.encoded.numericBytes.data()));
        EXPECT_EQ(
                range->dst_d,
                reinterpret_cast<uint8_t*>(fixture.output.data()));
        EXPECT_EQ(range->nbElts, 11u);
        EXPECT_EQ(range->byteOffset, 0u);
        EXPECT_EQ(range->numBytes, 18u);
        EXPECT_EQ(range->eltWidth, 2u);
        EXPECT_EQ(range->nbBits, 13u);
        // 11 * 13 = 143 bits -> 18 bytes -> remNbBits = 1 -> remBits << 7.
        const uint8_t remBits =
                std::to_integer<uint8_t>(fixture.encoded.codecHeader[1]);
        EXPECT_EQ(range->tailOrMask, static_cast<uint8_t>(remBits << 7));
    }

    {
        BitunpackRunFixture fixture{ 8, 13, false };
        ASSERT_EQ(fixture.encoded.codecHeader.size(), 1u);
        const std::optional<BitunpackRange> range =
                asBitunpackCodecRun(fixture.run);

        ASSERT_TRUE(range.has_value());
        EXPECT_EQ(range->nbElts, 8u);
        EXPECT_EQ(range->numBytes, 13u);
        EXPECT_EQ(range->tailOrMask, 0u);
    }
}

TEST(DecodeBitunpackBindingTest, AcceptsZeroOutputRunsWithNullAddresses)
{
    // Both nbElts == 0 and nbBits == 0 produce 0 serial output bytes, so the
    // allocator gives the output nullptr. Fails if binding rejects them.
    {
        BitunpackRunFixture fixture{ 8, 13, false };
        fixture.inputInfo[0].shape.numElts              = 0;
        fixture.inputInfo[0].availableStorage.dataBytes = 0;
        fixture.outputInfo[0].shape.numElts             = 0;
        fixture.outputInfo[0].storageSize.dataBytes     = 0;
        fixture.inputs[0].data_d                        = nullptr;
        fixture.outputs[0].data_d                       = nullptr;

        const std::optional<BitunpackRange> range =
                asBitunpackCodecRun(fixture.run);

        ASSERT_TRUE(range.has_value());
        EXPECT_EQ(range->numBytes, 0u);
        EXPECT_EQ(range->tailOrMask, 0u);
    }

    {
        BitunpackRunFixture fixture{ 8, 13, false };
        const std::array<std::byte, 1> zeroBitsHeader{ std::byte{ 0 } };
        fixture.run.info.codecHeader_h              = zeroBitsHeader;
        fixture.outputInfo[0].shape.numElts         = 0;
        fixture.outputInfo[0].storageSize.dataBytes = 0;
        fixture.outputs[0].data_d                   = nullptr;

        const std::optional<BitunpackRange> range =
                asBitunpackCodecRun(fixture.run);

        ASSERT_TRUE(range.has_value());
        EXPECT_EQ(range->nbElts, 8u);
        EXPECT_EQ(range->nbBits, 0u);
        EXPECT_EQ(range->numBytes, 0u);
    }
}

TEST(DecodeBitunpackBindingTest, RejectsInvalidOrMismatchedRuns)
{
    // Each case breaks one invariant of a valid bitunpack run. Fails if any
    // malformed or mismatched run passes binding.
    const std::array<std::byte, 3> longHeader{ std::byte{ 13 },
                                               std::byte{ 1 },
                                               std::byte{ 0 } };
    const std::array<std::byte, 1> tooWideBits{ std::byte{ 17 } };
    const std::array<std::byte, 1> header13Only{ std::byte{ 13 } };
    const std::array<std::byte, 2> badTailHeader{ std::byte{ 16 },
                                                  std::byte{ 1 } };
    const std::vector<
            std::pair<const char*, std::function<void(BitunpackRunFixture&)>>>
            cases{
                { "other transform",
                  [](BitunpackRunFixture& f) {
                      f.run.info.transform.trid += 1;
                  } },
                { "empty header",
                  [](BitunpackRunFixture& f) {
                      f.run.info.codecHeader_h = {};
                  } },
                { "3-byte header",
                  [&](BitunpackRunFixture& f) {
                      f.run.info.codecHeader_h = longHeader;
                  } },
                { "nbBits > 8*eltWidth",
                  [&](BitunpackRunFixture& f) {
                      f.run.info.codecHeader_h              = tooWideBits;
                      f.outputInfo[0].shape.numElts         = 24;
                      f.outputInfo[0].storageSize.dataBytes = 24;
                  } },
                { "2-byte header when remNbBits == 0",
                  [&](BitunpackRunFixture& f) {
                      f.run.info.codecHeader_h              = badTailHeader;
                      f.outputInfo[0].shape.numElts         = 11 * 2;
                      f.outputInfo[0].storageSize.dataBytes = 11 * 2;
                  } },
                { "serial input",
                  [](BitunpackRunFixture& f) {
                      f.inputInfo[0].shape.type = ZL_Type_serial;
                  } },
                { "invalid input width 3",
                  [](BitunpackRunFixture& f) {
                      f.inputInfo[0].shape.eltWidth             = 3;
                      f.inputInfo[0].availableStorage.dataBytes = 11 * 3;
                  } },
                { "numeric output",
                  [](BitunpackRunFixture& f) {
                      f.outputInfo[0].shape.type = ZL_Type_numeric;
                  } },
                { "wide serial output",
                  [](BitunpackRunFixture& f) {
                      f.outputInfo[0].shape.eltWidth = 2;
                  } },
                { "wrong output numElts",
                  [](BitunpackRunFixture& f) {
                      f.outputInfo[0].shape.numElts -= 1;
                  } },
                { "short input storage",
                  [](BitunpackRunFixture& f) {
                      f.inputInfo[0].availableStorage.dataBytes -= 1;
                  } },
                { "short output storage",
                  [](BitunpackRunFixture& f) {
                      f.outputInfo[0].storageSize.dataBytes -= 1;
                  } },
                { "null input address",
                  [](BitunpackRunFixture& f) {
                      f.inputs[0].data_d = nullptr;
                  } },
                { "null output address",
                  [](BitunpackRunFixture& f) {
                      f.outputs[0].data_d = nullptr;
                  } },
                { "totalBits overflow",
                  [&](BitunpackRunFixture& f) {
                      // 2^62 * 13 wraps mod 2^64 to 2^62 bits (2^59 bytes).
                      // Matching wrapped output size isolates the overflow
                      // guard.
                      const size_t huge =
                              std::numeric_limits<size_t>::max() / 4 + 1;
                      const size_t wrappedBits                  = huge * 13u;
                      f.run.info.codecHeader_h                  = header13Only;
                      f.inputInfo[0].shape.numElts              = huge;
                      f.inputInfo[0].availableStorage.dataBytes = SIZE_MAX;
                      f.outputInfo[0].shape.numElts = wrappedBits / 8u
                              + (wrappedBits % 8u != 0u ? 1u : 0u);
                      f.outputInfo[0].storageSize.dataBytes = SIZE_MAX;
                  } },
            };

    for (const auto& [name, breakRun] : cases) {
        BitunpackRunFixture fixture{ 11, 13, true };
        breakRun(fixture);
        EXPECT_FALSE(asBitunpackCodecRun(fixture.run).has_value()) << name;
    }
}

TEST(DecodeBitunpackBindingTest, ChecksRunInfoWithoutDeviceAddresses)
{
    // Kernel selection checks CodecRunInfo before allocation. Fails if
    // isBitunpackCodecRun depends on bound addresses.
    BitunpackRunFixture fixture{ 11, 13, true };
    fixture.inputs[0].data_d  = nullptr;
    fixture.outputs[0].data_d = nullptr;

    EXPECT_TRUE(isBitunpackCodecRun(fixture.run.info));
    EXPECT_FALSE(asBitunpackCodecRun(fixture.run).has_value());

    // Protects BitunpackRange::peel pointer and tailOrMask invariants: src_d
    // stays at run base, dst_d and byteOffset advance together, and only the
    // final slice keeps tailOrMask (exhausted range clears tailOrMask).
    std::array<uint8_t, 8> srcBuf{};
    std::array<uint8_t, 10> dstBuf{};
    BitunpackRange range{
        .src_d      = srcBuf.data(),
        .dst_d      = dstBuf.data(),
        .nbElts     = 6,
        .byteOffset = 0,
        .numBytes   = 10,
        .eltWidth   = 2,
        .nbBits     = 13,
        .tailOrMask = 0xC0u,
    };
    const BitunpackRange first = range.peel(4);
    EXPECT_EQ(first.src_d, srcBuf.data());
    EXPECT_EQ(first.dst_d, dstBuf.data());
    EXPECT_EQ(first.byteOffset, 0u);
    EXPECT_EQ(first.numBytes, 4u);
    EXPECT_EQ(first.tailOrMask, 0u);
    EXPECT_EQ(range.src_d, srcBuf.data());
    EXPECT_EQ(range.dst_d, dstBuf.data() + 4);
    EXPECT_EQ(range.byteOffset, 4u);
    EXPECT_EQ(range.numBytes, 6u);
    EXPECT_EQ(range.tailOrMask, 0xC0u);

    const BitunpackRange last = range.peel(100);
    EXPECT_EQ(last.dst_d, dstBuf.data() + 4);
    EXPECT_EQ(last.byteOffset, 4u);
    EXPECT_EQ(last.numBytes, 6u);
    EXPECT_EQ(last.tailOrMask, 0xC0u);
    EXPECT_EQ(range.numBytes, 0u);
    EXPECT_EQ(range.tailOrMask, 0u);
}

TEST(DecodeBitunpackBindingTest, PacksValuesFromCallableWithoutGlobalBuffers)
{
    // Protects the fusion-reusable packing helpers in bitunpack.hpp against
    // bit-shift or high-bit masking bugs across byte, 32-bit, 64-bit, and
    // 128-bit outputs without requiring a materialized numeric input buffer.
    // Fails if any helper disagrees with byte-wise packing or leaks high bits.
    auto readSynthetic = [](size_t idx) -> uint64_t {
        return (static_cast<uint64_t>(idx) * 0x9e3779b97f4a7c15ull)
                ^ 0xf0f0f0f0a5a5a5a5ull;
    };
    const std::array<uint8_t, 7> bitWidths{ 3, 8, 13, 16, 27, 33, 63 };
    for (uint8_t nbBits : bitWidths) {
        constexpr size_t kNbElts = 256;
        const size_t totalBytes  = (kNbElts * nbBits + 7u) / 8u;
        // Independent bit-by-bit reference oracle (uses no bitunpack helpers).
        std::vector<uint8_t> ref(totalBytes, 0);
        for (size_t elt = 0; elt < kNbElts; ++elt) {
            const uint64_t val = readSynthetic(elt);
            for (size_t b = 0; b < nbBits; ++b) {
                const size_t bitPos = elt * nbBits + b;
                if (((val >> b) & 1u) != 0u) {
                    ref[bitPos / 8u] |=
                            static_cast<uint8_t>(1u << (bitPos % 8u));
                }
            }
        }
        for (size_t b = 0; b < totalBytes; ++b) {
            const uint64_t bitStart = static_cast<uint64_t>(b) * 8u;
            EXPECT_EQ(
                    packBitunpackByteFrom(
                            kNbElts,
                            nbBits,
                            static_cast<size_t>(bitStart / nbBits),
                            static_cast<uint32_t>(bitStart % nbBits),
                            readSynthetic),
                    ref[b])
                    << "nbBits=" << unsigned{ nbBits } << " byte=" << b;
        }
        for (size_t off :
             { size_t{ 0 }, size_t{ 1 }, size_t{ 5 }, size_t{ 17 } }) {
            if (off + 16u >= totalBytes) {
                continue;
            }
            const uint64_t bitStart = static_cast<uint64_t>(off) * 8u;
            const size_t eltIdx     = static_cast<size_t>(bitStart / nbBits);
            const uint32_t bitInElt = static_cast<uint32_t>(bitStart % nbBits);

            uint32_t expected32 = 0;
            uint64_t expected64 = 0;
            uint64_t expectedHi = 0;
            for (size_t k = 0; k < 4u; ++k) {
                expected32 |= static_cast<uint32_t>(ref[off + k]) << (k * 8u);
            }
            for (size_t k = 0; k < 8u; ++k) {
                expected64 |= static_cast<uint64_t>(ref[off + k]) << (k * 8u);
                expectedHi |= static_cast<uint64_t>(ref[off + 8u + k])
                        << (k * 8u);
            }

            EXPECT_EQ(
                    packBitunpackWord32From(
                            nbBits, eltIdx, bitInElt, readSynthetic),
                    expected32)
                    << "nbBits=" << unsigned{ nbBits } << " off=" << off;
            EXPECT_EQ(
                    packBitunpackWord64From(
                            nbBits, eltIdx, bitInElt, readSynthetic),
                    expected64)
                    << "nbBits=" << unsigned{ nbBits } << " off=" << off;
            uint64_t lo = 0, hi = 0;
            packBitunpackWord128From(
                    nbBits, eltIdx, bitInElt, readSynthetic, lo, hi);
            EXPECT_EQ(lo, expected64)
                    << "nbBits=" << unsigned{ nbBits } << " off=" << off;
            EXPECT_EQ(hi, expectedHi)
                    << "nbBits=" << unsigned{ nbBits } << " off=" << off;

            if (nbBits >= 8u && nbBits <= 15u) {
                EXPECT_EQ(
                        packBitunpackWord32LowBitsFrom(
                                nbBits, eltIdx, bitInElt, readSynthetic),
                        expected32);
            } else if (nbBits >= 16u && nbBits <= 31u) {
                EXPECT_EQ(
                        packBitunpackWord64MidBitsFrom(
                                nbBits, eltIdx, bitInElt, readSynthetic),
                        expected64);
            } else if (nbBits >= 32u) {
                EXPECT_EQ(
                        packBitunpackWord64HiBitsFrom(
                                nbBits, eltIdx, bitInElt, readSynthetic),
                        expected64);
            }
        }
    }
}

} // namespace
} // namespace openzl::gpu
