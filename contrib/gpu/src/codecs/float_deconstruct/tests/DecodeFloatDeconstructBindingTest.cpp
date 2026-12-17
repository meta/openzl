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

#include "contrib/gpu/src/codecs/float_deconstruct/decode_float_deconstruct_binding.hpp"
#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_f16.hpp"
#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_f32.hpp"
#include "contrib/gpu/src/codecs/float_deconstruct/tests/bf16_test_frames.h"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/codecs/float_deconstruct/common_float_deconstruct_binding.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/zl_data.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

struct Bf16Tag {};
struct F32Tag {};
struct F16Tag {};

template <typename Tag>
struct FixtureTraits;

template <>
struct FixtureTraits<Bf16Tag> {
    using Word                             = uint16_t;
    static constexpr size_t kSignFracWidth = 1;
    static poly::span<const std::byte> header()
    {
        return test::kBf16Header;
    }
    static test::FloatDeconStreams encode(const std::vector<uint16_t>& values)
    {
        return test::encodeBf16(values);
    }
};

template <>
struct FixtureTraits<F32Tag> {
    using Word                             = uint32_t;
    static constexpr size_t kSignFracWidth = kF32SignFracBytes;
    static poly::span<const std::byte> header()
    {
        return test::kF32Header;
    }
    static test::FloatDeconStreams encode(const std::vector<uint32_t>& values)
    {
        return test::encodeF32(values);
    }
};

template <>
struct FixtureTraits<F16Tag> {
    using Word                             = uint16_t;
    static constexpr size_t kSignFracWidth = kF16SignFracBytes;
    static poly::span<const std::byte> header()
    {
        return test::kF16Header;
    }
    static test::FloatDeconStreams encode(const std::vector<uint16_t>& values)
    {
        return test::encodeF16(values);
    }
};

/**
 * A codec run bound to the encoded streams of one float_deconstruct variant and
 * to output storage. Not movable, because the run points into its own members.
 */
template <typename Tag>
struct RunFixture {
    using Traits = FixtureTraits<Tag>;
    using Word   = typename Traits::Word;

    explicit RunFixture(const std::vector<Word>& values)
    {
        test::FloatDeconStreams streams = Traits::encode(values);
        signFrac                        = std::move(streams.signFrac);
        exponent                        = std::move(streams.exponent);
        output.resize(values.size());
        bind();
    }

    RunFixture(const RunFixture&)            = delete;
    RunFixture& operator=(const RunFixture&) = delete;

    void bind()
    {
        const size_t numElts = exponent.size();
        inputInfo[0]         = {
                    .shape = { ZL_Type_struct, numElts, Traits::kSignFracWidth },
                    .availableStorage = { signFrac.size(), 0 },
        };
        inputInfo[1] = {
            .shape            = { ZL_Type_serial, numElts, 1 },
            .availableStorage = { exponent.size(), 0 },
        };
        outputInfo[0] = {
            .shape       = { ZL_Type_numeric, numElts, sizeof(Word) },
            .storageSize = { output.size() * sizeof(Word), 0 },
        };
        inputs[0]  = { .data_d = signFrac.data() };
        inputs[1]  = { .data_d = exponent.data() };
        outputs[0] = { .data_d = output.data() };
        run        = {
                   .info    = { .transform          = { trt_standard,
                                                        ZL_StandardTransformID_float_deconstruct },
                                .frameFormatVersion = ZL_MAX_FORMAT_VERSION,
                                .codecHeader_h      = Traits::header(),
                                .inputs             = inputInfo,
                                .outputs            = outputInfo },
                   .inputs  = inputs,
                   .outputs = outputs,
        };
    }

    std::vector<uint8_t> signFrac;
    std::vector<uint8_t> exponent;
    std::vector<Word> output;
    std::array<InputStreamInfo, 2> inputInfo{};
    std::array<OutputStreamInfo, 1> outputInfo{};
    std::array<BoundInputStream, 2> inputs{};
    std::array<BoundOutputStream, 1> outputs{};
    BoundCodecRun run{};
};

using Bf16RunFixture = RunFixture<Bf16Tag>;
using F32RunFixture  = RunFixture<F32Tag>;
using F16RunFixture  = RunFixture<F16Tag>;

TEST(DecodeFloatDeconstructBindingTest, LayoutConstantsMatchCoreWidths)
{
    // Ensures the constexpr GPU layout constants stay identical to core's
    // FLTDECON_SignFracWidth and FLTDECON_ElementWidth helpers. Fails if either
    // width constant diverges from core.
    const std::array<FloatDeconstructLayoutInfo, 3> layouts{ kBf16LayoutInfo,
                                                             kF32LayoutInfo,
                                                             kF16LayoutInfo };
    for (const FloatDeconstructLayoutInfo& layout : layouts) {
        const ZL_Report sfWidth  = FLTDECON_SignFracWidth(layout.type);
        const ZL_Report eltWidth = FLTDECON_ElementWidth(layout.type);
        ASSERT_FALSE(ZL_isError(sfWidth));
        ASSERT_FALSE(ZL_isError(eltWidth));
        EXPECT_EQ(layout.signFracWidth, ZL_validResult(sfWidth));
        EXPECT_EQ(layout.eltWidth, ZL_validResult(eltWidth));
    }
}

TEST(DecodeFloatDeconstructBindingTest, DescribesBoundBf16Run)
{
    // Verifies that binding maps the 1-byte signFrac stream, 1-byte exponent
    // stream, and 2-byte output into FloatDeconstructStreams. Fails if a valid
    // bf16 run is rejected or if stream pointers or element count are swapped.
    const std::vector<uint16_t> values = test::makeBf16Values(1000, 1);
    Bf16RunFixture fixture{ values };

    const std::optional<FloatDeconstructStreams> streams =
            floatDeconstructStreamsOf(fixture.run, kBf16LayoutInfo);

    ASSERT_TRUE(streams.has_value());
    EXPECT_EQ(streams->exponent_d, fixture.exponent.data());
    EXPECT_EQ(streams->signFrac_d, fixture.signFrac.data());
    EXPECT_EQ(streams->dst_d, fixture.output.data());
    EXPECT_EQ(streams->nbElts, values.size());
}

TEST(DecodeFloatDeconstructBindingTest, AcceptsZeroLengthRunWithNullPointers)
{
    // An empty run has no storage allocated on the device, so binding must
    // accept null device pointers when numElts is 0. Fails if zero-length runs
    // are rejected before launch.
    Bf16RunFixture fixture{ {} };
    fixture.inputs[0].data_d  = nullptr;
    fixture.inputs[1].data_d  = nullptr;
    fixture.outputs[0].data_d = nullptr;

    const std::optional<FloatDeconstructStreams> streams =
            floatDeconstructStreamsOf(fixture.run, kBf16LayoutInfo);

    ASSERT_TRUE(streams.has_value());
    EXPECT_EQ(streams->nbElts, 0u);
}

TEST(DecodeFloatDeconstructBindingTest, RejectsBf16RunsItCannotDecode)
{
    // Verifies that bf16 binding rejects wrong transform IDs, arity, headers,
    // stream types and widths, undersized storage, size overflows, and null
    // pointers for non-empty runs. Fails if any invalid run yields streams.
    const std::vector<uint16_t> values = test::makeBf16Values(1000, 2);
    const std::array<std::byte, 2> twoByteHeader{ test::kBf16Header[0],
                                                  std::byte{ 0 } };
    const std::vector<
            std::pair<const char*, std::function<void(Bf16RunFixture&)>>>
            cases{
                { "wrong transform",
                  [](Bf16RunFixture& f) {
                      f.run.info.transform.trid =
                              ZL_StandardTransformID_delta_int;
                  } },
                { "non-standard transform",
                  [](Bf16RunFixture& f) {
                      f.run.info.transform.trt = trt_custom;
                  } },
                { "one input",
                  [](Bf16RunFixture& f) {
                      f.run.info.inputs =
                              poly::span<const InputStreamInfo>{ f.inputInfo }
                                      .subspan(0, 1);
                  } },
                { "empty header",
                  [](Bf16RunFixture& f) { f.run.info.codecHeader_h = {}; } },
                { "2-byte header",
                  [&](Bf16RunFixture& f) {
                      f.run.info.codecHeader_h = twoByteHeader;
                  } },
                { "f32 header",
                  [](Bf16RunFixture& f) {
                      f.run.info.codecHeader_h = test::kF32Header;
                  } },
                { "f16 header",
                  [](Bf16RunFixture& f) {
                      f.run.info.codecHeader_h = test::kF16Header;
                  } },
                { "serial signFrac",
                  [](Bf16RunFixture& f) {
                      f.inputInfo[0].shape.type = ZL_Type_serial;
                  } },
                { "struct exponent",
                  [](Bf16RunFixture& f) {
                      f.inputInfo[1].shape.type = ZL_Type_struct;
                  } },
                { "wide exponent",
                  [](Bf16RunFixture& f) {
                      f.inputInfo[1].shape.eltWidth = 2;
                  } },
                { "serial output",
                  [](Bf16RunFixture& f) {
                      f.outputInfo[0].shape.type = ZL_Type_serial;
                  } },
                { "mismatched numElts",
                  [](Bf16RunFixture& f) {
                      f.inputInfo[0].shape.numElts -= 1;
                  } },
                { "wrong signFrac width",
                  [](Bf16RunFixture& f) {
                      f.inputInfo[0].shape.eltWidth = 2;
                  } },
                { "wrong output width",
                  [](Bf16RunFixture& f) {
                      f.outputInfo[0].shape.eltWidth = 4;
                  } },
                { "short signFrac",
                  [](Bf16RunFixture& f) {
                      f.inputInfo[0].availableStorage.dataBytes -= 1;
                  } },
                { "short exponent",
                  [](Bf16RunFixture& f) {
                      f.inputInfo[1].availableStorage.dataBytes -= 1;
                  } },
                { "short output",
                  [](Bf16RunFixture& f) {
                      f.outputInfo[0].storageSize.dataBytes -= 1;
                  } },
                { "overflow numElts",
                  [](Bf16RunFixture& f) {
                      constexpr size_t kMax =
                              std::numeric_limits<size_t>::max();
                      constexpr size_t kHuge                    = kMax / 2 + 1;
                      f.inputInfo[0].shape.numElts              = kHuge;
                      f.inputInfo[1].shape.numElts              = kHuge;
                      f.outputInfo[0].shape.numElts             = kHuge;
                      f.inputInfo[0].availableStorage.dataBytes = kMax;
                      f.inputInfo[1].availableStorage.dataBytes = kMax;
                      f.outputInfo[0].storageSize.dataBytes     = kMax;
                  } },
                { "null exponent",
                  [](Bf16RunFixture& f) { f.inputs[1].data_d  = nullptr; } },
                { "null output",
                  [](Bf16RunFixture& f) { f.outputs[0].data_d = nullptr; } },
            };

    for (const auto& [name, breakRun] : cases) {
        Bf16RunFixture fixture{ values };
        breakRun(fixture);
        EXPECT_FALSE(floatDeconstructStreamsOf(fixture.run, kBf16LayoutInfo)
                             .has_value())
                << name;
    }
}

TEST(DecodeFloatDeconstructBindingTest, RejectsZeroWidthLayout)
{
    // Exercises hasStorage's zero-width guard by matching the run's shape
    // widths to each zero-width layout so hasShapes passes and hasStorage
    // decides. Fails if hasStorage divides by zero or accepts the layout.
    const std::vector<uint16_t> values = test::makeBf16Values(16, 3);
    const FloatDeconstructLayoutInfo zeroElt{
        .type          = FLTDECON_ElementType_bfloat16,
        .signFracWidth = 1,
        .eltWidth      = 0,
    };
    const FloatDeconstructLayoutInfo zeroSignFrac{
        .type          = FLTDECON_ElementType_bfloat16,
        .signFracWidth = 0,
        .eltWidth      = 2,
    };

    Bf16RunFixture zeroEltFixture{ values };
    zeroEltFixture.outputInfo[0].shape.eltWidth = 0;
    EXPECT_FALSE(isFloatDeconstructRun(zeroEltFixture.run.info, zeroElt));

    Bf16RunFixture zeroSignFracFixture{ values };
    zeroSignFracFixture.inputInfo[0].shape.eltWidth = 0;
    EXPECT_FALSE(
            isFloatDeconstructRun(zeroSignFracFixture.run.info, zeroSignFrac));
}

TEST(DecodeFloatDeconstructBindingTest, DescribesBoundF32Run)
{
    // Verifies that binding maps the 3-byte signFrac stream, 1-byte exponent
    // stream, and 4-byte output into FloatDeconstructStreams. Fails if a valid
    // f32 run is rejected or if stream pointers or element count are swapped.
    const std::vector<uint32_t> values = test::makeF32Values(1000, 5);
    F32RunFixture fixture{ values };
    ASSERT_EQ(fixture.signFrac.size(), values.size() * kF32SignFracBytes);

    const std::optional<FloatDeconstructStreams> streams =
            floatDeconstructStreamsOf(fixture.run, kF32LayoutInfo);

    ASSERT_TRUE(streams.has_value());
    EXPECT_EQ(streams->exponent_d, fixture.exponent.data());
    EXPECT_EQ(streams->signFrac_d, fixture.signFrac.data());
    EXPECT_EQ(streams->dst_d, fixture.output.data());
    EXPECT_EQ(streams->nbElts, values.size());
}

TEST(DecodeFloatDeconstructBindingTest, RejectsF32RunsItCannotDecode)
{
    // Verifies that f32 binding rejects mismatched headers, stream widths,
    // undersized storage, and size overflows before launch. Fails if any
    // invalid run yields streams.
    const std::vector<uint32_t> values = test::makeF32Values(1000, 8);
    const std::vector<
            std::pair<const char*, std::function<void(F32RunFixture&)>>>
            cases{
                { "bf16 header",
                  [](F32RunFixture& f) {
                      f.run.info.codecHeader_h = test::kBf16Header;
                  } },
                { "f16 header",
                  [](F32RunFixture& f) {
                      f.run.info.codecHeader_h = test::kF16Header;
                  } },
                { "1-byte signFrac",
                  [](F32RunFixture& f) { f.inputInfo[0].shape.eltWidth = 1; } },
                { "2-byte output",
                  [](F32RunFixture& f) {
                      f.outputInfo[0].shape.eltWidth = 2;
                  } },
                { "short signFrac",
                  [](F32RunFixture& f) {
                      f.inputInfo[0].availableStorage.dataBytes -= 1;
                  } },
                { "short output",
                  [](F32RunFixture& f) {
                      f.outputInfo[0].storageSize.dataBytes -= 1;
                  } },
                { "overflow output bytes",
                  [](F32RunFixture& f) {
                      constexpr size_t kMax =
                              std::numeric_limits<size_t>::max();
                      constexpr size_t kHuge                    = kMax / 4 + 1;
                      f.inputInfo[0].shape.numElts              = kHuge;
                      f.inputInfo[1].shape.numElts              = kHuge;
                      f.outputInfo[0].shape.numElts             = kHuge;
                      f.inputInfo[0].availableStorage.dataBytes = kMax;
                      f.inputInfo[1].availableStorage.dataBytes = kMax;
                      f.outputInfo[0].storageSize.dataBytes     = kMax;
                  } },
            };

    for (const auto& [name, breakRun] : cases) {
        F32RunFixture fixture{ values };
        breakRun(fixture);
        EXPECT_FALSE(floatDeconstructStreamsOf(fixture.run, kF32LayoutInfo)
                             .has_value())
                << name;
    }
}

TEST(DecodeFloatDeconstructBindingTest, DescribesBoundF16Run)
{
    // Verifies that binding maps the 2-byte signFrac stream, 1-byte exponent
    // stream, and 2-byte output into FloatDeconstructStreams. Fails if a valid
    // f16 run is rejected or if stream pointers or element count are swapped.
    const std::vector<uint16_t> values = test::makeF16Values(1000, 9);
    F16RunFixture fixture{ values };
    ASSERT_EQ(fixture.signFrac.size(), values.size() * kF16SignFracBytes);

    const std::optional<FloatDeconstructStreams> streams =
            floatDeconstructStreamsOf(fixture.run, kF16LayoutInfo);

    ASSERT_TRUE(streams.has_value());
    EXPECT_EQ(streams->exponent_d, fixture.exponent.data());
    EXPECT_EQ(streams->signFrac_d, fixture.signFrac.data());
    EXPECT_EQ(streams->dst_d, fixture.output.data());
    EXPECT_EQ(streams->nbElts, values.size());
}

TEST(DecodeFloatDeconstructBindingTest, RejectsF16RunsItCannotDecode)
{
    // Verifies that f16 binding rejects mismatched headers, stream widths,
    // undersized storage, and null device pointers for non-empty runs. Fails if
    // any invalid run yields streams.
    const std::vector<uint16_t> values = test::makeF16Values(1000, 13);
    const std::vector<
            std::pair<const char*, std::function<void(F16RunFixture&)>>>
            cases{
                { "bf16 header",
                  [](F16RunFixture& f) {
                      f.run.info.codecHeader_h = test::kBf16Header;
                  } },
                { "f32 header",
                  [](F16RunFixture& f) {
                      f.run.info.codecHeader_h = test::kF32Header;
                  } },
                { "1-byte signFrac",
                  [](F16RunFixture& f) { f.inputInfo[0].shape.eltWidth = 1; } },
                { "3-byte signFrac",
                  [](F16RunFixture& f) { f.inputInfo[0].shape.eltWidth = 3; } },
                { "4-byte output",
                  [](F16RunFixture& f) {
                      f.outputInfo[0].shape.eltWidth = 4;
                  } },
                { "short signFrac",
                  [](F16RunFixture& f) {
                      f.inputInfo[0].availableStorage.dataBytes -= 1;
                  } },
                { "short output",
                  [](F16RunFixture& f) {
                      f.outputInfo[0].storageSize.dataBytes -= 1;
                  } },
                { "null signFrac",
                  [](F16RunFixture& f) { f.inputs[0].data_d = nullptr; } },
            };

    for (const auto& [name, breakRun] : cases) {
        F16RunFixture fixture{ values };
        breakRun(fixture);
        EXPECT_FALSE(floatDeconstructStreamsOf(fixture.run, kF16LayoutInfo)
                             .has_value())
                << name;
    }
}

} // namespace
} // namespace openzl::gpu
