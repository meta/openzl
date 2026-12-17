// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "contrib/gpu/src/codecs/zstd/plan_zstd_output.hpp"
#include "contrib/gpu/src/codecs/zstd/tests/zstd_test_frames.h"
#include "contrib/gpu/testkit/frame_factory.h"
#include "openzl/common/errors_internal.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/codecs/Zstd.hpp"
#include "openzl/openzl.hpp"
#include "openzl/zl_decompress.h"
#include "openzl/zl_reflection.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

const CodecDecodePlanningContext kZstdCodec{
    .transform          = { trt_standard, ZL_StandardTransformID_zstd },
    .frameFormatVersion = ZL_MAX_FORMAT_VERSION,
};

/// A planning input for @p stream with its first @p numPlanningBytes staged.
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

struct EncodedCoreFrame {
    std::string frame;
    std::vector<uint8_t> zstdStream;
};

/// Encodes @p input with core's zstd codec at @p formatVersion, checksums off,
/// and returns both the full OpenZL frame and the reflected zstd input stream.
EncodedCoreFrame encodeCoreZstdFrame(const Input& input, int formatVersion)
{
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, formatVersion);
    compressor.setParameter(
            CParam::CompressedChecksum,
            static_cast<int>(ZL_TernaryParam_disable));
    compressor.setParameter(
            CParam::ContentChecksum, static_cast<int>(ZL_TernaryParam_disable));
    const std::string frame = testkit::makeFrameWithGraph(
            compressor, graphs::Zstd{ 1 }(compressor), input, formatVersion);

    const std::unique_ptr<ZL_ReflectionCtx, void (*)(ZL_ReflectionCtx*)> rctx{
        ZL_ReflectionCtx_create(), ZL_ReflectionCtx_free
    };
    EXPECT_NE(rctx, nullptr);
    EXPECT_FALSE(ZL_isError(ZL_ReflectionCtx_setCompressedFrame(
            rctx.get(), frame.data(), frame.size())));
    std::vector<uint8_t> stream;
    for (size_t i = 0; i < ZL_ReflectionCtx_getNumCodecs_lastChunk(rctx.get());
         ++i) {
        const ZL_CodecInfo* const codec =
                ZL_ReflectionCtx_getCodec_lastChunk(rctx.get(), i);
        if (ZL_CodecInfo_isStandardCodec(codec)
            && ZL_CodecInfo_getCodecID(codec) == ZL_StandardTransformID_zstd) {
            const ZL_DataInfo* const data = ZL_CodecInfo_getOutput(codec, 0);
            const auto* const begin =
                    static_cast<const uint8_t*>(ZL_DataInfo_getDataPtr(data));
            stream.assign(begin, begin + ZL_DataInfo_getContentSize(data));
            break;
        }
    }
    EXPECT_FALSE(stream.empty());
    return { frame, stream };
}

/// Runs core's ZL_DCtx_decompress on @p frame with checksums disabled.
ZL_Report decompressWithCore(const std::string& frame, size_t dstCapacity)
{
    const std::unique_ptr<ZL_DCtx, void (*)(ZL_DCtx*)> dctx{ ZL_DCtx_create(),
                                                             ZL_DCtx_free };
    EXPECT_NE(dctx, nullptr);
    EXPECT_FALSE(ZL_isError(ZL_DCtx_setParameter(
            dctx.get(),
            ZL_DParam_checkCompressedChecksum,
            ZL_TernaryParam_disable)));
    EXPECT_FALSE(ZL_isError(ZL_DCtx_setParameter(
            dctx.get(),
            ZL_DParam_checkContentChecksum,
            ZL_TernaryParam_disable)));
    std::vector<uint8_t> dst(dstCapacity + 16);
    return ZL_DCtx_decompress(
            dctx.get(), dst.data(), dst.size(), frame.data(), frame.size());
}

TEST(PlanZstdOutputTest, PlansTheContentSizeFromTheStagedFrameHeader)
{
    // Protects basic output-size planning from the staged zstd frame header;
    // fails if shape or storage sizing disagrees with the decoded payload.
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

TEST(PlanZstdOutputTest, AcceptsPaddedAvailableStorageAboveNumElts)
{
    // Protects parity with zstdFrameInfoOf when availableStorage exceeds
    // numElts; fails if the planner demands staged bytes beyond numElts.
    const std::string values          = test::makeCompressibleBytes(16, 11);
    const std::vector<uint8_t> stream = test::encodeZstdStream(values);
    ASSERT_LT(stream.size(), zstdPlanningBytes());
    StreamPlanningInput input        = inputOf(stream, stream.size());
    input.availableStorage.dataBytes = stream.size() + 64;
    CodecDecodeOutputPlan output{};

    ZL_Report const result = plan(input, output);

    ASSERT_FALSE(ZL_isError(result)) << ZL_E_str(ZL_RES_error(result));
    EXPECT_EQ(output.shape.numElts, values.size());
}

TEST(PlanZstdOutputTest, NeedsThePlanningBytesOnTheHost)
{
    // Protects fallback when a zstd input is produced by an earlier codec and
    // has no staged prefix bytes; fails if the planner accepts or
    // misclassifies.
    const std::vector<uint8_t> stream =
            test::encodeZstdStream(test::makeCompressibleBytes(5000, 2));
    CodecDecodeOutputPlan output{};

    ZL_Report const result = plan(inputOf(stream, 0), output);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_temporaryLibraryLimitation);
}

TEST(PlanZstdOutputTest, RejectsAZeroElementWidthAsCoreDoes)
{
    // Protects zero element-width rejection; fails if element width 0 is
    // accepted or returns a different error code than core.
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
    // Protects truncated frame-header detection; fails if a short input is
    // accepted or reports an error code other than srcSize_tooSmall.
    std::vector<uint8_t> stream =
            test::encodeZstdStream(test::makeCompressibleBytes(5000, 4));
    stream.resize(3);
    CodecDecodeOutputPlan output{};

    ZL_Report const result = plan(inputOf(stream, zstdPlanningBytes()), output);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_srcSize_tooSmall);
}

TEST(PlanZstdOutputTest, RejectsEmptyAndNullInputWithoutPointerArithmeticUB)
{
    // Protects readZstdInputInfo against empty spans (matching core's varint
    // GENERIC error without NULL+0 UB) and non-empty null spans; fails if an
    // empty span returns the wrong code or a null non-empty span is read.
    const std::byte dummy{ 0 };
    ZstdInputInfo info{};
    EXPECT_EQ(
            ZL_errorCode(readZstdInputInfo(
                    poly::span<const std::byte>{},
                    ZL_MAX_FORMAT_VERSION,
                    info)),
            ZL_ErrorCode_GENERIC);
    EXPECT_EQ(
            ZL_errorCode(readZstdInputInfo(
                    poly::span<const std::byte>{ &dummy, size_t{ 0 } },
                    ZL_MAX_FORMAT_VERSION,
                    info)),
            ZL_ErrorCode_GENERIC);
    EXPECT_EQ(
            ZL_errorCode(readZstdInputInfo(
                    poly::span<const std::byte>{
                            static_cast<const std::byte*>(nullptr),
                            size_t{ 1 } },
                    ZL_MAX_FORMAT_VERSION,
                    info)),
            ZL_ErrorCode_parameter_invalid);
}

TEST(PlanZstdOutputTest, KeepsAnElementWidthOnlyIfSizeTHoldsIt)
{
    // Protects the size_t narrowing guard on element widths; fails if a
    // 64-bit build truncates the width or a 32-bit build accepts > SIZE_MAX.
    std::vector<uint8_t> input{
        // Varint for 1ULL << 32 (5 bytes): 0x80 0x80 0x80 0x80 0x10.
        0x80,
        0x80,
        0x80,
        0x80,
        0x10,
        // Regular zstd frame with magic and 1-byte content size 0.
        0x28,
        0xB5,
        0x2F,
        0xFD,
        0x20,
        0x00,
        0x01,
        0x00,
        0x00,
    };
    ZstdInputInfo info{};
    const ZL_Report res = readZstdInputInfo(
            poly::span<const std::byte>{
                    reinterpret_cast<const std::byte*>(input.data()),
                    input.size() },
            8,
            info);
    if (std::numeric_limits<size_t>::max() < (uint64_t{ 1 } << 32)) {
        EXPECT_EQ(ZL_errorCode(res), ZL_ErrorCode_corruption);
    } else {
        ASSERT_FALSE(ZL_isError(res));
        EXPECT_EQ(info.dstEltWidth, size_t{ 1 } << 32);
        EXPECT_EQ(info.dstSize, 0u);
        EXPECT_FALSE(info.magicless);
    }
}

TEST(PlanZstdOutputTest, RejectsFramesThatTheKernelReportsAsUnsupported)
{
    // Protects planning-time rejection of frames the GPU kernel does not
    // decode: all 16 skippable magic variants (0x184D2A50..0x184D2A5F, even
    // though libzstd reports the low nibble in dictID), unknown content size,
    // and window log above 31. Fails if any variant returns the wrong code.
    struct Case {
        const char* name;
        std::vector<uint8_t> stream;
        uint32_t formatVersion;
        ZL_ErrorCode expected;
    };
    const std::vector<Case> cases{
        { "skippable variant 0",
          { 1, 0x50, 0x2A, 0x4D, 0x18, 4, 0, 0, 0, 1, 2, 3, 4 },
          8,
          ZL_ErrorCode_temporaryLibraryLimitation },
        { "skippable variant 1 (nonzero low nibble)",
          { 1, 0x51, 0x2A, 0x4D, 0x18, 4, 0, 0, 0, 1, 2, 3, 4 },
          8,
          ZL_ErrorCode_temporaryLibraryLimitation },
        { "skippable variant 15",
          { 1, 0x5F, 0x2A, 0x4D, 0x18, 4, 0, 0, 0, 1, 2, 3, 4 },
          8,
          ZL_ErrorCode_temporaryLibraryLimitation },
        { "unknown content size",
          { 1, 0x00, 0x00, 0x01, 0x00, 0x00 },
          ZL_MAX_FORMAT_VERSION,
          ZL_ErrorCode_corruption },
        { "window log above 31",
          { 1, 0x40, 22 << 3, 0x00, 0x00, 0x01, 0x00, 0x00 },
          ZL_MAX_FORMAT_VERSION,
          ZL_ErrorCode_corruption },
    };

    for (const Case& c : cases) {
        const CodecDecodePlanningContext codec{
            .transform          = { trt_standard, ZL_StandardTransformID_zstd },
            .frameFormatVersion = c.formatVersion,
        };
        const StreamPlanningInput input =
                inputOf(c.stream, zstdPlanningBytes());
        CodecDecodeOutputPlan output{};

        ZL_Report const result = planZstdOutputs(
                codec,
                poly::span<const StreamPlanningInput>{ &input, 1 },
                poly::span<CodecDecodeOutputPlan>{ &output, 1 },
                nullptr);

        EXPECT_EQ(ZL_errorCode(result), c.expected) << c.name;
    }
}

TEST(PlanZstdOutputTest, MatchesCoreDecoderOnValidAndMalformedInputs)
{
    // Differential check against core's DI_zstd across format versions (magic
    // vs magicless), element widths, and malformed stored streams. Fails if
    // GPU input parsing drifts from core's decoded size, width, or error codes.
    const std::string serial = test::makeCompressibleBytes(4096, 7);
    for (const int version : { 8, ZL_MAX_FORMAT_VERSION }) {
        const EncodedCoreFrame enc = encodeCoreZstdFrame(
                Input::refSerial(serial.data(), serial.size()), version);
        ZstdInputInfo info{};
        const ZL_Report infoRep = readZstdInputInfo(
                poly::span<const std::byte>{
                        reinterpret_cast<const std::byte*>(
                                enc.zstdStream.data()),
                        std::min(enc.zstdStream.size(), kZstdInputPrefixMax) },
                static_cast<uint32_t>(version),
                info);
        ASSERT_FALSE(ZL_isError(infoRep)) << "format version " << version;
        EXPECT_EQ(info.dstEltWidth, 1u);
        EXPECT_EQ(info.dstSize, serial.size());
        EXPECT_EQ(info.magicless, version >= 9);

        const ZL_Report coreValid =
                decompressWithCore(enc.frame, serial.size());
        ASSERT_FALSE(ZL_isError(coreValid)) << "format version " << version;
        EXPECT_EQ(ZL_validResult(coreValid), serial.size());

        // Locate the stored zstd stream inside the frame so same-size header
        // mutations exercise core's real DI_zstd path directly.
        const std::string needle(
                reinterpret_cast<const char*>(enc.zstdStream.data()),
                enc.zstdStream.size());
        const size_t pos = enc.frame.find(needle);
        ASSERT_NE(pos, std::string::npos);

        struct Mutation {
            const char* name;
            std::vector<uint8_t> prefix;
        };
        const std::vector<Mutation> mutations = version >= 9
                ? std::vector<Mutation>{
                          { "zero elt width", { 0 } },
                          { "reserved fhd bit", { 1, 0x08 } },
                          { "unknown content size", { 1, 0x00, 0x00 } },
                          { "window log > 31", { 1, 0x40, 22 << 3, 0, 0 } },
                          { "non-multiple width",
                            { 3, 0x20, 0x05, 0x01, 0x00, 0x00 } },
                          { "dictionary id",
                            { 1, 0x21, 0x07, 0x00, 0x01, 0x00, 0x00 } },
                  }
                : std::vector<Mutation>{
                          { "zero elt width", { 0 } },
                          { "bad magic", { 1, 0x00, 0x00, 0x00, 0x00 } },
                          { "unknown content size",
                            { 1, 0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x00 } },
                          { "non-multiple width",
                            { 3, 0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x05 } },
                          { "dictionary id",
                            { 1, 0x28, 0xB5, 0x2F, 0xFD, 0x21, 0x07, 0x00 } },
                  };

        for (const Mutation& m : mutations) {
            std::vector<uint8_t> mutatedStream = enc.zstdStream;
            ASSERT_LE(m.prefix.size(), mutatedStream.size());
            std::copy(m.prefix.begin(), m.prefix.end(), mutatedStream.begin());
            std::string mutatedFrame = enc.frame;
            std::memcpy(
                    mutatedFrame.data() + pos,
                    mutatedStream.data(),
                    mutatedStream.size());

            const ZL_Report coreRep =
                    decompressWithCore(mutatedFrame, serial.size());
            ASSERT_TRUE(ZL_isError(coreRep)) << m.name << " v=" << version;

            const CodecDecodePlanningContext codec{
                .transform = { trt_standard, ZL_StandardTransformID_zstd },
                .frameFormatVersion = static_cast<uint32_t>(version),
            };
            const StreamPlanningInput planIn =
                    inputOf(mutatedStream, zstdPlanningBytes());
            CodecDecodeOutputPlan planOut{};
            const ZL_Report gpuRep = planZstdOutputs(
                    codec,
                    poly::span<const StreamPlanningInput>{ &planIn, 1 },
                    poly::span<CodecDecodeOutputPlan>{ &planOut, 1 },
                    nullptr);
            EXPECT_EQ(ZL_errorCode(gpuRep), ZL_errorCode(coreRep))
                    << m.name << " v=" << version;
        }
    }

    // Element width > 1 dividing content size: readZstdInputInfo reports the
    // width and byte size, while planZstdOutputs rejects non-serial widths.
    std::vector<uint8_t> width4Stream = test::encodeZstdStream(serial);
    ASSERT_FALSE(width4Stream.empty());
    width4Stream.front() = 4;
    ZstdInputInfo width4Info{};
    ASSERT_FALSE(ZL_isError(readZstdInputInfo(
            poly::span<const std::byte>{
                    reinterpret_cast<const std::byte*>(width4Stream.data()),
                    std::min(width4Stream.size(), kZstdInputPrefixMax) },
            ZL_MAX_FORMAT_VERSION,
            width4Info)));
    EXPECT_EQ(width4Info.dstEltWidth, 4u);
    EXPECT_EQ(width4Info.dstSize, serial.size());
    CodecDecodeOutputPlan width4PlanOut{};
    EXPECT_EQ(
            ZL_errorCode(plan(
                    inputOf(width4Stream, zstdPlanningBytes()), width4PlanOut)),
            ZL_ErrorCode_corruption);
}

} // namespace
} // namespace openzl::gpu
