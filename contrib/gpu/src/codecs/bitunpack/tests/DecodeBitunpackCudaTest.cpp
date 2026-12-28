// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/bitunpack/bitunpack.hpp"
#include "contrib/gpu/src/codecs/bitunpack/decode_bitunpack_cuda.hpp"
#include "contrib/gpu/src/codecs/bitunpack/decode_bitunpack_kernel.cuh"
#include "contrib/gpu/src/codecs/bitunpack/tests/bitunpack_test_frames.h"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/common/tests/unread_frame_statuses.h"
#include "contrib/gpu/src/decompress/gpu_decompress_cuda.h"
#include "contrib/gpu/src/decompress/tests/decompress_on_gpu.h"
#include "contrib/gpu/src/device/cuda_backend.hpp"
#include "contrib/gpu/testkit/cuda_test_device.h"
#include "contrib/gpu/testkit/frame_factory.h"
#include "contrib/gpu/testkit/frame_verifier.h"
#include "contrib/gpu/testkit/launch_runs.h"
#include "openzl/codecs/bitpack/common_bitpack_kernel.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/codecs/Bitunpack.hpp"
#include "openzl/cpp/codecs/FloatDeconstruct.hpp"
#include "openzl/cpp/codecs/Lz.hpp"
#include "openzl/openzl.hpp"
#include "openzl/zl_decompress.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

constexpr std::byte kSentinel{ 0xA5 };

struct DeviceBitunpackRun {
    DeviceBitunpackRun(
            std::vector<std::byte> numericBytes,
            size_t numElts,
            size_t eltWidth,
            std::vector<std::byte> header,
            size_t dstSizeIn,
            size_t inputOffset,
            size_t outputOffsetIn)
            : codecHeader(std::move(header)),
              dstSize(dstSizeIn),
              outputOffset(outputOffsetIn)
    {
        if (!numericBytes.empty()) {
            src_d = deviceAlloc<std::byte>(numericBytes.size() + inputOffset);
            ZL_CUDA_CHECK(cudaMemcpy(
                    src_d.get() + inputOffset,
                    numericBytes.data(),
                    numericBytes.size(),
                    cudaMemcpyHostToDevice));
        }
        if (dstSize > 0) {
            dst_d = deviceAlloc<std::byte>(dstSize + outputOffset);
            ZL_CUDA_CHECK(cudaMemset(
                    dst_d.get(),
                    std::to_integer<int>(kSentinel),
                    dstSize + outputOffset));
        }
        inputInfo[0] = {
            .shape            = { ZL_Type_numeric, numElts, eltWidth },
            .availableStorage = { numericBytes.size(), 0 },
        };
        outputInfo[0] = {
            .shape       = { ZL_Type_serial, dstSize, 1 },
            .storageSize = { dstSize, 0 },
        };
        inputs[0]  = { .data_d = numericBytes.empty()
                               ? nullptr
                               : src_d.get() + inputOffset };
        outputs[0] = { .data_d = dstSize == 0 ? nullptr
                                              : dst_d.get() + outputOffset };
        run        = {
                   .info    = { .transform          = { trt_standard,
                                                        ZL_StandardTransformID_bitunpack },
                                .frameFormatVersion = ZL_MAX_FORMAT_VERSION,
                                .codecHeader_h      = codecHeader,
                                .inputs             = inputInfo,
                                .outputs            = outputInfo },
                   .inputs  = inputs,
                   .outputs = outputs,
        };
    }

    DeviceBitunpackRun(const DeviceBitunpackRun&)            = delete;
    DeviceBitunpackRun& operator=(const DeviceBitunpackRun&) = delete;

    std::string download() const
    {
        std::string out(dstSize, '\0');
        if (dstSize > 0) {
            ZL_CUDA_CHECK(cudaMemcpy(
                    out.data(),
                    dst_d.get() + outputOffset,
                    dstSize,
                    cudaMemcpyDeviceToHost));
        }
        return out;
    }

    std::vector<std::byte> codecHeader;
    size_t dstSize;
    size_t outputOffset;
    DevicePtr<std::byte> src_d;
    DevicePtr<std::byte> dst_d;
    std::array<InputStreamInfo, 1> inputInfo{};
    std::array<OutputStreamInfo, 1> outputInfo{};
    std::array<BoundInputStream, 1> inputs{};
    std::array<BoundOutputStream, 1> outputs{};
    BoundCodecRun run{};
};

DevicePtr<uint64_t> clearedFailureWord()
{
    DevicePtr<uint64_t> failure_d = deviceAlloc<uint64_t>(1);
    ZL_CUDA_CHECK(cudaMemset(failure_d.get(), 0, sizeof(uint64_t)));
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    return failure_d;
}

uint64_t failureWordOf(const DevicePtr<uint64_t>& failure_d)
{
    uint64_t failure = 0;
    ZL_CUDA_CHECK(cudaMemcpy(
            &failure,
            failure_d.get(),
            sizeof(failure),
            cudaMemcpyDeviceToHost));
    return failure;
}

const DecodeKernel& bitunpackKernel()
{
    const auto kernels = bitunpackCudaKernels();
    for (const DecodeKernel& kernel : kernels) {
        if (std::string(kernel.name) == "bitunpack.cuda") {
            return kernel;
        }
    }
    throw std::runtime_error("missing bitunpack.cuda kernel");
}

ZL_Report decodeBatch(
        const DecodeKernel& kernel,
        poly::span<const BoundCodecRun> runs)
{
    const std::unique_ptr<Device> device = testkit::makeCurrentCudaTestDevice();
    const DevicePtr<uint64_t> failure_d  = clearedFailureWord();
    const ZL_Report result               = testkit::launchRuns(
            device->unboundStream(),
            kernel,
            runs,
            testkit::withUnreadFrameStatuses(failure_d.get()));
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    EXPECT_EQ(failureWordOf(failure_d), 0u);
    return result;
}

std::string deviceBytes(const void* src_d, size_t size)
{
    std::string bytes(size, '\0');
    if (size > 0) {
        ZL_CUDA_CHECK(
                cudaMemcpy(bytes.data(), src_d, size, cudaMemcpyDeviceToHost));
    }
    return bytes;
}

TEST(DecodeBitunpackCudaTest, MatchesCpuAcrossAllWidthsBitWidthsAndTailHeaders)
{
    // Exercises all four numeric element widths (1, 2, 4, 8), bit widths across
    // byte-aligned, odd, power-of-two, and boundary cases (1..64), both 1-byte
    // and 2-byte headers, and multi-CTA/multi-warp runs. Fails if bit ordering,
    // masking, warp subslicing, or tail-bit ORing diverges from core.
    const DecodeKernel& kernel = bitunpackKernel();
    struct Case {
        size_t nbElts;
        int nbBits;
        bool nonZeroTailBits;
    };
    const std::vector<Case> cases{
        { 1, 1, true },      { 1, 1, false },      { 7, 1, true },
        { 64, 2, false },    { 13, 3, true },      { 20001, 5, true },
        { 19999, 7, false }, { 50000, 8, false },  { 1, 9, true },
        { 25001, 13, true }, { 25001, 13, false }, { 16385, 16, false },
        { 12001, 17, true }, { 12000, 24, false }, { 10003, 27, true },
        { 9000, 32, false }, { 1, 33, true },      { 5001, 33, true },
        { 4000, 48, false }, { 1, 63, true },      { 4003, 63, true },
        { 4003, 63, false }, { 4097, 64, false },
    };

    std::vector<std::string> expected;
    std::vector<std::unique_ptr<DeviceBitunpackRun>> devices;
    std::vector<BoundCodecRun> runs;
    expected.reserve(cases.size());
    devices.reserve(cases.size());
    runs.reserve(cases.size());

    for (size_t i = 0; i < cases.size(); ++i) {
        const Case& c           = cases[i];
        const std::string input = test::makeBitunpackInputBytes(
                c.nbElts,
                c.nbBits,
                static_cast<unsigned>(100 + i),
                c.nonZeroTailBits);
        const std::string frame = test::mintBitunpackFrame(input, c.nbBits);
        ASSERT_TRUE(
                testkit::decompressedEquals(
                        frame, Input::refSerial(input.data(), input.size())));
        test::BitunpackEncodedRun encoded = test::extractBitunpackRun(frame);
        expected.push_back(input);
        devices.push_back(
                std::make_unique<DeviceBitunpackRun>(
                        std::move(encoded.numericBytes),
                        encoded.numElts,
                        encoded.eltWidth,
                        std::move(encoded.codecHeader),
                        input.size(),
                        0,
                        0));
        ASSERT_TRUE(kernel.accepts(devices.back()->run.info))
                << "case " << i << " nbBits=" << c.nbBits;
        runs.push_back(devices.back()->run);
    }

    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, runs)));

    for (size_t i = 0; i < cases.size(); ++i) {
        EXPECT_EQ(devices[i]->download(), expected[i])
                << "case " << i << " nbElts=" << cases[i].nbElts
                << " nbBits=" << cases[i].nbBits;
    }
}

TEST(DecodeBitunpackCudaTest, HandlesArbitraryInputAndOutputByteAlignments)
{
    // Both stored numeric inputs and serial outputs can begin at any byte
    // offset (including odd addresses). Fails if any width or bit-width faults
    // on misaligned addresses or computes the wrong bytes at non-zero offsets.
    const DecodeKernel& kernel = bitunpackKernel();
    struct Case {
        size_t nbElts;
        int nbBits;
        size_t srcOffset;
        size_t dstOffset;
    };
    const std::vector<Case> cases{
        { 1003, 5, 1, 3 },  { 1003, 8, 3, 1 },  { 2005, 13, 1, 5 },
        { 2005, 16, 3, 7 }, { 4007, 27, 1, 2 }, { 4007, 32, 5, 3 },
        { 3001, 48, 7, 1 }, { 3001, 63, 3, 5 }, { 3001, 64, 1, 7 },
    };

    std::vector<std::string> expected;
    std::vector<std::unique_ptr<DeviceBitunpackRun>> devices;
    std::vector<BoundCodecRun> runs;

    for (size_t i = 0; i < cases.size(); ++i) {
        const Case& c           = cases[i];
        const std::string input = test::makeBitunpackInputBytes(
                c.nbElts, c.nbBits, static_cast<unsigned>(200 + i), true);
        const std::string frame = test::mintBitunpackFrame(input, c.nbBits);
        test::BitunpackEncodedRun encoded = test::extractBitunpackRun(frame);
        expected.push_back(input);
        devices.push_back(
                std::make_unique<DeviceBitunpackRun>(
                        std::move(encoded.numericBytes),
                        encoded.numElts,
                        encoded.eltWidth,
                        std::move(encoded.codecHeader),
                        input.size(),
                        c.srcOffset,
                        c.dstOffset));
        runs.push_back(devices.back()->run);
    }

    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, runs)));

    for (size_t i = 0; i < cases.size(); ++i) {
        EXPECT_EQ(devices[i]->download(), expected[i]) << "case " << i;
    }
}

TEST(DecodeBitunpackCudaTest, HandlesNonCanonicalWidthsEmptyAndZeroBitRuns)
{
    // DI_bitunpack accepts any (eltWidth, nbBits) with nbBits <= 8*eltWidth,
    // plus nbElts == 0 and nbBits == 0. Fails if the kernel assumes
    // eltWidth == getEltWidth(nbBits) or mishandles zero-byte runs in a batch.
    const DecodeKernel& kernel = bitunpackKernel();
    struct NonCanonicalCase {
        size_t nbElts;
        size_t eltWidth;
        uint8_t nbBits;
        uint8_t remBits;
        size_t srcOffset;
    };
    const std::vector<NonCanonicalCase> cases{
        { 13, 2, 3, 1, 1 },  { 29, 4, 5, 3, 3 }, { 17, 4, 8, 0, 2 },
        { 11, 8, 13, 1, 5 }, { 9, 8, 24, 0, 1 },
    };

    std::vector<std::string> expected;
    std::vector<std::unique_ptr<DeviceBitunpackRun>> devices;
    std::vector<BoundCodecRun> runs;
    std::mt19937 rng(313);

    // Zero-element run and nbBits == 0 run mixed with non-empty runs.
    {
        devices.push_back(
                std::make_unique<DeviceBitunpackRun>(
                        std::vector<std::byte>{},
                        0,
                        4,
                        std::vector<std::byte>{ std::byte{ 17 } },
                        0,
                        0,
                        0));
        expected.emplace_back();
        runs.push_back(devices.back()->run);
    }
    {
        std::vector<std::byte> nonEmptyIn(16, std::byte{ 0x7F });
        devices.push_back(
                std::make_unique<DeviceBitunpackRun>(
                        std::move(nonEmptyIn),
                        4,
                        4,
                        std::vector<std::byte>{ std::byte{ 0 } },
                        0,
                        0,
                        0));
        expected.emplace_back();
        runs.push_back(devices.back()->run);
    }

    for (const NonCanonicalCase& c : cases) {
        std::vector<std::byte> srcBytes(c.nbElts * c.eltWidth, std::byte{ 0 });
        const uint64_t valMask = (uint64_t{ 1 } << c.nbBits) - 1u;
        for (size_t i = 0; i < c.nbElts; ++i) {
            const uint64_t v =
                    ((static_cast<uint64_t>(rng()) << 32) | rng()) & valMask;
            std::memcpy(srcBytes.data() + i * c.eltWidth, &v, c.eltWidth);
        }
        const size_t dstSize = ZS_bitpackEncodeBound(c.nbElts, c.nbBits);
        std::string cpuOut(dstSize, '\0');
        ASSERT_EQ(
                ZS_bitpackEncode(
                        cpuOut.data(),
                        cpuOut.size(),
                        srcBytes.data(),
                        c.nbElts,
                        c.eltWidth,
                        c.nbBits),
                dstSize);
        const size_t remNbBits = dstSize * 8u - c.nbElts * c.nbBits;
        std::vector<std::byte> header{ std::byte{ c.nbBits } };
        if (remNbBits > 0 && c.remBits != 0) {
            header.push_back(std::byte{ c.remBits });
            cpuOut.back() = static_cast<char>(
                    static_cast<uint8_t>(cpuOut.back())
                    | static_cast<uint8_t>(
                            static_cast<unsigned>(c.remBits)
                            << (8u - remNbBits)));
        }
        expected.push_back(std::move(cpuOut));
        devices.push_back(
                std::make_unique<DeviceBitunpackRun>(
                        std::move(srcBytes),
                        c.nbElts,
                        c.eltWidth,
                        std::move(header),
                        dstSize,
                        c.srcOffset,
                        1));
        runs.push_back(devices.back()->run);
    }

    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, runs)));

    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(devices[i]->download(), expected[i]) << "run " << i;
    }
}

TEST(DecodeBitunpackCudaTest,
     EndToEndDecodesSingleMultiChunkHostAndDeviceFramesOnGpu)
{
    // Proves real end-to-end GPU dispatch (not CPU fallback) through
    // ZL_CUDA_decompress for single-chunk and multi-chunk bitunpack frames
    // with odd chunk byte offsets, from both device-resident and host-only
    // inputs. Fails if any frame falls back to CPU or disagrees with CPU.
    const std::string singleInput =
            test::makeBitunpackInputBytes(10001, 13, 41, true);
    const std::string singleFrame = test::mintBitunpackFrame(singleInput, 13);

    // Four chunks; frame chunk 0 (chunk2, 32769 B) is odd-sized so frame
    // chunk 1 starts at an odd destination offset, and each chunk uses a
    // different bit width.
    const std::string chunk0 =
            test::makeBitunpackInputBytes(20001, 13, 42, true); // 32502 B
    const std::string chunk1 =
            test::makeBitunpackInputBytes(10001, 27, 43, true); // 33754 B
    const std::string chunk2 =
            test::makeBitunpackInputBytes(32769, 8, 44, false); // 32769 B (odd)
    const std::string chunk3 =
            test::makeBitunpackInputBytes(5001, 63, 45, true); // 39383 B
    const std::string multiInput = chunk2 + chunk0 + chunk1 + chunk3;
    const std::string multiFrame = test::mintBitunpackMultiChunkFrame(
            multiInput,
            { chunk2.size(), chunk0.size(), chunk1.size(), chunk3.size() },
            { 8, 13, 27, 63 });

    const std::vector<std::vector<uint32_t>> codecsPerChunk =
            testkit::standardCodecsPerChunk(multiFrame);
    ASSERT_EQ(codecsPerChunk.size(), 4u);
    for (const auto& codecs : codecsPerChunk) {
        EXPECT_NE(
                std::find(
                        codecs.begin(),
                        codecs.end(),
                        ZL_StandardTransformID_bitunpack),
                codecs.end());
    }

    const std::vector<std::pair<std::string, std::string>> pairs{
        { singleFrame, singleInput },
        { multiFrame, multiInput },
    };

    for (size_t i = 0; i < pairs.size(); ++i) {
        const auto& [frame, want] = pairs[i];
        std::string cpuOut(want.size(), '\0');
        const ZL_Report cpuRes = ZL_decompress(
                cpuOut.data(), cpuOut.size(), frame.data(), frame.size());
        ASSERT_FALSE(ZL_isError(cpuRes)) << "case " << i;
        ASSERT_EQ(cpuOut, want) << "case " << i;

        ZL_ErrorCode deviceCode = ZL_ErrorCode_no_error;
        ZL_ErrorCode hostCode   = ZL_ErrorCode_no_error;
        const std::string fromDevice =
                testkit::decompressOnGpu(frame, want.size(), deviceCode);
        const std::string fromHost =
                testkit::decompressHostFrameOnGpu(frame, want.size(), hostCode);

        ASSERT_EQ(deviceCode, ZL_ErrorCode_no_error)
                << "case " << i << ": " << ZL_ErrorCode_toString(deviceCode);
        ASSERT_EQ(hostCode, ZL_ErrorCode_no_error)
                << "case " << i << ": " << ZL_ErrorCode_toString(hostCode);
        EXPECT_EQ(fromDevice, want) << "case " << i;
        EXPECT_EQ(fromHost, want) << "case " << i;
    }
}

TEST(DecodeBitunpackCudaTest,
     EndToEndDecodesTwoWavePipelineReadingGpuWorkspaceStream)
{
    // Encodes Serial -> Bitunpack{13} (16-bit numeric) -> BFloat16Deconstruct
    // -> {Store, Store}. On decode, Wave 0 runs float_deconstruct.bf16.cuda
    // into workspace and Wave 1 runs bitunpack.cuda from that workspace stream.
    // Fails if wave ordering, workspace binding, or multi-codec dispatch
    // breaks.
    const std::string input =
            test::makeBitunpackInputBytes(20003, 13, 55, true);
    Compressor compressor;
    const GraphID bf16 = compressor.buildStaticGraph(
            nodes::BFloat16Deconstruct::node,
            { graphs::Store{}(), graphs::Store{}() });
    const GraphID graph = nodes::Bitunpack{ 13 }(compressor, bf16);
    compressor.selectStartingGraph(graph);

    CCtx cctx;
    cctx.refCompressor(compressor);
    cctx.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    cctx.setParameter(CParam::StoreOnExpansion, ZL_TernaryParam_disable);
    cctx.setParameter(CParam::MinStreamSize, -1);
    const Input in = Input::refSerial(input.data(), input.size());
    std::string frame(8u * input.size() + 65536u, '\0');
    frame.resize(cctx.compress(frame, poly::span<const Input>{ &in, 1 }));

    ASSERT_TRUE(
            testkit::frameHasExactlyCodecs(
                    frame,
                    { ZL_StandardTransformID_bitunpack,
                      ZL_StandardTransformID_float_deconstruct,
                      ZL_StandardTransformID_convert_struct_to_serial }));

    ZL_ErrorCode code = ZL_ErrorCode_no_error;
    const std::string decoded =
            testkit::decompressOnGpu(frame, input.size(), code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_EQ(decoded, input);
}

TEST(DecodeBitunpackCudaTest,
     EndToEndDecodesMergedMultiTaskBatchOverSixtyFourFrames)
{
    // 100 one-chunk bitunpack frames span two planning tasks (>64 chunks) and
    // merge into one GPU launch across all widths. Fails if task merging
    // swaps frame outputs or drops slices.
    std::vector<std::string> frames;
    std::vector<std::string> expected;
    std::vector<size_t> capacities;
    const std::array<int, 8> bitWidths{ 1, 5, 8, 13, 16, 27, 33, 63 };
    for (size_t f = 0; f < 100; ++f) {
        const int nbBits      = bitWidths[f % bitWidths.size()];
        const size_t nbElts   = 257 + f * 37;
        const bool nonZero    = (f % 2 == 0);
        const std::string raw = test::makeBitunpackInputBytes(
                nbElts, nbBits, static_cast<unsigned>(500 + f), nonZero);
        frames.push_back(test::mintBitunpackFrame(raw, nbBits));
        expected.push_back(raw);
        capacities.push_back(raw.size());
    }

    ZL_ErrorCode code = ZL_ErrorCode_no_error;
    const std::vector<std::string> decoded =
            testkit::decompressFramesOnGpu(frames, capacities, code);

    ASSERT_EQ(code, ZL_ErrorCode_no_error) << ZL_ErrorCode_toString(code);
    EXPECT_EQ(decoded, expected);
}

TEST(DecodeBitunpackCudaTest,
     EndToEndMixedBatchSeparatesGpuSuccessFallbackAndBrokenBitunpackFrames)
{
    // Verifies mixed-batch routing: valid bitunpack frames decode on GPU
    // (cpuFallback_h == 0, frameStatuses_d == 0), an unsupported codec
    // (Float32Deconstruct) routes to CPU fallback (temporaryLibraryLimitation),
    // and malformed/corrupted bitunpack frames report BROKEN with CPU-matching
    // error codes (cpuFallback_h == 0, failure_d set to lowest broken frame).
    const std::string goodA = test::makeBitunpackInputBytes(5003, 13, 61, true);
    const std::string frameGoodA = test::mintBitunpackFrame(goodA, 13);

    const std::string goodB = test::makeBitunpackInputBytes(3001, 27, 62, true);
    const std::string frameGoodB = test::mintBitunpackFrame(goodB, 27);

    // Unsupported GPU graph: LZ77 over repeatable serial bytes (always falls
    // back to CPU regardless of numeric codec coverage).
    std::string lzBytes(8192, '\0');
    for (size_t i = 0; i < lzBytes.size(); ++i) {
        lzBytes[i] = static_cast<char>((i % 37u) + ((i / 256u) % 7u));
    }
    Compressor compressor;
    const std::string frameUnsupported = testkit::makeFrameWithGraph(
            compressor,
            graphs::Lz{}(compressor),
            Input::refSerial(lzBytes.data(), lzBytes.size()));
    ASSERT_TRUE(
            testkit::decompressedEquals(
                    frameUnsupported,
                    Input::refSerial(lzBytes.data(), lzBytes.size())));

    // Broken bitunpack frame 1: corrupted bit width > 8*eltWidth (no checksums
    // so planning catches corruption rather than compressedChecksumWrong).
    // 201 * 13 = 2613 bits -> remNbBits = 3 -> 2-byte codec header.
    const std::string badRaw = test::makeBitunpackInputBytes(201, 13, 63, true);
    std::string frameBadNbBits = test::mintBitunpackFrame(
            badRaw,
            13,
            ZL_MAX_FORMAT_VERSION,
            ZL_TernaryParam_disable,
            ZL_TernaryParam_disable);
    // Find the 2-byte transform header [13, remBits] and replace nbBits with 17
    // (> 8 * 2). Verify CPU rejects the mutated frame with corruption.
    const test::BitunpackEncodedRun badInfo =
            test::extractBitunpackRun(frameBadNbBits);
    ASSERT_EQ(badInfo.codecHeader.size(), 2u);
    bool mutatedHeader = false;
    for (size_t pos = 0; pos + 1 < frameBadNbBits.size(); ++pos) {
        if (static_cast<std::byte>(frameBadNbBits[pos])
                    == badInfo.codecHeader[0]
            && static_cast<std::byte>(frameBadNbBits[pos + 1])
                    == badInfo.codecHeader[1]) {
            std::string candidate = frameBadNbBits;
            candidate[pos]        = static_cast<char>(17);
            std::string cpuCheck(badRaw.size(), '\0');
            const ZL_Report r = ZL_decompress(
                    cpuCheck.data(),
                    cpuCheck.size(),
                    candidate.data(),
                    candidate.size());
            if (ZL_errorCode(r) == ZL_ErrorCode_corruption) {
                frameBadNbBits = std::move(candidate);
                mutatedHeader  = true;
                break;
            }
        }
    }
    ASSERT_TRUE(mutatedHeader);

    // Broken bitunpack frame 2: payload byte flipped with compressed checksum.
    std::string frameBadChecksum = frameGoodA;
    frameBadChecksum[frameBadChecksum.size() - 10] ^= 0x01;
    {
        std::string cpuCheck(goodA.size(), '\0');
        const ZL_Report r = ZL_decompress(
                cpuCheck.data(),
                cpuCheck.size(),
                frameBadChecksum.data(),
                frameBadChecksum.size());
        ASSERT_EQ(ZL_errorCode(r), ZL_ErrorCode_compressedChecksumWrong);
    }

    struct BatchCase {
        std::string frame;
        size_t capacity;
        uint32_t expectedStatus;
        uint32_t expectedCpuFallback;
        std::string expectedBytes;
    };
    const std::vector<BatchCase> cases{
        { frameGoodA, goodA.size(), 0, 0, goodA },
        { frameUnsupported,
          lzBytes.size(),
          ZL_ErrorCode_temporaryLibraryLimitation,
          ZL_ErrorCode_temporaryLibraryLimitation,
          {} },
        { frameBadNbBits, badRaw.size(), ZL_ErrorCode_corruption, 0, {} },
        { frameGoodB, goodB.size(), 0, 0, goodB },
        { frameBadChecksum,
          goodA.size(),
          ZL_ErrorCode_compressedChecksumWrong,
          0,
          {} },
    };

    const CudaStream stream;
    std::vector<ZL_GPU_Frame> sources;
    std::vector<size_t> capacities;
    std::vector<DevicePtr<std::byte>> dsts;
    // Host array of device output buffer pointers for ZL_CUDA_decompress.
    std::vector<void*> dstPtrs;
    for (const BatchCase& c : cases) {
        sources.push_back(
                { .src_d   = nullptr,
                  .src_h   = c.frame.data(),
                  .srcSize = c.frame.size() });
        capacities.push_back(c.capacity);
        dsts.push_back(deviceAlloc<std::byte>(c.capacity));
        ZL_CUDA_CHECK(cudaMemsetAsync(
                dsts.back().get(), 0x5a, c.capacity, stream.get()));
        dstPtrs.push_back(dsts.back().get());
    }
    std::vector<size_t> dstSizes(cases.size(), 99);
    std::vector<uint32_t> statuses_h(cases.size(), 0);
    std::vector<uint32_t> cpuFallback_h(cases.size(), 99);
    const DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(cases.size());
    const DevicePtr<uint64_t> failure_d  = deviceAlloc<uint64_t>(1);
    ZL_CUDA_CHECK(cudaMemsetAsync(
            statuses_d.get(),
            0xff,
            cases.size() * sizeof(uint32_t),
            stream.get()));
    ZL_CUDA_CHECK(cudaMemsetAsync(
            failure_d.get(), 0, sizeof(uint64_t), stream.get()));
    ZL_GPU_DecodeStatus status{ .failure_d       = failure_d.get(),
                                .frameStatuses_d = statuses_d.get(),
                                .cpuFallback_h   = cpuFallback_h.data() };

    const ZL_Report result = ZL_CUDA_decompress(
            dstPtrs.data(),
            capacities.data(),
            dstSizes.data(),
            sources.data(),
            sources.size(),
            &status,
            stream.get());
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    // Frames 0 and 3 planned on GPU, plus frame 4 planned and failed at
    // compressed checksum on GPU -> 3 planned frames total.
    EXPECT_EQ(ZL_validResult(result), 3u);

    ZL_CUDA_CHECK(cudaMemcpy(
            statuses_h.data(),
            statuses_d.get(),
            cases.size() * sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
    const uint64_t word = failureWordOf(failure_d);
    EXPECT_EQ(ZL_GPU_failureFrameIndex(word), 2u);
    EXPECT_EQ(ZL_GPU_failureCode(word), ZL_ErrorCode_corruption);

    for (size_t f = 0; f < cases.size(); ++f) {
        const BatchCase& c = cases[f];
        EXPECT_EQ(statuses_h[f], c.expectedStatus) << "frame " << f;
        EXPECT_EQ(cpuFallback_h[f], c.expectedCpuFallback) << "frame " << f;
        if (c.expectedStatus == 0) {
            EXPECT_EQ(dstSizes[f], c.expectedBytes.size()) << "frame " << f;
            EXPECT_EQ(deviceBytes(dstPtrs[f], c.capacity), c.expectedBytes)
                    << "frame " << f;
        }
    }
}

TEST(DecodeBitunpackCudaTest, IgnoresCallerPendingCudaError)
{
    // Protects cudaLaunchKernelEx usage so bitunpack neither fails on nor
    // clears a CUDA error that the caller left pending before launch.
    const DecodeKernel& kernel = bitunpackKernel();
    const std::string input = test::makeBitunpackInputBytes(1000, 13, 71, true);
    const std::string frame = test::mintBitunpackFrame(input, 13);
    test::BitunpackEncodedRun encoded = test::extractBitunpackRun(frame);
    DeviceBitunpackRun dev{ std::move(encoded.numericBytes),
                            encoded.numElts,
                            encoded.eltWidth,
                            std::move(encoded.codecHeader),
                            input.size(),
                            0,
                            0 };
    const std::unique_ptr<Device> device = testkit::makeCurrentCudaTestDevice();
    const DevicePtr<uint64_t> failure_d  = clearedFailureWord();
    ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);

    const ZL_Report result = testkit::launchRuns(
            device->unboundStream(),
            kernel,
            poly::span<const BoundCodecRun>{ &dev.run, 1 },
            testkit::withUnreadFrameStatuses(failure_d.get()));

    EXPECT_FALSE(ZL_isError(result));
    EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidDevice);
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    EXPECT_EQ(dev.download(), input);
    EXPECT_EQ(failureWordOf(failure_d), 0u);
}

TEST(DecodeBitunpackCudaTest,
     MasksDirtyUpperBitsAcrossSpecializedWidthsAndDispatchModes)
{
    // Exercises every specialized width/bit-width kernel (w=1 b=1..8, w=2,
    // w=4, w=8, full-width, aligned and odd byte-truncation, and odd
    // alignments) across inline (<= 64 runs), warpPerSlice, mediumCta128,
    // pre-sliced multi-slice (> 64 runs), and skewed multi-shard outlier
    // dispatch modes. Inputs carry dirty bits above nbBits to verify
    // deterministic GPU masking against clean-value CPU encoding (valid
    // EI_bitunpack frames never emit bits above nbBits). Fails if any
    // specialized packer leaks high bits, misaligns a vectorized load, skips
    // expected mode selection, or drops a descriptor.
    const DecodeKernel& kernel = bitunpackKernel();
    struct Spec {
        size_t nbElts;
        size_t eltWidth;
        uint8_t nbBits;
        size_t srcOffset;
        size_t dstOffset;
    };
    const std::vector<Spec> specs{
        { 4099, 1, 1, 0, 0 },  { 4099, 1, 1, 3, 5 },  { 2051, 1, 2, 1, 3 },
        { 2051, 1, 3, 5, 1 },  { 2051, 1, 4, 7, 3 },  { 2051, 1, 5, 3, 5 },
        { 2051, 1, 6, 1, 2 },  { 2051, 1, 7, 5, 3 },  { 1029, 1, 8, 3, 1 },
        { 1027, 2, 5, 1, 3 },  { 1027, 2, 8, 3, 1 },  { 1027, 2, 9, 1, 5 },
        { 1027, 2, 13, 3, 3 }, { 1027, 2, 15, 0, 0 }, { 1027, 2, 16, 1, 7 },
        { 1027, 4, 5, 3, 5 },  { 1027, 4, 8, 1, 2 },  { 1027, 4, 13, 5, 1 },
        { 1027, 4, 16, 3, 0 }, { 1027, 4, 16, 3, 1 }, { 1027, 4, 17, 1, 3 },
        { 1027, 4, 24, 3, 1 }, { 1027, 4, 27, 0, 0 }, { 1027, 4, 27, 5, 3 },
        { 1027, 4, 32, 3, 5 }, { 601, 8, 13, 5, 3 },  { 601, 8, 16, 0, 0 },
        { 601, 8, 32, 3, 0 },  { 601, 8, 32, 3, 1 },  { 601, 8, 33, 0, 0 },
        { 601, 8, 48, 5, 3 },  { 601, 8, 63, 0, 0 },  { 601, 8, 63, 7, 1 },
        { 601, 8, 64, 1, 3 },
    };

    auto lowMask = [](uint8_t bits) -> uint64_t {
        if (bits == 0u) {
            return 0u;
        }
        return bits >= 64u ? ~uint64_t{ 0 } : (uint64_t{ 1 } << bits) - 1u;
    };

    auto makeDirtyRun = [&lowMask](const Spec& s, uint32_t seed) {
        std::mt19937 rng(seed);
        const uint64_t valMask = lowMask(s.nbBits);
        const uint64_t widthMask =
                lowMask(static_cast<uint8_t>(s.eltWidth * 8u));
        const uint64_t dirtyHi = (~valMask) & widthMask;
        std::vector<std::byte> cleanBytes(s.nbElts * s.eltWidth);
        std::vector<std::byte> dirtyBytes(s.nbElts * s.eltWidth);
        for (size_t i = 0; i < s.nbElts; ++i) {
            const uint64_t raw   = (static_cast<uint64_t>(rng()) << 32) | rng();
            const uint64_t clean = raw & valMask;
            const uint64_t dirty =
                    clean | ((i & 1u) != 0u ? dirtyHi : (raw & dirtyHi));
            std::memcpy(cleanBytes.data() + i * s.eltWidth, &clean, s.eltWidth);
            std::memcpy(dirtyBytes.data() + i * s.eltWidth, &dirty, s.eltWidth);
        }
        const size_t dstSize = ZS_bitpackEncodeBound(s.nbElts, s.nbBits);
        std::string expected(dstSize, '\0');
        EXPECT_EQ(
                ZS_bitpackEncode(
                        expected.data(),
                        expected.size(),
                        cleanBytes.data(),
                        s.nbElts,
                        s.eltWidth,
                        s.nbBits),
                dstSize);
        const size_t remNbBits = dstSize * 8u - s.nbElts * s.nbBits;
        std::vector<std::byte> header{ std::byte{ s.nbBits } };
        if (remNbBits > 0) {
            const uint8_t remBits =
                    static_cast<uint8_t>((1u << remNbBits) - 1u);
            header.push_back(std::byte{ remBits });
            expected.back() = static_cast<char>(
                    static_cast<uint8_t>(expected.back())
                    | static_cast<uint8_t>(
                            static_cast<unsigned>(remBits)
                            << (8u - remNbBits)));
        }
        auto dev = std::make_unique<DeviceBitunpackRun>(
                std::move(dirtyBytes),
                s.nbElts,
                s.eltWidth,
                std::move(header),
                dstSize,
                s.srcOffset,
                s.dstOffset);
        return std::make_pair(std::move(dev), std::move(expected));
    };

    // Single-width inline batches exercise width1/2/4/8 specialized kernels.
    for (size_t width :
         { size_t{ 1 }, size_t{ 2 }, size_t{ 4 }, size_t{ 8 } }) {
        std::vector<std::unique_ptr<DeviceBitunpackRun>> devices;
        std::vector<std::string> expected;
        std::vector<BoundCodecRun> runs;
        uint32_t seed = 900u + static_cast<uint32_t>(width) * 100u;
        for (const Spec& s : specs) {
            if (s.eltWidth != width) {
                continue;
            }
            auto [dev, exp] = makeDirtyRun(s, seed++);
            runs.push_back(dev->run);
            devices.push_back(std::move(dev));
            expected.push_back(std::move(exp));
        }
        ASSERT_FALSE(ZL_isError(decodeBatch(kernel, runs)))
                << "width=" << width;
        for (size_t i = 0; i < devices.size(); ++i) {
            EXPECT_EQ(devices[i]->download(), expected[i])
                    << "width=" << width << " run=" << i;
        }
    }

    // Batch with > 64 small runs exercises warpPerSlice device descriptors.
    {
        constexpr size_t kSmallCount = 96;
        std::vector<std::unique_ptr<DeviceBitunpackRun>> devices;
        std::vector<std::string> expected;
        std::vector<BoundCodecRun> runs;
        std::vector<CodecRunInfo> infos;
        devices.reserve(kSmallCount);
        expected.reserve(kSmallCount);
        runs.reserve(kSmallCount);
        infos.reserve(kSmallCount);
        for (size_t i = 0; i < kSmallCount; ++i) {
            const Spec& base = specs[i % specs.size()];
            Spec small       = base;
            small.nbElts     = 17u + (i % 61u);
            auto [dev, exp] =
                    makeDirtyRun(small, 2000u + static_cast<uint32_t>(i));
            runs.push_back(dev->run);
            infos.push_back(dev->run.info);
            devices.push_back(std::move(dev));
            expected.push_back(std::move(exp));
        }
        ShardMeasure measure{};
        BatchChoices choices{};
        ASSERT_FALSE(ZL_isError(kernel.measure(infos, measure)));
        ASSERT_FALSE(ZL_isError(kernel.choose(
                poly::span<const ShardMeasure>{ &measure, 1 }, choices)));
        EXPECT_EQ(
                choices.values[0],
                static_cast<uint64_t>(BitunpackLaunchMode::warpPerSlice));
        ASSERT_FALSE(ZL_isError(decodeBatch(kernel, runs)));
        for (size_t i = 0; i < kSmallCount; ++i) {
            EXPECT_EQ(devices[i]->download(), expected[i]) << "small run=" << i;
        }
    }

    // Batch with > 64 medium runs exercises mediumCta128 device descriptors.
    {
        constexpr size_t kMedCount = 72;
        std::vector<std::unique_ptr<DeviceBitunpackRun>> devices;
        std::vector<std::string> expected;
        std::vector<BoundCodecRun> runs;
        std::vector<CodecRunInfo> infos;
        devices.reserve(kMedCount);
        expected.reserve(kMedCount);
        runs.reserve(kMedCount);
        infos.reserve(kMedCount);
        for (size_t i = 0; i < kMedCount; ++i) {
            const Spec& base = specs[i % specs.size()];
            Spec med         = base;
            // Run 0 (eltWidth=1, nbBits=1, 16000 elts) produces ~18000 B work,
            // strictly inside (8192, 32768] while batch average stays <= 8192.
            med.nbElts = (i == 0u) ? 16000u : (257u + (i % 127u));
            auto [dev, exp] =
                    makeDirtyRun(med, 3000u + static_cast<uint32_t>(i));
            runs.push_back(dev->run);
            infos.push_back(dev->run.info);
            devices.push_back(std::move(dev));
            expected.push_back(std::move(exp));
        }
        ShardMeasure measure{};
        BatchChoices choices{};
        ASSERT_FALSE(ZL_isError(kernel.measure(infos, measure)));
        ASSERT_FALSE(ZL_isError(kernel.choose(
                poly::span<const ShardMeasure>{ &measure, 1 }, choices)));
        EXPECT_EQ(
                choices.values[0],
                static_cast<uint64_t>(BitunpackLaunchMode::mediumCta128));
        ASSERT_FALSE(ZL_isError(decodeBatch(kernel, runs)));
        for (size_t i = 0; i < kMedCount; ++i) {
            EXPECT_EQ(devices[i]->download(), expected[i])
                    << "medium run=" << i;
        }
    }

    // Single-shard > 64-run batch with a large 13-bit run exceeding
    // bitunpackSliceBytesForRun exercises host pre-slicing via
    // BitunpackRange::peel across multiple slices with a 2-byte tail header.
    {
        constexpr size_t kPreSliceCount = 70;
        std::vector<std::unique_ptr<DeviceBitunpackRun>> devices;
        std::vector<std::string> expected;
        std::vector<BoundCodecRun> runs;
        std::vector<CodecRunInfo> infos;
        devices.reserve(kPreSliceCount);
        expected.reserve(kPreSliceCount);
        runs.reserve(kPreSliceCount);
        infos.reserve(kPreSliceCount);
        for (size_t i = 0; i < kPreSliceCount; ++i) {
            Spec s = (i == 0u) ? Spec{ 60001, 2, 13, 3, 5 }
                               : specs[i % specs.size()];
            if (i > 0u) {
                s.nbElts = 23u + (i % 47u);
            }
            auto [dev, exp] = makeDirtyRun(s, 4000u + static_cast<uint32_t>(i));
            runs.push_back(dev->run);
            infos.push_back(dev->run.info);
            devices.push_back(std::move(dev));
            expected.push_back(std::move(exp));
        }
        ShardMeasure measure{};
        ASSERT_FALSE(ZL_isError(kernel.measure(infos, measure)));
        EXPECT_GT(measure.scratch.numDescriptors, kPreSliceCount);
        ASSERT_FALSE(ZL_isError(decodeBatch(kernel, runs)));
        for (size_t i = 0; i < kPreSliceCount; ++i) {
            EXPECT_EQ(devices[i]->download(), expected[i])
                    << "pre-sliced run=" << i;
        }
    }

    // Direct compact launch with > 64 unsliced descriptors containing one large
    // outlier (> 2 * kBitunpackPreSliceWorkBytes) mixed with tiny runs
    // exercises the inline outlier split + regular skip path.
    {
        constexpr size_t kSkewCount = 80;
        std::vector<std::unique_ptr<DeviceBitunpackRun>> devices;
        std::vector<std::string> expected;
        std::vector<CompactBitunpackRange> descs;
        devices.reserve(kSkewCount);
        expected.reserve(kSkewCount);
        descs.reserve(kSkewCount);
        for (size_t i = 0; i < kSkewCount; ++i) {
            Spec s = (i == 0u) ? Spec{ 120001, 4, 27, 1, 3 }
                               : specs[i % specs.size()];
            if (i > 0u) {
                s.nbElts = 19u + (i % 41u);
            }
            auto [dev, exp] = makeDirtyRun(s, 5000u + static_cast<uint32_t>(i));
            const size_t dstBytes  = exp.size();
            const uint8_t tailMask = dev->codecHeader.size() == 2
                    ? static_cast<uint8_t>(
                              static_cast<unsigned>(std::to_integer<uint8_t>(
                                      dev->codecHeader[1]))
                              << (8u - (dstBytes * 8u - s.nbElts * s.nbBits)))
                    : 0u;
            descs.push_back(
                    CompactBitunpackRange{
                            .src_d = static_cast<const uint8_t*>(
                                    dev->inputs[0].data_d),
                            .dst_d = static_cast<uint8_t*>(
                                    dev->outputs[0].data_d),
                            .nbElts     = static_cast<uint32_t>(s.nbElts),
                            .byteOffset = 0u,
                            .numBytes   = static_cast<uint32_t>(dstBytes),
                            .eltWidth   = static_cast<uint8_t>(s.eltWidth),
                            .nbBits     = s.nbBits,
                            .tailOrMask = tailMask,
                            .reserved   = 0u,
                    });
            devices.push_back(std::move(dev));
            expected.push_back(std::move(exp));
        }
        const CudaStream stream;
        const size_t scratchBytes =
                descs.size() * sizeof(CompactBitunpackRange);
        const DevicePtr<std::byte> scratch_d =
                deviceAlloc<std::byte>(scratchBytes);
        ASSERT_EQ(
                bitunpackDecodeCompactSlices(
                        descs.data(),
                        static_cast<uint32_t>(descs.size()),
                        scratch_d.get(),
                        scratchBytes,
                        stream.get(),
                        BitunpackLaunchMode::mixedCta),
                cudaSuccess);
        ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        for (size_t i = 0; i < kSkewCount; ++i) {
            EXPECT_EQ(devices[i]->download(), expected[i])
                    << "skewed run=" << i;
        }
    }
}

TEST(DecodeBitunpackCudaTest, RejectsSliceCountOverUint32MaxInChoose)
{
    // bitunpackDecodeSlices takes a uint32_t slice count, so measure and
    // choose must return temporaryLibraryLimitation (enabling CPU fallback)
    // when descriptor totals exceed UINT32_MAX.
    const DecodeKernel& kernel = bitunpackKernel();
    const std::array<ShardMeasure, 2> shards{ {
            { .scratch = { .numDescriptors =
                                   std::numeric_limits<uint32_t>::max() } },
            { .scratch = { .numDescriptors = 1 } },
    } };
    BatchChoices choices;

    EXPECT_EQ(
            ZL_errorCode(kernel.choose(shards, choices)),
            ZL_ErrorCode_temporaryLibraryLimitation);

    // A single huge full-width run in a > 64-run shard also overflows uint32_t
    // descriptors in measureRuns and must return temporaryLibraryLimitation.
    const std::array<std::byte, 1> header64{ std::byte{ 64 } };
    const InputStreamInfo hugeIn{
        .shape            = { ZL_Type_numeric, size_t{ 1 } << 46, 8 },
        .availableStorage = { size_t{ 1 } << 49, 0 },
    };
    const OutputStreamInfo hugeOut{
        .shape       = { ZL_Type_serial, size_t{ 1 } << 49, 1 },
        .storageSize = { size_t{ 1 } << 49, 0 },
    };
    const InputStreamInfo emptyIn{
        .shape            = { ZL_Type_numeric, 0, 8 },
        .availableStorage = { 0, 0 },
    };
    const OutputStreamInfo emptyOut{
        .shape       = { ZL_Type_serial, 0, 1 },
        .storageSize = { 0, 0 },
    };
    std::vector<CodecRunInfo> overflowRuns(
            65,
            CodecRunInfo{
                    .transform          = { trt_standard,
                                            ZL_StandardTransformID_bitunpack },
                    .frameFormatVersion = ZL_MAX_FORMAT_VERSION,
                    .codecHeader_h      = header64,
                    .inputs             = { &emptyIn, 1 },
                    .outputs            = { &emptyOut, 1 },
            });
    overflowRuns[0].inputs  = { &hugeIn, 1 };
    overflowRuns[0].outputs = { &hugeOut, 1 };
    ShardMeasure overflowMeasure{};
    EXPECT_EQ(
            ZL_errorCode(kernel.measure(overflowRuns, overflowMeasure)),
            ZL_ErrorCode_temporaryLibraryLimitation);
}

} // namespace
} // namespace openzl::gpu
