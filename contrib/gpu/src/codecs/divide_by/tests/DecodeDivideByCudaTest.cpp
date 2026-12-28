// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/divide_by/decode_divide_by_cuda.hpp"
#include "contrib/gpu/src/codecs/divide_by/tests/divide_by_test_frames.h"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/common/failure_report.hpp"
#include "contrib/gpu/src/common/tests/unread_frame_statuses.h"
#include "contrib/gpu/src/decompress/gpu_decompress.hpp"
#include "contrib/gpu/src/decompress/gpu_decompress_cuda.h"
#include "contrib/gpu/src/decompress/tests/decompress_on_gpu.h"
#include "contrib/gpu/src/device/cuda_backend.hpp"
#include "contrib/gpu/src/device/cuda_kernel_table.hpp"
#include "contrib/gpu/src/execution/decode_executor.hpp"
#include "contrib/gpu/testkit/cuda_test_device.h"
#include "contrib/gpu/testkit/frame_factory.h"
#include "contrib/gpu/testkit/frame_verifier.h"
#include "contrib/gpu/testkit/jump_table_frame.h"
#include "contrib/gpu/testkit/launch_runs.h"
#include "contrib/gpu/testkit/multichunk_frame.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/DCtx.hpp"
#include "openzl/cpp/codecs/Conversion.hpp"
#include "openzl/cpp/codecs/DivideBy.hpp"
#include "openzl/openzl.hpp"
#include "openzl/shared/varint.h"
#include "openzl/zl_decompress.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

constexpr std::byte kSentinel{ 0xA5 };
constexpr size_t kGuardBytes = 32;

template <typename T>
std::string bytesOf(const std::vector<T>& values)
{
    return { reinterpret_cast<const char*>(values.data()),
             values.size() * sizeof(T) };
}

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

DecodeKernel divideByCudaKernel()
{
    const DeviceKernelTable table = cudaKernelTable();
    const auto& list = table.decode[ZL_StandardTransformID_divide_by];
    for (const DecodeKernel& kernel : list) {
        if (std::string{ kernel.name } == "divide_by.cuda") {
            return kernel;
        }
    }
    throw std::runtime_error("divide_by.cuda not found in cudaKernelTable()");
}

DevicePtr<uint64_t> clearedFailureWord()
{
    DevicePtr<uint64_t> failure_d = deviceAlloc<uint64_t>(1);
    ZL_CUDA_CHECK(cudaMemset(failure_d.get(), 0, sizeof(uint64_t)));
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    return failure_d;
}

uint64_t readDeviceU64(const uint64_t* ptr_d)
{
    uint64_t val = 0;
    ZL_CUDA_CHECK(cudaMemcpy(&val, ptr_d, sizeof(val), cudaMemcpyDeviceToHost));
    return val;
}

std::vector<uint32_t> readDeviceU32s(const uint32_t* ptr_d, size_t count)
{
    std::vector<uint32_t> out(count);
    ZL_CUDA_CHECK(cudaMemcpy(
            out.data(),
            ptr_d,
            count * sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
    return out;
}

std::string readDeviceBytes(const void* ptr_d, size_t count)
{
    std::string out(count, '\0');
    if (count > 0) {
        ZL_CUDA_CHECK(
                cudaMemcpy(out.data(), ptr_d, count, cudaMemcpyDeviceToHost));
    }
    return out;
}

/// One divide_by run staged in device memory with caller-controlled input and
/// output byte offsets plus sentinel guard bytes surrounding the output.
/// Non-movable because @c run holds spans into its own members.
struct DeviceDivideByRun {
    DeviceDivideByRun(
            const std::vector<uint8_t>& quotients,
            std::vector<std::byte> header,
            size_t width,
            size_t elts,
            size_t inputOffset,
            size_t outOffset,
            uint32_t frameIndex = 0,
            uint64_t reportRank = 0)
            : codecHeader{ std::move(header) },
              eltWidth{ width },
              numElts{ elts },
              outputOffset{ outOffset }
    {
        const size_t dataBytes = numElts * eltWidth;
        if (dataBytes > 0) {
            input_d = deviceAlloc<std::byte>(dataBytes + inputOffset);
            ZL_CUDA_CHECK(cudaMemcpy(
                    input_d.get() + inputOffset,
                    quotients.data(),
                    dataBytes,
                    cudaMemcpyHostToDevice));
            output_d = deviceAlloc<std::byte>(
                    dataBytes + outputOffset + 2 * kGuardBytes);
            ZL_CUDA_CHECK(cudaMemset(
                    output_d.get(),
                    std::to_integer<int>(kSentinel),
                    dataBytes + outputOffset + 2 * kGuardBytes));
        }

        inputInfo[0] = {
            .shape            = { ZL_Type_numeric, numElts, eltWidth },
            .availableStorage = { dataBytes, 0 },
        };
        outputInfo[0] = {
            .shape       = { ZL_Type_numeric, numElts, eltWidth },
            .storageSize = { dataBytes, 0 },
        };
        inputs[0]  = { .data_d = dataBytes > 0 ? input_d.get() + inputOffset
                                               : nullptr };
        outputs[0] = { .data_d = dataBytes > 0
                               ? output_d.get() + kGuardBytes + outputOffset
                               : nullptr };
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

    DeviceDivideByRun(const DeviceDivideByRun&)            = delete;
    DeviceDivideByRun& operator=(const DeviceDivideByRun&) = delete;

    std::string download() const
    {
        const size_t dataBytes = numElts * eltWidth;
        if (dataBytes == 0) {
            return {};
        }
        return readDeviceBytes(
                output_d.get() + kGuardBytes + outputOffset, dataBytes);
    }

    void expectGuardsIntact() const
    {
        const size_t dataBytes = numElts * eltWidth;
        if (dataBytes == 0) {
            return;
        }
        const std::string expectedBefore(
                kGuardBytes + outputOffset,
                static_cast<char>(std::to_integer<unsigned char>(kSentinel)));
        const std::string expectedAfter(
                kGuardBytes,
                static_cast<char>(std::to_integer<unsigned char>(kSentinel)));
        EXPECT_EQ(
                readDeviceBytes(output_d.get(), kGuardBytes + outputOffset),
                expectedBefore);
        EXPECT_EQ(
                readDeviceBytes(
                        output_d.get() + kGuardBytes + outputOffset + dataBytes,
                        kGuardBytes),
                expectedAfter);
    }

    std::vector<std::byte> codecHeader;
    size_t eltWidth;
    size_t numElts;
    size_t outputOffset;
    DevicePtr<std::byte> input_d;
    DevicePtr<std::byte> output_d;
    std::array<InputStreamInfo, 1> inputInfo{};
    std::array<OutputStreamInfo, 1> outputInfo{};
    std::array<BoundInputStream, 1> inputs{};
    std::array<BoundOutputStream, 1> outputs{};
    BoundCodecRun run{};
};

template <typename T>
std::unique_ptr<DeviceDivideByRun> makeRealDeviceRun(
        const std::vector<T>& values,
        std::optional<uint64_t> divisor,
        size_t inputOffset,
        size_t outputOffset,
        std::string& expectedBytes,
        uint32_t frameIndex = 0,
        uint64_t reportRank = 0)
{
    expectedBytes = bytesOf(values);
    const std::string frame =
            test::encodeDivideBySerialFrame<T>(values, divisor);
    test::DivideByStreams streams = test::reflectDivideByRun(frame);
    return std::make_unique<DeviceDivideByRun>(
            streams.quotients,
            std::move(streams.codecHeader),
            sizeof(T),
            values.size(),
            inputOffset,
            outputOffset,
            frameIndex,
            reportRank);
}

TEST(DecodeDivideByCudaTest, DecodesMixedWidthsSizesAndAlignmentsInOneBatch)
{
    // Protects warp-uniform multi-width execution, multi-slice runs (>16384
    // elements), ragged vector tails, empty runs, divisor == 1 and max(T),
    // trailing header bytes, and arbitrary input/output byte alignments
    // (including odd offsets for u16, u32, and u64) with surrounding guard
    // sentinels. Fails if any width or offset faults, writes out of bounds, or
    // disagrees with CPU values.
    const DecodeKernel& kernel = divideByCudaKernel();

    std::vector<std::unique_ptr<DeviceDivideByRun>> owned;
    std::vector<std::string> expected;
    std::vector<BoundCodecRun> runs;

    auto addRun = [&](std::unique_ptr<DeviceDivideByRun> run, std::string exp) {
        ASSERT_TRUE(kernel.accepts(run->run.info));
        runs.push_back(run->run);
        owned.push_back(std::move(run));
        expected.push_back(std::move(exp));
    };

    auto addReal = [&](auto values,
                       std::optional<uint64_t> divisor,
                       size_t inputOffset,
                       size_t outputOffset) {
        using T = typename decltype(values)::value_type;
        std::string exp;
        auto run = makeRealDeviceRun<T>(
                values, divisor, inputOffset, outputOffset, exp);
        addRun(std::move(run), std::move(exp));
    };

    // Aligned multi-slice and boundary-divisor runs across all 4 widths.
    addReal(test::makeDivisibleValues<uint8_t>(40003, 7, 1), 7, 0, 0);
    addReal(test::makeDivisibleValues<uint8_t>(19, 255, 2), 255, 0, 0);
    addReal(test::makeDivisibleValues<uint16_t>(35001, 13, 3), 13, 0, 0);
    addReal(test::makeDivisibleValues<uint16_t>(17, 65535, 4), 65535, 0, 0);
    addReal(test::makeDivisibleValues<uint32_t>(20007, 100003, 5),
            100003,
            0,
            0);
    addReal(test::makeDivisibleValues<uint32_t>(5, 1, 6), 1, 0, 0);
    addReal(test::makeDivisibleValues<uint64_t>(17003, 1000000007ULL, 7),
            1000000007ULL,
            0,
            0);
    addReal(test::makeDivisibleValues<uint64_t>(
                    11, std::numeric_limits<uint64_t>::max(), 8),
            std::numeric_limits<uint64_t>::max(),
            0,
            0);

    // Odd and sub-vector alignments on inputs, outputs, or both.
    addReal(test::makeDivisibleValues<uint8_t>(513, 5, 10), 5, 3, 5);
    addReal(test::makeDivisibleValues<uint16_t>(515, 29, 11), 29, 1, 0);
    addReal(test::makeDivisibleValues<uint16_t>(515, 29, 12), 29, 0, 1);
    addReal(test::makeDivisibleValues<uint16_t>(515, 29, 13), 29, 2, 2);
    addReal(test::makeDivisibleValues<uint32_t>(1027, 97, 14), 97, 1, 0);
    addReal(test::makeDivisibleValues<uint32_t>(1027, 97, 15), 97, 3, 5);
    addReal(test::makeDivisibleValues<uint32_t>(1027, 97, 16), 97, 4, 4);
    addReal(test::makeDivisibleValues<uint64_t>(1029, 1009, 17), 1009, 1, 0);
    addReal(test::makeDivisibleValues<uint64_t>(1029, 1009, 18), 1009, 7, 3);
    addReal(test::makeDivisibleValues<uint64_t>(1029, 1009, 19), 1009, 8, 8);

    // Empty 0-element run with null addresses mixed into the same batch.
    addRun(std::make_unique<DeviceDivideByRun>(
                   std::vector<uint8_t>{}, encodeVarint(3), 4, 0, 0, 0),
           {});

    // Trailing header byte (matching core's ZL_varintDecode behavior).
    {
        const std::vector<uint32_t> vals =
                test::makeDivisibleValues<uint32_t>(33, 11, 20);
        const std::string frame =
                test::encodeDivideBySerialFrame<uint32_t>(vals, 11);
        test::DivideByStreams s = test::reflectDivideByRun(frame);
        s.codecHeader.push_back(std::byte{ 0xEE });
        addRun(std::make_unique<DeviceDivideByRun>(
                       s.quotients, std::move(s.codecHeader), 4, 33, 0, 0),
               bytesOf(vals));
    }

    const std::unique_ptr<Device> device = testkit::makeCurrentCudaTestDevice();
    const DevicePtr<uint64_t> failure_d  = clearedFailureWord();
    const ZL_Report res                  = testkit::launchRuns(
            device->unboundStream(),
            kernel,
            runs,
            testkit::withUnreadFrameStatuses(failure_d.get()));
    ASSERT_FALSE(ZL_isError(res)) << ZL_ErrorCode_toString(ZL_errorCode(res));
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    EXPECT_EQ(readDeviceU64(failure_d.get()), 0u);

    for (size_t i = 0; i < owned.size(); ++i) {
        EXPECT_EQ(owned[i]->download(), expected[i]) << "run " << i;
        owned[i]->expectGuardsIntact();
    }
}

template <typename T>
void verifyOverflowThreshold(
        T divisor,
        size_t inputOffset,
        size_t outputOffset,
        size_t numElts,
        size_t targetIndex)
{
    const DecodeKernel& kernel = divideByCudaKernel();
    const T maxQ = static_cast<T>(std::numeric_limits<T>::max() / divisor);
    ASSERT_LT(maxQ, std::numeric_limits<T>::max());
    ASSERT_LT(targetIndex, numElts);

    // Frame 0: valid run with maxQ at index 0, targetIndex, and back() (exact
    // boundary across head, vectorized body, and scalar tail).
    // Frame 1: invalid run with maxQ + 1 at targetIndex (overflow).
    // Frame 2: valid run that must stay unaffected in the same launch.
    std::vector<T> validQ(numElts, 1);
    validQ.front()      = maxQ;
    validQ[targetIndex] = maxQ;
    validQ.back()       = maxQ;
    std::vector<T> overflowQ(numElts, 1);
    overflowQ[targetIndex] = static_cast<T>(maxQ + 1);

    std::vector<T> expectedValid(numElts);
    for (size_t i = 0; i < numElts; ++i) {
        expectedValid[i] = static_cast<T>(validQ[i] * divisor);
    }

    auto toBytes = [](const std::vector<T>& v) {
        std::vector<uint8_t> out(v.size() * sizeof(T));
        std::memcpy(out.data(), v.data(), out.size());
        return out;
    };

    const std::vector<std::byte> hdr = encodeVarint(divisor);
    DeviceDivideByRun r0(
            toBytes(validQ),
            hdr,
            sizeof(T),
            numElts,
            inputOffset,
            outputOffset,
            0,
            10);
    DeviceDivideByRun r1(
            toBytes(overflowQ),
            hdr,
            sizeof(T),
            numElts,
            inputOffset,
            outputOffset,
            1,
            20);
    DeviceDivideByRun r2(
            toBytes(validQ),
            hdr,
            sizeof(T),
            numElts,
            inputOffset,
            outputOffset,
            2,
            30);
    const std::array<BoundCodecRun, 3> runs{ r0.run, r1.run, r2.run };

    const std::unique_ptr<Device> device = testkit::makeCurrentCudaTestDevice();
    const DevicePtr<uint64_t> failure_d  = clearedFailureWord();
    const DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(3);
    ZL_CUDA_CHECK(cudaMemset(statuses_d.get(), 0, 3 * sizeof(uint32_t)));
    const FailureOutputs failure{
        .word_d          = failure_d.get(),
        .frameStatuses_d = statuses_d.get(),
    };

    const ZL_Report res =
            testkit::launchRuns(device->unboundStream(), kernel, runs, failure);
    ASSERT_FALSE(ZL_isError(res));
    ZL_CUDA_CHECK(cudaDeviceSynchronize());

    const uint64_t word = readDeviceU64(failure_d.get());
    EXPECT_EQ(ZL_GPU_failureCode(word), ZL_ErrorCode_corruption)
            << "width=" << sizeof(T) << " inOff=" << inputOffset
            << " outOff=" << outputOffset << " idx=" << targetIndex;
    EXPECT_EQ(ZL_GPU_failureFrameIndex(word), 1u)
            << "width=" << sizeof(T) << " inOff=" << inputOffset
            << " outOff=" << outputOffset << " idx=" << targetIndex;
    EXPECT_EQ(
            readDeviceU32s(statuses_d.get(), 3),
            (std::vector<uint32_t>{ 0, ZL_ErrorCode_corruption, 0 }))
            << "width=" << sizeof(T) << " inOff=" << inputOffset
            << " outOff=" << outputOffset << " idx=" << targetIndex;
    EXPECT_EQ(r0.download(), bytesOf(expectedValid));
    EXPECT_EQ(r2.download(), bytesOf(expectedValid));
    r0.expectGuardsIntact();
    r1.expectGuardsIntact();
    r2.expectGuardsIntact();
}

TEST(DecodeDivideByCudaTest, DetectsExactOverflowBoundaryAcrossAllWidths)
{
    // Protects unsigned multiplication overflow detection across all 4 widths
    // on aligned (16B vector body + scalar tail), shifted-src, and odd-dst
    // paths: quotient == max(T)/divisor succeeds while max(T)/divisor + 1
    // placed in both the vectorized body (index 128) and the scalar tail
    // (index 258) reports ZL_ErrorCode_corruption on its exact frame without
    // corrupting sibling frames. Fails if overflow wraps silently or rejects
    // maxQ in any vector or scalar path.
    for (const size_t idx : { size_t{ 128 }, size_t{ 258 } }) {
        verifyOverflowThreshold<uint8_t>(3, 0, 0, 259, idx);
        verifyOverflowThreshold<uint8_t>(3, 1, 0, 259, idx);
        verifyOverflowThreshold<uint8_t>(3, 1, 3, 259, idx);
        verifyOverflowThreshold<uint16_t>(7, 0, 0, 259, idx);
        verifyOverflowThreshold<uint16_t>(7, 1, 0, 259, idx);
        verifyOverflowThreshold<uint16_t>(7, 1, 3, 259, idx);
        verifyOverflowThreshold<uint32_t>(11, 0, 0, 259, idx);
        verifyOverflowThreshold<uint32_t>(11, 3, 0, 259, idx);
        verifyOverflowThreshold<uint32_t>(11, 3, 5, 259, idx);
        verifyOverflowThreshold<uint64_t>(13, 0, 0, 259, idx);
        verifyOverflowThreshold<uint64_t>(13, 5, 0, 259, idx);
        verifyOverflowThreshold<uint64_t>(13, 5, 7, 259, idx);
    }
}

TEST(DecodeDivideByCudaTest, IgnoresPendingErrorAndRejectsSliceCountOverflow)
{
    // Protects two host-boundary contracts: launch must not report or clear a
    // caller's pending CUDA error, and choose must reject shard descriptor
    // counts summing past UINT32_MAX before allocation.
    const DecodeKernel& kernel = divideByCudaKernel();

    const std::array<ShardMeasure, 2> shards{
        ShardMeasure{
                .scratch = { .numDescriptors =
                                     std::numeric_limits<uint32_t>::max() } },
        ShardMeasure{ .scratch = { .numDescriptors = 1 } },
    };
    BatchChoices choices;
    EXPECT_EQ(
            ZL_errorCode(kernel.choose(shards, choices)),
            ZL_ErrorCode_allocation);

    std::string expected;
    auto devRun = makeRealDeviceRun<uint32_t>(
            test::makeDivisibleValues<uint32_t>(256, 9, 30), 9, 0, 0, expected);
    const std::unique_ptr<Device> device = testkit::makeCurrentCudaTestDevice();
    const DevicePtr<uint64_t> failure_d  = clearedFailureWord();
    ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);

    const ZL_Report res = testkit::launchRuns(
            device->unboundStream(),
            kernel,
            { &devRun->run, 1 },
            testkit::withUnreadFrameStatuses(failure_d.get()));
    EXPECT_FALSE(ZL_isError(res));
    EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidDevice);
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    EXPECT_EQ(readDeviceU64(failure_d.get()), 0u);
    EXPECT_EQ(devRun->download(), expected);
}

TEST(DecodeDivideByCudaTest, EndToEndProvesActualGpuDispatchForAllWidths)
{
    // End-to-end proof that ZL_CUDA_decompress plans and dispatches non-empty
    // divide_by (ID 53) runs to divide_by.cuda on the GPU (no CPU fallback) for
    // all 4 widths, explicit and GCD divisors, multi-chunk frames, and chained
    // divide_by nodes, while handling empty frames as a clean no-op, across
    // both device-only and host-only frame copies, matching CPU DCtx
    // byte-for-byte.
    std::vector<std::string> frames;
    std::vector<std::string> expected;

    auto addSingle = [&](std::string frame, std::string exp) {
        ASSERT_EQ(openzl::DCtx{}.decompressSerial(frame), exp);
        frames.push_back(std::move(frame));
        expected.push_back(std::move(exp));
    };

    // 1) All 4 widths with explicit divisors.
    {
        const auto v8 = test::makeDivisibleValues<uint8_t>(40001, 5, 41);
        addSingle(test::encodeDivideBySerialFrame<uint8_t>(v8, 5), bytesOf(v8));
        const auto v16 = test::makeDivisibleValues<uint16_t>(30003, 17, 42);
        addSingle(
                test::encodeDivideBySerialFrame<uint16_t>(v16, 17),
                bytesOf(v16));
        const auto v32 = test::makeDivisibleValues<uint32_t>(25005, 1001, 43);
        addSingle(
                test::encodeDivideBySerialFrame<uint32_t>(v32, 1001),
                bytesOf(v32));
        const auto v64 =
                test::makeDivisibleValues<uint64_t>(18007, 1000003ULL, 44);
        addSingle(
                test::encodeDivideBySerialFrame<uint64_t>(v64, 1000003ULL),
                bytesOf(v64));
    }
    // 2) Auto-GCD divisor discovery.
    {
        const auto v32 = test::makeDivisibleValues<uint32_t>(10000, 12, 45);
        addSingle(
                test::encodeDivideBySerialFrame<uint32_t>(v32, std::nullopt),
                bytesOf(v32));
    }
    // 3) Empty (0-element) divide_by frame.
    {
        const std::vector<uint32_t> empty;
        addSingle(
                test::encodeDivideBySerialFrame<uint32_t>(empty, 7),
                bytesOf(empty));
    }
    // 4) Multi-chunk frame (>= 32 KiB per chunk).
    {
        const auto v32 = test::makeDivisibleValues<uint32_t>(25000, 9, 46);
        Compressor c;
        c.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
        const NodeID divNode = nodes::DivideBy{ 9 }.parameterize(c);
        const GraphID g      = nodes::ConvertSerialToNumLE32{}(
                c, c.buildStaticGraph(divNode, { graphs::Store{}() }));
        const std::string frame = testkit::makeMultiChunkFrame(
                c,
                { testkit::ChunkSpec{ 10000 * sizeof(uint32_t), g },
                  testkit::ChunkSpec{ 15000 * sizeof(uint32_t), g } },
                Input::refSerial(v32.data(), v32.size() * sizeof(uint32_t)));
        const auto perChunk = testkit::standardCodecsPerChunk(frame);
        ASSERT_EQ(perChunk.size(), 2u);
        for (const auto& codecs : perChunk) {
            EXPECT_NE(
                    std::find(
                            codecs.begin(),
                            codecs.end(),
                            static_cast<uint32_t>(
                                    ZL_StandardTransformID_divide_by)),
                    codecs.end());
        }
        addSingle(frame, bytesOf(v32));
    }
    // 5) Chained divide_by -> divide_by (multi-wave execution on GPU).
    {
        const auto v64 = test::makeDivisibleValues<uint64_t>(8193, 35, 47);
        Compressor c;
        c.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
        const NodeID div5   = nodes::DivideBy{ 5 }.parameterize(c);
        const NodeID div7   = nodes::DivideBy{ 7 }.parameterize(c);
        const GraphID inner = c.buildStaticGraph(div7, { graphs::Store{}() });
        const GraphID chain = c.buildStaticGraph(div5, { inner });
        const GraphID g     = nodes::ConvertSerialToNumLE64{}(c, chain);
        const std::string frame = testkit::makeFrameWithGraph(
                c,
                g,
                Input::refSerial(v64.data(), v64.size() * sizeof(uint64_t)));
        addSingle(frame, bytesOf(v64));
    }

    // Proof 1: Explicitly verify planDecodeExecution on CudaDevice assigns
    // shards specifically to kernel "divide_by.cuda".
    {
        const std::unique_ptr<Device> device =
                testkit::makeCurrentCudaTestDevice();
        const ZL_GPU_Frame hostSrc{ .src_d   = nullptr,
                                    .src_h   = frames[2].data(),
                                    .srcSize = frames[2].size() };
        ParsedFrames parsed;
        ASSERT_FALSE(ZL_isError(
                parseFrames(device->unboundStream(), { &hostSrc, 1 }, parsed)));
        DCtxPool pool;
        Result<std::vector<PreparedGPUChunk>> prepared =
                prepareChunksForPlanning(parsed, pool);
        ASSERT_FALSE(prepared.isError());
        std::vector<PreparedGpuChunkView> views;
        for (PreparedGPUChunk& ch : prepared.value()) {
            views.push_back(viewOf(ch));
        }
        Result<PlannedDecode> planned =
                planDecodeExecution(device->kernelTable(), views);
        ASSERT_FALSE(planned.isError());
        bool sawDivideByCuda = false;
        for (const PlannedShard& shard : planned.value().shards) {
            if (shard.kernel != nullptr
                && std::string{ shard.kernel->name } == "divide_by.cuda") {
                sawDivideByCuda = true;
            }
        }
        EXPECT_TRUE(sawDivideByCuda)
                << "expected shard scheduled onto divide_by.cuda";
    }

    // Proof 2: Full ZL_CUDA_decompress on both device-only and host-only
    // batches, verifying ZL_validResult == frames.size(), cpuFallback_h == 0,
    // frameStatuses_d == 0, failure_d == 0, and byte-exact parity with CPU.
    // The decoder plans a device-only frame from its jump table, so each
    // device-only frame carries one.
    std::vector<size_t> caps;
    for (const std::string& exp : expected) {
        caps.push_back(exp.size());
    }
    for (const bool hostOnly : { false, true }) {
        const CudaStream stream;
        std::vector<DevicePtr<std::byte>> srcBufs;
        std::vector<DevicePtr<std::byte>> dstBufs;
        std::vector<ZL_GPU_Frame> sources;
        std::vector<void*> dsts_d;
        for (size_t i = 0; i < frames.size(); ++i) {
            if (!hostOnly) {
                const std::string src = testkit::withJumpTable(frames[i]);
                srcBufs.push_back(deviceAlloc<std::byte>(src.size()));
                ZL_CUDA_CHECK(cudaMemcpy(
                        srcBufs.back().get(),
                        src.data(),
                        src.size(),
                        cudaMemcpyHostToDevice));
                sources.push_back(
                        { .src_d   = srcBufs.back().get(),
                          .src_h   = nullptr,
                          .srcSize = src.size() });
            } else {
                sources.push_back(
                        { .src_d   = nullptr,
                          .src_h   = frames[i].data(),
                          .srcSize = frames[i].size() });
            }
            dstBufs.push_back(
                    deviceAlloc<std::byte>(std::max<size_t>(caps[i], 1)));
            dsts_d.push_back(dstBufs.back().get());
        }
        std::vector<size_t> dstSizes(frames.size(), 999);
        std::vector<uint32_t> cpuFallback_h(frames.size(), 99);
        const DevicePtr<uint64_t> failure_d = clearedFailureWord();
        const DevicePtr<uint32_t> statuses_d =
                deviceAlloc<uint32_t>(frames.size());
        ZL_CUDA_CHECK(cudaMemsetAsync(
                statuses_d.get(),
                0xFF,
                frames.size() * sizeof(uint32_t),
                stream.get()));
        ZL_GPU_DecodeStatus status{ .failure_d       = failure_d.get(),
                                    .frameStatuses_d = statuses_d.get(),
                                    .cpuFallback_h   = cpuFallback_h.data() };

        const ZL_Report res = ZL_CUDA_decompress(
                dsts_d.data(),
                caps.data(),
                dstSizes.data(),
                sources.data(),
                sources.size(),
                &status,
                stream.get());
        ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));

        ASSERT_FALSE(ZL_isError(res))
                << "hostOnly=" << hostOnly << " "
                << ZL_ErrorCode_toString(ZL_errorCode(res));
        EXPECT_EQ(ZL_validResult(res), frames.size())
                << "hostOnly=" << hostOnly;
        EXPECT_EQ(readDeviceU64(failure_d.get()), 0u)
                << "hostOnly=" << hostOnly;
        EXPECT_EQ(
                readDeviceU32s(statuses_d.get(), frames.size()),
                std::vector<uint32_t>(frames.size(), 0u))
                << "hostOnly=" << hostOnly;
        EXPECT_EQ(cpuFallback_h, std::vector<uint32_t>(frames.size(), 0u))
                << "hostOnly=" << hostOnly;
        for (size_t i = 0; i < frames.size(); ++i) {
            EXPECT_EQ(dstSizes[i], expected[i].size()) << "frame " << i;
            EXPECT_EQ(readDeviceBytes(dsts_d[i], dstSizes[i]), expected[i])
                    << "hostOnly=" << hostOnly << " frame " << i;
        }
    }
}

TEST(DecodeDivideByCudaTest, EndToEndDecodesDeviceFramesAtEveryByteOffsetMod8)
{
    // OpenZL stores streams back-to-back with no padding. Shifting a device
    // frame's base pointer across offsets 0..7 guarantees that stored 2-, 4-,
    // and 8-byte divide_by quotient streams hit every byte alignment mod 8,
    // including odd addresses. Fails if any alignment faults or misdecodes.
    const auto v16 = test::makeDivisibleValues<uint16_t>(1027, 13, 51);
    const auto v32 = test::makeDivisibleValues<uint32_t>(1027, 29, 52);
    const auto v64 = test::makeDivisibleValues<uint64_t>(1027, 1009, 53);
    const std::array<std::pair<std::string, std::string>, 3> items{
        std::make_pair(
                test::encodeDivideBySerialFrame<uint16_t>(v16, 13),
                bytesOf(v16)),
        std::make_pair(
                test::encodeDivideBySerialFrame<uint32_t>(v32, 29),
                bytesOf(v32)),
        std::make_pair(
                test::encodeDivideBySerialFrame<uint64_t>(v64, 1009),
                bytesOf(v64)),
    };

    const CudaStream stream;
    for (size_t off = 0; off < 8; ++off) {
        std::vector<DevicePtr<std::byte>> srcBufs;
        std::vector<DevicePtr<std::byte>> dstBufs;
        std::vector<ZL_GPU_Frame> sources;
        std::vector<void*> dsts_d;
        std::vector<size_t> caps;
        for (const auto& [frame, exp] : items) {
            srcBufs.push_back(deviceAlloc<std::byte>(frame.size() + off));
            ZL_CUDA_CHECK(cudaMemcpy(
                    srcBufs.back().get() + off,
                    frame.data(),
                    frame.size(),
                    cudaMemcpyHostToDevice));
            sources.push_back(
                    { .src_d   = srcBufs.back().get() + off,
                      .src_h   = frame.data(),
                      .srcSize = frame.size() });
            dstBufs.push_back(deviceAlloc<std::byte>(exp.size()));
            dsts_d.push_back(dstBufs.back().get());
            caps.push_back(exp.size());
        }
        const DevicePtr<uint64_t> failure_d  = clearedFailureWord();
        const DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(3);
        std::array<uint32_t, 3> cpuFallback_h{ 9, 9, 9 };
        ZL_GPU_DecodeStatus status{ .failure_d       = failure_d.get(),
                                    .frameStatuses_d = statuses_d.get(),
                                    .cpuFallback_h   = cpuFallback_h.data() };

        const ZL_Report res = ZL_CUDA_decompress(
                dsts_d.data(),
                caps.data(),
                nullptr,
                sources.data(),
                sources.size(),
                &status,
                stream.get());
        ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));

        ASSERT_FALSE(ZL_isError(res)) << "offset=" << off;
        EXPECT_EQ(ZL_validResult(res), 3u) << "offset=" << off;
        EXPECT_EQ(readDeviceU64(failure_d.get()), 0u) << "offset=" << off;
        EXPECT_EQ(
                readDeviceU32s(statuses_d.get(), 3),
                (std::vector<uint32_t>{ 0, 0, 0 }))
                << "offset=" << off;
        EXPECT_EQ(cpuFallback_h, (std::array<uint32_t, 3>{ 0, 0, 0 }));
        for (size_t i = 0; i < items.size(); ++i) {
            EXPECT_EQ(readDeviceBytes(dsts_d[i], caps[i]), items[i].second)
                    << "offset=" << off << " item=" << i;
        }
    }
}

/// Locates the stored quotient payload inside a single-chunk serial divide_by
/// frame minted with checksums as specified, and mutates one quotient element
/// to @p newQuotient so CPU and GPU both see an overflowing quotient.
template <typename T>
std::string makeOverflowingDivideByFrame(
        T divisor,
        T newQuotient,
        bool compressedChecksum,
        bool contentChecksum,
        size_t numElts = 256)
{
    std::vector<T> values(numElts, 0);
    for (size_t i = 0; i < numElts; ++i) {
        values[i] = static_cast<T>((i % 5 + 1) * divisor);
    }
    std::string frame = test::encodeDivideBySerialFrame<T>(
            values, divisor, compressedChecksum, contentChecksum);
    const test::DivideByStreams streams = test::reflectDivideByRun(frame);
    const std::string needle(
            reinterpret_cast<const char*>(streams.quotients.data()),
            streams.quotients.size());
    const size_t pos = frame.find(needle);
    EXPECT_NE(pos, std::string::npos);
    if (pos != std::string::npos) {
        // Mutate the last quotient element to trigger unsigned overflow.
        const size_t eltPos = pos + (numElts - 1) * sizeof(T);
        std::memcpy(frame.data() + eltPos, &newQuotient, sizeof(T));
    }
    return frame;
}

TEST(DecodeDivideByCudaTest,
     EndToEndMixedBatchMalformedHeadersOverflowAndRankOrdering)
{
    // End-to-end mixed batch combining:
    //  0: valid divide_by u32 frame (must decode on GPU)
    //  1: unsupported Bitpack frame (must request CPU fallback, NOT broken)
    //  2: divide_by frame with header mutated to divisor == 0 (broken at
    //     planning -> corruption, cpuFallback_h == 0)
    //  3: divide_by frame with overflowing quotient + content checksum on,
    //     compressed checksum off (planned on GPU; kernel reports corruption
    //     at codec stage, winning over contentChecksumWrong)
    //  4: divide_by frame with overflowing quotient + compressed checksum on
    //     (compressedChecksumWrong at stage 0 wins over divide_by at stage 1)
    //  5: valid divide_by u64 frame (must decode on GPU untouched by failures)
    // Fails if planning/kernel failure classification, CPU fallback flags,
    // ranked failure precedence, or sibling frame outputs break.
    const auto v32 = test::makeDivisibleValues<uint32_t>(512, 13, 61);
    const std::string good32 =
            test::encodeDivideBySerialFrame<uint32_t>(v32, 13);

    // Unsupported codec frame (Bitpack on serial->numeric).
    std::vector<uint32_t> bpVals(1024);
    for (size_t i = 0; i < bpVals.size(); ++i) {
        bpVals[i] = static_cast<uint32_t>(i % 15);
    }
    Compressor bpComp;
    bpComp.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const std::string unsupported = testkit::makeFrameWithGraph(
            bpComp,
            nodes::ConvertSerialToNumLE32{}(bpComp, graphs::Bitpack{}()),
            Input::refSerial(bpVals.data(), bpVals.size() * sizeof(uint32_t)));

    // Frame 2: valid divide_by u8 frame (checksums off) whose 1-byte varint
    // header (divisor = 73) is mutated to 0.
    const auto v8 = test::makeDivisibleValues<uint8_t>(128, 73, 62);
    std::string badDivisorFrame =
            test::encodeDivideBySerialFrame<uint8_t>(v8, 73, false, false);
    {
        const test::DivideByStreams s =
                test::reflectDivideByRun(badDivisorFrame);
        ASSERT_EQ(s.codecHeader.size(), 1u);
        ASSERT_EQ(s.codecHeader[0], std::byte{ 73 });
        // Find the unique codec header byte (divisor 73) before the stored
        // quotients (all quotients are <= 255 / 73 == 3, never 73).
        const std::string qBytes(
                reinterpret_cast<const char*>(s.quotients.data()),
                s.quotients.size());
        const size_t qPos = badDivisorFrame.find(qBytes);
        ASSERT_NE(qPos, std::string::npos);
        const size_t hdrPos =
                badDivisorFrame.rfind(static_cast<char>(73), qPos);
        ASSERT_NE(hdrPos, std::string::npos);
        badDivisorFrame[hdrPos] = 0;
        std::string cpuOut(v8.size(), '\0');
        ASSERT_TRUE(ZL_isError(ZL_decompress(
                cpuOut.data(),
                cpuOut.size(),
                badDivisorFrame.data(),
                badDivisorFrame.size())));
    }

    // Frame 3: overflowing u32 quotient, compressed checksum OFF, content
    // checksum ON -> divide_by (stage 1) beats contentChecksum (stage 0xFFFF).
    const uint32_t overflowQ32 = static_cast<uint32_t>(UINT32_MAX / 11 + 1);
    const std::string overflowWithContentCsum =
            makeOverflowingDivideByFrame<uint32_t>(
                    11, overflowQ32, false, true);
    {
        std::string cpuOut(256 * sizeof(uint32_t), '\0');
        const ZL_Report cpuR = ZL_decompress(
                cpuOut.data(),
                cpuOut.size(),
                overflowWithContentCsum.data(),
                overflowWithContentCsum.size());
        ASSERT_EQ(ZL_errorCode(cpuR), ZL_ErrorCode_node_invalid_input);
    }

    // Frame 4: overflowing u32 quotient, compressed checksum ON ->
    // compressedChecksumWrong (stage 0) beats divide_by (stage 1).
    const std::string overflowWithCompCsum =
            makeOverflowingDivideByFrame<uint32_t>(11, overflowQ32, true, true);
    {
        std::string cpuOut(256 * sizeof(uint32_t), '\0');
        const ZL_Report cpuR = ZL_decompress(
                cpuOut.data(),
                cpuOut.size(),
                overflowWithCompCsum.data(),
                overflowWithCompCsum.size());
        ASSERT_EQ(ZL_errorCode(cpuR), ZL_ErrorCode_compressedChecksumWrong);
    }

    // Frame 5: valid divide_by u64 frame.
    const auto v64 = test::makeDivisibleValues<uint64_t>(512, 997, 63);
    const std::string good64 =
            test::encodeDivideBySerialFrame<uint64_t>(v64, 997);

    struct BatchItem {
        std::string frame;
        size_t cap;
        uint32_t expectedStatus;
        uint32_t expectedCpuFallback;
        std::string expectedOutput;
    };
    const std::vector<BatchItem> items{
        { good32, bytesOf(v32).size(), 0, 0, bytesOf(v32) },
        { unsupported,
          bpVals.size() * sizeof(uint32_t),
          ZL_ErrorCode_temporaryLibraryLimitation,
          ZL_ErrorCode_temporaryLibraryLimitation,
          {} },
        { badDivisorFrame, v8.size(), ZL_ErrorCode_corruption, 0, {} },
        { overflowWithContentCsum,
          256 * sizeof(uint32_t),
          ZL_ErrorCode_corruption,
          0,
          {} },
        { overflowWithCompCsum,
          256 * sizeof(uint32_t),
          ZL_ErrorCode_compressedChecksumWrong,
          0,
          {} },
        { good64, bytesOf(v64).size(), 0, 0, bytesOf(v64) },
    };

    const CudaStream stream;
    std::vector<ZL_GPU_Frame> sources;
    std::vector<DevicePtr<std::byte>> dstBufs;
    std::vector<void*> dsts_d;
    std::vector<size_t> caps;
    for (const BatchItem& item : items) {
        sources.push_back(
                { .src_d   = nullptr,
                  .src_h   = item.frame.data(),
                  .srcSize = item.frame.size() });
        dstBufs.push_back(deviceAlloc<std::byte>(item.cap));
        ZL_CUDA_CHECK(cudaMemsetAsync(
                dstBufs.back().get(), 0x5A, item.cap, stream.get()));
        dsts_d.push_back(dstBufs.back().get());
        caps.push_back(item.cap);
    }
    std::vector<uint32_t> cpuFallback_h(items.size(), 99);
    const DevicePtr<uint64_t> failure_d  = clearedFailureWord();
    const DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(items.size());
    ZL_GPU_DecodeStatus status{ .failure_d       = failure_d.get(),
                                .frameStatuses_d = statuses_d.get(),
                                .cpuFallback_h   = cpuFallback_h.data() };

    const ZL_Report res = ZL_CUDA_decompress(
            dsts_d.data(),
            caps.data(),
            nullptr,
            sources.data(),
            sources.size(),
            &status,
            stream.get());
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));

    ASSERT_FALSE(ZL_isError(res)) << ZL_ErrorCode_toString(ZL_errorCode(res));
    // Frames 0, 3, 4, 5 planned (4 frames); frame 1 needs CPU, frame 2 broken
    // at planning.
    EXPECT_EQ(ZL_validResult(res), 4u);

    const std::vector<uint32_t> statuses_h =
            readDeviceU32s(statuses_d.get(), items.size());
    for (size_t i = 0; i < items.size(); ++i) {
        EXPECT_EQ(statuses_h[i], items[i].expectedStatus) << "frame " << i;
        EXPECT_EQ(cpuFallback_h[i], items[i].expectedCpuFallback)
                << "frame " << i;
        if (items[i].expectedStatus != 0 && items[i].expectedCpuFallback == 0) {
            EXPECT_TRUE(isBrokenFrameCode(statuses_h[i])) << "frame " << i;
        }
    }
    // Lowest broken frame is frame 2 (bad divisor at planning).
    const uint64_t word = readDeviceU64(failure_d.get());
    EXPECT_EQ(ZL_GPU_failureCode(word), ZL_ErrorCode_corruption);
    EXPECT_EQ(ZL_GPU_failureFrameIndex(word), 2u);

    // Valid sibling frames 0 and 5 decoded byte-exact; rejected frames 1 and 2
    // did not touch caller destination buffers.
    EXPECT_EQ(readDeviceBytes(dsts_d[0], caps[0]), items[0].expectedOutput);
    EXPECT_EQ(readDeviceBytes(dsts_d[5], caps[5]), items[5].expectedOutput);
    EXPECT_EQ(
            readDeviceBytes(dsts_d[1], caps[1]), std::string(caps[1], '\x5A'));
    EXPECT_EQ(
            readDeviceBytes(dsts_d[2], caps[2]), std::string(caps[2], '\x5A'));
}

TEST(DecodeDivideByCudaTest,
     DecodesManySmallRunsAndMixedSmallLargeBatchesAcrossAllModes)
{
    // Protects all three device dispatch paths and multi-tile realignment
    // across tile boundaries: (1) a >32-run small batch (all <= 16 KiB), (2) a
    // <=32-run large batch with odd src and odd dst (> 16 KiB), and (3) a >32-
    // run mixed batch combining tiny and large runs with odd alignments plus
    // exact overflow detection inside a multi-tile odd-dst run. Fails if any
    // dispatch mode misroutes tiles, writes past guard sentinels, misaligns a
    // tile seam, or misses overflow.
    const DecodeKernel& kernel           = divideByCudaKernel();
    const std::unique_ptr<Device> device = testkit::makeCurrentCudaTestDevice();

    auto runAndVerify =
            [&](std::vector<std::unique_ptr<DeviceDivideByRun>>& owned,
                const std::vector<std::string>& expected) {
                std::vector<BoundCodecRun> runs;
                runs.reserve(owned.size());
                for (const auto& r : owned) {
                    ASSERT_TRUE(kernel.accepts(r->run.info));
                    runs.push_back(r->run);
                }
                const DevicePtr<uint64_t> failure_d = clearedFailureWord();
                const ZL_Report res                 = testkit::launchRuns(
                        device->unboundStream(),
                        kernel,
                        runs,
                        testkit::withUnreadFrameStatuses(failure_d.get()));
                ASSERT_FALSE(ZL_isError(res))
                        << ZL_ErrorCode_toString(ZL_errorCode(res));
                ZL_CUDA_CHECK(cudaDeviceSynchronize());
                EXPECT_EQ(readDeviceU64(failure_d.get()), 0u);
                for (size_t i = 0; i < owned.size(); ++i) {
                    EXPECT_EQ(owned[i]->download(), expected[i]) << "run " << i;
                    owned[i]->expectGuardsIntact();
                }
            };

    // 1) Small-only batch (> 32 runs, all <= 16 KiB, mixed widths & offsets).
    {
        std::vector<std::unique_ptr<DeviceDivideByRun>> owned;
        std::vector<std::string> expected;
        for (size_t i = 0; i < 48; ++i) {
            const size_t so   = (i * 3) & 15;
            const size_t doff = (i * 5) & 15;
            std::string exp;
            if ((i & 3) == 0) {
                owned.push_back(
                        makeRealDeviceRun<uint8_t>(
                                test::makeDivisibleValues<uint8_t>(
                                        33 + i * 7, 5, 100 + i),
                                5,
                                so,
                                doff,
                                exp));
            } else if ((i & 3) == 1) {
                owned.push_back(
                        makeRealDeviceRun<uint16_t>(
                                test::makeDivisibleValues<uint16_t>(
                                        33 + i * 7, 19, 100 + i),
                                19,
                                so,
                                doff,
                                exp));
            } else if ((i & 3) == 2) {
                owned.push_back(
                        makeRealDeviceRun<uint32_t>(
                                test::makeDivisibleValues<uint32_t>(
                                        33 + i * 7, 131, 100 + i),
                                131,
                                so,
                                doff,
                                exp));
            } else {
                owned.push_back(
                        makeRealDeviceRun<uint64_t>(
                                test::makeDivisibleValues<uint64_t>(
                                        33 + i * 5, 1009, 100 + i),
                                1009,
                                so,
                                doff,
                                exp));
            }
            expected.push_back(std::move(exp));
        }
        runAndVerify(owned, expected);
    }

    // 2) Few large runs (<= 32 runs, > 16 KiB) with separate batches for each
    //    alignment specialization: kAligned16, kElemAlignedDst, and kAny.
    {
        auto makeLargeQuad = [&](size_t inOff, size_t outOff) {
            std::vector<std::unique_ptr<DeviceDivideByRun>> owned;
            std::vector<std::string> expected;
            std::string exp;
            owned.push_back(
                    makeRealDeviceRun<uint8_t>(
                            test::makeDivisibleValues<uint8_t>(70003, 9, 201),
                            9,
                            inOff,
                            outOff,
                            exp));
            expected.push_back(std::move(exp));
            owned.push_back(
                    makeRealDeviceRun<uint16_t>(
                            test::makeDivisibleValues<uint16_t>(35005, 29, 202),
                            29,
                            inOff,
                            outOff,
                            exp));
            expected.push_back(std::move(exp));
            owned.push_back(
                    makeRealDeviceRun<uint32_t>(
                            test::makeDivisibleValues<uint32_t>(20007, 97, 203),
                            97,
                            inOff,
                            outOff,
                            exp));
            expected.push_back(std::move(exp));
            owned.push_back(
                    makeRealDeviceRun<uint64_t>(
                            test::makeDivisibleValues<uint64_t>(
                                    10009, 1009, 204),
                            1009,
                            inOff,
                            outOff,
                            exp));
            expected.push_back(std::move(exp));
            runAndVerify(owned, expected);
        };
        makeLargeQuad(0, 0); // Mode 2 kAligned16
        makeLargeQuad(3, 0); // Mode 2 kElemAlignedDst
        makeLargeQuad(5, 3); // Mode 2 kAny
    }

    // 3) Mixed/many-run batches (> 32 runs with large runs) across all three
    //    Mode 3 alignment policies (kAligned16, kElemAlignedDst, kAny) plus the
    //    one-tile-per-run fast path and Mode 3 odd-dst overflow reporting.
    {
        auto runMode3 = [&](size_t inOff, size_t outOff, size_t largeElts) {
            std::vector<std::unique_ptr<DeviceDivideByRun>> owned;
            std::vector<std::string> expected;
            for (size_t i = 0; i < 40; ++i) {
                std::string exp;
                owned.push_back(
                        makeRealDeviceRun<uint32_t>(
                                test::makeDivisibleValues<uint32_t>(
                                        17 + i * 3, 13, 300 + i),
                                13,
                                inOff,
                                outOff,
                                exp));
                expected.push_back(std::move(exp));
            }
            std::string exp;
            owned.push_back(
                    makeRealDeviceRun<uint32_t>(
                            test::makeDivisibleValues<uint32_t>(
                                    largeElts, 13, 350),
                            13,
                            inOff,
                            outOff,
                            exp));
            expected.push_back(std::move(exp));
            owned.push_back(
                    makeRealDeviceRun<uint64_t>(
                            test::makeDivisibleValues<uint64_t>(
                                    largeElts / 2 + 1, 1009, 352),
                            1009,
                            inOff,
                            outOff,
                            exp));
            expected.push_back(std::move(exp));
            runAndVerify(owned, expected);
        };
        runMode3(0, 0, 25003); // Mode 3 kAligned16 (multi-tile prefix scan)
        runMode3(
                3, 0, 25003); // Mode 3 kElemAlignedDst (multi-tile prefix scan)
        runMode3(5, 7, 25003); // Mode 3 kAny (multi-tile prefix scan)
        // One-tile-per-run Mode 3 batch (> 16 KiB max run, <= 64 KiB tile).
        runMode3(0, 0, 4200);
    }

    // 4) Mode 3 (> 32 runs) overflow inside a multi-tile odd-dst run.
    {
        std::vector<std::unique_ptr<DeviceDivideByRun>> owned;
        std::vector<std::string> expected;
        for (uint32_t i = 0; i < 36; ++i) {
            std::string exp;
            owned.push_back(
                    makeRealDeviceRun<uint32_t>(
                            test::makeDivisibleValues<uint32_t>(
                                    33 + i, 11, 400 + i),
                            11,
                            3,
                            5,
                            exp,
                            i,
                            100u + i));
            expected.push_back(std::move(exp));
        }
        constexpr uint32_t kDiv  = 11;
        constexpr uint32_t kMaxQ = std::numeric_limits<uint32_t>::max() / kDiv;
        constexpr size_t kElts   = 25003;
        std::vector<uint32_t> badQ(kElts, 1);
        badQ[kElts / 2] = kMaxQ + 1;
        std::vector<uint8_t> badBytes(kElts * sizeof(uint32_t));
        std::memcpy(badBytes.data(), badQ.data(), badBytes.size());
        constexpr uint32_t kBadFrame = 36;
        owned.push_back(
                std::make_unique<DeviceDivideByRun>(
                        badBytes,
                        encodeVarint(kDiv),
                        sizeof(uint32_t),
                        kElts,
                        3,
                        5,
                        kBadFrame,
                        200u));

        std::vector<BoundCodecRun> runs;
        runs.reserve(owned.size());
        for (const auto& r : owned) {
            runs.push_back(r->run);
        }
        const DevicePtr<uint64_t> failure_d = clearedFailureWord();
        const DevicePtr<uint32_t> statuses_d =
                deviceAlloc<uint32_t>(owned.size());
        ZL_CUDA_CHECK(cudaMemset(
                statuses_d.get(), 0, owned.size() * sizeof(uint32_t)));
        const FailureOutputs failure{
            .word_d          = failure_d.get(),
            .frameStatuses_d = statuses_d.get(),
        };
        const ZL_Report res = testkit::launchRuns(
                device->unboundStream(), kernel, runs, failure);
        ASSERT_FALSE(ZL_isError(res));
        ZL_CUDA_CHECK(cudaDeviceSynchronize());
        const uint64_t word = readDeviceU64(failure_d.get());
        EXPECT_EQ(ZL_GPU_failureCode(word), ZL_ErrorCode_corruption);
        EXPECT_EQ(ZL_GPU_failureFrameIndex(word), kBadFrame);
        const std::vector<uint32_t> statuses =
                readDeviceU32s(statuses_d.get(), owned.size());
        for (size_t i = 0; i < owned.size(); ++i) {
            EXPECT_EQ(
                    statuses[i],
                    i == kBadFrame
                            ? static_cast<uint32_t>(ZL_ErrorCode_corruption)
                            : 0u);
            owned[i]->expectGuardsIntact();
            if (i != kBadFrame) {
                EXPECT_EQ(owned[i]->download(), expected[i]) << "run " << i;
            }
        }
    }

    // 5) Large multi-tile odd-src + odd-dst overflow boundary checks in both
    //    the shifted-destination vectorized body and scalar tail.
    verifyOverflowThreshold<uint32_t>(11, 3, 5, 25003, 12500);
    verifyOverflowThreshold<uint32_t>(11, 3, 5, 25003, 25002);
    verifyOverflowThreshold<uint64_t>(13, 5, 7, 12005, 6000);
    verifyOverflowThreshold<uint64_t>(13, 5, 7, 12005, 12004);
}

} // namespace
} // namespace openzl::gpu
