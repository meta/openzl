// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/float_deconstruct/decode_float_deconstruct_cuda.hpp"
#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_f16.hpp"
#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_f32.hpp"
#include "contrib/gpu/src/codecs/float_deconstruct/tests/bf16_test_frames.h"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/common/tests/unread_frame_statuses.h"
#include "contrib/gpu/src/device/cuda_backend.hpp"
#include "contrib/gpu/src/device/decode_dispatch.hpp"
#include "contrib/gpu/testkit/cuda_test_device.h"
#include "contrib/gpu/testkit/launch_runs.h"
#include "openzl/codecs/float_deconstruct/decode_float_deconstruct_kernel.h"
#include "openzl/common/wire_format.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

constexpr std::byte kSentinel{ 0xA5 };

struct Bf16Tag {};
struct F32Tag {};
struct F16Tag {};

template <typename Tag>
struct DeviceRunTraits;

template <>
struct DeviceRunTraits<Bf16Tag> {
    using Word                             = uint16_t;
    static constexpr size_t kSignFracWidth = 1;
    static poly::span<const std::byte> header()
    {
        return test::kBf16Header;
    }
    static std::vector<uint16_t> makeValues(size_t numElts, unsigned seed)
    {
        return test::makeBf16Values(numElts, seed);
    }
    static test::FloatDeconStreams encode(const std::vector<uint16_t>& values)
    {
        return test::encodeBf16(values);
    }
};

template <>
struct DeviceRunTraits<F32Tag> {
    using Word                             = uint32_t;
    static constexpr size_t kSignFracWidth = kF32SignFracBytes;
    static poly::span<const std::byte> header()
    {
        return test::kF32Header;
    }
    static std::vector<uint32_t> makeValues(size_t numElts, unsigned seed)
    {
        return test::makeF32Values(numElts, seed);
    }
    static test::FloatDeconStreams encode(const std::vector<uint32_t>& values)
    {
        return test::encodeF32(values);
    }
};

template <>
struct DeviceRunTraits<F16Tag> {
    using Word                             = uint16_t;
    static constexpr size_t kSignFracWidth = kF16SignFracBytes;
    static poly::span<const std::byte> header()
    {
        return test::kF16Header;
    }
    static std::vector<uint16_t> makeValues(size_t numElts, unsigned seed)
    {
        return test::makeF16Values(numElts, seed);
    }
    static test::FloatDeconStreams encode(const std::vector<uint16_t>& values)
    {
        return test::encodeF16(values);
    }
};

/**
 * A run of @p Tag elements whose streams and output live on the device, each at
 * a chosen byte offset, so that tests control alignment. Not movable, because
 * the run points into its own members.
 */
template <typename Tag>
struct DeviceRun {
    using Traits                           = DeviceRunTraits<Tag>;
    using Word                             = typename Traits::Word;
    static constexpr size_t kSignFracWidth = Traits::kSignFracWidth;

    DeviceRun(
            const std::vector<Word>& values,
            size_t signFracOffset,
            size_t exponentOffset,
            size_t outputByteOffset)
            : DeviceRun(
                      Traits::encode(values),
                      values.size(),
                      signFracOffset,
                      exponentOffset,
                      outputByteOffset)
    {
    }

    DeviceRun(
            const std::vector<Word>& values,
            size_t inputOffset,
            size_t outputByteOffset)
            : DeviceRun(values, inputOffset, inputOffset, outputByteOffset)
    {
    }

    DeviceRun(
            const test::FloatDeconStreams& streams,
            size_t count,
            size_t signFracOffset,
            size_t exponentOffset,
            size_t outputByteOffset)
            : numElts{ count }, outputOffset{ outputByteOffset }
    {
        signFrac_d = upload(streams.signFrac, signFracOffset);
        exponent_d = upload(streams.exponent, exponentOffset);
        if (outputBytes() + outputByteOffset > 0) {
            output_d = deviceAlloc<std::byte>(outputBytes() + outputByteOffset);
            ZL_CUDA_CHECK(cudaMemset(
                    output_d.get(),
                    std::to_integer<int>(kSentinel),
                    outputBytes() + outputByteOffset));
        }

        inputInfo[0] = {
            .shape            = { ZL_Type_struct, numElts, kSignFracWidth },
            .availableStorage = { streams.signFrac.size(), 0 },
        };
        inputInfo[1] = {
            .shape            = { ZL_Type_serial, numElts, 1 },
            .availableStorage = { streams.exponent.size(), 0 },
        };
        outputInfo[0] = {
            .shape       = { ZL_Type_numeric, numElts, sizeof(Word) },
            .storageSize = { outputBytes(), 0 },
        };
        inputs[0]  = { .data_d = signFrac_d.get() != nullptr
                               ? signFrac_d.get() + signFracOffset
                               : nullptr };
        inputs[1]  = { .data_d = exponent_d.get() != nullptr
                               ? exponent_d.get() + exponentOffset
                               : nullptr };
        outputs[0] = { .data_d = output_d.get() != nullptr
                               ? output_d.get() + outputOffset
                               : nullptr };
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

    DeviceRun(const DeviceRun&)            = delete;
    DeviceRun& operator=(const DeviceRun&) = delete;

    std::vector<Word> download() const
    {
        std::vector<Word> output(numElts);
        if (outputBytes() > 0) {
            ZL_CUDA_CHECK(cudaMemcpy(
                    output.data(),
                    output_d.get() + outputOffset,
                    outputBytes(),
                    cudaMemcpyDeviceToHost));
        }
        return output;
    }

    void expectPrefixUntouched() const
    {
        if (outputOffset == 0) {
            return;
        }
        std::vector<std::byte> prefix(outputOffset);
        ZL_CUDA_CHECK(cudaMemcpy(
                prefix.data(),
                output_d.get(),
                outputOffset,
                cudaMemcpyDeviceToHost));
        EXPECT_EQ(prefix, std::vector<std::byte>(outputOffset, kSentinel));
    }

    size_t numElts;
    size_t outputOffset;
    DevicePtr<std::byte> signFrac_d;
    DevicePtr<std::byte> exponent_d;
    DevicePtr<std::byte> output_d;
    std::array<InputStreamInfo, 2> inputInfo{};
    std::array<OutputStreamInfo, 1> outputInfo{};
    std::array<BoundInputStream, 2> inputs{};
    std::array<BoundOutputStream, 1> outputs{};
    BoundCodecRun run{};

   private:
    size_t outputBytes() const
    {
        return numElts * sizeof(Word);
    }

    static DevicePtr<std::byte> upload(
            const std::vector<uint8_t>& bytes,
            size_t offset)
    {
        if (bytes.size() + offset == 0) {
            return {};
        }
        DevicePtr<std::byte> buffer_d =
                deviceAlloc<std::byte>(bytes.size() + offset);
        if (!bytes.empty()) {
            ZL_CUDA_CHECK(cudaMemcpy(
                    buffer_d.get() + offset,
                    bytes.data(),
                    bytes.size(),
                    cudaMemcpyHostToDevice));
        }
        return buffer_d;
    }
};

/** Runs of the given sizes and offsets, and the values each must decode to. */
template <typename Tag>
struct RunBatch {
    using Word = typename DeviceRunTraits<Tag>::Word;

    RunBatch(
            const std::vector<size_t>& sizes,
            const std::vector<size_t>& signFracOffsets,
            const std::vector<size_t>& exponentOffsets,
            size_t outputOffset)
    {
        for (size_t i = 0; i < sizes.size(); ++i) {
            values.push_back(
                    DeviceRunTraits<Tag>::makeValues(
                            sizes[i], static_cast<unsigned>(i + 20)));
            devices.push_back(
                    std::make_unique<DeviceRun<Tag>>(
                            values.back(),
                            signFracOffsets[i],
                            exponentOffsets[i],
                            outputOffset));
            runs.push_back(devices.back()->run);
        }
    }

    RunBatch(
            const std::vector<size_t>& sizes,
            const std::vector<size_t>& inputOffsets,
            size_t outputOffset)
            : RunBatch(sizes, inputOffsets, inputOffsets, outputOffset)
    {
    }

    void expectDecoded() const
    {
        for (size_t i = 0; i < values.size(); ++i) {
            devices[i]->expectPrefixUntouched();
            EXPECT_EQ(devices[i]->download(), values[i]) << "run " << i;
        }
    }

    std::vector<std::vector<Word>> values;
    std::vector<std::unique_ptr<DeviceRun<Tag>>> devices;
    std::vector<BoundCodecRun> runs;
};

using Bf16Batch = RunBatch<Bf16Tag>;
using F32Batch  = RunBatch<F32Tag>;
using F16Batch  = RunBatch<F16Tag>;

const DecodeKernel& kernelNamed(const char* name)
{
    const auto kernels = floatDeconstructCudaKernels();
    for (const DecodeKernel& kernel : kernels) {
        if (std::string{ kernel.name } == name) {
            return kernel;
        }
    }
    ADD_FAILURE() << "missing kernel " << name;
    return kernels.front();
}

const std::vector<size_t> kUnevenSizes{ 50000, 1, 200000, 12345, 7 };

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

ZL_Report decodeBatch(
        const DecodeKernel& kernel,
        poly::span<const BoundCodecRun> runs)
{
    const std::unique_ptr<Device> device = testkit::makeCurrentCudaTestDevice();
    const DevicePtr<uint64_t> failure_d  = clearedFailureWord();
    ZL_Report const result               = testkit::launchRuns(
            device->unboundStream(),
            kernel,
            runs,
            testkit::withUnreadFrameStatuses(failure_d.get()));
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    EXPECT_EQ(failureWordOf(failure_d), 0u);
    return result;
}

TEST(DecodeFloatDeconstructCudaTest, ListsOneKernelForEachElementType)
{
    // Dispatch chooses kernels from floatDeconstructCudaKernels(). Fails if
    // any float_deconstruct element type is missing or renamed.
    std::vector<std::string> names;
    const auto kernels = floatDeconstructCudaKernels();
    for (const DecodeKernel& kernel : kernels) {
        names.emplace_back(kernel.name);
    }

    const std::vector<std::string> expected{ "float_deconstruct.bf16.cuda",
                                             "float_deconstruct.f32.cuda",
                                             "float_deconstruct.f16.cuda" };
    EXPECT_EQ(names, expected);
}

TEST(DecodeFloatDeconstructCudaTest, DecodesAnAlignedBatchThroughTheInterface)
{
    // Fresh device allocations take the 4-element bf16 vector path. Fails if
    // the standalone bf16 DecodeKernel rejects aligned runs or writes wrong
    // values.
    const DecodeKernel& kernel = kernelNamed("float_deconstruct.bf16.cuda");
    const Bf16Batch batch{ kUnevenSizes, { 0, 0, 0, 0, 0 }, 0 };
    for (const BoundCodecRun& run : batch.runs) {
        ASSERT_TRUE(kernel.accepts(run.info));
    }

    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, batch.runs)));

    batch.expectDecoded();
}

TEST(DecodeFloatDeconstructCudaTest, DecodesSingleRunFastPathForAllTypes)
{
    // A single-run launch passes its descriptor by value without a device
    // scratch upload, selecting the aligned or skewed single-run kernel for f32
    // and f16. Fails if any single-run kernel decodes wrong values or
    // overwrites prefix bytes.
    const Bf16Batch bf16{ { 65537 }, { 0 }, 0 };
    const F32Batch f32Aligned{ { 65537 }, { 0 }, 0 };
    const F32Batch f32Skewed{ { 65537 }, { 1 }, { 2 }, 4 };
    const F16Batch f16Aligned{ { 65537 }, { 0 }, 0 };
    const F16Batch f16Skewed{ { 65537 }, { 1 }, { 3 }, 2 };

    ASSERT_FALSE(ZL_isError(decodeBatch(
            kernelNamed("float_deconstruct.bf16.cuda"), bf16.runs)));
    ASSERT_FALSE(ZL_isError(decodeBatch(
            kernelNamed("float_deconstruct.f32.cuda"), f32Aligned.runs)));
    ASSERT_FALSE(ZL_isError(decodeBatch(
            kernelNamed("float_deconstruct.f32.cuda"), f32Skewed.runs)));
    ASSERT_FALSE(ZL_isError(decodeBatch(
            kernelNamed("float_deconstruct.f16.cuda"), f16Aligned.runs)));
    ASSERT_FALSE(ZL_isError(decodeBatch(
            kernelNamed("float_deconstruct.f16.cuda"), f16Skewed.runs)));

    bf16.expectDecoded();
    f32Aligned.expectDecoded();
    f32Skewed.expectDecoded();
    f16Aligned.expectDecoded();
    f16Skewed.expectDecoded();
}

TEST(DecodeFloatDeconstructCudaTest, DecodesRunsWithMisalignedAddresses)
{
    // Stored inputs in a frame can start at any byte offset and outputs can
    // start at any 2-byte boundary. Fails if misaligned bf16 runs take the
    // vector path or decode wrong values.
    const DecodeKernel& kernel = kernelNamed("float_deconstruct.bf16.cuda");
    const Bf16Batch batch{ kUnevenSizes, { 1, 2, 3, 1, 0 }, 2 };

    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, batch.runs)));

    batch.expectDecoded();
}

TEST(DecodeFloatDeconstructCudaTest, RejectsAnOddDestinationBeforeLaunching)
{
    // The bf16 kernel stores 2-byte values, so describe must reject an odd
    // destination address before launching. Fails if the kernel launches or
    // writes into the destination buffer.
    const DecodeKernel& kernel = kernelNamed("float_deconstruct.bf16.cuda");
    const Bf16Batch batch{ { 1000 }, { 0 }, 1 };

    ZL_Report const result = decodeBatch(kernel, batch.runs);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
    std::vector<std::byte> output(1000 * sizeof(uint16_t));
    ZL_CUDA_CHECK(cudaMemcpy(
            output.data(),
            batch.devices[0]->output_d.get() + 1,
            output.size(),
            cudaMemcpyDeviceToHost));
    EXPECT_EQ(output, std::vector<std::byte>(output.size(), kSentinel));
}

TEST(DecodeFloatDeconstructCudaTest, RejectsSliceCountOverUint32MaxInChoose)
{
    // Choose checks that both merged descriptor counts and merged tile counts
    // fit in 32 bits. Fails if choose lets either count overflow UINT32_MAX.
    const DecodeKernel& kernel = kernelNamed("float_deconstruct.bf16.cuda");
    const std::array<ShardMeasure, 2> tooManyRuns{
        ShardMeasure{
                .scratch = { .numDescriptors =
                                     std::numeric_limits<uint32_t>::max() } },
        ShardMeasure{ .scratch = { .numDescriptors = 1 } },
    };
    BatchChoices choices;
    EXPECT_EQ(
            ZL_errorCode(kernel.choose(tooManyRuns, choices)),
            ZL_ErrorCode_allocation);

    ShardMeasure maxTiles{};
    maxTiles.scratch.numDescriptors = 1;
    maxTiles.values[0]              = std::numeric_limits<uint32_t>::max();
    ShardMeasure oneMoreTile{};
    oneMoreTile.scratch.numDescriptors = 1;
    oneMoreTile.values[0]              = 1;
    const std::array<ShardMeasure, 2> tooManyTiles{ maxTiles, oneMoreTile };
    EXPECT_EQ(
            ZL_errorCode(kernel.choose(tooManyTiles, choices)),
            ZL_ErrorCode_allocation);
}

TEST(DecodeFloatDeconstructCudaTest, RejectsARunOverTheSliceLimitInMeasure)
{
    // One launch indexes tiles with 32 bits, so an accepted run needing more
    // than UINT32_MAX tiles must fail in measure with
    // temporaryLibraryLimitation on every float_deconstruct kernel. Fails if
    // measure accepts the run and defers failure to launch.
    constexpr size_t kHugeElts =
            (static_cast<size_t>(std::numeric_limits<uint32_t>::max()) + 1u)
            * 16384u;
    struct Case {
        const char* name;
        poly::span<const std::byte> header;
        size_t signFracWidth;
        size_t eltWidth;
    };
    const std::array<Case, 3> cases{
        Case{ "float_deconstruct.bf16.cuda", test::kBf16Header, 1, 2 },
        Case{ "float_deconstruct.f32.cuda",
              test::kF32Header,
              kF32SignFracBytes,
              4 },
        Case{ "float_deconstruct.f16.cuda",
              test::kF16Header,
              kF16SignFracBytes,
              2 },
    };
    for (const Case& c : cases) {
        const DecodeKernel& kernel = kernelNamed(c.name);
        std::array<InputStreamInfo, 2> inputs{};
        inputs[0] = {
            .shape            = { ZL_Type_struct, kHugeElts, c.signFracWidth },
            .availableStorage = { kHugeElts * c.signFracWidth, 0 },
        };
        inputs[1] = {
            .shape            = { ZL_Type_serial, kHugeElts, 1 },
            .availableStorage = { kHugeElts, 0 },
        };
        std::array<OutputStreamInfo, 1> outputs{};
        outputs[0] = {
            .shape       = { ZL_Type_numeric, kHugeElts, c.eltWidth },
            .storageSize = { kHugeElts * c.eltWidth, 0 },
        };
        const CodecRunInfo run{
            .transform          = { trt_standard,
                                    ZL_StandardTransformID_float_deconstruct },
            .frameFormatVersion = ZL_MAX_FORMAT_VERSION,
            .codecHeader_h      = c.header,
            .inputs             = inputs,
            .outputs            = outputs,
        };
        ASSERT_TRUE(kernel.accepts(run)) << c.name;

        ShardMeasure measure;
        ZL_Report const result = kernel.measure({ &run, 1 }, measure);
        EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_temporaryLibraryLimitation)
                << c.name;
    }
}

TEST(DecodeFloatDeconstructCudaTest, IgnoresAnErrorThatTheCallerLeftPending)
{
    // The launcher must not read or clear cudaGetLastError(), so a caller's
    // pending (non-sticky) CUDA error stays untouched and does not poison a
    // clean decode launch. Only a build that links one CUDA runtime (such as
    // opt or CMake) observes a launcher reading or clearing the pending error.
    // Fails if launch reports an error or clears it.
    const DecodeKernel& kernel = kernelNamed("float_deconstruct.bf16.cuda");
    const Bf16Batch batch{ { 1000 }, { 0 }, 0 };
    const std::unique_ptr<Device> device = testkit::makeCurrentCudaTestDevice();
    ASSERT_NE(device, nullptr);
    const DevicePtr<uint64_t> failure_d = clearedFailureWord();
    const FailureOutputs failure =
            testkit::withUnreadFrameStatuses(failure_d.get());
    EXPECT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);
    ASSERT_EQ(cudaPeekAtLastError(), cudaErrorInvalidDevice);

    ZL_Report const result = testkit::launchRuns(
            device->unboundStream(), kernel, batch.runs, failure);

    EXPECT_FALSE(ZL_isError(result));
    EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidDevice);
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    batch.expectDecoded();
    EXPECT_EQ(failureWordOf(failure_d), 0u);
}

TEST(DecodeFloatDeconstructCudaTest, DecodesAnAlignedF32Batch)
{
    // Fresh allocations take the 4-element f32 vector path, and an empty run in
    // the same batch must be skipped cleanly. Fails if the kernel rejects
    // aligned f32 runs or unpacks 24-bit signFrac words wrongly.
    const DecodeKernel& kernel = kernelNamed("float_deconstruct.f32.cuda");
    const std::vector<size_t> sizes{ 50000, 0, 1, 200000, 12345, 7 };
    const F32Batch batch{ sizes, { 0, 0, 0, 0, 0, 0 }, 0 };
    for (const BoundCodecRun& run : batch.runs) {
        ASSERT_TRUE(kernel.accepts(run.info));
    }

    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, batch.runs)));

    batch.expectDecoded();
}

TEST(DecodeFloatDeconstructCudaTest, DecodesMisalignedF32Runs)
{
    // The f32 aligned vector path requires 4-byte aligned inputs and a 16-byte
    // aligned destination; other runs take the peeled skewed path. Fails if any
    // skewed input or 4-/8-byte aligned destination decodes a wrong value or
    // overwrites prefix bytes.
    const DecodeKernel& kernel = kernelNamed("float_deconstruct.f32.cuda");
    const F32Batch skewedInputs{
        kUnevenSizes, { 1, 2, 3, 1, 0 }, { 0, 1, 2, 3, 1 }, 0
    };
    const F32Batch outputOffset8{ kUnevenSizes, { 0, 0, 0, 0, 0 }, 8 };
    const F32Batch outputOffset4{ kUnevenSizes, { 0, 0, 0, 0, 0 }, 4 };

    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, skewedInputs.runs)));
    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, outputOffset8.runs)));
    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, outputOffset4.runs)));

    skewedInputs.expectDecoded();
    outputOffset8.expectDecoded();
    outputOffset4.expectDecoded();
}

TEST(DecodeFloatDeconstructCudaTest,
     RejectsAMisalignedF32DestinationBeforeLaunching)
{
    // The f32 kernel stores 4-byte values, so describe must reject a 2-byte
    // aligned destination before launching. Fails if the kernel launches or
    // writes into the destination buffer.
    const DecodeKernel& kernel = kernelNamed("float_deconstruct.f32.cuda");
    const F32Batch batch{ { 1000 }, { 0 }, 2 };

    ZL_Report const result = decodeBatch(kernel, batch.runs);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
    std::vector<std::byte> output(1000 * sizeof(uint32_t));
    ZL_CUDA_CHECK(cudaMemcpy(
            output.data(),
            batch.devices[0]->output_d.get() + 2,
            output.size(),
            cudaMemcpyDeviceToHost));
    EXPECT_EQ(output, std::vector<std::byte>(output.size(), kSentinel));
}

TEST(DecodeFloatDeconstructCudaTest, DecodesAll65536F16BitPatternsWithCpuParity)
{
    // Exhaustively verifies every 16-bit IEEE 754 binary16 bit pattern (all
    // normals, subnormals, +-0, +-inf, and signaling/quiet NaNs) across the
    // scalar decodeF16Elt helper, the aligned 8-element GPU path (separate
    // launch), and the skewed peeled-vector GPU path (separate launch) against
    // core's CPU decoder. Fails if any path mis-shifts or canonicalizes bits.
    std::vector<uint16_t> allPatterns(65536);
    for (size_t i = 0; i < allPatterns.size(); ++i) {
        allPatterns[i] = static_cast<uint16_t>(i);
    }
    const test::FloatDeconStreams encoded = test::encodeF16(allPatterns);
    ASSERT_EQ(encoded.exponent.size(), allPatterns.size());
    ASSERT_EQ(encoded.signFrac.size(), allPatterns.size() * kF16SignFracBytes);
    std::vector<uint16_t> cpuDecoded(allPatterns.size());
    FLTDECON_float16_deconstruct_decode(
            cpuDecoded.data(),
            encoded.exponent.data(),
            encoded.signFrac.data(),
            allPatterns.size());
    ASSERT_EQ(cpuDecoded, allPatterns);

    for (size_t i = 0; i < allPatterns.size(); ++i) {
        EXPECT_EQ(
                decodeF16Elt(
                        encoded.exponent[i],
                        readF16SignFrac(encoded.signFrac.data() + i * 2)),
                cpuDecoded[i])
                << "scalar pattern " << i;
    }

    const DecodeKernel& kernel = kernelNamed("float_deconstruct.f16.cuda");
    const DeviceRun<F16Tag> aligned{ encoded, allPatterns.size(), 0, 0, 0 };
    const DeviceRun<F16Tag> skewed{ encoded, allPatterns.size(), 1, 3, 2 };
    ASSERT_TRUE(kernel.accepts(aligned.run.info));
    ASSERT_TRUE(kernel.accepts(skewed.run.info));

    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, { &aligned.run, 1 })));
    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, { &skewed.run, 1 })));

    EXPECT_EQ(aligned.download(), cpuDecoded);
    skewed.expectPrefixUntouched();
    EXPECT_EQ(skewed.download(), cpuDecoded);
}

TEST(DecodeFloatDeconstructCudaTest, MatchesCpuOnNonCanonicalF16UnusedBits)
{
    // Core's FLTDECON_float16_deconstruct_decode does not mask unused upper
    // bits in exponent (bits 5..7) or signFrac (bits 11..15). The aligned GPU
    // path and skewed GPU path (launched separately) must match core
    // bit-for-bit on arbitrary stream bytes. Fails if either path diverges.
    constexpr size_t kNumElts = 4099;
    test::FloatDeconStreams raw;
    raw.exponent.resize(kNumElts);
    raw.signFrac.resize(kNumElts * kF16SignFracBytes);
    for (size_t i = 0; i < kNumElts; ++i) {
        raw.exponent[i]         = static_cast<uint8_t>((i * 37 + 0xA0) & 0xFFu);
        const uint16_t sf       = static_cast<uint16_t>((i * 257 + 0xF800u));
        raw.signFrac[2 * i]     = static_cast<uint8_t>(sf & 0xFFu);
        raw.signFrac[2 * i + 1] = static_cast<uint8_t>(sf >> 8);
    }
    std::vector<uint16_t> cpuDecoded(kNumElts);
    FLTDECON_float16_deconstruct_decode(
            cpuDecoded.data(),
            raw.exponent.data(),
            raw.signFrac.data(),
            kNumElts);

    const DecodeKernel& kernel = kernelNamed("float_deconstruct.f16.cuda");
    const DeviceRun<F16Tag> aligned{ raw, kNumElts, 0, 0, 0 };
    const DeviceRun<F16Tag> misaligned{ raw, kNumElts, 2, 1, 2 };

    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, { &aligned.run, 1 })));
    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, { &misaligned.run, 1 })));

    EXPECT_EQ(aligned.download(), cpuDecoded);
    misaligned.expectPrefixUntouched();
    EXPECT_EQ(misaligned.download(), cpuDecoded);
}

TEST(DecodeFloatDeconstructCudaTest, DecodesAnAlignedF16Batch)
{
    // Fresh allocations take the 8-element f16 vector path, and an empty run in
    // the same batch must be skipped cleanly. Fails if the kernel rejects
    // aligned f16 runs, mishandles 0-element runs, or unpacks signFrac wrongly.
    const DecodeKernel& kernel = kernelNamed("float_deconstruct.f16.cuda");
    const std::vector<size_t> sizes{ 50000, 0, 1, 200000, 12345, 7 };
    const F16Batch batch{ sizes, { 0, 0, 0, 0, 0, 0 }, 0 };
    for (const BoundCodecRun& run : batch.runs) {
        ASSERT_TRUE(kernel.accepts(run.info));
    }

    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, batch.runs)));

    batch.expectDecoded();
}

TEST(DecodeFloatDeconstructCudaTest, DecodesMisalignedF16Runs)
{
    // The f16 aligned path requires an 8-byte aligned exponent and 16-byte
    // aligned signFrac and destination; all other runs take the peeled skewed
    // path. Covers exact boundary offsets (exp +4, sf +8, dst +8) as well as
    // odd/2-byte/4-byte offsets. Fails if any misaligned run takes the aligned
    // path, decodes a wrong value, or overwrites prefix bytes.
    const DecodeKernel& kernel = kernelNamed("float_deconstruct.f16.cuda");
    const F16Batch expBoundary{
        kUnevenSizes, { 0, 0, 0, 0, 0 }, { 4, 4, 4, 4, 4 }, 0
    };
    const F16Batch sfBoundary{
        kUnevenSizes, { 8, 8, 8, 8, 8 }, { 0, 0, 0, 0, 0 }, 0
    };
    const F16Batch dstBoundary8{ kUnevenSizes, { 0, 0, 0, 0, 0 }, 8 };
    const F16Batch skewedInputs{
        kUnevenSizes, { 4, 1, 2, 0, 3 }, { 0, 0, 1, 2, 3 }, 0
    };
    const F16Batch outputOffset2{ kUnevenSizes, { 0, 0, 0, 0, 0 }, 2 };
    const F16Batch outputOffset4{ kUnevenSizes, { 0, 0, 0, 0, 0 }, 4 };
    const F16Batch allMisaligned{
        kUnevenSizes, { 1, 3, 2, 1, 3 }, { 3, 1, 2, 0, 1 }, 2
    };

    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, expBoundary.runs)));
    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, sfBoundary.runs)));
    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, dstBoundary8.runs)));
    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, skewedInputs.runs)));
    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, outputOffset2.runs)));
    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, outputOffset4.runs)));
    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, allMisaligned.runs)));

    expBoundary.expectDecoded();
    sfBoundary.expectDecoded();
    dstBoundary8.expectDecoded();
    skewedInputs.expectDecoded();
    outputOffset2.expectDecoded();
    outputOffset4.expectDecoded();
    allMisaligned.expectDecoded();
}

TEST(DecodeFloatDeconstructCudaTest, RejectsAnOddF16DestinationBeforeLaunching)
{
    // The f16 kernel stores 2-byte values, so describe must reject an odd
    // destination address before launching. Fails if the kernel launches or
    // writes into the destination buffer.
    const DecodeKernel& kernel = kernelNamed("float_deconstruct.f16.cuda");
    const F16Batch batch{ { 1000 }, { 0 }, 1 };

    ZL_Report const result = decodeBatch(kernel, batch.runs);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
    std::vector<std::byte> output(1000 * sizeof(uint16_t));
    ZL_CUDA_CHECK(cudaMemcpy(
            output.data(),
            batch.devices[0]->output_d.get() + 1,
            output.size(),
            cudaMemcpyDeviceToHost));
    EXPECT_EQ(output, std::vector<std::byte>(output.size(), kSentinel));
}

TEST(DecodeFloatDeconstructCudaTest, SplitsBf16F32AndF16RunsIntoThreeBatches)
{
    // A wave containing bf16, f32, and f16 float_deconstruct runs must split
    // into one shard per element type and decode each shard independently.
    // Fails if any kernel accepts another type or writes to the wrong output.
    const Bf16Batch bf16{ { 50000, 7 }, { 0, 0 }, 0 };
    const F32Batch f32{ { 30000, 12345 }, { 0, 0 }, 0 };
    const F16Batch f16{ { 40000, 999 }, { 0, 0 }, 0 };
    const std::vector<BoundCodecRun> runs{
        bf16.runs[0], f32.runs[0], f16.runs[0],
        bf16.runs[1], f16.runs[1], f32.runs[1],
    };
    std::vector<CodecRunInfo> infos;
    for (const BoundCodecRun& run : runs) {
        infos.push_back(run.info);
    }
    const std::unique_ptr<Device> device = testkit::makeCurrentCudaTestDevice();
    ASSERT_NE(device, nullptr);
    std::vector<DecodeShard> shards;

    ASSERT_FALSE(ZL_isError(
            chooseDecodeShards(device->kernelTable(), infos, shards)));

    ASSERT_EQ(shards.size(), 3);
    EXPECT_EQ(
            std::string{ shards[0].kernel->name },
            "float_deconstruct.bf16.cuda");
    EXPECT_EQ(shards[0].runs, (std::vector<size_t>{ 0, 3 }));
    EXPECT_EQ(
            std::string{ shards[1].kernel->name },
            "float_deconstruct.f32.cuda");
    EXPECT_EQ(shards[1].runs, (std::vector<size_t>{ 1, 5 }));
    EXPECT_EQ(
            std::string{ shards[2].kernel->name },
            "float_deconstruct.f16.cuda");
    EXPECT_EQ(shards[2].runs, (std::vector<size_t>{ 2, 4 }));
    for (const DecodeShard& shard : shards) {
        std::vector<BoundCodecRun> shardRuns;
        for (const size_t i : shard.runs) {
            shardRuns.push_back(runs[i]);
        }
        ASSERT_FALSE(ZL_isError(decodeBatch(*shard.kernel, shardRuns)));
    }
    bf16.expectDecoded();
    f32.expectDecoded();
    f16.expectDecoded();
}

TEST(DecodeFloatDeconstructCudaTest, DecodesF32SpecialBitPatternsWithCpuParity)
{
    // Verifies IEEE 754 binary32 special bit patterns (+-0, subnormals, +-inf,
    // signaling and quiet NaNs) on the aligned path (separate launch) and on
    // skewed paths whose post-peel sfSkew and expSkew are both non-zero against
    // core's CPU decoder. Fails if bit rotation or realignment alters any bits.
    std::vector<uint32_t> values{
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007FFFFFu,
        0x807FFFFFu, 0x00800000u, 0x3F800000u, 0xBF800000u, 0x7F7FFFFFu,
        0xFF7FFFFFu, 0x7F800000u, 0xFF800000u, 0x7F800001u, 0x7FC00000u,
        0x7FFFFFFFu, 0xFF800001u, 0xFFC00000u, 0xFFFFFFFFu,
    };
    for (size_t i = values.size(); i < 521; ++i) {
        values.push_back(static_cast<uint32_t>(i * 0x9E3779B9u));
    }
    const test::FloatDeconStreams encoded = test::encodeF32(values);
    ASSERT_EQ(encoded.exponent.size(), values.size());
    ASSERT_EQ(encoded.signFrac.size(), values.size() * kF32SignFracBytes);
    std::vector<uint32_t> cpuDecoded(values.size());
    FLTDECON_float32_deconstruct_decode(
            cpuDecoded.data(),
            encoded.exponent.data(),
            encoded.signFrac.data(),
            values.size());
    ASSERT_EQ(cpuDecoded, values);

    const DecodeKernel& kernel = kernelNamed("float_deconstruct.f32.cuda");
    const DeviceRun<F32Tag> aligned{ encoded, values.size(), 0, 0, 0 };
    // Non-zero post-peel sfSkew and expSkew:
    //   dst 0 (head 0): expSkew = 2, sfSkew = 1
    //   dst 8 (head 2): expSkew = (1+2)&3 = 3, sfSkew = (3+6)&3 = 1
    const DeviceRun<F32Tag> skewed{ encoded, values.size(), 1, 2, 0 };
    const DeviceRun<F32Tag> dst8{ encoded, values.size(), 3, 1, 8 };
    const std::array<BoundCodecRun, 2> skewedRuns{ skewed.run, dst8.run };

    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, { &aligned.run, 1 })));
    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, skewedRuns)));

    EXPECT_EQ(aligned.download(), cpuDecoded);
    EXPECT_EQ(skewed.download(), cpuDecoded);
    dst8.expectPrefixUntouched();
    EXPECT_EQ(dst8.download(), cpuDecoded);
}

TEST(DecodeFloatDeconstructCudaTest,
     DecodesF16AndF32EdgeSizesAcrossSkewsAndDispatchPaths)
{
    // Exercises exact head/tail boundaries across the 32-thread group,
    // 128-thread group, and warp-tiled skewed launch regimes, verifying both
    // decoded values and untouched leading sentinel bytes before dst_d. Fails
    // if peeled vector bounds miscompute edges or overwrite bytes before dst_d.
    const std::vector<size_t> smallSizes{
        0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 255, 256, 257
    };
    const std::vector<size_t> medSizes{ 0, 1, 7, 513, 1023, 1024, 4095, 4096 };
    std::vector<size_t> jaggedSizes{ 20481 };
    for (size_t i = 0; i < 40; ++i) {
        jaggedSizes.push_back(i % 19);
    }

    auto makeOffsets = [](size_t n, size_t step, size_t mod) {
        std::vector<size_t> out(n);
        for (size_t i = 0; i < n; ++i) {
            out[i] = (i % mod) * step;
        }
        return out;
    };

    const DecodeKernel& f16Kernel = kernelNamed("float_deconstruct.f16.cuda");
    const F16Batch f16Small{ smallSizes,
                             makeOffsets(smallSizes.size(), 1, 4),
                             makeOffsets(smallSizes.size(), 1, 3),
                             2 };
    const F16Batch f16Med{ medSizes,
                           makeOffsets(medSizes.size(), 3, 4),
                           makeOffsets(medSizes.size(), 1, 4),
                           4 };
    const F16Batch f16Jagged{ jaggedSizes,
                              makeOffsets(jaggedSizes.size(), 1, 4),
                              makeOffsets(jaggedSizes.size(), 2, 4),
                              6 };
    ASSERT_FALSE(ZL_isError(decodeBatch(f16Kernel, f16Small.runs)));
    ASSERT_FALSE(ZL_isError(decodeBatch(f16Kernel, f16Med.runs)));
    ASSERT_FALSE(ZL_isError(decodeBatch(f16Kernel, f16Jagged.runs)));
    f16Small.expectDecoded();
    f16Med.expectDecoded();
    f16Jagged.expectDecoded();

    const DecodeKernel& f32Kernel = kernelNamed("float_deconstruct.f32.cuda");
    const F32Batch f32Small{ smallSizes,
                             makeOffsets(smallSizes.size(), 1, 4),
                             makeOffsets(smallSizes.size(), 1, 3),
                             4 };
    const F32Batch f32Med{ medSizes,
                           makeOffsets(medSizes.size(), 3, 4),
                           makeOffsets(medSizes.size(), 1, 4),
                           8 };
    const F32Batch f32Jagged{ jaggedSizes,
                              makeOffsets(jaggedSizes.size(), 1, 4),
                              makeOffsets(jaggedSizes.size(), 2, 4),
                              12 };
    ASSERT_FALSE(ZL_isError(decodeBatch(f32Kernel, f32Small.runs)));
    ASSERT_FALSE(ZL_isError(decodeBatch(f32Kernel, f32Med.runs)));
    ASSERT_FALSE(ZL_isError(decodeBatch(f32Kernel, f32Jagged.runs)));
    f32Small.expectDecoded();
    f32Med.expectDecoded();
    f32Jagged.expectDecoded();
}

TEST(DecodeFloatDeconstructCudaTest,
     DecodesAlignedF16MultiRunBatchWithIntermediateTileSize)
{
    // A multi-run aligned f16 batch whose total element count picks an
    // intermediate tile size between kMinTileElts and kMaxTileElts must keep
    // every tile 16-byte aligned for uint2/uint4 loads and stores. Fails with
    // misaligned address or wrong values if tileElts is not a multiple of 8.
    const DecodeKernel& kernel = kernelNamed("float_deconstruct.f16.cuda");
    const F16Batch batch{ { 1500000, 1500000 }, { 0, 0 }, 0 };

    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, batch.runs)));

    batch.expectDecoded();
}

} // namespace
} // namespace openzl::gpu
