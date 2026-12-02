// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/float_deconstruct/decode_float_deconstruct_cuda.hpp"
#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_f32.hpp"
#include "contrib/gpu/src/codecs/float_deconstruct/tests/float_deconstruct_test_frames.h"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/device/cuda_device.hpp"
#include "contrib/gpu/testkit/launch_runs.h"
#include "openzl/common/wire_format.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

constexpr std::byte kSentinel{ 0xA5 };

/**
 * One run of @p Word elements (bf16 or f32) whose encoded streams and output
 * live on the device, each at a chosen byte offset from an allocation, so that
 * tests control alignment. Not movable, because the run points into its own
 * members.
 */
template <typename Word>
struct DeviceRun {
    static constexpr bool kIsBf16          = sizeof(Word) == sizeof(uint16_t);
    static constexpr size_t kSignFracWidth = kIsBf16 ? 1 : kF32SignFracBytes;

    DeviceRun(
            const std::vector<Word>& values,
            size_t inputOffset,
            size_t outputOffset)
            : numElts{ values.size() }, outputOffset{ outputOffset }
    {
        const test::FloatDeconStreams streams = encode(values);
        signFrac_d = upload(streams.signFrac, inputOffset);
        exponent_d = upload(streams.exponent, inputOffset);
        output_d   = deviceAlloc<std::byte>(outputBytes() + outputOffset);
        ZL_CUDA_CHECK(cudaMemset(
                output_d.get(),
                std::to_integer<int>(kSentinel),
                outputBytes() + outputOffset));

        inputInfo[0] = {
            .shape            = { ZL_Type_struct, numElts, kSignFracWidth },
            .availableStorage = { numElts * kSignFracWidth, 0 },
        };
        inputInfo[1] = {
            .shape            = { ZL_Type_serial, numElts, 1 },
            .availableStorage = { numElts, 0 },
        };
        outputInfo[0] = {
            .shape       = { ZL_Type_numeric, numElts, sizeof(Word) },
            .storageSize = { outputBytes(), 0 },
        };
        inputs[0]  = { .data_d = signFrac_d.get() + inputOffset };
        inputs[1]  = { .data_d = exponent_d.get() + inputOffset };
        outputs[0] = { .data_d = output_d.get() + outputOffset };
        run        = {
                   .info    = { .transform          = { trt_standard,
                                                        ZL_StandardTransformID_float_deconstruct },
                                .frameFormatVersion = ZL_MAX_FORMAT_VERSION,
                                .codecHeader_h      = kIsBf16
                                             ? poly::span<const std::byte>{ test::kBf16Header }
                                             : poly::span<const std::byte>{ test::kF32Header },
                                .inputs             = inputInfo,
                                .outputs            = outputInfo },
                   .inputs  = inputs,
                   .outputs = outputs,
        };
    }

    static test::FloatDeconStreams encode(const std::vector<uint16_t>& values)
    {
        return test::encodeBf16(values);
    }

    static test::FloatDeconStreams encode(const std::vector<uint32_t>& values)
    {
        return test::encodeF32(values);
    }

    DeviceRun(const DeviceRun&)            = delete;
    DeviceRun& operator=(const DeviceRun&) = delete;

    std::vector<Word> download() const
    {
        std::vector<Word> output(numElts);
        ZL_CUDA_CHECK(cudaMemcpy(
                output.data(),
                output_d.get() + outputOffset,
                outputBytes(),
                cudaMemcpyDeviceToHost));
        return output;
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
        DevicePtr<std::byte> buffer_d =
                deviceAlloc<std::byte>(bytes.size() + offset);
        ZL_CUDA_CHECK(cudaMemcpy(
                buffer_d.get() + offset,
                bytes.data(),
                bytes.size(),
                cudaMemcpyHostToDevice));
        return buffer_d;
    }
};

const DecodeKernel& kernelNamed(const std::string& name)
{
    for (const DecodeKernel& kernel : floatDeconstructCudaKernels()) {
        if (kernel.name == name) {
            return kernel;
        }
    }
    throw std::runtime_error("no kernel named " + name);
}

/**
 * Decodes @p runs as one batch with @p kernel on the default stream of the
 * current device, and waits.
 */
ZL_Report decodeBatch(
        const DecodeKernel& kernel,
        poly::span<const BoundCodecRun> runs)
{
    const std::unique_ptr<Device> device = makeCurrentCudaDevice();
    ZL_Report const result =
            testkit::launchRuns(device->defaultStream(), kernel, runs);
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    return result;
}

/** Runs of the given sizes and offsets, and the values each must decode to. */
template <typename Word>
struct RunBatch {
    RunBatch(
            const std::vector<size_t>& sizes,
            const std::vector<size_t>& inputOffsets,
            size_t outputOffset)
    {
        for (size_t i = 0; i < sizes.size(); ++i) {
            values.push_back(
                    makeValues(sizes[i], static_cast<unsigned>(i + 20)));
            devices.push_back(
                    std::make_unique<DeviceRun<Word>>(
                            values.back(), inputOffsets[i], outputOffset));
            runs.push_back(devices.back()->run);
        }
    }

    void expectDecoded() const
    {
        for (size_t i = 0; i < values.size(); ++i) {
            EXPECT_EQ(devices[i]->download(), values[i]) << "run " << i;
        }
    }

    static std::vector<Word> makeValues(size_t numElts, unsigned seed)
    {
        if constexpr (DeviceRun<Word>::kIsBf16) {
            return test::makeBf16Values(numElts, seed);
        } else {
            return test::makeF32Values(numElts, seed);
        }
    }

    std::vector<std::vector<Word>> values;
    std::vector<std::unique_ptr<DeviceRun<Word>>> devices;
    std::vector<BoundCodecRun> runs;
};

using Bf16Batch = RunBatch<uint16_t>;
using F32Batch  = RunBatch<uint32_t>;

const std::vector<size_t> kUnevenSizes{ 50000, 1, 200000, 12345, 7 };

TEST(DecodeFloatDeconstructCudaTest, DecodesAnAlignedBatch)
{
    // Runs on fresh allocations take the vector path. This fails if the kernel
    // rejects such a run, or decodes a value that differs from the one
    // compressed.
    const DecodeKernel& kernel = kernelNamed("float_deconstruct.bf16.cuda");
    const Bf16Batch batch{ kUnevenSizes, { 0, 0, 0, 0, 0 }, 0 };
    for (const BoundCodecRun& run : batch.runs) {
        ASSERT_TRUE(kernel.accepts(run.info));
    }

    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, batch.runs)));
    ZL_CUDA_CHECK(cudaDeviceSynchronize());

    batch.expectDecoded();
}

TEST(DecodeFloatDeconstructCudaTest, DecodesMisalignedRuns)
{
    // Inputs stored in a frame start at any offset, and a later chunk's output
    // can start at any 2-byte boundary. This fails if the kernel rejects such a
    // run, or if a misaligned slice takes the vector path.
    const DecodeKernel& kernel = kernelNamed("float_deconstruct.bf16.cuda");
    const Bf16Batch batch{ kUnevenSizes, { 1, 3, 2, 1, 3 }, 2 };
    for (const BoundCodecRun& run : batch.runs) {
        ASSERT_TRUE(kernel.accepts(run.info));
    }

    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, batch.runs)));
    ZL_CUDA_CHECK(cudaDeviceSynchronize());

    batch.expectDecoded();
}

TEST(DecodeFloatDeconstructCudaTest, DecodesAMixedBatchInOneCall)
{
    // Aligned runs take the vector path and misaligned ones the element path,
    // inside one launch. This fails if a run is dropped or decoded into another
    // run's output.
    const DecodeKernel& kernel = kernelNamed("float_deconstruct.bf16.cuda");
    const Bf16Batch batch{ kUnevenSizes, { 0, 3, 0, 1, 2 }, 0 };

    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, batch.runs)));
    ZL_CUDA_CHECK(cudaDeviceSynchronize());

    batch.expectDecoded();
}

TEST(DecodeFloatDeconstructCudaTest,
     DecodesRunsWhoseOnlyMisalignedAddressIsTheDestination)
{
    // The inputs are aligned, and each output starts 2 bytes into its
    // allocation. This fails if the destination is not checked before the
    // vector path, whose 8-byte stores would then be misaligned.
    const DecodeKernel& kernel = kernelNamed("float_deconstruct.bf16.cuda");
    const Bf16Batch batch{ kUnevenSizes, { 0, 0, 0, 0, 0 }, 2 };

    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, batch.runs)));
    ZL_CUDA_CHECK(cudaDeviceSynchronize());

    batch.expectDecoded();
}

TEST(DecodeFloatDeconstructCudaTest, IgnoresAnErrorThatTheCallerLeftPending)
{
    // This fails if the launch reports an error that the caller left pending
    // as its own, or clears it. A dev build links a separate CUDA runtime, with
    // its own pending error, into each library, so only a build with one
    // runtime, such as opt, can catch that.
    const DecodeKernel& kernel = kernelNamed("float_deconstruct.bf16.cuda");
    const Bf16Batch batch{ { 1000 }, { 0 }, 0 };
    const std::unique_ptr<Device> device = makeCurrentCudaDevice();
    ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);

    ZL_Report const result =
            testkit::launchRuns(device->defaultStream(), kernel, batch.runs);

    EXPECT_FALSE(ZL_isError(result));
    EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidDevice);
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    batch.expectDecoded();
}

TEST(DecodeFloatDeconstructCudaTest, RejectsAnOddDestinationBeforeLaunching)
{
    // The kernel stores bf16 values with 2-byte stores, which need an even
    // address. The layout never gives an odd one. This fails if a caller that
    // breaks that rule gets a launch, or anything is written to its output.
    const DecodeKernel& kernel = kernelNamed("float_deconstruct.bf16.cuda");
    const Bf16Batch batch{ { 1000 }, { 0 }, 1 };

    ZL_Report const result = decodeBatch(kernel, batch.runs);
    ZL_CUDA_CHECK(cudaDeviceSynchronize());

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
    std::vector<std::byte> output(1000 * sizeof(uint16_t));
    ZL_CUDA_CHECK(cudaMemcpy(
            output.data(),
            batch.devices[0]->output_d.get() + 1,
            output.size(),
            cudaMemcpyDeviceToHost));
    EXPECT_EQ(output, std::vector<std::byte>(output.size(), kSentinel));
}

TEST(DecodeFloatDeconstructCudaTest, ListsOneKernelForEachElementType)
{
    // This fails if an element type loses its kernel, or the order changes.
    std::vector<std::string> names;
    for (const DecodeKernel& kernel : floatDeconstructCudaKernels()) {
        names.emplace_back(kernel.name);
    }

    const std::vector<std::string> expected{ "float_deconstruct.bf16.cuda",
                                             "float_deconstruct.f32.cuda" };
    EXPECT_EQ(names, expected);
}

TEST(DecodeFloatDeconstructCudaTest, DecodesAnAlignedF32Batch)
{
    // Runs on fresh allocations take the vector path. This fails if the f32
    // kernel rejects such a run, or decodes a value that differs from the one
    // compressed.
    const DecodeKernel& kernel = kernelNamed("float_deconstruct.f32.cuda");
    const F32Batch batch{ kUnevenSizes, { 0, 0, 0, 0, 0 }, 0 };
    for (const BoundCodecRun& run : batch.runs) {
        ASSERT_TRUE(kernel.accepts(run.info));
    }

    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, batch.runs)));

    batch.expectDecoded();
}

TEST(DecodeFloatDeconstructCudaTest, DecodesMisalignedF32Runs)
{
    // Inputs stored in a frame start at any offset, and a later chunk's output
    // can start at any 4-byte boundary. This fails if a misaligned slice
    // takes the vector path, whose 16-byte stores need a 16-byte boundary.
    const DecodeKernel& kernel = kernelNamed("float_deconstruct.f32.cuda");
    const F32Batch batch{ kUnevenSizes, { 1, 3, 2, 0, 3 }, 4 };

    ASSERT_FALSE(ZL_isError(decodeBatch(kernel, batch.runs)));

    batch.expectDecoded();
}

TEST(DecodeFloatDeconstructCudaTest,
     RejectsAnF32DestinationThatIsNot4ByteAligned)
{
    // The f32 kernel stores whole 4-byte values. This fails if a destination
    // that the layout never gives is launched, or anything is written to it.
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

TEST(DecodeFloatDeconstructCudaTest, SplitsBf16AndF32RunsIntoTwoBatches)
{
    // One wave can hold float_deconstruct runs of both element types. Each
    // type has its own kernel, so the device makes one batch for each. This
    // fails if the runs share a batch, if a run lands in the other type's
    // batch, or if either batch decodes wrong values.
    const Bf16Batch bf16{ { 50000, 7 }, { 0, 0 }, 0 };
    const F32Batch f32{ { 30000, 12345 }, { 0, 0 }, 0 };
    const std::vector<BoundCodecRun> runs{
        bf16.runs[0], f32.runs[0], bf16.runs[1], f32.runs[1]
    };
    std::vector<CodecRunInfo> infos;
    for (const BoundCodecRun& run : runs) {
        infos.push_back(run.info);
    }
    const std::unique_ptr<Device> device = makeCurrentCudaDevice();
    ASSERT_NE(device, nullptr);
    std::vector<DecodeBatch> batches;

    ASSERT_FALSE(ZL_isError(device->chooseDecodeBatches(infos, batches)));

    ASSERT_EQ(batches.size(), 2);
    EXPECT_EQ(
            std::string{ batches[0].kernel->name },
            "float_deconstruct.bf16.cuda");
    EXPECT_EQ(batches[0].runs, (std::vector<size_t>{ 0, 2 }));
    EXPECT_EQ(
            std::string{ batches[1].kernel->name },
            "float_deconstruct.f32.cuda");
    EXPECT_EQ(batches[1].runs, (std::vector<size_t>{ 1, 3 }));
    for (const DecodeBatch& batch : batches) {
        std::vector<BoundCodecRun> batchRuns;
        for (const size_t i : batch.runs) {
            batchRuns.push_back(runs[i]);
        }
        ASSERT_FALSE(ZL_isError(decodeBatch(*batch.kernel, batchRuns)));
    }
    bf16.expectDecoded();
    f32.expectDecoded();
}

} // namespace
} // namespace openzl::gpu
