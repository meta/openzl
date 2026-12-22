// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/bitpack/bitpack.hpp"
#include "contrib/gpu/src/codecs/bitpack/decode_bitpack_cuda.hpp"
#include "contrib/gpu/src/codecs/bitpack/decode_bitpack_kernel.cuh"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/common/tests/unread_frame_statuses.h"
#include "contrib/gpu/src/device/cuda_device.hpp"
#include "contrib/gpu/testkit/launch_runs.h"
#include "openzl/codecs/bitpack/common_bitpack_kernel.h"
#include "openzl/common/wire_format.h"
#include "openzl/zl_data.h"
#include "openzl/zl_errors.h"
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

struct NumericRun {
    size_t eltWidth = 0;
    int nbBits      = 0;
    size_t numElts  = 0;
    std::vector<uint8_t> values;
    std::vector<uint8_t> packed;
    std::vector<std::byte> header;
};

NumericRun encodeNumeric(
        size_t eltWidth,
        int nbBits,
        size_t n,
        std::mt19937_64& rng,
        bool poisonTailBits = false)
{
    NumericRun run;
    run.eltWidth = eltWidth;
    run.nbBits   = nbBits;
    run.numElts  = n;
    run.values.resize(n * eltWidth);
    const uint64_t mask = bitpackLowMask64(static_cast<uint32_t>(nbBits));
    for (size_t i = 0; i < n; ++i) {
        const uint64_t v = (i == n / 2) ? mask : (rng() & mask);
        std::memcpy(run.values.data() + i * eltWidth, &v, eltWidth);
    }
    run.packed.resize(ZS_bitpackEncodeBound(n, nbBits));
    const size_t written = ZS_bitpackEncode(
            run.packed.data(),
            run.packed.size(),
            run.values.data(),
            n,
            eltWidth,
            nbBits);
    run.packed.resize(written);
    if (poisonTailBits && !run.packed.empty()) {
        const size_t usedTailBits = (n * static_cast<size_t>(nbBits)) % 8u;
        if (usedTailBits != 0u) {
            run.packed.back() |= static_cast<uint8_t>(0xFFu << usedTailBits);
        }
    }
    run.header.push_back(
            std::byte{ static_cast<uint8_t>(
                    (log2OfWidth(eltWidth) << 6)
                    | static_cast<uint8_t>(nbBits - 1)) });
    const size_t extra =
            (run.packed.size() * 8u) / static_cast<size_t>(nbBits) - n;
    if (extra != 0) {
        run.header.push_back(std::byte{ static_cast<uint8_t>(extra) });
    }
    return run;
}

std::vector<uint8_t> coreDecodeNumeric(const NumericRun& run)
{
    std::vector<uint8_t> out(run.numElts * run.eltWidth);
    EXPECT_EQ(
            ZS_bitpackDecode(
                    out.data(),
                    run.numElts,
                    run.eltWidth,
                    run.packed.data(),
                    run.packed.size(),
                    run.nbBits),
            run.packed.size());
    return out;
}

struct DeviceRun {
    size_t packedAt = 0;
    size_t outputAt = 0;
    InputStreamInfo inputInfo{};
    OutputStreamInfo outputInfo{};
    BoundInputStream input{};
    BoundOutputStream output{};
};

/// Places runs into device memory with 0xFF guard bytes before and after each
/// packed stream and 0xA5 guard bytes before and after each output.
class NumericBatch {
   public:
    NumericBatch(
            std::vector<NumericRun> runs,
            size_t packedSkew,
            size_t outputSkew,
            bool varyPackedSkew,
            ZL_StandardTransformID transform =
                    ZL_StandardTransformID_bitpack_int,
            ZL_Type outputType = ZL_Type_numeric)
            : runs_{ std::move(runs) },
              placed_(runs_.size()),
              transform_{ transform }
    {
        size_t packedBytes = 16;
        size_t outputBytes = 16;
        for (size_t r = 0; r < runs_.size(); ++r) {
            DeviceRun& d = placed_[r];
            d.packedAt   = ((packedBytes + 15) / 16) * 16 + packedSkew
                    + (varyPackedSkew ? (r % 8) : 0);
            d.outputAt  = ((outputBytes + 15) / 16) * 16 + outputSkew;
            packedBytes = d.packedAt + runs_[r].packed.size() + 1;
            outputBytes = d.outputAt + runs_[r].values.size() + 1;
        }
        packed_d_  = deviceAlloc<uint8_t>(packedBytes + 16);
        outputs_d_ = deviceAlloc<uint8_t>(outputBytes + 16);
        ZL_CUDA_CHECK(cudaMemset(packed_d_.get(), 0xFF, packedBytes + 16));
        ZL_CUDA_CHECK(cudaMemset(outputs_d_.get(), kGuard, outputBytes + 16));
        for (size_t r = 0; r < runs_.size(); ++r) {
            const NumericRun& run = runs_[r];
            DeviceRun& d          = placed_[r];
            if (!run.packed.empty()) {
                ZL_CUDA_CHECK(cudaMemcpy(
                        packed_d_.get() + d.packedAt,
                        run.packed.data(),
                        run.packed.size(),
                        cudaMemcpyHostToDevice));
            }
            const size_t packed   = run.packed.size();
            const size_t n        = run.numElts;
            const size_t outBytes = run.values.size();
            d.inputInfo           = {
                          .shape            = { ZL_Type_serial, packed, 1 },
                          .availableStorage = { packed, 0 },
            };
            d.outputInfo = {
                .shape       = { outputType, n, run.eltWidth },
                .storageSize = { outBytes, 0 },
            };
            d.input  = { .data_d = n != 0 ? packed_d_.get() + d.packedAt
                                          : nullptr };
            d.output = { .data_d = n != 0 ? outputs_d_.get() + d.outputAt
                                          : nullptr };
            bound_.push_back(
                    { .info    = { .transform = { trt_standard, transform_ },
                                   .frameFormatVersion = ZL_MAX_FORMAT_VERSION,
                                   .codecHeader_h      = run.header,
                                   .inputs             = { &d.inputInfo, 1 },
                                   .outputs            = { &d.outputInfo, 1 } },
                      .inputs  = { &d.input, 1 },
                      .outputs = { &d.output, 1 } });
        }
    }

    NumericBatch(const NumericBatch&)            = delete;
    NumericBatch& operator=(const NumericBatch&) = delete;

    void expectDecodesAsCore() const
    {
        const poly::span<const DecodeKernel> kernels =
                transform_ == ZL_StandardTransformID_bitpack_serial
                ? bitpackSerialCudaKernels()
                : bitpackIntCudaKernels();
        ASSERT_EQ(kernels.size(), 1u);
        for (const BoundCodecRun& run : bound_) {
            ASSERT_TRUE(kernels[0].accepts(run.info));
        }
        const std::unique_ptr<Device> device = makeCurrentCudaDevice();
        const DevicePtr<uint64_t> failure_d  = deviceAlloc<uint64_t>(1);
        ZL_CUDA_CHECK(cudaMemset(failure_d.get(), 0, sizeof(uint64_t)));

        const ZL_Report result = testkit::launchRuns(
                device->defaultStream(),
                kernels[0],
                bound_,
                testkit::withUnreadFrameStatuses(failure_d.get()));
        ZL_CUDA_CHECK(cudaDeviceSynchronize());

        ASSERT_FALSE(ZL_isError(result))
                << ZL_ErrorCode_toString(ZL_errorCode(result));
        uint64_t failure = 0;
        ZL_CUDA_CHECK(cudaMemcpy(
                &failure,
                failure_d.get(),
                sizeof(failure),
                cudaMemcpyDeviceToHost));
        EXPECT_EQ(failure, 0u);
        for (size_t r = 0; r < runs_.size(); ++r) {
            const std::vector<uint8_t> core = coreDecodeNumeric(runs_[r]);
            std::vector<uint8_t> expected;
            expected.reserve(core.size() + 2);
            expected.push_back(kGuard);
            expected.insert(expected.end(), core.begin(), core.end());
            expected.push_back(kGuard);
            std::vector<uint8_t> decoded(expected.size());
            ZL_CUDA_CHECK(cudaMemcpy(
                    decoded.data(),
                    outputs_d_.get() + placed_[r].outputAt - 1,
                    decoded.size(),
                    cudaMemcpyDeviceToHost));
            EXPECT_EQ(decoded, expected)
                    << "run " << r << ": width=" << runs_[r].eltWidth
                    << " bits=" << runs_[r].nbBits << " n=" << runs_[r].numElts;
        }
    }

   private:
    static constexpr uint8_t kGuard = 0xA5;

    std::vector<NumericRun> runs_;
    std::vector<DeviceRun> placed_;
    ZL_StandardTransformID transform_;
    std::vector<BoundCodecRun> bound_;
    DevicePtr<uint8_t> packed_d_;
    DevicePtr<uint8_t> outputs_d_;
};

std::vector<NumericRun> makeAllWidthRuns()
{
    std::mt19937_64 rng{ 28 };
    std::vector<NumericRun> runs;
    // Covers all 120 valid (width, nbBits) pairs across widths 1, 2, 4, and 8
    // in one batched launch, plus multi-slice and empty runs on boundary bit
    // widths.
    for (const size_t width :
         { size_t{ 1 }, size_t{ 2 }, size_t{ 4 }, size_t{ 8 } }) {
        const int maxBits = static_cast<int>(width * 8u);
        for (int nbBits = 1; nbBits <= maxBits; ++nbBits) {
            for (const size_t n : { size_t{ 1 }, size_t{ 9 }, size_t{ 257 } }) {
                runs.push_back(encodeNumeric(width, nbBits, n, rng, true));
            }
            const bool boundary = nbBits == 1 || nbBits == 8
                    || nbBits == maxBits - 1 || nbBits == maxBits
                    || (width == 1 && nbBits == 3)
                    || (width == 2 && nbBits == 13)
                    || (width == 4 && nbBits == 25)
                    || (width == 8 && nbBits == 57);
            if (boundary) {
                for (const size_t n : { size_t{ 0 },
                                        size_t{ 7 },
                                        size_t{ 8 },
                                        size_t{ 5003 } }) {
                    runs.push_back(encodeNumeric(width, nbBits, n, rng, true));
                }
            }
        }
    }
    return runs;
}

TEST(DecodeBitpackCudaTest, DecodesEveryNumericWidthAndBitCountAsCoreDoes)
{
    const NumericBatch batch{ makeAllWidthRuns(), 0, 0, false };
    batch.expectDecodesAsCore();
}

TEST(DecodeBitpackCudaTest, DecodesMisalignedNumericInputsAndOutputsAsCoreDoes)
{
    const NumericBatch batch{ makeAllWidthRuns(), 1, 1, true };
    batch.expectDecodesAsCore();
}

TEST(DecodeBitpackCudaTest, DecodesDirectSlicesWithNonZeroBitOffsets)
{
    // Peels 3- and 7-element slices across an odd-bit-width 64-bit run so
    // slices enter the device kernel with non-zero bitOffset values (1..7).
    std::mt19937_64 rng{ 2801 };
    const NumericRun run                = encodeNumeric(8, 57, 53, rng, true);
    const std::vector<uint8_t> expected = coreDecodeNumeric(run);

    const DevicePtr<uint8_t> src_d =
            deviceAlloc<uint8_t>(run.packed.size() + 16);
    const DevicePtr<uint8_t> dst_d = deviceAlloc<uint8_t>(expected.size() + 16);
    ZL_CUDA_CHECK(cudaMemset(src_d.get(), 0xFF, run.packed.size() + 16));
    ZL_CUDA_CHECK(cudaMemset(dst_d.get(), 0xA5, expected.size() + 16));
    ZL_CUDA_CHECK(cudaMemcpy(
            src_d.get() + 3,
            run.packed.data(),
            run.packed.size(),
            cudaMemcpyHostToDevice));

    BitpackRange rest{
        .src_d     = src_d.get() + 3,
        .srcEnd_d  = src_d.get() + 3 + run.packed.size(),
        .dst_d     = dst_d.get() + 5,
        .bitOffset = 0,
        .nbBits    = static_cast<uint32_t>(run.nbBits),
        .eltWidth  = static_cast<uint32_t>(run.eltWidth),
        .reserved  = 0,
        .nbElts    = run.numElts,
    };
    std::vector<BitpackRange> slices;
    bool seenNonZeroBitOffset = false;
    while (rest.nbElts > 0) {
        const BitpackRange slice =
                rest.peel(slices.size() % 2 == 0 ? size_t{ 3 } : size_t{ 7 });
        seenNonZeroBitOffset = seenNonZeroBitOffset || slice.bitOffset != 0u;
        slices.push_back(slice);
    }
    ASSERT_TRUE(seenNonZeroBitOffset);

    const CudaStream stream;
    const size_t scratchBytes            = slices.size() * sizeof(BitpackRange);
    const DevicePtr<std::byte> scratch_d = deviceAlloc<std::byte>(scratchBytes);
    ASSERT_EQ(
            bitpackDecodeSlices(
                    slices.data(),
                    static_cast<uint32_t>(slices.size()),
                    scratch_d.get(),
                    scratchBytes,
                    stream.get()),
            cudaSuccess);
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));

    std::vector<uint8_t> got(expected.size() + 16);
    ZL_CUDA_CHECK(cudaMemcpy(
            got.data(), dst_d.get(), got.size(), cudaMemcpyDeviceToHost));
    std::vector<uint8_t> expectedBuf(expected.size() + 16, 0xA5);
    std::memcpy(expectedBuf.data() + 5, expected.data(), expected.size());
    EXPECT_EQ(got, expectedBuf);
}

TEST(DecodeBitpackCudaTest, RejectsOverflowingSliceCountsAndInvalidScratch)
{
    const poly::span<const DecodeKernel> kernels = bitpackIntCudaKernels();
    ASSERT_EQ(kernels.size(), 1u);
    const DecodeKernel& kernel = kernels[0];

    const std::array<ShardMeasure, 2> shards{ {
            { .scratch = { .numDescriptors =
                                   std::numeric_limits<uint32_t>::max() } },
            { .scratch = { .numDescriptors = 1 } },
    } };
    BatchChoices choices{};
    EXPECT_EQ(
            ZL_errorCode(kernel.choose(shards, choices)),
            ZL_ErrorCode_temporaryLibraryLimitation);

    const std::array<std::byte, 1> header{ std::byte{ 0x07 } };
    const InputStreamInfo hugeIn{
        .shape            = { ZL_Type_serial, size_t{ 1 } << 47, 1 },
        .availableStorage = { size_t{ 1 } << 47, 0 },
    };
    const OutputStreamInfo hugeOut{
        .shape       = { ZL_Type_numeric, size_t{ 1 } << 47, 1 },
        .storageSize = { size_t{ 1 } << 47, 0 },
    };
    const CodecRunInfo hugeRun{
        .transform = { trt_standard, ZL_StandardTransformID_bitpack_int },
        .frameFormatVersion = ZL_MAX_FORMAT_VERSION,
        .codecHeader_h      = header,
        .inputs             = { &hugeIn, 1 },
        .outputs            = { &hugeOut, 1 },
    };
    ShardMeasure measure{};
    EXPECT_EQ(
            ZL_errorCode(kernel.measure({ &hugeRun, 1 }, measure)),
            ZL_ErrorCode_temporaryLibraryLimitation);

    const BitpackRange dummy{};
    const CudaStream stream;
    const DevicePtr<std::byte> scratch_d =
            deviceAlloc<std::byte>(sizeof(BitpackRange) + 8);
    EXPECT_EQ(
            bitpackDecodeSlices(
                    &dummy, 1, nullptr, sizeof(BitpackRange), stream.get()),
            cudaErrorInvalidValue);
    EXPECT_EQ(
            bitpackDecodeSlices(
                    &dummy,
                    1,
                    scratch_d.get(),
                    sizeof(BitpackRange) - 1,
                    stream.get()),
            cudaErrorInvalidValue);
    EXPECT_EQ(
            bitpackDecodeSlices(
                    &dummy,
                    1,
                    scratch_d.get() + 1,
                    sizeof(BitpackRange),
                    stream.get()),
            cudaErrorInvalidValue);
}

std::vector<NumericRun> makeAllSerialRuns()
{
    std::mt19937_64 rng{ 27 };
    std::vector<NumericRun> runs;
    for (int nbBits = 1; nbBits <= 8; ++nbBits) {
        for (const size_t n : { size_t{ 0 },
                                size_t{ 1 },
                                size_t{ 7 },
                                size_t{ 8 },
                                size_t{ 9 },
                                size_t{ 100003 } }) {
            runs.push_back(encodeNumeric(1, nbBits, n, rng, true));
        }
    }
    return runs;
}

TEST(DecodeBitpackCudaTest, DecodesEverySerialBitCountAsCoreDoes)
{
    const NumericBatch batch{
        makeAllSerialRuns(), 0, 0, false, ZL_StandardTransformID_bitpack_serial,
        ZL_Type_serial
    };
    batch.expectDecodesAsCore();
}

TEST(DecodeBitpackCudaTest, DecodesMisalignedSerialRunsAsCoreDoes)
{
    const NumericBatch batch{
        makeAllSerialRuns(), 1, 1, true, ZL_StandardTransformID_bitpack_serial,
        ZL_Type_serial
    };
    batch.expectDecodesAsCore();
}

} // namespace
} // namespace openzl::gpu
