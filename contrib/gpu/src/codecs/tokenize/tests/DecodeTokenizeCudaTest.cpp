// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/tokenize/decode_tokenize_cuda.hpp"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/common/tests/unread_frame_statuses.h"
#include "contrib/gpu/src/device/cuda_device.hpp"
#include "contrib/gpu/testkit/launch_runs.h"
#include "openzl/codecs/tokenize/decode_tokenize_kernel.h"
#include "openzl/common/wire_format.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

/// A failure word in device memory that holds 0 before any later work starts.
DevicePtr<uint64_t> clearedFailureWord()
{
    DevicePtr<uint64_t> failure_d = deviceAlloc<uint64_t>(1);
    ZL_CUDA_CHECK(cudaMemset(failure_d.get(), 0, sizeof(uint64_t)));
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    return failure_d;
}

/// The value of the failure word at @p failure_d, after the device is idle.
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

/// One tokenize codec: its transform, its stream type, and its kernels.
struct Scheme {
    const char* name;
    ZL_StandardTransformID transform;
    ZL_Type type;
    poly::span<const DecodeKernel> (*kernels)();
};

const Scheme kNumeric{ "tokenize_numeric",
                       ZL_StandardTransformID_tokenize_numeric,
                       ZL_Type_numeric,
                       tokenizeNumericCudaKernels };
const Scheme kFixed{ "tokenize_fixed",
                     ZL_StandardTransformID_tokenize_fixed,
                     ZL_Type_struct,
                     tokenizeFixedCudaKernels };

/// The two stored streams of one run, and its element and index widths.
struct TokenizeRun {
    const Scheme* scheme;
    size_t eltWidth;
    size_t idxWidth;
    size_t alphabetSize;
    std::vector<uint8_t> alphabet;
    std::vector<uint8_t> indices;

    size_t numElts() const
    {
        return indices.size() / idxWidth;
    }
};

/**
 * A run of @p numElts random indices into a random alphabet of
 * @p alphabetSize elements. Every 97th index is past the alphabet. A run of
 * more than 2 indices has one index at the largest value of its width. A run
 * of more than 3 indices wider than 1 byte also has an index past the
 * alphabet whose low half is inside it.
 */
TokenizeRun randomRun(
        const Scheme& scheme,
        size_t eltWidth,
        size_t idxWidth,
        size_t alphabetSize,
        size_t numElts,
        std::mt19937_64& rng)
{
    TokenizeRun run{ &scheme,
                     eltWidth,
                     idxWidth,
                     alphabetSize,
                     std::vector<uint8_t>(alphabetSize * eltWidth),
                     std::vector<uint8_t>(numElts * idxWidth) };
    for (uint8_t& b : run.alphabet) {
        b = (uint8_t)rng();
    }
    const uint64_t maxIndex = idxWidth == 8
            ? ~uint64_t{ 0 }
            : (uint64_t{ 1 } << (8 * idxWidth)) - 1;
    for (size_t i = 0; i < numElts; ++i) {
        uint64_t index = alphabetSize == 0 ? 0 : rng() % alphabetSize;
        if (i % 97 == 96) {
            index = alphabetSize + rng() % 3;
        }
        if (i == numElts / 2 && numElts > 2) {
            index = maxIndex;
        }
        if (i == numElts / 2 + 1 && numElts > 3 && idxWidth > 1) {
            index = (uint64_t{ 1 } << (8 * idxWidth - 1)) + 1;
        }
        for (size_t b = 0; b < idxWidth; ++b) {
            run.indices[i * idxWidth + b] = (uint8_t)(index >> (8 * b));
        }
    }
    return run;
}

/// What core's ZS_tokenizeDecode writes for @p run.
std::vector<uint8_t> coreDecode(const TokenizeRun& run)
{
    std::vector<uint8_t> out(run.numElts() * run.eltWidth);
    EXPECT_TRUE(ZS_tokenizeDecode(
            out.data(),
            run.alphabet.data(),
            run.alphabetSize,
            run.indices.data(),
            run.numElts(),
            run.eltWidth,
            run.idxWidth));
    return out;
}

/// Byte offsets of each run's streams past a 16-byte boundary of their
/// device buffers.
struct Skews {
    size_t alphabet = 0;
    size_t indices  = 0;
    size_t output   = 0;
};

/// The device placement of one run. The run's spans point into it, so it must
/// not move once a batch takes its address.
struct DeviceRun {
    size_t alphabetAt = 0;
    size_t indicesAt  = 0;
    size_t outputAt   = 0;
    std::array<InputStreamInfo, 2> inputInfos{};
    OutputStreamInfo outputInfo{};
    std::array<BoundInputStream, 2> inputs{};
    BoundOutputStream output{};
};

/**
 * One batch of tokenize runs of one scheme in three device buffers: the
 * alphabets, the indices, and the outputs. A numeric output skews by a
 * multiple of its width, as the layout aligns numbers. Each output is
 * followed by one guard byte.
 */
class TokenizeBatch {
   public:
    TokenizeBatch(
            const Scheme& scheme,
            std::vector<TokenizeRun> runs,
            Skews skews)
            : scheme_{ scheme }, runs_{ std::move(runs) }, placed_(runs_.size())
    {
        size_t alphabetBytes = 0;
        size_t indicesBytes  = 0;
        size_t outputBytes   = 0;
        for (size_t r = 0; r < runs_.size(); ++r) {
            const TokenizeRun& run  = runs_[r];
            DeviceRun& d            = placed_[r];
            const size_t outputSkew = scheme.type == ZL_Type_numeric
                    ? skews.output * run.eltWidth
                    : skews.output;
            d.alphabetAt  = (alphabetBytes + 15) / 16 * 16 + skews.alphabet;
            d.indicesAt   = (indicesBytes + 15) / 16 * 16 + skews.indices;
            d.outputAt    = (outputBytes + 15) / 16 * 16 + outputSkew;
            alphabetBytes = d.alphabetAt + run.alphabet.size();
            indicesBytes  = d.indicesAt + run.indices.size();
            outputBytes   = d.outputAt + run.numElts() * run.eltWidth + 1;
        }
        alphabets_d_ = deviceAlloc<uint8_t>(alphabetBytes + 1);
        indices_d_   = deviceAlloc<uint8_t>(indicesBytes + 1);
        outputs_d_   = deviceAlloc<uint8_t>(outputBytes);
        ZL_CUDA_CHECK(cudaMemset(outputs_d_.get(), kGuard, outputBytes));
        for (size_t r = 0; r < runs_.size(); ++r) {
            const TokenizeRun& run = runs_[r];
            DeviceRun& d           = placed_[r];
            copyToDevice(alphabets_d_.get() + d.alphabetAt, run.alphabet);
            copyToDevice(indices_d_.get() + d.indicesAt, run.indices);
            d.inputInfos = {
                InputStreamInfo{
                        .shape            = { scheme.type,
                                              run.alphabetSize,
                                              run.eltWidth },
                        .availableStorage = { run.alphabet.size(), 0 },
                },
                InputStreamInfo{
                        .shape            = { ZL_Type_numeric,
                                              run.numElts(),
                                              run.idxWidth },
                        .availableStorage = { run.indices.size(), 0 },
                },
            };
            d.outputInfo = {
                .shape       = { scheme.type, run.numElts(), run.eltWidth },
                .storageSize = { run.numElts() * run.eltWidth, 0 },
            };
            d.inputs = {
                BoundInputStream{ .data_d = alphabets_d_.get() + d.alphabetAt },
                BoundInputStream{ .data_d = indices_d_.get() + d.indicesAt },
            };
            d.output = { .data_d = outputs_d_.get() + d.outputAt };
            bound_.push_back(
                    { .info = { .transform = { trt_standard, scheme.transform },
                                .frameFormatVersion = ZL_MAX_FORMAT_VERSION,
                                .codecHeader_h      = {},
                                .inputs             = d.inputInfos,
                                .outputs            = { &d.outputInfo, 1 } },
                      .inputs  = d.inputs,
                      .outputs = { &d.output, 1 } });
        }
    }

    TokenizeBatch(const TokenizeBatch&)            = delete;
    TokenizeBatch& operator=(const TokenizeBatch&) = delete;

    /**
     * Decodes the batch with the scheme's one CUDA kernel, and checks each
     * output against core's, and its guard byte.
     */
    void expectDecodesAsCore() const
    {
        const poly::span<const DecodeKernel> kernels = scheme_.kernels();
        ASSERT_EQ(kernels.size(), 1) << scheme_.name;
        for (const BoundCodecRun& run : bound_) {
            ASSERT_TRUE(kernels[0].accepts(run.info))
                    << scheme_.name << ", " << run.info.inputs[0].shape.eltWidth
                    << "-byte elements";
        }
        const std::unique_ptr<Device> device = makeCurrentCudaDevice();

        const DevicePtr<uint64_t> failure_d = clearedFailureWord();

        const ZL_Report result = testkit::launchRuns(
                device->defaultStream(),
                kernels[0],
                bound_,
                testkit::withUnreadFrameStatuses(failure_d.get()));
        ZL_CUDA_CHECK(cudaDeviceSynchronize());

        // Every index decodes, so the kernel reports no failure.
        EXPECT_EQ(failureWordOf(failure_d), 0u) << scheme_.name;

        ASSERT_FALSE(ZL_isError(result))
                << scheme_.name << ": "
                << ZL_ErrorCode_toString(ZL_errorCode(result));
        for (size_t r = 0; r < runs_.size(); ++r) {
            std::vector<uint8_t> expected = coreDecode(runs_[r]);
            expected.push_back(kGuard);
            std::vector<uint8_t> decoded(expected.size());
            ZL_CUDA_CHECK(cudaMemcpy(
                    decoded.data(),
                    outputs_d_.get() + placed_[r].outputAt,
                    decoded.size(),
                    cudaMemcpyDeviceToHost));
            EXPECT_EQ(decoded, expected)
                    << scheme_.name << ", run " << r << ": "
                    << runs_[r].numElts() << " indices of " << runs_[r].idxWidth
                    << " bytes into " << runs_[r].alphabetSize
                    << " elements of " << runs_[r].eltWidth << " bytes";
        }
    }

   private:
    static constexpr uint8_t kGuard = 0xA5;

    static void copyToDevice(uint8_t* dst_d, const std::vector<uint8_t>& src)
    {
        ZL_CUDA_CHECK(cudaMemcpy(
                dst_d, src.data(), src.size(), cudaMemcpyHostToDevice));
    }

    const Scheme& scheme_;
    std::vector<TokenizeRun> runs_;
    std::vector<DeviceRun> placed_;
    std::vector<BoundCodecRun> bound_;
    DevicePtr<uint8_t> alphabets_d_;
    DevicePtr<uint8_t> indices_d_;
    DevicePtr<uint8_t> outputs_d_;
};

/**
 * Runs of @p scheme for each element width of @p eltWidths and each index
 * width: an empty run with an empty alphabet, short runs that end inside a
 * vector step, and a run that spans many slices.
 */
std::vector<TokenizeRun> runsOf(
        const Scheme& scheme,
        const std::vector<size_t>& eltWidths)
{
    std::mt19937_64 rng{ 36 };
    std::vector<TokenizeRun> runs;
    for (const size_t eltWidth : eltWidths) {
        runs.push_back(randomRun(scheme, eltWidth, 1, 0, 0, rng));
        for (const size_t idxWidth : { 1, 2, 4, 8 }) {
            const size_t alphabetSize = idxWidth == 1 ? 200 : 300;
            for (const size_t n : { 1, 3, 5, 100003 }) {
                runs.push_back(randomRun(
                        scheme, eltWidth, idxWidth, alphabetSize, n, rng));
            }
        }
    }
    runs.push_back(randomRun(scheme, eltWidths.front(), 4, 70000, 300001, rng));
    return runs;
}

const std::vector<size_t> kNumericWidths{ 1, 2, 4, 8 };
const std::vector<size_t> kFixedWidths{ 1, 2, 3, 4, 5, 8, 12, 16, 33 };

TEST(DecodeTokenizeCudaTest, DecodesEveryWidthAsCoreDoes)
{
    // Streams on 16-byte boundaries take the vector step for 2-byte and 4-byte
    // elements with 1-byte indices. Every 97th index is past the alphabet,
    // which core decodes as element 0. This fails if a width has no kernel or
    // two, if an element copies the wrong bytes, if an index past the
    // alphabet decodes as anything but element 0, or if a run writes past
    // its end.
    const TokenizeBatch numeric{ kNumeric,
                                 runsOf(kNumeric, kNumericWidths),
                                 {} };
    numeric.expectDecodesAsCore();
    const TokenizeBatch fixed{ kFixed, runsOf(kFixed, kFixedWidths), {} };
    fixed.expectDecodesAsCore();
}

TEST(DecodeTokenizeCudaTest, DecodesMisalignedRunsAsCoreDoes)
{
    // A stored alphabet and stored indices can start at any byte, and a
    // struct output can start at any byte of the caller's buffer. The first
    // two batches keep the indices aligned and misalign one other stream, so
    // each alignment check of the vector step has a batch of its own. This
    // fails if such a run takes the vector step, or if an element load or
    // store assumes an aligned address.
    for (const Skews& skews :
         { Skews{ .alphabet = 1 },
           Skews{ .output = 1 },
           Skews{ .alphabet = 1, .indices = 3, .output = 1 } }) {
        const TokenizeBatch numeric{ kNumeric,
                                     runsOf(kNumeric, kNumericWidths),
                                     skews };
        numeric.expectDecodesAsCore();
        const TokenizeBatch fixed{ kFixed,
                                   runsOf(kFixed, kFixedWidths),
                                   skews };
        fixed.expectDecodesAsCore();
    }
}

} // namespace
} // namespace openzl::gpu
