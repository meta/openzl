// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

#include "contrib/gpu/src/codecs/flatpack/decode_flatpack_binding.hpp"
#include "contrib/gpu/src/codecs/flatpack/decode_flatpack_cuda.hpp"
#include "contrib/gpu/src/codecs/flatpack/plan_flatpack_output.hpp"
#include "contrib/gpu/src/codecs/flatpack/tests/flatpack_test_data.hpp"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/common/failure_report.hpp"
#include "contrib/gpu/src/device/decode_dispatch.hpp"
#include "openzl/codecs/flatpack/decode_flatpack_kernel.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

constexpr uint8_t kCanary    = 0xa5;
constexpr size_t kGuardBytes = 32;
constexpr PublicTransformInfo kTransform{
    trt_standard,
    ZL_StandardTransformID_flatpack,
};

struct Offsets {
    size_t alphabet = 0;
    size_t packed   = 0;
    size_t output   = 0;
};

DevicePtr<uint8_t> uploadExact(
        const std::vector<uint8_t>& bytes_h,
        size_t offset)
{
    if (bytes_h.empty()) {
        return {};
    }
    // No post-padding. The offset prefix is deliberately uninitialized so
    // initcheck can detect a shifted read before the readable input.
    auto storage_d = deviceAlloc<uint8_t>(offset + bytes_h.size());
    ZL_CUDA_CHECK(cudaMemcpy(
            storage_d.get() + offset,
            bytes_h.data(),
            bytes_h.size(),
            cudaMemcpyHostToDevice));
    return storage_d;
}

class DeviceRun {
   public:
    DeviceRun(
            const test::EncodedFlatpack& data,
            Offsets offsets,
            uint32_t version  = ZL_MAX_FORMAT_VERSION,
            bool stageTrailer = true)
            : expected_h_(data.original),
              offsets_(offsets),
              version_(version),
              alphabet_d_(uploadExact(data.alphabet, offsets.alphabet)),
              packed_d_(uploadExact(data.packed, offsets.packed)),
              output_d_(deviceAlloc<uint8_t>(outputBytes()))
    {
        const std::array sizes{ data.alphabet.size(), data.packed.size() };
        std::array<StreamPlanningInput, 2> planning{};
        for (size_t i = 0; i < sizes.size(); ++i) {
            inputs_[i] = { { ZL_Type_serial, sizes[i], 1 }, { sizes[i], 0 } };
            planning[i].shape            = inputs_[i].shape;
            planning[i].availableStorage = inputs_[i].availableStorage;
        }
        if (stageTrailer && !data.packed.empty()) {
            planning[1].planningSuffix_h = {
                reinterpret_cast<const std::byte*>(&data.packed.back()), 1
            };
        }
        CodecDecodeOutputPlan plan;
        const auto report = planFlatpackOutputs(
                { kTransform, version_, {} }, planning, { &plan, 1 }, nullptr);
        if (ZL_isError(report) || plan.shape.numElts != expected_h_.size()
            || plan.storageSize.dataBytes != expected_h_.size()) {
            throw std::runtime_error("Unexpected Flatpack output plan");
        }
        outputInfo_  = { plan.shape, plan.storageSize };
        boundInputs_ = {
            BoundInputStream{ alphabet_d_ ? alphabet_d_.get() + offsets.alphabet
                                          : nullptr },
            BoundInputStream{ packed_d_ ? packed_d_.get() + offsets.packed
                                        : nullptr }
        };
        boundOutput_.data_d = expected_h_.empty()
                ? nullptr
                : output_d_.get() + outputOffset();
    }

    BoundCodecRun bound() const
    {
        return { { kTransform, version_, {}, inputs_, { &outputInfo_, 1 } },
                 boundInputs_,
                 { &boundOutput_, 1 } };
    }

    void reset(cudaStream_t stream) const
    {
        ZL_CUDA_CHECK(cudaMemsetAsync(
                output_d_.get(), kCanary, outputBytes(), stream));
    }

    void expectOutput() const
    {
        SCOPED_TRACE(
                testing::Message()
                << inputs_[0].shape.numElts << " alphabet entries, "
                << expected_h_.size()
                << " decoded bytes; offsets (alphabet, packed, output): "
                << offsets_.alphabet << ", " << offsets_.packed << ", "
                << offsets_.output);
        std::vector<uint8_t> actual_h(outputBytes());
        ZL_CUDA_CHECK(cudaMemcpy(
                actual_h.data(),
                output_d_.get(),
                actual_h.size(),
                cudaMemcpyDeviceToHost));
        const auto begin = actual_h.cbegin() + outputOffset();
        const auto end   = begin + expected_h_.size();
        const auto guard = [](uint8_t byte) { return byte == kCanary; };
        EXPECT_TRUE(std::all_of(actual_h.cbegin(), begin, guard));
        EXPECT_TRUE(std::all_of(end, actual_h.cend(), guard));
        const auto mismatch = std::mismatch(begin, end, expected_h_.cbegin());
        EXPECT_EQ(mismatch.first, end)
                << "first differing output byte: " << mismatch.first - begin;
    }

   private:
    size_t outputOffset() const
    {
        return kGuardBytes + offsets_.output;
    }

    size_t outputBytes() const
    {
        return outputOffset() + expected_h_.size() + kGuardBytes;
    }

    const std::vector<uint8_t>& expected_h_;
    Offsets offsets_;
    uint32_t version_;
    DevicePtr<uint8_t> alphabet_d_;
    DevicePtr<uint8_t> packed_d_;
    DevicePtr<uint8_t> output_d_;
    std::array<InputStreamInfo, 2> inputs_;
    std::array<BoundInputStream, 2> boundInputs_;
    OutputStreamInfo outputInfo_;
    BoundOutputStream boundOutput_;
};

struct PreparedBatch {
    const DecodeKernel* kernel_h;
    BatchChoices choices;
    std::vector<std::byte> descriptors_h;
};

struct PreparedDecode {
    std::vector<PreparedBatch> batches;

    size_t scratchBytes() const
    {
        size_t bytes = 0;
        for (const auto& batch : batches) {
            bytes += batch.descriptors_h.size();
        }
        return bytes;
    }

    ZL_Report launch(
            std::byte* scratch_d,
            cudaStream_t stream,
            FailureOutputs failure = {}) const
    {
        for (const auto& batch : batches) {
            const size_t bytes = batch.descriptors_h.size();
            if (bytes == 0) {
                continue;
            }
            const auto report = batch.kernel_h->launch(
                    batch.choices,
                    batch.descriptors_h,
                    scratch_d,
                    bytes,
                    failure,
                    stream);
            if (ZL_isError(report)) {
                return report;
            }
            scratch_d += bytes;
        }
        return ZL_returnSuccess();
    }
};

PreparedDecode prepare(poly::span<const BoundCodecRun> bound_h)
{
    const auto check = [](ZL_Report report) {
        if (ZL_isError(report)) {
            throw std::runtime_error(
                    ZL_ErrorCode_toString(ZL_errorCode(report)));
        }
    };
    struct Group {
        const DecodeKernel* kernel_h;
        std::vector<BoundCodecRun> runs;
    };
    std::vector<Group> groups;
    const auto kernels_h = flatpackCudaKernels();
    for (const auto& run : bound_h) {
        const auto* kernel_h = selectDecodeKernel(kernels_h, run.info);
        if (kernel_h == nullptr) {
            throw std::runtime_error("No decoder for Flatpack test run");
        }
        EXPECT_EQ(
                std::count_if(
                        kernels_h.begin(),
                        kernels_h.end(),
                        [&](const auto& k) { return k.accepts(run.info); }),
                1);
        const auto group =
                std::find_if(groups.begin(), groups.end(), [&](const auto& g) {
                    return g.kernel_h == kernel_h;
                });
        if (group == groups.end()) {
            groups.push_back({ kernel_h, { run } });
        } else {
            group->runs.push_back(run);
        }
    }
    PreparedDecode decode;
    for (const auto& group : groups) {
        std::vector<CodecRunInfo> infos;
        infos.reserve(group.runs.size());
        for (const auto& run : group.runs) {
            infos.push_back(run.info);
        }
        PreparedBatch batch{ group.kernel_h, {}, {} };
        ShardMeasure measure;
        check(group.kernel_h->measure(infos, measure));
        check(group.kernel_h->choose({ &measure, 1 }, batch.choices));
        batch.descriptors_h.resize(
                measure.scratch.numDescriptors * batch.choices.descriptorSize);
        check(group.kernel_h->describe(
                batch.choices, group.runs, batch.descriptors_h));
        decode.batches.push_back(std::move(batch));
    }
    return decode;
}

void expectBatch(
        poly::span<const DeviceRun> runs_h,
        poly::span<const size_t> corruptRuns_h = {})
{
    const CudaStream stream;
    std::vector<BoundCodecRun> bound;
    for (const auto& run : runs_h) {
        bound.push_back(run.bound());
        bound.back().info.frameIndex = static_cast<uint32_t>(bound.size() - 1);
        bound.back().info.reportRank = reportRankOf(4, codecRunStage(2));
        run.reset(stream.get());
    }
    auto batch         = prepare(bound);
    const size_t bytes = batch.scratchBytes();
    auto descriptors_d =
            bytes == 0 ? DevicePtr<std::byte>{} : deviceAlloc<std::byte>(bytes);
    const auto reports_d = deviceAlloc<uint64_t>(reportsWordsOf(runs_h.size()));
    const auto word_d    = deviceAlloc<uint64_t>(1);
    const auto statuses_d = deviceAlloc<uint32_t>(runs_h.size());
    std::vector<uint64_t> actual_h(reportsWordsOf(runs_h.size()));
    ZL_CUDA_CHECK(cudaMemsetAsync(
            reports_d.get(),
            0xff,
            actual_h.size() * sizeof(uint64_t),
            stream.get()));
    const auto decoded = batch.launch(
            descriptors_d.get(),
            stream.get(),
            { word_d.get(), statuses_d.get(), reports_d.get() });
    ASSERT_FALSE(ZL_isError(decoded))
            << ZL_ErrorCode_toString(ZL_errorCode(decoded));
    for (auto& group : batch.batches) {
        std::fill(
                group.descriptors_h.begin(),
                group.descriptors_h.end(),
                std::byte{ 0xff });
    }
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    ZL_CUDA_CHECK(cudaMemcpy(
            actual_h.data(),
            reports_d.get(),
            actual_h.size() * sizeof(uint64_t),
            cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < runs_h.size(); ++i) {
        const bool corrupt =
                std::find(corruptRuns_h.begin(), corruptRuns_h.end(), i)
                != corruptRuns_h.end();
        EXPECT_EQ(
                actual_h[failure_report::kFirstReportWord + i],
                corrupt ? failure_report::reportOf(
                                  bound[i].info.reportRank,
                                  failure_report::reportedCode(
                                          ZL_ErrorCode_corruption))
                        : failure_report::kNoReport);
    }
    for (const auto& run : runs_h) {
        run.expectOutput();
    }
}

TEST(DecodeFlatpackCudaTest, RoundTripsCpuEncodedExactPlanes)
{
    std::vector<test::EncodedFlatpack> encoded;
    for (size_t count :
         { 0,  1,  2,  3,   4,   5,   7,   8,   9,   15,   16,   17,
           31, 32, 33, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025 }) {
        encoded.push_back(
                test::encodeFlatpack(count, std::min(count, size_t{ 5 })));
    }
    for (size_t entries : { 1, 2, 3, 5, 9, 16, 17, 31, 32, 33, 65, 129, 256 }) {
        for (size_t count : { entries, size_t{ 257 }, size_t{ 4097 } }) {
            encoded.push_back(test::encodeFlatpack(count, entries));
        }
    }

    for (const auto version : { uint32_t{ ZL_MIN_FORMAT_VERSION },
                                uint32_t{ ZL_MAX_FORMAT_VERSION } }) {
        std::vector<DeviceRun> device;
        device.reserve(4 * encoded.size());
        for (size_t i = 0; i < encoded.size(); ++i) {
            for (const auto offsets :
                 { Offsets{},
                   Offsets{ 1 + i % 7, 0, 0 },
                   Offsets{ 0, 1 + i % 7, 0 },
                   Offsets{ (i + 3) % 8, i % 8, 1 + i % 7 } }) {
                device.emplace_back(encoded[i], offsets, version);
            }
        }
        expectBatch(device);
    }
}

TEST(DecodeFlatpackCudaTest, EmptyStreamsNeedNoDescriptorScratch)
{
    const auto empty = test::encodeFlatpack(0, 0);
    const test::EncodedFlatpack emptyAlphabet{ {}, {}, { 0xff } };
    const test::EncodedFlatpack emptyPacked{ {}, { 12 }, {} };
    const test::EncodedFlatpack emptyIndexes{ {}, { 12 }, { 1 } };
    const std::array device{ DeviceRun(empty, {}),
                             DeviceRun(emptyAlphabet, {}),
                             DeviceRun(emptyPacked, {}) };
    expectBatch(device);
    EXPECT_EQ(prepare(std::array{ device.back().bound() }).scratchBytes(), 0u);
    // The packed extent is not empty, so even a zero-element output can
    // require checking the end marker.
    expectBatch(std::array{ DeviceRun(emptyIndexes, {}) });
}

TEST(DecodeFlatpackCudaTest, SixBitMixedLengthsAndPacketAlignment)
{
    const auto shortRun = test::encodeFlatpack(257, 62);
    const auto medium   = test::encodeFlatpack(1041, 62);
    const auto longRun  = test::encodeFlatpack(16384 + 35, 64);
    auto badIndex       = test::encodeFlatpack(1041, 62);
    // The first index in the second 16-output-byte packet is out of range.
    badIndex.packed[12] |= uint8_t{ 63 };
    badIndex.original[16] = 0;
    const std::array device{
        DeviceRun(shortRun, {}),
        DeviceRun(medium, {}),
        // Peeling eight output bytes advances the packed plane by six bytes.
        DeviceRun(longRun, { 1, 2, 8 }),
        DeviceRun(medium, { 1, 1, 0 }),
        DeviceRun(longRun, { 0, 0, 1 }),
        DeviceRun(badIndex, {}),
    };
    const std::array<size_t, 1> corrupt{ device.size() - 1 };
    expectBatch(device, corrupt);
}

TEST(DecodeFlatpackCudaTest, BoundsInvalidIndicesAndLengthInferredTrailers)
{
    auto badIndex = test::encodeFlatpack(1033, 17);
    // One invalid index in a non-power-of-two alphabet; rest stay intact.
    badIndex.packed.front() |= uint8_t{ 31 };
    badIndex.original.front() = 0;
    auto badTrailer           = test::encodeFlatpack(1033, 129);
    badTrailer.packed.back()  = 3;
    std::fill(badTrailer.original.begin(), badTrailer.original.end(), 0);
    auto badSparse = test::encodeFlatpack(129, 17);
    badSparse.packed.front() |= uint8_t{ 31 };
    badSparse.original.front() = 0;
    auto badTiny               = test::encodeFlatpack(17, 1);
    badTiny.packed.front() |= uint8_t{ 1 };
    badTiny.original.front() = 0;

    const std::array device{
        DeviceRun(badIndex, { 3, 1, 0 }),
        DeviceRun(badTrailer, { 0, 3, 1 }, ZL_MAX_FORMAT_VERSION, false),
        DeviceRun(badSparse, { 2, 1, 3 }),
        DeviceRun(badTiny, { 1, 3, 7 }),
    };
    const std::array<size_t, 4> corrupt{ 0, 1, 2, 3 };
    expectBatch(device, corrupt);
}

using CapturedGraph = std::unique_ptr<
        std::remove_pointer_t<cudaGraph_t>,
        decltype(&cudaGraphDestroy)>;
using CapturedExec = std::unique_ptr<
        std::remove_pointer_t<cudaGraphExec_t>,
        decltype(&cudaGraphExecDestroy)>;

CapturedGraph captureDecode(
        const PreparedDecode& batch,
        std::byte* scratch_d,
        cudaStream_t stream)
{
    ZL_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const auto decoded = batch.launch(scratch_d, stream);
    cudaGraph_t handle = nullptr;
    const auto ended   = cudaStreamEndCapture(stream, &handle);
    CapturedGraph graph(handle, cudaGraphDestroy);
    if (ZL_isError(decoded)) {
        throw std::runtime_error(ZL_ErrorCode_toString(ZL_errorCode(decoded)));
    }
    ZL_CUDA_CHECK(ended);
    return graph;
}

TEST(DecodeFlatpackCudaTest, RejectsInvalidScratchAndBindings)
{
    const auto encoded = test::encodeFlatpack(17, 5);
    const DeviceRun run(encoded, {});
    auto bound    = std::array{ run.bound() };
    auto prepared = prepare(bound);
    ASSERT_EQ(prepared.batches.size(), 1u);
    auto& batch        = prepared.batches.front();
    const auto& kernel = *batch.kernel_h;
    const size_t bytes = batch.descriptors_h.size();
    ASSERT_GT(bytes, 0u);
    const auto descriptors_d = deviceAlloc<std::byte>(bytes + 1);
    EXPECT_EQ(
            ZL_errorCode(kernel.launch(
                    batch.choices,
                    batch.descriptors_h,
                    descriptors_d.get(),
                    bytes - 1,
                    {},
                    nullptr)),
            ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(
            ZL_errorCode(kernel.launch(
                    batch.choices,
                    batch.descriptors_h,
                    descriptors_d.get() + 1,
                    bytes,
                    {},
                    nullptr)),
            ZL_ErrorCode_parameter_invalid);
    bound.front().inputs = {};
    EXPECT_EQ(
            ZL_errorCode(
                    kernel.describe(batch.choices, bound, batch.descriptors_h)),
            ZL_ErrorCode_parameter_invalid);
    for (const auto& candidate : flatpackCudaKernels()) {
        EXPECT_FALSE(
                ZL_isError(candidate.launch({}, {}, nullptr, 0, {}, nullptr)));
    }
}

struct KernelShape {
    std::string_view name;
    unsigned threads;
    unsigned gridX;
    unsigned gridY = 1;
};

void expectCapturedKernel(
        poly::span<const DeviceRun> runs_h,
        std::initializer_list<KernelShape> expected)
{
    std::vector<BoundCodecRun> bound;
    for (const auto& run : runs_h) {
        bound.push_back(run.bound());
    }
    // The host descriptor source stays alive through capture and replay.
    const auto batch   = prepare(bound);
    const size_t bytes = batch.scratchBytes();
    const auto descriptors_d =
            bytes == 0 ? DevicePtr<std::byte>{} : deviceAlloc<std::byte>(bytes);
    const CudaStream stream;
    auto graph = captureDecode(batch, descriptors_d.get(), stream.get());

    size_t numNodes = 0;
    ZL_CUDA_CHECK(cudaGraphGetNodes(graph.get(), nullptr, &numNodes));
    std::vector<cudaGraphNode_t> nodes(numNodes);
    ZL_CUDA_CHECK(cudaGraphGetNodes(graph.get(), nodes.data(), &numNodes));
    size_t copies = 0;
    std::vector<std::string_view> seen;
    for (const auto node : nodes) {
        cudaGraphNodeType type;
        ZL_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        if (type == cudaGraphNodeTypeMemcpy) {
            ++copies;
        } else if (type == cudaGraphNodeTypeKernel) {
            cudaKernelNodeParams params{};
            ZL_CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &params));
            const char* name_h = nullptr;
            ZL_CUDA_CHECK(cudaFuncGetName(&name_h, params.func));
            ASSERT_NE(name_h, nullptr);
            const auto shape = std::find_if(
                    expected.begin(), expected.end(), [&](const auto& wanted) {
                        return std::string_view(name_h).find(wanted.name)
                                != std::string_view::npos;
                    });
            ASSERT_NE(shape, expected.end()) << name_h;
            EXPECT_EQ(
                    std::find(seen.begin(), seen.end(), shape->name),
                    seen.end())
                    << name_h;
            seen.push_back(shape->name);
            EXPECT_EQ(params.blockDim.x, shape->threads) << name_h;
            EXPECT_EQ(params.gridDim.x, shape->gridX) << name_h;
            EXPECT_EQ(params.gridDim.y, shape->gridY) << name_h;
        } else {
            ADD_FAILURE() << "Unexpected node in captured Flatpack decode: "
                          << type;
        }
    }
    EXPECT_EQ(copies, expected.size());
    EXPECT_EQ(seen.size(), expected.size());
    if (expected.size() == 0) {
        return;
    }

    cudaGraphExec_t handle = nullptr;
    ZL_CUDA_CHECK(cudaGraphInstantiate(&handle, graph.get(), 0));
    const CapturedExec exec(handle, cudaGraphExecDestroy);
    graph.reset();
    ZL_CUDA_CHECK(cudaMemsetAsync(descriptors_d.get(), 0, bytes, stream.get()));
    for (const auto& run : runs_h) {
        run.reset(stream.get());
    }
    ZL_CUDA_CHECK(cudaGraphLaunch(exec.get(), stream.get()));
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    for (const auto& run : runs_h) {
        run.expectOutput();
    }
}

TEST(DecodeFlatpackCudaTest, EmptyWaveDoesNotEnqueueWork)
{
    const auto empty = test::encodeFlatpack(0, 0);
    expectCapturedKernel(std::array{ DeviceRun(empty, {}) }, {});
}

TEST(DecodeFlatpackCudaTest, SparseWarpsAroundOneWordPerLane)
{
    const auto below = test::encodeFlatpack(127, 17);
    const auto at    = test::encodeFlatpack(128, 23);
    const auto above = test::encodeFlatpack(129, 29);
    const auto large = test::encodeFlatpack(1023, 32);
    const std::array device{
        DeviceRun(below, { 1, 3, 2 }),
        DeviceRun(at, { 0, 1, 0 }),
        DeviceRun(above, { 3, 0, 1 }),
        DeviceRun(large, {}),
    };
    expectCapturedKernel(device, { { "decodeFlatpackWarps", 32, 4 } });
}

TEST(DecodeFlatpackCudaTest, FiveBitWarpPacketsWithExactPlanes)
{
    std::vector<test::EncodedFlatpack> encoded;
    for (size_t count : { 129,
                          135,
                          136,
                          247,
                          248,
                          249,
                          255,
                          256,
                          257,
                          511,
                          512,
                          513,
                          1017,
                          1023 }) {
        encoded.push_back(
                test::encodeFlatpack(count, 32, static_cast<uint8_t>(count)));
    }
    std::vector<DeviceRun> device;
    for (const auto& run : encoded) {
        for (size_t packed = 0; packed < 4; ++packed) {
            for (size_t output = 0; output < 8; ++output) {
                device.emplace_back(
                        run, Offsets{ (packed + output) % 8, packed, output });
            }
        }
    }
    auto bad = test::encodeFlatpack(255, 32);
    bad.packed.back() |= uint8_t{ 0x80 };
    std::fill(bad.original.begin(), bad.original.end(), 0);
    const std::array<size_t, 1> corrupt{ device.size() };
    device.emplace_back(bad, Offsets{}, ZL_MAX_FORMAT_VERSION, false);
    expectBatch(device, corrupt);
}

TEST(DecodeFlatpackCudaTest, StagesDifferentWidthsWithIndependentOffsets)
{
    std::vector<test::EncodedFlatpack> encoded;
    for (size_t entries : { 1, 3, 5, 9, 17, 33, 65, 129, 256 }) {
        for (size_t count : { 1023, 1024, 1025, 4097 }) {
            encoded.push_back(test::encodeFlatpack(count, entries));
        }
    }
    for (bool shifted : { false, true }) {
        std::vector<DeviceRun> device;
        device.reserve(encoded.size());
        for (size_t i = 0; i < encoded.size(); ++i) {
            const Offsets offsets = !shifted
                    ? Offsets{ i % 8, 0, 0 }
                    : (i % 4 == 0           ? Offsets{ 0, 0, 0 }
                               : i % 4 == 1 ? Offsets{ 3, 0, 1 }
                               : i % 4 == 2 ? Offsets{ 0, 1, 0 }
                                            : Offsets{ 2, 7, 3 });
            device.emplace_back(encoded[i], offsets);
        }
        expectCapturedKernel(
                device,
                { { "decodeFlatpackWarps", 32, 9 },
                  { "decodeFlatpackCtas", 64, 27 } });
    }
}

TEST(DecodeFlatpackCudaTest, EightBitVectorEdgesAndInvalidIndices)
{
    const auto first  = test::encodeFlatpack(257, 256);
    const auto middle = test::encodeFlatpack(8192, 255);
    const auto last   = test::encodeFlatpack(2 * kFlatpackTileElts + 33, 129);
    auto bad          = last;
    for (size_t i : { size_t{ 0 }, size_t{ 56 }, bad.original.size() - 1 }) {
        bad.packed[i]   = 255;
        bad.original[i] = 0;
    }
    const std::array device{
        DeviceRun(first, Offsets{}),
        DeviceRun(first, Offsets{ 3, 7, 7 }),
        DeviceRun(middle, Offsets{}),
        DeviceRun(middle, Offsets{ 1, 1, 1 }),
        DeviceRun(last, Offsets{ 7, 15, 15 }),
        DeviceRun(last, Offsets{ 0, 1, 2 }),
        DeviceRun(bad, Offsets{ 3, 1, 1 }),
    };
    expectBatch(device, std::array<size_t, 1>{ device.size() - 1 });
}

TEST(DecodeFlatpackCudaTest, PacketPeelingAcrossWidths)
{
    for (unsigned bits = 1; bits <= 8; ++bits) {
        const auto shortRun = test::encodeFlatpack(517, 1u << bits);
        const auto longRun  = test::encodeFlatpack(1031, 1u << bits);
        std::vector<DeviceRun> device;
        for (size_t packed = 0; packed < 4; ++packed) {
            for (size_t output = 0; output < 32; ++output) {
                if (output < 8) {
                    device.emplace_back(shortRun, Offsets{ 0, packed, output });
                }
                device.emplace_back(longRun, Offsets{ 0, packed, output });
            }
        }
        expectBatch(device);
    }
}

TEST(DecodeFlatpackCudaTest, FiveBitCtasWithWordAlignedPackedInputs)
{
    const auto shortRun   = test::encodeFlatpack(1023, 31);
    const auto full       = test::encodeFlatpack(1024, 17);
    const auto oddPackets = test::encodeFlatpack(1040, 31);
    const auto tail       = test::encodeFlatpack(2049, 17);
    const std::array device{
        DeviceRun(shortRun, { 1, 3, 5 }),
        DeviceRun(full, { 0, 4, 0 }),
        DeviceRun(oddPackets, { 2, 0, 0 }),
        DeviceRun(tail, { 0, 4, 16 }),
    };
    expectCapturedKernel(
            device,
            { { "decodeFlatpackWarps", 32, 1 },
              { "decodeFlatpackCtas", 64, 3 } });
}

TEST(DecodeFlatpackCudaTest, FiveBitCtasWithShiftedInputs)
{
    std::vector<test::EncodedFlatpack> encoded;
    for (size_t tail : { 0, 1, 2, 3, 4, 15, 16, 31 }) {
        encoded.push_back(test::encodeFlatpack(2048 + tail, 31));
    }
    std::vector<DeviceRun> device;
    device.reserve(encoded.size());
    for (size_t skew = 0; skew < encoded.size(); ++skew) {
        device.emplace_back(encoded[skew], Offsets{ 7 - skew, skew, 16 });
    }
    expectCapturedKernel(device, { { "decodeFlatpackCtas", 64, 8 } });
}

TEST(DecodeFlatpackCudaTest, FiveBitCtaCorruptionAtExactPacketEdges)
{
    std::vector<test::EncodedFlatpack> encoded;
    for (size_t tail : { 0, 1, 2, 3, 4, 15, 16, 31 }) {
        encoded.push_back(test::encodeFlatpack(2048 + tail, 17 + tail % 16));
    }
    const auto shortRun = test::encodeFlatpack(1023, 31);

    auto invalidIndex = test::encodeFlatpack(1157, 17);
    // Invalid indices in the head, the interior, and the scalar tail.
    for (const size_t i : { size_t{ 0 }, size_t{ 47 }, size_t{ 1156 } }) {
        for (size_t bit = i * 5; bit < (i + 1) * 5; ++bit) {
            invalidIndex.packed[bit / 8] |=
                    static_cast<uint8_t>(1u << (bit % 8));
        }
        invalidIndex.original[i] = 0;
    }
    auto invalidTrailer = test::encodeFlatpack(1028, 31);
    invalidTrailer.packed.back() |= uint8_t{ 0x80 };
    std::fill(
            invalidTrailer.original.begin(), invalidTrailer.original.end(), 0);

    std::vector<DeviceRun> device;
    device.reserve(8 * encoded.size() + 3);
    for (size_t skew = 0; skew < 8; ++skew) {
        for (const auto& data : encoded) {
            device.emplace_back(data, Offsets{ (5 * skew + 3) % 8, skew, 0 });
        }
    }
    device.emplace_back(shortRun, Offsets{ 3, 1, 5 });
    device.emplace_back(invalidIndex, Offsets{ 0, 3, 0 });
    device.emplace_back(
            invalidTrailer, Offsets{ 0, 1, 0 }, ZL_MAX_FORMAT_VERSION, false);
    expectCapturedKernel(
            device,
            { { "decodeFlatpackWarps", 32, 1 },
              { "decodeFlatpackCtas", 64, 66 } });
    expectBatch(
            device,
            std::array<size_t, 2>{ device.size() - 2, device.size() - 1 });
}

TEST(DecodeFlatpackCudaTest, ReusesStagedAlphabetPastGridCap)
{
    // The first warp handles two short runs with different shared alphabets
    // after the two-warps-per-CTA grid caps at 65,535 blocks.
    constexpr size_t kRuns = 2 * 65535 + 1;
    const auto tiny        = test::encodeFlatpack(7, 5);
    const auto last        = test::encodeFlatpack(23, 17, 173);
    const DeviceRun small(tiny, {});
    const DeviceRun final(last, {});
    std::vector<uint8_t> expected_h(kRuns * kGuardBytes, kCanary);
    const auto output_d = deviceAlloc<uint8_t>(expected_h.size());
    std::vector<BoundOutputStream> outputs(kRuns);
    std::vector<BoundCodecRun> bound;
    bound.reserve(kRuns);
    for (size_t i = 0; i < kRuns; ++i) {
        const bool isLast   = i + 1 == kRuns;
        const size_t offset = i * kGuardBytes;
        const auto& bytes_h = isLast ? last.original : tiny.original;
        std::copy(bytes_h.begin(), bytes_h.end(), expected_h.data() + offset);
        outputs[i].data_d = output_d.get() + offset;
        bound.push_back(isLast ? final.bound() : small.bound());
        bound.back().outputs = { &outputs[i], 1 };
    }
    const auto batch         = prepare(bound);
    const size_t bytes       = batch.scratchBytes();
    const auto descriptors_d = deviceAlloc<std::byte>(bytes);
    const CudaStream stream;
    ZL_CUDA_CHECK(cudaMemsetAsync(
            output_d.get(), kCanary, expected_h.size(), stream.get()));
    const auto decoded = batch.launch(descriptors_d.get(), stream.get());
    ASSERT_FALSE(ZL_isError(decoded))
            << ZL_ErrorCode_toString(ZL_errorCode(decoded));
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    std::vector<uint8_t> actual_h(expected_h.size());
    ZL_CUDA_CHECK(cudaMemcpy(
            actual_h.data(),
            output_d.get(),
            actual_h.size(),
            cudaMemcpyDeviceToHost));
    const auto mismatch =
            std::mismatch(actual_h.begin(), actual_h.end(), expected_h.begin());
    EXPECT_EQ(mismatch.first, actual_h.end())
            << "first differing byte: " << mismatch.first - actual_h.begin();
}

TEST(DecodeFlatpackCudaTest, TilesAcrossWidthsAndPlacement)
{
    std::vector<test::EncodedFlatpack> encoded;
    for (size_t entries : { 1, 2, 3, 5, 9, 17, 33, 65, 129, 256 }) {
        for (size_t count : { kFlatpackTileElts - 1,
                              kFlatpackTileElts,
                              kFlatpackTileElts + 1,
                              kFlatpackWholeRunElts - 1,
                              kFlatpackWholeRunElts,
                              kFlatpackWholeRunElts + 1,
                              kFlatpackWholeRunElts + 31 }) {
            encoded.push_back(test::encodeFlatpack(count, entries));
        }
    }
    for (const auto offsets : { Offsets{},
                                Offsets{ 1, 1, 0 },
                                Offsets{ 0, 0, 1 },
                                Offsets{ 3, 7, 15 } }) {
        std::vector<DeviceRun> device;
        std::vector<BoundCodecRun> bound;
        device.reserve(encoded.size());
        for (const auto& data : encoded) {
            device.emplace_back(data, offsets);
        }
        for (const auto& run : device) {
            bound.push_back(run.bound());
        }
        const auto batch = prepare(bound);
        ASSERT_EQ(batch.batches.size(), 1u);
        EXPECT_EQ(batch.scratchBytes() / sizeof(FlatpackRange), 110u);
        expectBatch(device);
    }
}

TEST(DecodeFlatpackCudaTest, ReportsInvalidIndicesInLaterTiles)
{
    std::vector<test::EncodedFlatpack> data;
    constexpr std::array<size_t, 5> entries{ 1, 3, 5, 17, 129 };
    constexpr std::array<unsigned, 5> widths{ 1, 2, 3, 5, 8 };
    constexpr size_t count        = 3 * kFlatpackTileElts + 17;
    constexpr size_t corruptIndex = 2 * kFlatpackTileElts + 53;
    std::array<size_t, entries.size()> bad{};
    for (size_t j = 0; j < entries.size(); ++j) {
        auto run = test::encodeFlatpack(count, entries[j]);
        for (size_t bit = corruptIndex * widths[j];
             bit < (corruptIndex + 1) * widths[j];
             ++bit) {
            run.packed[bit / 8] |= static_cast<uint8_t>(1u << (bit % 8));
        }
        run.original[corruptIndex] = 0;
        data.push_back(std::move(run));
        bad[j] = j;
    }
    std::vector<DeviceRun> device;
    for (const auto& run : data) {
        device.emplace_back(run, Offsets{ 3, 1, 1 });
    }
    expectBatch(device, bad);
}

TEST(DecodeFlatpackCudaTest, MixedRunKeepsTinyTerminalTileOnCtas)
{
    const auto first = test::encodeFlatpack(1023, 5);
    const auto at    = test::encodeFlatpack(1024, 32);
    const auto above = test::encodeFlatpack(1025, 31);
    const auto tail  = test::encodeFlatpack(2 * kFlatpackTileElts + 1, 32);
    const auto last  = test::encodeFlatpack(513, 65);
    const std::array device{
        DeviceRun(first, { 5, 0, 7 }), DeviceRun(at, { 0, 7, 0 }),
        DeviceRun(above, { 3, 3, 0 }), DeviceRun(tail, { 4, 1, 0 }),
        DeviceRun(last, { 0, 3, 5 }),
    };
    for (const auto* run_h : { &first, &at, &above, &tail, &last }) {
        std::vector<uint8_t> output_h(run_h->original.size());
        ASSERT_FALSE(ZS_FlatPack_isError(ZS_flatpackDecode(
                output_h.data(),
                output_h.size(),
                run_h->alphabet.data(),
                run_h->alphabet.size(),
                run_h->packed.data(),
                run_h->packed.size())));
        EXPECT_EQ(output_h, run_h->original);
    }
    expectCapturedKernel(
            device,
            { { "decodeFlatpackWarps", 32, 2 },
              { "decodeFlatpackCtas", 64, 5, 8 } });
}

TEST(DecodeFlatpackCudaTest, SparseCtasSliceExactShiftedPackets)
{
    const auto tiny = test::encodeFlatpack(256, 32);
    const auto tail = test::encodeFlatpack(kFlatpackWholeRunElts - 1, 31);
    const std::array device{
        DeviceRun(tiny, {}),
        DeviceRun(tail, { 1, 3, 16 }),
        DeviceRun(tail, { 0, 0, 16 }),
    };
    expectCapturedKernel(
            device,
            { { "decodeFlatpackWarps", 32, 1 },
              { "decodeFlatpackCtas", 64, 2, 8 } });
}

TEST(DecodeFlatpackCudaTest, AlignedFiveBitCtasWithExactTileEdges)
{
    // Enough descriptors to leave the 8 KiB tiles unsliced. Exercise an
    // exact final partial tile and a whole-run descriptor with a short tail.
    const auto large = test::encodeFlatpack(257 * kFlatpackTileElts + 126, 32);
    const auto odd   = test::encodeFlatpack(kFlatpackWholeRunElts - 5, 32, 129);
    const auto almostAligned =
            test::encodeFlatpack(kFlatpackWholeRunElts - 7, 32, 119);
    const auto partialAlphabet =
            test::encodeFlatpack(kFlatpackTileElts + 17, 31, 94);
    auto bad = test::encodeFlatpack(kFlatpackWholeRunElts - 1, 32);
    bad.packed.back() |= uint8_t{ 0x80 };
    std::fill(bad.original.begin(), bad.original.end(), 0);
    const std::array device{
        DeviceRun(large, Offsets{}),
        DeviceRun(odd, Offsets{}),
        DeviceRun(almostAligned, Offsets{ 3, 4, 16 }),
        DeviceRun(partialAlphabet, Offsets{}),
        DeviceRun(bad, Offsets{}, ZL_MAX_FORMAT_VERSION, false),
    };
    const std::array<size_t, 1> corrupt{ device.size() - 1 };
    expectBatch(device, corrupt);
}

TEST(DecodeFlatpackCudaTest, MixedRoutesReportInvalidTerminalMarkerAcrossTiles)
{
    const auto shortRun = test::encodeFlatpack(531, 17);
    for (const auto entries : { size_t{ 17 }, size_t{ 65 } }) {
        // These 5- and 7-bit lengths are unambiguous even without the suffix.
        auto bad = test::encodeFlatpack(3 * kFlatpackTileElts + 12, entries);
        bad.packed.back() = 0;
        std::vector<uint8_t> cpu(bad.original.size());
        EXPECT_TRUE(ZS_FlatPack_isError(ZS_flatpackDecode(
                cpu.data(),
                cpu.size(),
                bad.alphabet.data(),
                bad.alphabet.size(),
                bad.packed.data(),
                bad.packed.size())));
        std::fill(bad.original.begin(), bad.original.end(), 0);
        const std::array device{
            DeviceRun(shortRun, { 1, 0, 3 }),
            DeviceRun(
                    bad,
                    { 3, 7, entries == 17 ? 0u : 1u },
                    ZL_MAX_FORMAT_VERSION,
                    false),
        };
        const std::array<size_t, 1> corrupt{ 1 };
        expectBatch(device, corrupt);
    }
}

TEST(DecodeFlatpackCudaTest, PacksDenseShortRunsAcrossWarps)
{
    constexpr size_t kDense = 2048;
    std::vector<test::EncodedFlatpack> encoded;
    for (size_t i = 0; i <= kDense; ++i) {
        encoded.push_back(test::encodeFlatpack(257 + i % 255, 1 + i % 256));
    }
    std::vector<DeviceRun> device;
    device.reserve(encoded.size() + 1);
    for (size_t i = 0; i < encoded.size(); ++i) {
        device.emplace_back(encoded[i], Offsets{ i % 8, i % 8, i % 16 });
    }
    expectCapturedKernel(
            { device.data(), kDense - 1 },
            { { "decodeFlatpackWarps", 32, 2047 } });
    expectCapturedKernel(
            { device.data(), kDense }, { { "decodeFlatpackWarps", 64, 1024 } });
    expectCapturedKernel(device, { { "decodeFlatpackWarps", 64, 1025 } });
    const auto longRun = test::encodeFlatpack(kFlatpackWholeRunElts + 31, 65);
    device.emplace_back(longRun, Offsets{ 1, 7, 5 });
    expectCapturedKernel(
            device,
            { { "decodeFlatpackWarps", 64, 1025 },
              { "decodeFlatpackCtas", 64, 3, 8 } });
}

} // namespace
} // namespace openzl::gpu
