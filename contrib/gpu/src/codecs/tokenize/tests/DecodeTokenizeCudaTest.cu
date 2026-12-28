// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "contrib/gpu/src/codecs/tokenize/decode_tokenize.cuh"
#include "contrib/gpu/src/codecs/tokenize/decode_tokenize_binding.hpp"
#include "contrib/gpu/src/codecs/tokenize/decode_tokenize_cuda.hpp"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/common/cuda_target.hpp"
#include "contrib/gpu/src/common/tests/unread_frame_statuses.h"
#include "contrib/gpu/src/device/cuda_backend.hpp"
#include "contrib/gpu/src/device/decode_dispatch.hpp"
#include "contrib/gpu/testkit/cuda_test_device.h"
#include "contrib/gpu/testkit/frame_factory.h"
#include "contrib/gpu/testkit/launch_runs.h"
#include "openzl/codecs/tokenize/decode_tokenize_kernel.h"
#include "openzl/openzl.hpp"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

constexpr uint8_t kCanary    = 0x55;
constexpr size_t kGuardBytes = 16;

struct RunData {
    ZL_IDType transform;
    size_t eltWidth;
    size_t indexWidth = 0;
    std::vector<uint8_t> alphabet;
    std::vector<uint8_t> indices;
    std::vector<uint8_t> original;
};

struct RunOffsets {
    size_t alphabet;
    size_t indices;
    size_t output;
};

DevicePtr<uint8_t> upload(const std::vector<uint8_t>& bytes, size_t offset)
{
    auto dst_d = deviceAlloc<uint8_t>(bytes.size() + offset);
    if (!bytes.empty()) {
        ZL_CUDA_CHECK(cudaMemcpy(
                dst_d.get() + offset,
                bytes.data(),
                bytes.size(),
                cudaMemcpyHostToDevice));
    }
    return dst_d;
}

// Each input allocation ends exactly after its stream bytes (verifiable under
// Compute Sanitizer memcheck). On an unaligned run, the bytes before the
// streams are left uninitialized.
struct DeviceRun {
    DeviceRun(const RunData& data, RunOffsets streamOffsets)
            : original(data.original),
              offsets(streamOffsets),
              alphabet_d(upload(data.alphabet, streamOffsets.alphabet)),
              indices_d(upload(data.indices, streamOffsets.indices)),
              output_d(deviceAlloc<uint8_t>(outputAllocationBytes())),
              info{
                  .transform          = { trt_standard, data.transform },
                  .frameFormatVersion = ZL_MAX_FORMAT_VERSION,
              },
              inputs{
                  InputStreamInfo{
                          .shape = { data.transform == ZL_StandardTransformID_tokenize_numeric
                                             ? ZL_Type_numeric
                                             : ZL_Type_struct,
                                     data.alphabet.size() / data.eltWidth,
                                     data.eltWidth },
                          .availableStorage = { data.alphabet.size(), 0 } },
                  InputStreamInfo{
                          .shape            = { ZL_Type_numeric,
                                                data.indices.size() / data.indexWidth,
                                                data.indexWidth },
                          .availableStorage = { data.indices.size(), 0 } },
              },
              outputInfo{ { inputs[0].shape.type,
                            data.original.size() / data.eltWidth,
                            data.eltWidth },
                          { data.original.size(), 0 } },
              boundInputs{
                  BoundInputStream{ .data_d = data.alphabet.empty()
                                            ? nullptr
                                            : alphabet_d.get()
                                                    + streamOffsets.alphabet },
                  BoundInputStream{ .data_d = data.indices.empty()
                                            ? nullptr
                                            : indices_d.get()
                                                    + streamOffsets.indices },
              },
              boundOutput{ .data_d = output_d.get() + streamOffsets.output }
    {
        resetOutput();
    }

    void resetOutput(cudaStream_t stream = nullptr) const
    {
        if (stream != nullptr) {
            ZL_CUDA_CHECK(cudaMemsetAsync(
                    output_d.get(), kCanary, outputAllocationBytes(), stream));
            return;
        }
        ZL_CUDA_CHECK(
                cudaMemset(output_d.get(), kCanary, outputAllocationBytes()));
    }

    BoundCodecRun bound() const
    {
        CodecRunInfo run = info;
        run.inputs       = inputs;
        run.outputs      = { &outputInfo, 1 };
        return { run, boundInputs, { &boundOutput, 1 } };
    }

    void expectOriginalBytes() const
    {
        SCOPED_TRACE(
                testing::Message()
                << "transform=" << info.transform.trid
                << " alphabet=" << inputs[0].shape.numElts << " entries of "
                << inputs[0].shape.eltWidth << " bytes"
                << " indices=" << inputs[1].shape.numElts << " of "
                << inputs[1].shape.eltWidth << " bytes"
                << " offsets (alphabet, indices, output)=(" << offsets.alphabet
                << ", " << offsets.indices << ", " << offsets.output << ")");

        std::vector<uint8_t> actual(outputAllocationBytes());
        ZL_CUDA_CHECK(cudaMemcpy(
                actual.data(),
                output_d.get(),
                actual.size(),
                cudaMemcpyDeviceToHost));

        const auto decoded  = actual.cbegin() + offsets.output;
        const auto end      = decoded + original.size();
        const auto isCanary = [](uint8_t byte) { return byte == kCanary; };
        EXPECT_TRUE(std::all_of(actual.cbegin(), decoded, isCanary))
                << "Write before the output buffer";
        EXPECT_TRUE(std::all_of(end, actual.cend(), isCanary))
                << "Write past the output buffer";

        const auto [want, got] =
                std::mismatch(original.cbegin(), original.cend(), decoded);
        if (want != original.cend()) {
            ADD_FAILURE() << "Mismatch at decoded byte "
                          << want - original.cbegin() << ": expected "
                          << static_cast<unsigned>(*want) << ", got "
                          << static_cast<unsigned>(*got);
        }
    }

    const std::vector<uint8_t>& original;
    RunOffsets offsets;
    DevicePtr<uint8_t> alphabet_d;
    DevicePtr<uint8_t> indices_d;
    DevicePtr<uint8_t> output_d;
    CodecRunInfo info;
    std::array<InputStreamInfo, 2> inputs;
    OutputStreamInfo outputInfo;
    std::array<BoundInputStream, 2> boundInputs;
    BoundOutputStream boundOutput;

   private:
    size_t outputAllocationBytes() const
    {
        return offsets.output + original.size() + kGuardBytes;
    }
};

void expectDeviceRunsDecodeWithKernel(
        const std::vector<DeviceRun>& device,
        const DecodeKernel& kernel)
{
    std::vector<BoundCodecRun> runs;
    runs.reserve(device.size());
    for (const auto& run : device) {
        runs.push_back(run.bound());
        ASSERT_TRUE(kernel.accepts(runs.back().info)) << "run " << runs.size();
    }

    const CudaStream stream;
    const std::unique_ptr<Device> cudaDevice =
            testkit::makeCurrentCudaTestDevice();
    const Stream wrapped =
            testkit::bindCudaTestStream(*cudaDevice, stream.get());
    const auto failure_d = deviceAlloc<uint64_t>(1);
    ZL_CUDA_CHECK(cudaMemsetAsync(
            failure_d.get(), 0, sizeof(uint64_t), stream.get()));
    const ZL_Report result = testkit::launchRuns(
            wrapped,
            kernel,
            runs,
            testkit::withUnreadFrameStatuses(failure_d.get()));
    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    uint64_t failure = 0;
    ZL_CUDA_CHECK(cudaMemcpy(
            &failure,
            failure_d.get(),
            sizeof(failure),
            cudaMemcpyDeviceToHost));
    EXPECT_EQ(failure, 0u);
    for (size_t i = 0; i < device.size(); ++i) {
        SCOPED_TRACE(i);
        device[i].expectOriginalBytes();
    }
}

void expectDeviceRunsDecode(const std::vector<DeviceRun>& device)
{
    // Always exercise both portable and forced sector-store variants on every
    // GPU and toolkit so the compiled portable fallback body stays verified.
    {
        SCOPED_TRACE("portable");
        ASSERT_NO_FATAL_FAILURE(expectDeviceRunsDecodeWithKernel(
                device, tokenizeCudaKernels(false).front()));
    }
    {
        SCOPED_TRACE("sector_stores");
        for (const auto& run : device) {
            run.resetOutput();
        }
        ASSERT_NO_FATAL_FAILURE(expectDeviceRunsDecodeWithKernel(
                device, tokenizeCudaKernels(true).front()));
    }
}

void expectBatchDecodes(const std::vector<RunData>& data, bool unaligned)
{
    std::vector<DeviceRun> device;
    device.reserve(data.size() * (unaligned ? 7 : 1));
    for (const auto& run : data) {
        if (!unaligned) {
            device.emplace_back(run, RunOffsets{});
            continue;
        }
        const RunOffsets offsets[]{
            // Offset each stream on its own, then offset inputs together
            // with a byte-misaligned or naturally aligned destination.
            { 1, 0, 0 },
            { 0, 1, 0 },
            { 0, 0, 1 },
            { 1, 1, 1 },
            { 1, 1, run.eltWidth },
            // Natural alignment does not imply packed-load alignment.
            { run.eltWidth, std::max(size_t{ 4 }, run.indexWidth), 0 },
            // A 7-byte input offset also covers the larger index lookahead.
            { 7, 7, 0 },
        };
        for (const auto& offset : offsets) {
            device.emplace_back(run, offset);
        }
    }
    expectDeviceRunsDecode(device);
}

std::vector<uint8_t> copyBytes(const Input& input)
{
    if (input.contentSize() == 0) {
        return {};
    }
    const auto* const begin = static_cast<const uint8_t*>(input.ptr());
    return { begin, begin + input.contentSize() };
}

// Capture the real CPU encoder's outputs before they are stored. No CPU
// decoder runs, and the test does not prescribe the dictionary or index data.
class CaptureTokenizeOutputs final : public FunctionGraph {
   public:
    CaptureTokenizeOutputs(NodeID node, RunData& run) : node_(node), run_(run)
    {
    }

    FunctionGraphDescription functionGraphDescription() const override
    {
        return {
            .name           = "capture_tokenize_outputs",
            .inputTypeMasks = { TypeMask::Any },
            .customNodes    = { node_ },
        };
    }

    void graph(GraphState& state) const override
    {
        auto outputs = state.edges()[0].runNode(state.customNodes()[0]);
        ASSERT_EQ(outputs.size(), 2u);
        run_.alphabet   = copyBytes(outputs[0].getInput());
        run_.indices    = copyBytes(outputs[1].getInput());
        run_.indexWidth = outputs[1].getInput().eltWidth();
        for (auto& output : outputs) {
            output.setDestination(graphs::Store{}());
        }
    }

   private:
    NodeID node_;
    RunData& run_;
};

enum class TokenizeMode { Numeric, SortedNumeric, Fixed };

void appendCpuEncodedRun(
        std::vector<RunData>& runs,
        const Input& input,
        TokenizeMode mode)
{
    const bool fixed = mode == TokenizeMode::Fixed;
    RunData run{
        .transform = static_cast<ZL_IDType>(
                fixed ? ZL_StandardTransformID_tokenize_fixed
                      : ZL_StandardTransformID_tokenize_numeric),
        .eltWidth = input.eltWidth(),
        .original = copyBytes(input),
    };
    Compressor compressor;
    const NodeID node = fixed
            ? nodes::TokenizeStruct::node
            : nodes::TokenizeNumeric{ mode == TokenizeMode::SortedNumeric }
                      .parameterize(compressor);
    const auto graph  = compressor.registerFunctionGraph(
            std::make_shared<CaptureTokenizeOutputs>(node, run));
    (void)testkit::makeFrameWithGraph(compressor, graph, input);
    ASSERT_NE(run.indexWidth, 0u) << "CPU tokenize did not produce indices";
    runs.push_back(std::move(run));
}

template <typename Value>
void appendCpuEncodedRuns(std::vector<RunData>& runs)
{
    for (auto mode : { TokenizeMode::Numeric,
                       TokenizeMode::SortedNumeric,
                       TokenizeMode::Fixed }) {
        const size_t firstRun = runs.size();
        const auto append     = [&](size_t count, size_t distinct) {
            SCOPED_TRACE(
                    testing::Message()
                    << "mode=" << static_cast<int>(mode)
                    << " value bytes=" << sizeof(Value) << " values=" << count
                    << " distinct=" << distinct);
            std::vector<Value> values(count);
            for (size_t i = 0; i < count; ++i) {
                // Permute the low bits to get distinct values without
                // presenting the same order as the sorted dictionary.
                values[i] = static_cast<Value>(
                        (distinct - 1 - i % distinct)
                        * uint64_t{ 0x9e3779b97f4a7c15 });
            }
            const auto input = mode == TokenizeMode::Fixed
                        ? Input::refStruct(values.data(), values.size())
                        : Input::refNumeric(values.data(), values.size());
            appendCpuEncodedRun(runs, input, mode);
        };

        // Short runs, packet/warp tails, and a long run with a small table.
        for (size_t count : { 0,
                              1,
                              7,
                              8,
                              9,
                              15,
                              16,
                              17,
                              255,
                              256,
                              257,
                              511,
                              512,
                              513,
                              8193 }) {
            ASSERT_NO_FATAL_FAILURE(
                    append(count, std::min(count, size_t{ 64 })));
        }
        // Let the encoder choose the index width at both cardinality
        // transitions. Narrow values cannot have as many distinct symbols.
        for (size_t distinct : { 256, 257, 65536, 65537 }) {
            if (distinct - 1 <= std::numeric_limits<Value>::max()) {
                ASSERT_NO_FATAL_FAILURE(append(distinct + 17, distinct));
            }
        }
        if constexpr (sizeof(Value) == 4 || sizeof(Value) == 8) {
            // A dictionary that fits in the 2 KiB shared prefix and one
            // that needs a lookup beyond it.
            constexpr size_t kCachedEntries = (2 * 1024) / sizeof(Value);
            constexpr size_t kCount         = kCachedEntries + 1;
            ASSERT_NO_FATAL_FAILURE(append(kCount, kCachedEntries));
            ASSERT_NO_FATAL_FAILURE(append(kCount, kCount));
        }
        // Require decoder coverage across the batch without prescribing how
        // the encoder represents any individual fixture.
        for (size_t width : { 1, 2, 4 }) {
            if (width > sizeof(Value)) {
                continue;
            }
            EXPECT_TRUE(
                    std::any_of(
                            runs.cbegin() + firstRun,
                            runs.cend(),
                            [width](const auto& run) {
                                return run.indexWidth == width
                                        && !run.indices.empty();
                            }))
                    << "No run with " << width
                    << "-byte indices for mode=" << static_cast<int>(mode)
                    << " and " << sizeof(Value) << "-byte values";
        }
    }
}

void expectCpuEncodedRoundTrip(bool unaligned)
{
    std::vector<RunData> runs;
    // Every value differs from its neighbor. This catches a one-entry
    // lookup error even if the incorrect lookup stays inside the table.
    std::array<uint32_t, 37> alternating{};
    for (size_t i = 0; i < alternating.size(); ++i) {
        alternating[i] = i % 2 == 0 ? 0x10203040u : 0x50607080u;
    }
    ASSERT_NO_FATAL_FAILURE(appendCpuEncodedRun(
            runs,
            Input::refNumeric(alternating.data(), alternating.size()),
            TokenizeMode::Numeric));

    ASSERT_NO_FATAL_FAILURE(appendCpuEncodedRuns<uint8_t>(runs));
    ASSERT_NO_FATAL_FAILURE(appendCpuEncodedRuns<uint16_t>(runs));
    ASSERT_NO_FATAL_FAILURE(appendCpuEncodedRuns<uint32_t>(runs));
    ASSERT_NO_FATAL_FAILURE(appendCpuEncodedRuns<uint64_t>(runs));

    // Numeric tokenize preserves raw FP32 bit patterns, including signed
    // zero and NaN payloads.
    const uint32_t bits[]{ 0, 0x80000000, 0x7fc12345, 0x7f800000, 0xff800000 };
    ASSERT_NO_FATAL_FAILURE(appendCpuEncodedRun(
            runs,
            Input::refNumeric(bits, std::size(bits)),
            TokenizeMode::Numeric));

    expectBatchDecodes(runs, unaligned);
}

TEST(DecodeTokenizeCudaTest, RoundTripsCpuEncodedDataWithAlignedBuffers)
{
    expectCpuEncodedRoundTrip(false);
}

TEST(DecodeTokenizeCudaTest, RoundTripsCpuEncodedDataWithMisalignedBuffers)
{
    expectCpuEncodedRoundTrip(true);
}

RunData makeIndexedRun(
        ZL_IDType transform,
        size_t eltWidth,
        size_t indexWidth,
        size_t entries,
        size_t count)
{
    RunData data{
        .transform  = transform,
        .eltWidth   = eltWidth,
        .indexWidth = indexWidth,
        .alphabet   = std::vector<uint8_t>(entries * eltWidth),
        .indices    = std::vector<uint8_t>(count * indexWidth),
        .original   = std::vector<uint8_t>(count * eltWidth),
    };
    for (size_t i = 0; i < data.alphabet.size(); ++i) {
        data.alphabet[i] = static_cast<uint8_t>(i * 73 + i / 251);
    }
    for (size_t i = 0; i < count; ++i) {
        // Include out-of-range codes when the alphabet leaves room for them.
        const uint64_t index =
                i % 97 == 96 ? UINT64_MAX : (i * 5197 + i / 193) % entries;
        std::memcpy(data.indices.data() + i * indexWidth, &index, indexWidth);
    }
    EXPECT_TRUE(ZS_tokenizeDecode(
            data.original.data(),
            data.alphabet.data(),
            entries,
            data.indices.data(),
            count,
            eltWidth,
            indexWidth));
    return data;
}

bool sameTokenizeRange(const TokenizeRange& a, const TokenizeRange& b)
{
    return std::tie(
                   a.alphabet_d,
                   a.indices_d,
                   a.dst_d,
                   a.alphabetSize,
                   a.nbElts,
                   a.eltWidth,
                   a.indexWidth,
                   a.tiled,
                   a.interior)
            == std::tie(
                    b.alphabet_d,
                    b.indices_d,
                    b.dst_d,
                    b.alphabetSize,
                    b.nbElts,
                    b.eltWidth,
                    b.indexWidth,
                    b.tiled,
                    b.interior);
}

void expectMixedShardsDecode(
        const std::array<DeviceRun, 4>& deviceRuns,
        std::array<size_t, 2> descriptorCounts,
        std::array<size_t, 2> shortCounts      = { 1, 1 },
        std::optional<bool> expectLatencyTiles = std::nullopt,
        bool verifySingleCapturedLaunch        = false)
{
    const std::unique_ptr<Device> device = testkit::makeCurrentCudaTestDevice();
    const std::array runs{
        deviceRuns[0].bound(),
        deviceRuns[1].bound(),
        deviceRuns[2].bound(),
        deviceRuns[3].bound(),
    };
    const CudaStream native;
    const Stream stream = testkit::bindCudaTestStream(*device, native.get());
    const DecodeKernel* kernel = nullptr;
    std::array<ShardMeasure, 2> measures;
    for (size_t i = 0; i < measures.size(); ++i) {
        const std::array info{ runs[2 * i].info, runs[2 * i + 1].info };
        std::vector<DecodeShard> shards;
        ASSERT_FALSE(ZL_isError(chooseDecodeShards(
                stream.device().kernelTable(), info, shards)));
        ASSERT_EQ(shards.size(), 1u);
        if (kernel == nullptr) {
            kernel = shards.front().kernel;
        }
        ASSERT_NE(kernel, nullptr);
        ASSERT_EQ(kernel, shards.front().kernel);
        ASSERT_FALSE(ZL_isError(kernel->measure(info, measures[i])));
        EXPECT_EQ(measures[i].scratch.numDescriptors, descriptorCounts[i]);
        EXPECT_EQ(measures[i].values[0], shortCounts[i]);
    }
    BatchChoices choices;
    ASSERT_FALSE(ZL_isError(kernel->choose(measures, choices)));
    ASSERT_EQ(choices.descriptorSize, sizeof(TokenizeRange));
    const size_t numShort = shortCounts[0] + shortCounts[1];
    EXPECT_EQ(choices.values[0], numShort);
    const size_t count      = descriptorCounts[0] + descriptorCounts[1];
    const bool latencyTiles = useTokenizeLatencyTiles(
            choices.values[0], count, choices.values[3]);
    if (expectLatencyTiles.has_value()) {
        EXPECT_EQ(latencyTiles, *expectLatencyTiles);
    }
    std::vector<TokenizeRange> descriptors_h(count);
    size_t offset = 0;
    for (size_t i = 0; i < measures.size(); ++i) {
        ASSERT_FALSE(ZL_isError(kernel->describe(
                choices,
                { runs.data() + 2 * i, 2 },
                { reinterpret_cast<std::byte*>(descriptors_h.data() + offset),
                  descriptorCounts[i] * sizeof(TokenizeRange) })));
        for (size_t j = 0; j < descriptorCounts[i]; ++j) {
            EXPECT_EQ(descriptors_h[offset + j].tiled, j >= shortCounts[i]);
        }
        offset += descriptorCounts[i];
    }
    const auto scratch_d = deviceAlloc<TokenizeRange>(count);
    const auto word_d    = deviceAlloc<uint64_t>(1);
    const auto status_d  = deviceAlloc<uint32_t>(1);
    const auto reports_d = deviceAlloc<uint64_t>(reportsWordsOf(1));
    const size_t bytes   = count * sizeof(TokenizeRange);
    if (verifySingleCapturedLaunch) {
        // Capture only to count enqueued nodes; destroy the capture and run
        // the ordinary uncaptured launch below to verify decoded bytes.
        ZL_CUDA_CHECK(cudaStreamBeginCapture(
                native.get(), cudaStreamCaptureModeThreadLocal));
        const auto result = stream.launchBatch(
                *kernel,
                choices,
                { reinterpret_cast<const std::byte*>(descriptors_h.data()),
                  bytes },
                scratch_d.get(),
                bytes,
                { word_d.get(), status_d.get(), reports_d.get() });
        cudaGraph_t graph = nullptr;
        ZL_CUDA_CHECK(cudaStreamEndCapture(native.get(), &graph));
        const struct GraphGuard {
            cudaGraph_t handle;
            ~GraphGuard()
            {
                if (handle != nullptr) {
                    (void)cudaGraphDestroy(handle);
                }
            }
        } graphGuard{ graph };
        ASSERT_FALSE(ZL_isError(result))
                << ZL_ErrorCode_toString(ZL_errorCode(result));
        size_t numNodes = 0;
        ZL_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &numNodes));
        std::vector<cudaGraphNode_t> nodes(numNodes);
        ZL_CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &numNodes));
        size_t kernelNodes = 0;
        size_t memcpyNodes = 0;
        for (const cudaGraphNode_t node : nodes) {
            cudaGraphNodeType type{};
            ZL_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
            if (type == cudaGraphNodeTypeKernel) {
                ++kernelNodes;
            } else if (type == cudaGraphNodeTypeMemcpy) {
                ++memcpyNodes;
            }
        }
        EXPECT_EQ(kernelNodes, 1u);
        EXPECT_EQ(memcpyNodes, 1u);
    }
    const auto result = stream.launchBatch(
            *kernel,
            choices,
            { reinterpret_cast<const std::byte*>(descriptors_h.data()), bytes },
            scratch_d.get(),
            bytes,
            { word_d.get(), status_d.get(), reports_d.get() });
    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    ZL_CUDA_CHECK(cudaStreamSynchronize(native.get()));
    if (!latencyTiles && numShort > 0 && numShort < count) {
        // Verify that launchRuns packed all short descriptors from every shard
        // into [0, numShort) and all tiled descriptors into [numShort, count).
        std::vector<TokenizeRange> expectedRegrouped;
        expectedRegrouped.reserve(count);
        for (const bool tiled : { false, true }) {
            for (const auto& range : descriptors_h) {
                if ((range.tiled != 0) == tiled) {
                    expectedRegrouped.push_back(range);
                }
            }
        }
        ASSERT_EQ(expectedRegrouped.size(), count);
        std::vector<TokenizeRange> uploaded_h(count);
        ZL_CUDA_CHECK(cudaMemcpy(
                uploaded_h.data(),
                scratch_d.get(),
                bytes,
                cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < count; ++i) {
            EXPECT_TRUE(sameTokenizeRange(uploaded_h[i], expectedRegrouped[i]))
                    << "regrouped descriptor " << i;
        }
    }
    for (const auto& run : deviceRuns) {
        run.expectOriginalBytes();
    }
}

TEST(DecodeTokenizeCudaTest, RoutesMixedNumericShards)
{
    constexpr auto codec = ZL_StandardTransformID_tokenize_numeric;
    const std::array runs{
        makeIndexedRun(codec, 8, 1, 256, 65539),
        makeIndexedRun(codec, 8, 2, 256, 4096),
        makeIndexedRun(codec, 8, 4, 256, 4093),
        makeIndexedRun(codec, 4, 2, 32768, 32789),
    };
    const std::array deviceRuns{
        // Full interior tiles can use shifted vector loads, but the last
        // three indices end exactly at the end of the allocation.
        DeviceRun{ runs[0], { 1, 1, 0 } },
        DeviceRun{ runs[1], {} },
        DeviceRun{ runs[2], {} },
        DeviceRun{ runs[3], {} },
    };
    // 4096 is the whole-run cutoff for both shards; tiles are 2048 elements.
    expectMixedShardsDecode(deviceRuns, { 34, 18 });
}

TEST(DecodeTokenizeCudaTest, FusesShortAndTiledNumericRangesInSmallBatches)
{
    // Protects low-latency fusion of small mixed batches into a single
    // block-per-range CUDA kernel launch and single H2D copy. Fails if
    // useTokenizeLatencyTiles misclassifies boundary counts, if launchRuns
    // splits the 8-descriptor batch into two kernel launches, or if decoded
    // bytes mismatch CPU output.
    constexpr auto codec = ZL_StandardTransformID_tokenize_numeric;
    const std::array runs{
        makeIndexedRun(codec, 4, 2, 1025, 4097),
        makeIndexedRun(codec, 4, 1, 197, 511),
        makeIndexedRun(codec, 8, 2, 1153, 4403),
        makeIndexedRun(codec, 8, 2, 256, 1275),
    };
    constexpr uint64_t tiny   = tokenizeShortFlags(128, 4, 1, 64);
    constexpr uint64_t medium = tokenizeShortFlags(511, 4, 1, 197);
    EXPECT_TRUE(useTokenizeLatencyTiles(2, 8, tiny));
    EXPECT_TRUE(useTokenizeLatencyTiles(2, 2, medium));
    EXPECT_TRUE(useTokenizeLatencyTiles(1024, 1056, medium));
    EXPECT_FALSE(useTokenizeLatencyTiles(2, 2, tiny));
    EXPECT_TRUE(useTokenizeLatencyTiles(511, 511, medium));
    EXPECT_FALSE(useTokenizeLatencyTiles(512, 512, medium));
    EXPECT_TRUE(useTokenizeLatencyTiles(2045, 2048, medium));
    EXPECT_FALSE(useTokenizeLatencyTiles(2046, 2049, medium));
    EXPECT_FALSE(useTokenizeLatencyTiles(1024, 1056, tiny));
    EXPECT_FALSE(useTokenizeLatencyTiles(0, 8, medium));
    EXPECT_FALSE(useTokenizeLatencyTiles(1, 16384, medium));
    for (const auto offsets :
         { RunOffsets{}, RunOffsets{ 1, 1, 0 }, RunOffsets{ 0, 0, 1 } }) {
        const std::array deviceRuns{
            DeviceRun{ runs[0], offsets },
            DeviceRun{ runs[1], offsets },
            DeviceRun{ runs[2], offsets },
            DeviceRun{ runs[3], offsets },
        };
        // Each shard describes its short run first; all eight descriptors must
        // share one block-based kernel launch.
        expectMixedShardsDecode(
                deviceRuns,
                { 4, 4 },
                { 1, 1 },
                /*expectLatencyTiles=*/true,
                /*verifySingleCapturedLaunch=*/true);
    }
}

TEST(DecodeTokenizeCudaTest, TiledNumericGathersHandleShiftedPacketEdges)
{
    constexpr auto codec = ZL_StandardTransformID_tokenize_numeric;
    const std::array runs{
        makeIndexedRun(codec, 8, 2, 256, 65539),
        makeIndexedRun(codec, 8, 2, 256, 37),
        makeIndexedRun(codec, 4, 2, 32768, 32789),
        makeIndexedRun(codec, 4, 2, 32768, 29),
    };
    // Exercise full tiles as well as the short final tiles. DeviceRun sizes
    // each input allocation to end right after its stream bytes (verifiable
    // under Compute Sanitizer memcheck).
    for (const auto offsets : { RunOffsets{ 0, 0, 0 },
                                RunOffsets{ 1, 1, 0 },
                                RunOffsets{ 3, 3, 8 },
                                RunOffsets{ 1, 1, 1 } }) {
        const std::array deviceRuns{
            DeviceRun{ runs[0], offsets },
            DeviceRun{ runs[1], {} },
            DeviceRun{ runs[2], offsets },
            DeviceRun{ runs[3], {} },
        };
        expectMixedShardsDecode(deviceRuns, { 34, 18 });
    }
}

TEST(DecodeTokenizeCudaTest, KeepsWideU64RunsOnTheBlockPath)
{
    // Protects block-path routing for wide 64-bit dictionaries
    // (isWideDictionaryGather<uint64_t>, >256 entries with 2-byte indices)
    // across both sides of directWideDictionary's 1,024-element unroll stride
    // and multi-tile splits. Fails if wide 64-bit runs fall back to warp
    // descriptors or produce wrong decoded bytes.
    constexpr auto codec = ZL_StandardTransformID_tokenize_numeric;
    const std::array runs{
        makeIndexedRun(codec, 8, 2, 4096, 1024),
        makeIndexedRun(codec, 8, 2, 4096, 1025),
        makeIndexedRun(codec, 8, 2, 4096, 4097),
        makeIndexedRun(codec, 8, 2, 256, 4096),
    };
    // Both 1024 and 1025 elements fit in one block range across the
    // directWideDictionary unroll stride; the 4097-element run splits into two
    // full tiles plus a 1-element tail.
    for (const auto offsets : { RunOffsets{ 0, 0, 0 },
                                RunOffsets{ 1, 1, 0 },
                                RunOffsets{ 0, 0, 1 } }) {
        const std::array deviceRuns{
            DeviceRun{ runs[0], offsets },
            DeviceRun{ runs[1], offsets },
            DeviceRun{ runs[2], offsets },
            DeviceRun{ runs[3], {} },
        };
        expectMixedShardsDecode(deviceRuns, { 2, 4 }, { 0, 1 });
    }
}

TEST(DecodeTokenizeCudaTest, DecodesShortWideU64WithExactOffsetBuffers)
{
    constexpr auto codec = ZL_StandardTransformID_tokenize_numeric;
    const std::array runs{
        makeIndexedRun(codec, 8, 2, 257, 128),
        makeIndexedRun(codec, 8, 2, 257, 129),
        makeIndexedRun(codec, 8, 2, 4096, 256),
        makeIndexedRun(codec, 8, 2, 4096, 257),
    };
    // The buffers have no padding after their usable bytes. The 257-entry
    // cases hit both ends of the alphabet as well as out-of-range indices.
    for (const auto offsets : { RunOffsets{ 1, 0, 0 },
                                RunOffsets{ 0, 1, 0 },
                                RunOffsets{ 7, 1, 0 },
                                RunOffsets{ 1, 1, 1 } }) {
        const std::array deviceRuns{
            DeviceRun{ runs[0], offsets },
            DeviceRun{ runs[1], offsets },
            DeviceRun{ runs[2], offsets },
            DeviceRun{ runs[3], offsets },
        };
        expectMixedShardsDecode(deviceRuns, { 2, 2 }, { 0, 0 });
    }
}

TEST(DecodeTokenizeCudaTest, RoutesMixedFixedShards)
{
    constexpr auto codec = ZL_StandardTransformID_tokenize_fixed;
    const std::array runs{
        makeIndexedRun(codec, 2, 1, 62, 18007),
        makeIndexedRun(codec, 2, 1, 64, 2049),
        makeIndexedRun(codec, 3, 1, 62, 18007),
        makeIndexedRun(codec, 3, 1, 62, 517),
    };
    const std::array deviceRuns{
        DeviceRun{ runs[0], {} },
        DeviceRun{ runs[1], {} },
        DeviceRun{ runs[2], { 1, 1, 0 } },
        DeviceRun{ runs[3], {} },
    };
    expectMixedShardsDecode(deviceRuns, { 10, 10 }, { 0, 1 });
    const std::array offsetRuns{
        DeviceRun{ runs[0], { 1, 1, 0 } },
        DeviceRun{ runs[1], { 1, 1, 0 } },
        DeviceRun{ runs[2], { 0, 1, 1 } },
        DeviceRun{ runs[3], { 1, 3, 1 } },
    };
    expectMixedShardsDecode(offsetRuns, { 10, 10 }, { 0, 1 });

    // Both shards now have only small two-byte tiles. The dedicated launch
    // must handle an offset dictionary and indices and an unaligned output.
    for (size_t outputOffset : { 0, 1 }) {
        const std::array smallFixedTiles{
            DeviceRun{ runs[0], {} },
            DeviceRun{ runs[1], {} },
            DeviceRun{ runs[0], { 1, 1, outputOffset } },
            DeviceRun{ runs[1], { 1, 1, 0 } },
        };
        expectMixedShardsDecode(smallFixedTiles, { 10, 10 }, { 0, 0 });
    }
}

TEST(DecodeTokenizeCudaTest, KeepsExpensiveRunsOnBlocksAcrossBatchBoundaries)
{
    constexpr auto numeric = ZL_StandardTransformID_tokenize_numeric;
    constexpr auto fixed   = ZL_StandardTransformID_tokenize_fixed;
    const auto shortData   = makeIndexedRun(numeric, 8, 2, 4096, 1024);
    const auto nextData    = makeIndexedRun(numeric, 8, 2, 4096, 1025);
    const auto longData    = makeIndexedRun(numeric, 8, 2, 4096, 4097);
    const auto fixedData   = makeIndexedRun(fixed, 2, 1, 64, 4096);
    const DeviceRun shortRun{ shortData, {} };
    const DeviceRun nextRun{ nextData, {} };
    const DeviceRun longRun{ longData, {} };
    const DeviceRun fixedRun{ fixedData, {} };
    const auto& kernel         = tokenizeCudaKernels(false).front();
    const auto expectBlockPlan = [&](const DeviceRun& run,
                                     size_t count,
                                     const DeviceRun* tail,
                                     size_t expectedDescriptors) {
        SCOPED_TRACE(count);
        std::vector<CodecRunInfo> info(count, run.bound().info);
        if (tail != nullptr) {
            info.push_back(tail->bound().info);
        }
        constexpr size_t kShardRuns = 64;
        std::vector<ShardMeasure> measures;
        size_t descriptors = 0;
        for (size_t i = 0; i < info.size(); i += kShardRuns) {
            auto& measure = measures.emplace_back();
            ASSERT_FALSE(ZL_isError(kernel.measure(
                    { info.data() + i, std::min(kShardRuns, info.size() - i) },
                    measure)));
            EXPECT_EQ(measure.values[0], 0u);
            descriptors += measure.scratch.numDescriptors;
        }
        BatchChoices choices;
        ASSERT_FALSE(ZL_isError(kernel.choose(measures, choices)));
        EXPECT_EQ(choices.values[0], 0u);
        EXPECT_EQ(descriptors, expectedDescriptors);
    };

    expectBlockPlan(shortRun, 512, nullptr, 512);
    expectBlockPlan(nextRun, 512, nullptr, 512);
    expectBlockPlan(shortRun, 2045, &longRun, 2048);
    expectBlockPlan(shortRun, 2046, &longRun, 2049);
    expectBlockPlan(fixedRun, 511, nullptr, 511);
    expectBlockPlan(fixedRun, 512, nullptr, 512);
}

void expectShortPathDecodes(
        poly::span<const DeviceRun> deviceRuns,
        TokenizeShortPath path)
{
    const auto count = static_cast<uint32_t>(deviceRuns.size());
    std::vector<TokenizeRange> ranges;
    ranges.reserve(count);
    for (const auto& run : deviceRuns) {
        const auto range = asTokenizeRange(run.bound());
        ASSERT_TRUE(range.has_value());
        ranges.push_back(*range);
    }
    const auto ranges_d = deviceAlloc<TokenizeRange>(count);
    ZL_CUDA_CHECK(cudaMemcpy(
            ranges_d.get(),
            ranges.data(),
            count * sizeof(TokenizeRange),
            cudaMemcpyHostToDevice));
    const CudaStream stream;
    for (const bool sectorStores : { false, true }) {
        SCOPED_TRACE(sectorStores ? "sector_stores" : "portable");
        for (const auto& run : deviceRuns) {
            run.resetOutput(stream.get());
        }
        if (sectorStores) {
            launchTokenizeRuns<true>(ranges_d.get(), count, stream.get(), path);
        } else {
            launchTokenizeRuns<false>(
                    ranges_d.get(), count, stream.get(), path);
        }
        ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        for (const auto& run : deviceRuns) {
            run.expectOriginalBytes();
        }
    }
}

void expectTilePathDecodes(
        poly::span<const DeviceRun> deviceRuns,
        TokenizeTilePath path)
{
    const auto count = static_cast<uint32_t>(deviceRuns.size());
    std::vector<TokenizeRange> ranges_h;
    ranges_h.reserve(count);
    for (const auto& run : deviceRuns) {
        const auto range = asTokenizeRange(run.bound());
        ASSERT_TRUE(range.has_value());
        ranges_h.push_back(*range);
    }
    const auto ranges_d = deviceAlloc<TokenizeRange>(count);
    ZL_CUDA_CHECK(cudaMemcpy(
            ranges_d.get(),
            ranges_h.data(),
            count * sizeof(TokenizeRange),
            cudaMemcpyHostToDevice));
    const CudaStream stream;
    for (const bool sectorStores : { false, true }) {
        SCOPED_TRACE(sectorStores ? "sector_stores" : "portable");
        for (const auto& run : deviceRuns) {
            run.resetOutput(stream.get());
        }
        if (sectorStores) {
            launchTokenizeTiles<true>(
                    ranges_d.get(), count, stream.get(), path);
        } else {
            launchTokenizeTiles<false>(
                    ranges_d.get(), count, stream.get(), path);
        }
        ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        for (const auto& run : deviceRuns) {
            run.expectOriginalBytes();
        }
    }
}

TEST(DecodeTokenizeCudaTest, DecodesCompactRunsWithMixedAlignment)
{
    constexpr auto codec   = ZL_StandardTransformID_tokenize_fixed;
    constexpr size_t kRuns = 41;
    std::vector<RunData> data;
    std::vector<DeviceRun> deviceRuns;
    data.reserve(kRuns);
    deviceRuns.reserve(kRuns);
    for (size_t i = 0; i < kRuns; ++i) {
        data.push_back(makeIndexedRun(codec, 2, 1, 24 + i % 9, 128));
        // Most outputs fit sector stores; one warp must instead take the
        // ordinary path. The last group contains only one valid descriptor.
        deviceRuns.emplace_back(
                data.back(), RunOffsets{ i % 2, i % 4, i == 6 });
    }
    expectShortPathDecodes(deviceRuns, TokenizeShortPath::compactFixed2);
}

TEST(DecodeTokenizeCudaTest, DecodesShiftedFixed2PacketsInWarpRuns)
{
    constexpr auto codec = ZL_StandardTransformID_tokenize_fixed;
    const std::array runs{
        makeIndexedRun(codec, 2, 1, 64, 512),
        makeIndexedRun(codec, 2, 1, 64, 513),
        makeIndexedRun(codec, 2, 1, 64, 2047),
    };
    // Different widths of the bounded prefix and tail share a block;
    // only the run with an unaligned output must use the generic gather.
    const std::array deviceRuns{
        DeviceRun{ runs[0], {} },          DeviceRun{ runs[0], { 1, 1, 0 } },
        DeviceRun{ runs[1], { 0, 3, 0 } }, DeviceRun{ runs[1], { 1, 2, 1 } },
        DeviceRun{ runs[2], { 1, 1, 0 } },
    };
    expectShortPathDecodes(deviceRuns, TokenizeShortPath::sectorFixed2);
}

TEST(DecodeTokenizeCudaTest, DecodesShiftedSevenByteLookahead)
{
    // Protects the Blackwell ExtraWords == 2 shifted-index lookahead
    // (loadWideIndices<16, 2>) and its final-packet tail guard for 4-byte
    // values with 1-byte indices and 32-byte aligned destinations on both
    // warp (launchTokenizeRuns) and block (launchTokenizeTiles) paths. Fails
    // if shifted loads misalign bytes, drop tail elements at 32/33 or 512/513,
    // or overwrite guard canaries.
    constexpr auto codec = ZL_StandardTransformID_tokenize_numeric;
    const std::array runs{
        makeIndexedRun(codec, 4, 1, 197, 32),
        makeIndexedRun(codec, 4, 1, 197, 33),
        makeIndexedRun(codec, 4, 1, 197, 512),
        makeIndexedRun(codec, 4, 1, 197, 513),
        makeIndexedRun(codec, 4, 1, 256, 512),
        makeIndexedRun(codec, 4, 1, 256, 513),
    };
    std::vector<DeviceRun> deviceRuns;
    deviceRuns.reserve(runs.size() * 3);
    for (const auto& run : runs) {
        // Offsets 7 and 4 produce skew == 7 and skew == 4 (>= 4) on 256-byte
        // aligned allocations, exercising ExtraWords == 2 on both sides of the
        // tail-guard boundary.
        for (const auto offset : { RunOffsets{ 7, 7, 0 },
                                   RunOffsets{ 0, 7, 0 },
                                   RunOffsets{ 4, 4, 0 } }) {
            deviceRuns.emplace_back(run, offset);
        }
    }
    {
        SCOPED_TRACE("warp_runs");
        ASSERT_NO_FATAL_FAILURE(
                expectShortPathDecodes(deviceRuns, TokenizeShortPath::generic));
    }
    for (const auto& run : deviceRuns) {
        run.resetOutput();
    }
    {
        SCOPED_TRACE("block_tiles");
        ASSERT_NO_FATAL_FAILURE(
                expectTilePathDecodes(deviceRuns, TokenizeTilePath::generic));
    }
}

TEST(DecodeTokenizeCudaTest, RegroupsMixedNumericShardsAboveLatencyLimit)
{
    // Protects multi-shard descriptor regrouping in launchRuns when a mixed
    // numeric batch exceeds the 2,048-descriptor latency limit (2,052
    // descriptors across two interleaved shards). Also exercises
    // tryDecodeCachedU64 on both block (2-byte indices) and warp (2- and
    // 4-byte indices) paths plus shifted 7-byte tiled byte-index lookahead.
    // Fails if latency routing fires above 2,048 descriptors, if regrouped
    // descriptors land at wrong device scratch offsets, or if any output byte
    // or canary diverges from CPU ZS_tokenizeDecode.
    constexpr auto codec = ZL_StandardTransformID_tokenize_numeric;
    const std::array runs{
        makeIndexedRun(codec, 8, 2, 256, 2097153),
        makeIndexedRun(codec, 8, 2, 256, 4096),
        makeIndexedRun(codec, 4, 1, 197, 2097155),
        makeIndexedRun(codec, 8, 4, 256, 4093),
    };
    const std::array deviceRuns{
        DeviceRun{ runs[0], {} },
        DeviceRun{ runs[1], {} },
        DeviceRun{ runs[2], { 7, 7, 0 } },
        DeviceRun{ runs[3], {} },
    };
    expectMixedShardsDecode(
            deviceRuns,
            { 1026, 1026 },
            { 1, 1 },
            /*expectLatencyTiles=*/false);
}

TEST(DecodeTokenizeCudaTest, RegroupsMixedFixedShardsAboveLatencyLimit)
{
    // Protects multi-shard descriptor regrouping for tokenize_fixed above the
    // 2,048-descriptor latency limit (2,051 descriptors across two interleaved
    // shards), exercising warp-level decodeFixed3Sectors (aligned and shifted
    // 3-byte short runs) alongside fixed2 and fixed3 block tiles. Fails if
    // regrouping misplaces descriptors across shards or if any decoded byte or
    // canary diverges from CPU ZS_tokenizeDecode.
    constexpr auto codec = ZL_StandardTransformID_tokenize_fixed;
    const std::array runs{
        makeIndexedRun(codec, 3, 1, 62, 2097155),
        makeIndexedRun(codec, 3, 1, 62, 517),
        makeIndexedRun(codec, 2, 1, 64, 2096000),
        makeIndexedRun(codec, 3, 1, 62, 517),
    };
    const std::array deviceRuns{
        DeviceRun{ runs[0], { 1, 1, 0 } },
        DeviceRun{ runs[1], {} },
        DeviceRun{ runs[2], { 1, 1, 0 } },
        DeviceRun{ runs[3], { 1, 1, 0 } },
    };
    expectMixedShardsDecode(
            deviceRuns,
            { 1026, 1025 },
            { 1, 1 },
            /*expectLatencyTiles=*/false);
}

TEST(DecodeTokenizeCudaTest, DeviceSetupAndLaunchPreservePendingCudaError)
{
    // Protects immutable per-ordinal Device setup and tokenize launch without
    // disturbing a caller's pending CUDA error, exercising separate Device
    // handles across two GPU ordinals when available.
    int initialDevice = 0;
    int deviceCount   = 0;
    ZL_CUDA_CHECK(cudaGetDevice(&initialDevice));
    ZL_CUDA_CHECK(cudaGetDeviceCount(&deviceCount));

    ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);
    const Result<std::unique_ptr<Device>> setup = makeCudaDevice(initialDevice);
    EXPECT_FALSE(setup.isError())
            << ZL_ErrorCode_toString(ZL_errorCode(setup.report()));
    EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidDevice);

    const auto data = makeIndexedRun(
            ZL_StandardTransformID_tokenize_numeric, 4, 1, 64, 513);
    const auto decodeOnDevice = [&](int ordinal) {
        Result<std::unique_ptr<Device>> created = makeCudaDevice(ordinal);
        ASSERT_FALSE(created.isError())
                << ZL_ErrorCode_toString(ZL_errorCode(created.report()));
        const std::unique_ptr<Device> device = std::move(created).value();
        const DeviceRun run{ data, { 7, 7, 0 } };
        const BoundCodecRun bound = run.bound();
        const CudaStream native;
        const Result<Stream> boundStream = device->bindStream(native.get());
        ASSERT_FALSE(boundStream.isError());
        const Stream& stream = boundStream.value();
        const auto& tokenizeKernels =
                stream.device()
                        .kernelTable()
                        .decode[ZL_StandardTransformID_tokenize_numeric];
        ASSERT_FALSE(tokenizeKernels.empty());
        const auto failure_d = deviceAlloc<uint64_t>(1);
        ZL_CUDA_CHECK(cudaMemset(failure_d.get(), 0, sizeof(uint64_t)));
        ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);
        const ZL_Report res = testkit::launchRuns(
                stream,
                tokenizeKernels.front(),
                { &bound, 1 },
                testkit::withUnreadFrameStatuses(failure_d.get()));
        EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidDevice);
        ASSERT_FALSE(ZL_isError(res))
                << ZL_ErrorCode_toString(ZL_errorCode(res));
        ZL_CUDA_CHECK(cudaStreamSynchronize(native.get()));
        run.expectOriginalBytes();
    };

    ASSERT_NO_FATAL_FAILURE(decodeOnDevice(initialDevice));
    if (deviceCount >= 2) {
        const int otherDevice = (initialDevice + 1) % deviceCount;
        ZL_CUDA_CHECK(cudaSetDevice(otherDevice));
        const auto restoreDevice = [&]() {
            (void)cudaSetDevice(initialDevice);
        };
        struct RestoreGuard {
            decltype(restoreDevice) fn;
            ~RestoreGuard()
            {
                fn();
            }
        } guard{ restoreDevice };
        ASSERT_NO_FATAL_FAILURE(decodeOnDevice(otherDevice));
    }
}

TEST(DecodeTokenizeCudaTest, SelectsSectorStoresOnlyForCompatibleTargetAndBuild)
{
    const auto portable = tokenizeCudaKernels(false);
    const auto sector   = tokenizeCudaKernels(true);

    const bool builtForSm100 = tokenizeSectorStoresBuiltFor(10, 0);
    const bool builtForSm103 = tokenizeSectorStoresBuiltFor(10, 3);
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 13
    EXPECT_EQ(builtForSm100, cudaBuildSupportsMinArch(1000, 10, 0));
    EXPECT_EQ(builtForSm103, cudaBuildSupportsMinArch(1000, 10, 3));
#else
    EXPECT_FALSE(builtForSm100);
    EXPECT_FALSE(builtForSm103);
#endif
    EXPECT_FALSE(tokenizeSectorStoresBuiltFor(8, 0));
    EXPECT_FALSE(tokenizeSectorStoresBuiltFor(9, 0));

    EXPECT_EQ(tokenizeCudaKernels().data(), portable.data());
    EXPECT_EQ(
            tokenizeCudaKernels(CudaTarget{ 8, 0, 13000 }).data(),
            portable.data());
    EXPECT_EQ(
            tokenizeCudaKernels(CudaTarget{ 9, 0, 13000 }).data(),
            portable.data());
    EXPECT_EQ(
            tokenizeCudaKernels(CudaTarget{ 10, 0, 12090 }).data(),
            portable.data());
    EXPECT_EQ(
            tokenizeCudaKernels(CudaTarget{ 10, 0, 13000 }).data(),
            builtForSm100 ? sector.data() : portable.data());
    EXPECT_EQ(
            tokenizeCudaKernels(CudaTarget{ 10, 3, 13030 }).data(),
            builtForSm103 ? sector.data() : portable.data());

    // A pending CUDA error does not block probing and is preserved.
    const bool expectedPreferred =
            tokenizeSectorStoresPreferredOnCurrentDevice();
    ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);
    const bool preferredWhilePending =
            tokenizeSectorStoresPreferredOnCurrentDevice();
    EXPECT_EQ(preferredWhilePending, expectedPreferred);
    EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidDevice);
}

TEST(DecodeTokenizeCudaTest, RejectsTruncatedDescriptorBufferBeforeCountCheck)
{
    // Protects validation ordering in launchRuns: a descriptor buffer whose
    // byte size is not a whole multiple of sizeof(TokenizeRange) must return
    // parameter_invalid rather than tripping logicError (which aborts under
    // ZL_ENABLE_ASSERT) on choices.values[kShortRuns] > truncated numRanges.
    const DecodeKernel& kernel = tokenizeCudaKernels().front();
    BatchChoices choices{};
    choices.descriptorSize = sizeof(TokenizeRange);
    choices.alignment      = alignof(TokenizeRange);
    choices.values[0]      = 1;
    const std::array<std::byte, 1> truncated_h{ std::byte{ 0 } };
    const auto scratch_d = deviceAlloc<TokenizeRange>(1);
    const auto word_d    = deviceAlloc<uint64_t>(1);
    const auto status_d  = deviceAlloc<uint32_t>(1);
    const auto reports_d = deviceAlloc<uint64_t>(reportsWordsOf(1));
    const CudaStream native;

    const ZL_Report res = kernel.launch(
            choices,
            truncated_h,
            scratch_d.get(),
            sizeof(TokenizeRange),
            { word_d.get(), status_d.get(), reports_d.get() },
            native.get());
    EXPECT_EQ(ZL_errorCode(res), ZL_ErrorCode_parameter_invalid);
}

} // namespace
} // namespace openzl::gpu
