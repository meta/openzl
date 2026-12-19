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
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "contrib/gpu/src/codecs/tokenize/decode_tokenize.cuh"
#include "contrib/gpu/src/codecs/tokenize/decode_tokenize_binding.hpp"
#include "contrib/gpu/src/codecs/tokenize/decode_tokenize_cuda.hpp"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/common/tests/unread_frame_statuses.h"
#include "contrib/gpu/src/device/cuda_device.hpp"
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

// The device runs end exactly at the input allocations' ends. On an
// unaligned run, the bytes before the streams were never initialized.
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

void expectDeviceRunsDecode(const std::vector<DeviceRun>& device)
{
    // Exercise the portable path even when the test is running on Blackwell.
    const DecodeKernel& kernel = tokenizeCudaKernels(false).front();
    std::vector<BoundCodecRun> runs;
    for (const auto& run : device) {
        runs.push_back(run.bound());
        ASSERT_TRUE(kernel.accepts(runs.back().info)) << "run " << runs.size();
    }

    const CudaStream stream;
    const auto cudaDevice = makeCurrentCudaDevice();
    ASSERT_NE(cudaDevice, nullptr);
    std::optional<Stream> wrapped;
    ASSERT_FALSE(ZL_isError(cudaDevice->wrapStream(stream.get(), wrapped)));
    ASSERT_TRUE(wrapped.has_value());
    const auto failure_d = deviceAlloc<uint64_t>(1);
    ZL_CUDA_CHECK(cudaMemset(failure_d.get(), 0, sizeof(uint64_t)));
    const ZL_Report result = testkit::launchRuns(
            *wrapped,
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

void expectMixedShardsDecode(
        const std::array<DeviceRun, 4>& deviceRuns,
        std::array<size_t, 2> descriptorCounts,
        std::array<size_t, 2> shortCounts = { 1, 1 })
{
    auto device = makeCurrentCudaDevice();
    ASSERT_NE(device, nullptr);
    const std::array runs{
        deviceRuns[0].bound(),
        deviceRuns[1].bound(),
        deviceRuns[2].bound(),
        deviceRuns[3].bound(),
    };
    const DecodeKernel* kernel = nullptr;
    std::array<ShardMeasure, 2> measures;
    for (size_t i = 0; i < measures.size(); ++i) {
        const std::array info{ runs[2 * i].info, runs[2 * i + 1].info };
        std::vector<DecodeShard> shards;
        ASSERT_FALSE(ZL_isError(device->chooseDecodeShards(info, shards)));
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
    EXPECT_EQ(choices.values[0], shortCounts[0] + shortCounts[1]);
    const size_t count = descriptorCounts[0] + descriptorCounts[1];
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
    const CudaStream native;
    std::optional<Stream> stream;
    ASSERT_FALSE(ZL_isError(device->wrapStream(native.get(), stream)));
    ASSERT_TRUE(stream.has_value());
    const size_t bytes = count * sizeof(TokenizeRange);
    const auto result  = stream->launchBatch(
            *kernel,
            choices,
            { reinterpret_cast<const std::byte*>(descriptors_h.data()), bytes },
            scratch_d.get(),
            bytes,
            { word_d.get(), status_d.get(), reports_d.get() });
    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    ZL_CUDA_CHECK(cudaStreamSynchronize(native.get()));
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
        // Each shard describes its short run first, but all eight
        // descriptors must work together in the same block-based launch.
        expectMixedShardsDecode(deviceRuns, { 4, 4 });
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
    // Exercise full tiles as well as the short final tiles. DeviceRun leaves
    // no readable padding after each index array or dictionary.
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

TEST(DecodeTokenizeCudaTest, KeepsWideU64OnTheBlockPathAcrossTheOldCutoff)
{
    constexpr auto codec = ZL_StandardTransformID_tokenize_numeric;
    const std::array runs{
        makeIndexedRun(codec, 8, 2, 4096, 1024),
        makeIndexedRun(codec, 8, 2, 4096, 1025),
        makeIndexedRun(codec, 8, 2, 4096, 4097),
        makeIndexedRun(codec, 8, 2, 256, 4096),
    };
    // Both sides of 1024 fit in one block range. The 4097-element run
    // still has two full tiles and an exact tail.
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
    bool sectors = false;
#if __CUDACC_VER_MAJOR__ >= 13
    int ordinal = 0;
    int major   = 0;
    ZL_CUDA_CHECK(cudaGetDevice(&ordinal));
    ZL_CUDA_CHECK(cudaDeviceGetAttribute(
            &major, cudaDevAttrComputeCapabilityMajor, ordinal));
    sectors = major >= 10;
#endif
    if (sectors) {
        launchTokenizeRuns<true>(ranges_d.get(), count, stream.get(), path);
    } else {
        launchTokenizeRuns<false>(ranges_d.get(), count, stream.get(), path);
    }
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    for (const auto& run : deviceRuns) {
        run.expectOriginalBytes();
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

} // namespace
} // namespace openzl::gpu
