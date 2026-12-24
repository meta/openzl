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
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <vector>

#include "contrib/gpu/src/codecs/bitpack/decode_bitpack.cuh"
#include "contrib/gpu/src/codecs/bitpack/decode_bitpack_cuda.hpp"
#include "contrib/gpu/src/codecs/bitpack/tests/bitpack_test_frames.hpp"
#include "contrib/gpu/src/common/cuda_raii.cuh"

namespace openzl::gpu {
namespace {

constexpr uint8_t kCanary    = 0x55;
constexpr size_t kGuardBytes = 32;

class DeviceRun {
   public:
    DeviceRun(
            const test::BitpackCpuFixture& fixture,
            size_t srcSkew,
            size_t dstSkew)
            : fixture_(fixture),
              srcSkew_(srcSkew),
              dstOffset_(kGuardBytes + dstSkew),
              src_(deviceAlloc<uint8_t>(srcSkew + fixture.packed.size())),
              dst_(deviceAlloc<uint8_t>(outputBytes())),
              input_{ { ZL_Type_serial, fixture.packed.size(), 1 },
                      { fixture.packed.size(), 0 } },
              output_{ fixture.output, { fixture.decoded.size(), 0 } },
              packed_{ src_.get() + srcSkew },
              decoded_{ dst_.get() + dstOffset_ }
    {
        // No readable padding at the end, and no initialized prefix.
        if (!fixture.packed.empty()) {
            ZL_CUDA_CHECK(cudaMemcpy(
                    src_.get() + srcSkew,
                    fixture.packed.data(),
                    fixture.packed.size(),
                    cudaMemcpyHostToDevice));
        }
    }

    BoundCodecRun bound() const
    {
        return {
            { fixture_.transform,
              fixture_.formatVersion,
              fixture_.header,
              { &input_, 1 },
              { &output_, 1 } },
            { &packed_, 1 },
            { &decoded_, 1 },
        };
    }

    void reset(cudaStream_t stream) const
    {
        ZL_CUDA_CHECK(
                cudaMemsetAsync(dst_.get(), kCanary, outputBytes(), stream));
    }

    void expectCpuParity() const
    {
        SCOPED_TRACE(
                testing::Message() << "id=" << fixture_.transform.trid
                                   << " width=" << fixture_.output.eltWidth
                                   << " bits=" << fixture_.nbBits
                                   << " count=" << fixture_.output.numElts
                                   << " offsets (src,dst)=" << srcSkew_ << ','
                                   << dstOffset_ - kGuardBytes);
        std::vector<uint8_t> actual(outputBytes());
        ZL_CUDA_CHECK(cudaMemcpy(
                actual.data(),
                dst_.get(),
                actual.size(),
                cudaMemcpyDeviceToHost));
        const auto begin   = actual.cbegin() + dstOffset_;
        const auto end     = begin + fixture_.decoded.size();
        const auto isGuard = [](uint8_t byte) { return byte == kCanary; };
        EXPECT_TRUE(std::all_of(actual.cbegin(), begin, isGuard));
        EXPECT_TRUE(std::all_of(end, actual.cend(), isGuard));
        const auto mismatch =
                std::mismatch(begin, end, fixture_.decoded.cbegin());
        EXPECT_EQ(mismatch.first, end)
                << "first differing decoded byte: " << mismatch.first - begin;
    }

   private:
    size_t outputBytes() const
    {
        return dstOffset_ + fixture_.decoded.size() + kGuardBytes;
    }

    const test::BitpackCpuFixture& fixture_;
    size_t srcSkew_;
    size_t dstOffset_;
    DevicePtr<uint8_t> src_;
    DevicePtr<uint8_t> dst_;
    InputStreamInfo input_;
    OutputStreamInfo output_;
    BoundInputStream packed_;
    BoundOutputStream decoded_;
};

class BoundBatch {
   public:
    explicit BoundBatch(poly::span<const DeviceRun> devices)
            : numFrames_(devices.size()),
              failureWord_d_(deviceAlloc<uint64_t>(1)),
              frameStatuses_d_(deviceAlloc<uint32_t>(numFrames_)),
              reports_d_(deviceAlloc<uint64_t>(reportsWordsOf(numFrames_)))
    {
        // Partition each shard by the production accepts predicates, then
        // join the corresponding descriptors before launching each route.
        std::vector<unsigned> matches(devices.size());
        for (const auto& kernel : bitpackCudaKernels()) {
            std::array<std::vector<BoundCodecRun>, 2> byShard;
            for (size_t i = 0; i < devices.size(); ++i) {
                const auto run = devices[i].bound();
                if (kernel.accepts(run.info)) {
                    ++matches[i];
                    byShard[i >= devices.size() / 2].push_back(run);
                }
            }
            if (byShard[0].empty() && byShard[1].empty()) {
                continue;
            }
            std::array<ShardMeasure, 2> measures;
            for (size_t i = 0; i < byShard.size(); ++i) {
                std::vector<CodecRunInfo> infos;
                for (const auto& run : byShard[i]) {
                    infos.push_back(run.info);
                }
                check(kernel.measure(infos, measures[i]));
            }
            auto& route = routes_.emplace_back(RoutedBatch{ &kernel });
            check(kernel.choose(measures, route.choices));
            const size_t count = measures[0].scratch.numDescriptors
                    + measures[1].scratch.numDescriptors;
            route.descriptors.resize(count * route.choices.descriptorSize);
            route.scratch = deviceAlloc<std::byte>(route.descriptors.size());
            size_t offset = 0;
            for (size_t i = 0; i < byShard.size(); ++i) {
                const size_t bytes = measures[i].scratch.numDescriptors
                        * route.choices.descriptorSize;
                if (bytes != 0) {
                    check(kernel.describe(
                            route.choices,
                            byShard[i],
                            { route.descriptors.data() + offset, bytes }));
                }
                offset += bytes;
            }
        }
        if (std::any_of(matches.begin(), matches.end(), [](auto n) {
                return n != 1;
            })) {
            throw std::runtime_error(
                    "each Bitpack run must match exactly one route");
        }
    }

    ZL_Report launch(cudaStream_t stream) const
    {
        // Initialize the executor-owned failure storage on the caller stream.
        ZL_CUDA_CHECK(cudaMemsetAsync(
                failureWord_d_.get(), 0, sizeof(uint64_t), stream));
        ZL_CUDA_CHECK(cudaMemsetAsync(
                frameStatuses_d_.get(),
                0,
                numFrames_ * sizeof(uint32_t),
                stream));
        ZL_CUDA_CHECK(cudaMemsetAsync(
                reports_d_.get(),
                0xff,
                reportsWordsOf(numFrames_) * sizeof(uint64_t),
                stream));
        const FailureOutputs failure{ failureWord_d_.get(),
                                      frameStatuses_d_.get(),
                                      reports_d_.get() };
        for (const auto& route : routes_) {
            const auto report = route.kernel->launch(
                    route.choices,
                    route.descriptors,
                    route.scratch.get(),
                    route.descriptors.size(),
                    failure,
                    stream);
            if (ZL_isError(report)) {
                return report;
            }
        }
        return ZL_returnSuccess();
    }

    size_t descriptorCount() const
    {
        size_t count = 0;
        for (const auto& route : routes_) {
            count += route.descriptors.size() / route.choices.descriptorSize;
        }
        return count;
    }

    size_t descriptorBytes() const
    {
        size_t count = 0;
        for (const auto& route : routes_) {
            count += route.descriptors.size();
        }
        return count;
    }

    void clearScratch(cudaStream_t stream) const
    {
        for (const auto& route : routes_) {
            ZL_CUDA_CHECK(cudaMemsetAsync(
                    route.scratch.get(), 0, route.descriptors.size(), stream));
        }
    }

    void overwriteHost()
    {
        for (auto& route : routes_) {
            std::fill(
                    route.descriptors.begin(),
                    route.descriptors.end(),
                    std::byte{});
        }
    }

   private:
    struct RoutedBatch {
        const DecodeKernel* kernel;
        BatchChoices choices{};
        std::vector<std::byte> descriptors{};
        DevicePtr<std::byte> scratch{};
    };

    size_t numFrames_;
    DevicePtr<uint64_t> failureWord_d_;
    DevicePtr<uint32_t> frameStatuses_d_;
    DevicePtr<uint64_t> reports_d_;
    std::vector<RoutedBatch> routes_;

    static void check(ZL_Report report)
    {
        if (ZL_isError(report)) {
            throw std::runtime_error(
                    ZL_ErrorCode_toString(ZL_errorCode(report)));
        }
    }
};

TEST(DecodeBitpackCudaTest, MatchesCpuAtAllBitWidthsAndIndependentSkews)
{
    auto fixtures = test::makeBitpackCpuFixtures();
    // Set padding bits (including ignored whole slots). Those bits are not
    // part of the original CPU-decoded values.
    for (auto& fixture : fixtures) {
        const unsigned tail = (fixture.output.numElts * fixture.nbBits) % 8;
        if (tail != 0) {
            fixture.packed.back() |= static_cast<uint8_t>(0xffu << tail);
        }
    }

    for (const bool wideFields : { false, true }) {
        std::vector<DeviceRun> devices;
        for (const auto& fixture : fixtures) {
            const bool wide = fixture.nbBits > 32
                    && fixture.nbBits != 8 * fixture.output.eltWidth;
            if (wide != wideFields) {
                continue;
            }
            for (const auto& [src, dst] : {
                         std::array{ 0u, 0u },
                         std::array{ 1u, 0u },
                         std::array{ 0u, 1u },
                         std::array{ 3u, 2u },
                         std::array{ 7u, 8u },
                         std::array{ 15u, 15u },
                 }) {
                devices.emplace_back(fixture, src, dst);
            }
        }
        const BoundBatch batch(devices);
        const CudaStream stream;
        for (const auto& device : devices) {
            device.reset(stream.get());
        }
        const auto result = batch.launch(stream.get());
        ASSERT_FALSE(ZL_isError(result))
                << ZL_ErrorCode_toString(ZL_errorCode(result));
        ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        for (const auto& device : devices) {
            device.expectCpuParity();
        }
    }
}

struct ExpectedLaunch {
    std::string_view name;
    unsigned blocks  = 0; // Zero means don't require a specific grid size.
    unsigned uploads = 1;
};

void expectGraphReplays(
        poly::span<const DeviceRun> devices,
        std::initializer_list<ExpectedLaunch> launches,
        unsigned replayBlocks = 0)
{
    // Retain this test-owned capture source until the graph is destroyed.
    // This is not a test of executor-level graph capture.
    BoundBatch batch(devices);
    const CudaStream stream;
    ZL_CUDA_CHECK(
            cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeGlobal));
    const auto decoded = batch.launch(stream.get());
    cudaGraph_t handle = nullptr;
    const auto ended   = cudaStreamEndCapture(stream.get(), &handle);
    std::unique_ptr<
            std::remove_pointer_t<cudaGraph_t>,
            decltype(&cudaGraphDestroy)>
            graph(handle, cudaGraphDestroy);
    ASSERT_FALSE(ZL_isError(decoded))
            << ZL_ErrorCode_toString(ZL_errorCode(decoded));
    ZL_CUDA_CHECK(ended);

    size_t numNodes = 0;
    ZL_CUDA_CHECK(cudaGraphGetNodes(graph.get(), nullptr, &numNodes));
    std::vector<cudaGraphNode_t> nodes(numNodes);
    ZL_CUDA_CHECK(cudaGraphGetNodes(graph.get(), nodes.data(), &numNodes));
    std::vector<ExpectedLaunch> remaining(launches);
    size_t uploads          = 0;
    cudaGraphNode_t resized = nullptr;
    cudaKernelNodeParams replayParams{};
    if (replayBlocks != 0) {
        ASSERT_EQ(launches.size(), 1u);
    }
    for (const auto node : nodes) {
        cudaGraphNodeType type;
        ZL_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        if (type == cudaGraphNodeTypeMemcpy) {
            ++uploads;
        } else if (type == cudaGraphNodeTypeKernel) {
            cudaKernelNodeParams params{};
            ZL_CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &params));
            const char* name = nullptr;
            ZL_CUDA_CHECK(cudaFuncGetName(&name, params.func));
            ASSERT_NE(name, nullptr);
            const auto expected = std::find_if(
                    remaining.begin(),
                    remaining.end(),
                    [&](const auto& launch) {
                        return std::string_view(name).find(launch.name)
                                != std::string_view::npos
                                && (launch.blocks == 0
                                    || launch.blocks == params.gridDim.x);
                    });
            ASSERT_NE(expected, remaining.end())
                    << "Unexpected launch: " << name << " with "
                    << params.gridDim.x << " blocks";
            if (replayBlocks != 0) {
                ASSERT_LT(replayBlocks, params.gridDim.x);
                resized                = node;
                replayParams           = params;
                replayParams.gridDim.x = replayBlocks;
            }
            remaining.erase(expected);
        }
    }
    size_t expectedUploads = 0;
    for (const auto& launch : launches) {
        expectedUploads += launch.uploads;
    }
    EXPECT_EQ(uploads, expectedUploads);
    EXPECT_TRUE(remaining.empty());

    cudaGraphExec_t execHandle = nullptr;
    ZL_CUDA_CHECK(cudaGraphInstantiate(&execHandle, graph.get(), 0));
    const std::unique_ptr<
            std::remove_pointer_t<cudaGraphExec_t>,
            decltype(&cudaGraphExecDestroy)>
            exec(execHandle, cudaGraphExecDestroy);
    if (replayBlocks != 0) {
        ASSERT_NE(resized, nullptr);
        ZL_CUDA_CHECK(cudaGraphExecKernelNodeSetParams(
                exec.get(), resized, &replayParams));
    }
    graph.reset();
    if (uploads == 0) {
        batch.overwriteHost();
    }
    for (int replay = 0; replay < 2; ++replay) {
        SCOPED_TRACE(replay);
        batch.clearScratch(stream.get());
        for (const auto& device : devices) {
            device.reset(stream.get());
        }
        ZL_CUDA_CHECK(cudaGraphLaunch(exec.get(), stream.get()));
        ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        for (const auto& device : devices) {
            device.expectCpuParity();
        }
    }
}

TEST(DecodeBitpackCudaTest, NumericCtaPacketsMatchCpuAtEveryWidth)
{
    test::BitpackFixtureEncoder encoder;
    for (const unsigned width : { 4u, 8u }) {
        const size_t n = 32 * 1024 / width + 3;
        for (unsigned bits = 1; bits <= width * 8; ++bits) {
            SCOPED_TRACE(
                    testing::Message()
                    << "width=" << width << " bits=" << bits);
            const auto fixture = encoder.encode(false, width, n, bits, bits);
            const std::array runs{
                DeviceRun(fixture, 0, 0),  DeviceRun(fixture, 1, 0),
                DeviceRun(fixture, 0, 1),  DeviceRun(fixture, 3, 2),
                DeviceRun(fixture, 15, 7), DeviceRun(fixture, 5, 8),
            };
            const BitpackTiles tiles(n, width, bits);
            const auto* kernel = tiles.route() == BitpackRoute::StagedU32Block
                    ? "decodeBitpackStagedU32Chunks"
                    : bits == width * 8 ? "decodeBlockBitpackChunks"
                    : width == 4        ? "decodeBitpackStagedU32Packets"
                                        : "decodeBitpackStagedU64Packets";
            expectGraphReplays(
                    runs,
                    { { kernel,
                        static_cast<unsigned>(tiles.size() * runs.size()) } },
                    1);
        }
    }
}

TEST(DecodeBitpackCudaTest, NumericCtaMixedFormatsRetainTheOrdinaryPath)
{
    test::BitpackFixtureEncoder encoder;
    const auto u32       = encoder.encode(false, 4, 1033, 19, 1);
    const auto otherBits = encoder.encode(false, 4, 1031, 31, 2);
    const auto u64       = encoder.encode(false, 8, 513, 19, 3);
    const std::array mixedBits{ DeviceRun(u32, 1, 0),
                                DeviceRun(otherBits, 0, 1) };
    const std::array mixedWidth{ DeviceRun(u32, 0, 1), DeviceRun(u64, 1, 0) };
    expectGraphReplays(mixedBits, { { "decodeBlockBitpackChunks", 4 } });
    expectGraphReplays(mixedWidth, { { "decodeBlockBitpackChunks", 4 } });
}

TEST(DecodeBitpackCudaTest, ReplaysACapturedDescriptorUpload)
{
    test::BitpackFixtureEncoder encoder;
    const auto a = encoder.encode(true, 1, 257, 3, 1);
    const auto b = encoder.encode(false, 8, 1031, 33, 2);
    const std::array runs{ DeviceRun(a, 1, 0), DeviceRun(b, 0, 1) };
    const BoundBatch batch(runs);
    EXPECT_EQ(
            batch.descriptorBytes(),
            sizeof(BitpackRange) + 5 * sizeof(BitpackPacketTile));
    expectGraphReplays(
            runs,
            { { "decodeInterleavedBitpackRuns", 1 },
              { "decodeBitpackStagedU64Packets", 5 } });
}

TEST(DecodeBitpackCudaTest, SplitsMediumStagedUploads)
{
    test::BitpackFixtureEncoder encoder;
    const auto fixture = encoder.encode(false, 8, 16384, 33, 1);
    std::vector<DeviceRun> devices;
    constexpr unsigned kRuns = 43;
    for (unsigned i = 0; i < kRuns; ++i) {
        devices.emplace_back(fixture, i % 16, (i + 1) % 16);
    }
    const unsigned tiles = static_cast<unsigned>(
            kRuns * BitpackTiles(fixture.output.numElts, 8, 33).size());
    expectGraphReplays(
            devices, { { "decodeBitpackStagedU64Packets", tiles, 2 } });

    const CudaStream stream;
    for (const auto native : { stream.get(), cudaStream_t{} }) {
        BoundBatch batch(devices);
        for (const auto& device : devices) {
            device.reset(native);
        }
        const auto result = batch.launch(native);
        ASSERT_FALSE(ZL_isError(result))
                << ZL_ErrorCode_toString(ZL_errorCode(result));
        batch.overwriteHost();
        ZL_CUDA_CHECK(cudaStreamSynchronize(native));
        for (const auto& device : devices) {
            device.expectCpuParity();
        }
    }
}

TEST(DecodeBitpackCudaTest, PreservesCallerPendingCudaError)
{
    test::BitpackFixtureEncoder encoder;
    const auto fixture = encoder.encode(true, 1, 257, 3, 1);
    const std::array runs{ DeviceRun(fixture, 1, 0) };
    const BoundBatch batch(runs);
    const CudaStream stream;
    runs.front().reset(stream.get());

    ASSERT_EQ(cudaSetDevice(-1), cudaErrorInvalidDevice);
    const auto report = batch.launch(stream.get());
    EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidDevice);
    ASSERT_FALSE(ZL_isError(report))
            << ZL_ErrorCode_toString(ZL_errorCode(report));
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    runs.front().expectCpuParity();
}

TEST(DecodeBitpackCudaTest, Serial3PeelsIndependentSkewsAroundWidePacketEdges)
{
    test::BitpackFixtureEncoder encoder;
    const auto shortRun   = encoder.encode(true, 1, 2048, 3, 1);
    const auto eligible   = encoder.encode(true, 1, 2049, 3, 2);
    const auto before     = encoder.encode(true, 1, 4095, 3, 3);
    const auto full       = encoder.encode(true, 1, 4096, 3, 4);
    const auto multiChunk = encoder.encode(true, 1, 40001, 3, 5);
    const std::array wide{
        DeviceRun(eligible, 1, 0),
        DeviceRun(before, 0, 1),
        DeviceRun(full, 7, 15),
        DeviceRun(multiChunk, 15, 31),
    };
    expectGraphReplays(wide, { { "decodeBitpackU8Packets", 9 } }, 1);
    const std::array mixed{ DeviceRun(eligible, 1, 1),
                            DeviceRun(shortRun, 0, 0) };
    expectGraphReplays(
            mixed,
            { { "decodeBitpackU8Packets", 1 },
              { "decodeBitpackU8Packets", 2 } });
    const std::array mostlyPacket{
        DeviceRun(shortRun, 0, 1),
        DeviceRun(multiChunk, 1, 0),
    };
    expectGraphReplays(
            mostlyPacket,
            { { "decodeBitpackU8Packets", 1 },
              { "decodeBitpackU8Packets", 3 } });
}

TEST(DecodeBitpackCudaTest, StagedU8PacketsKeepExactPayloadBounds)
{
    test::BitpackFixtureEncoder encoder;
    for (unsigned bits : { 2u, 5u, 7u }) {
        const auto a = encoder.encode(true, 1, 4097, bits, bits);
        const auto b = encoder.encode(true, 1, 4099, bits, bits + 1);
        const std::array devices{
            DeviceRun(a, 0, 0), DeviceRun(a, 1, 0), DeviceRun(b, 0, 1),
            DeviceRun(b, 3, 2), DeviceRun(a, 7, 7), DeviceRun(b, 15, 15),
        };
        // A smaller replay grid makes each CTA reuse its input stage.
        expectGraphReplays(
                devices, { { "decodeInlineStagedBitpackBytes", 12, 0 } }, 1);
    }
}

TEST(DecodeBitpackCudaTest, StagedU8PacketUploadBoundary)
{
    test::BitpackFixtureEncoder encoder;
    constexpr size_t boundary = 128 * kBitpackDefaultChunkBytes;
    const auto full           = encoder.encode(true, 1, boundary, 5, 1);
    const auto tail           = encoder.encode(true, 1, boundary + 1, 5, 2);
    const std::array inlineRun{ DeviceRun(full, 1, 0) };
    const std::array uploadedRun{ DeviceRun(tail, 0, 1) };
    expectGraphReplays(
            inlineRun, { { "decodeInlineStagedBitpackBytes", 128, 0 } });
    expectGraphReplays(uploadedRun, { { "decodeBitpackU8Packets", 129 } });
}

TEST(DecodeBitpackCudaTest, MixedCtaWidthsKeepTheOrdinaryDecoder)
{
    test::BitpackFixtureEncoder encoder;
    const auto two   = encoder.encode(false, 1, 4097, 2, 3);
    const auto seven = encoder.encode(false, 1, 4099, 7, 4);
    const auto u16   = encoder.encode(false, 2, 2051, 2, 5);
    // The two runs are measured in separate shards in BoundBatch.
    const std::array mixedBits{ DeviceRun(two, 1, 0), DeviceRun(seven, 0, 1) };
    const std::array mixedOutput{ DeviceRun(two, 1, 0), DeviceRun(u16, 0, 1) };
    expectGraphReplays(mixedBits, { { "decodeBlockBitpackChunks", 4 } }, 1);
    expectGraphReplays(mixedOutput, { { "decodeBlockBitpackChunks", 4 } }, 1);
}

TEST(DecodeBitpackCudaTest, Int17PrefetchesOnlyEligibleRuns)
{
    test::BitpackFixtureEncoder encoder;
    // No Int17 run is exactly 1024 bytes: the adjacent wire sizes are
    // 1023 and 1025 bytes. Also exercise the second/third 256-value tiles
    // and the eight-value peel of a skewed input.
    const auto shortRun = encoder.encode(false, 4, 481, 17, 1);
    const auto first    = encoder.encode(false, 4, 482, 17, 2);
    const auto before   = encoder.encode(false, 4, 511, 17, 3);
    const auto edge     = encoder.encode(false, 4, 512, 17, 4);
    const auto after    = encoder.encode(false, 4, 513, 17, 5);
    const auto peel     = encoder.encode(false, 4, 776, 17, 6);
    const auto refill   = encoder.encode(false, 4, 1281, 17, 7);
    const std::array aligned{
        DeviceRun(first, 0, 0),
        DeviceRun(edge, 0, 0),
        DeviceRun(peel, 0, 0),
        DeviceRun(refill, 0, 0),
    };
    const std::array realigned{
        DeviceRun(before, 1, 0),
        DeviceRun(after, 15, 0),
        DeviceRun(peel, 7, 0),
        DeviceRun(refill, 0, 0),
    };
    const std::array split{
        DeviceRun(first, 0, 16),
        DeviceRun(edge, 1, 16),
        DeviceRun(peel, 15, 0),
        DeviceRun(refill, 7, 16),
    };
    const std::array byteSkew{
        DeviceRun(first, 0, 0),
        DeviceRun(peel, 1, 1),
        DeviceRun(refill, 0, 2),
        DeviceRun(refill, 15, 19),
    };
    const std::array below{
        DeviceRun(first, 1, 16),
        DeviceRun(shortRun, 0, 0),
    };
    expectGraphReplays(
            aligned, { { "decodeBitpackStagedU32AlignedWarps", 1 } });
    expectGraphReplays(
            realigned, { { "decodeBitpackStagedU32RealignedWarps", 1 } });
    expectGraphReplays(
            split, { { "decodeBitpackStagedU32SplitStoreWarps", 1 } });
    expectGraphReplays(
            byteSkew, { { "decodeBitpackStagedU32ShiftedWarps", 1 } });
    expectGraphReplays(
            below,
            { { "decodeInterleavedBitpackRuns", 1 },
              { "decodeBitpackStagedU32SplitStoreWarps", 1 } });
    const std::array generic{ DeviceRun(refill, 1, 7) };
    expectGraphReplays(
            generic, { { "decodeBitpackStagedU32ShiftedWarps", 1 } });

    const auto longRun = encoder.encode(false, 4, 8201, 17, 8);
    const std::array cta{
        DeviceRun(longRun, 0, 0),
        DeviceRun(longRun, 1, 16),
        DeviceRun(longRun, 1, 1),
        DeviceRun(longRun, 7, 2),
        DeviceRun(longRun, 0, 19),
        DeviceRun(longRun, 15, 7), // Must use the bounded fallback.
    };
    expectGraphReplays(cta, { { "decodeBitpackStagedU32Chunks", 18 } });
}

TEST(DecodeBitpackCudaTest, ReusesInt17StagingAcrossGridStrideIterations)
{
    test::BitpackFixtureEncoder encoder;
    const auto a = encoder.encode(false, 4, 8201, 17, 9);
    const auto b = encoder.encode(false, 4, 4099, 17, 10);
    const std::array runs{ DeviceRun(a, 1, 1), DeviceRun(b, 7, 2) };
    // Verify the normal launch first, then replay with one block so it must
    // reuse its shared input stage across multiple chunks and both runs.
    expectGraphReplays(runs, { { "decodeBitpackStagedU32Chunks", 5 } }, 1);
}

TEST(DecodeBitpackCudaTest, KeepsPackedAndGeneralFallbacks)
{
    test::BitpackFixtureEncoder encoder;
    const auto full = encoder.encode(false, 8, 1031, 64, 1);
    const auto word = encoder.encode(false, 8, 513, 32, 2);
    const auto byte = encoder.encode(true, 1, 513, 8, 3);
    const auto low  = encoder.encode(false, 4, 1027, 17, 4);
    const std::array packed{
        DeviceRun(full, 1, 1), DeviceRun(word, 3, 0), DeviceRun(word, 0, 7),
        DeviceRun(byte, 0, 1), DeviceRun(low, 1, 4),
    };
    expectGraphReplays(
            packed,
            { { "decodePackedBitpackRuns", 1 },
              { "decodeBlockBitpackChunks", 7 },
              { "decodeBitpackStagedU32SplitStoreWarps", 1 } });
    const std::array mismatched{ DeviceRun(full, 1, 0) };
    expectGraphReplays(mismatched, { { "decodeBlockBitpackChunks", 3 } });
}

TEST(DecodeBitpackCudaTest, ChoosesWarpKernelAcrossShards)
{
    test::BitpackFixtureEncoder encoder;
    const test::BitpackCpuFixture empty{
        { trt_standard, ZL_StandardTransformID_bitpack_serial },
        3,
        { ZL_Type_serial, 0, 1 },
        8,
        { std::byte{ 7 } },
        {},
        {},
    };
    const auto serial = encoder.encode(true, 1, 129, 5, 2);
    const auto narrow = encoder.encode(false, 4, 127, 19, 3);
    const auto full   = encoder.encode(false, 4, 128, 32, 4);
    const std::array interleaved{
        DeviceRun(empty, 1, 0),
        DeviceRun(serial, 1, 0),
        DeviceRun(narrow, 0, 1),
        DeviceRun(narrow, 1, 1),
    };
    expectGraphReplays(interleaved, { { "decodeInterleavedBitpackRuns", 2 } });
    const std::array packed{
        DeviceRun(full, 0, 1),
        DeviceRun(empty, 1, 0),
        DeviceRun(serial, 1, 0),
        DeviceRun(narrow, 0, 1),
    };
    expectGraphReplays(packed, { { "decodePackedBitpackRuns", 1 } });
}

TEST(DecodeBitpackCudaTest, CopiesFullWidthFromWordAlignedInput)
{
    test::BitpackFixtureEncoder encoder;
    const auto shortRun = encoder.encode(false, 4, 513, 32, 1);
    const auto longRun  = encoder.encode(false, 8, 1031, 64, 2);
    // Aligning each output leaves the corresponding input at offset 12
    // within its 16-byte packet boundary.
    const std::array runs{ DeviceRun(shortRun, 0, 4),
                           DeviceRun(longRun, 1, 5) };
    expectGraphReplays(
            runs,
            { { "decodePackedBitpackRuns", 1 },
              { "decodeBlockBitpackChunks", 3 } });
}

TEST(DecodeBitpackCudaTest, CopiesFullWidthWithExactSectorTails)
{
    test::BitpackFixtureEncoder encoder;
    const auto tail = encoder.encode(false, 8, 1031, 64, 2);
    const std::array runs{ DeviceRun(tail, 0, 0),
                           DeviceRun(tail, 16, 0),
                           DeviceRun(tail, 0, 16),
                           DeviceRun(tail, 16, 16) };
    expectGraphReplays(runs, { { "decodeBlockBitpackChunks", 12 } });
}

void expectWideBatch(
        unsigned bits,
        size_t elements,
        size_t count,
        bool partial = false)
{
    test::BitpackFixtureEncoder encoder;
    const auto a    = encoder.encode(false, 8, elements, bits, 5);
    const auto b    = encoder.encode(false, 8, elements, bits, 7);
    const auto edge = partial ? encoder.encode(false, 8, elements + 1, bits, 11)
                              : test::BitpackCpuFixture{};
    std::vector<DeviceRun> devices;
    devices.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        devices.emplace_back(
                partial && i == count / 2 ? edge
                        : i % 2           ? a
                                          : b,
                i % 4,
                (i / 4) % 17);
    }
    const BoundBatch batch(devices);
    EXPECT_EQ(
            batch.descriptorCount(),
            (count - partial) * BitpackTiles(elements, 8, bits).size()
                    + (partial ? BitpackTiles(elements + 1, 8, bits).size()
                               : 0));
    const size_t stride = !partial ? sizeof(BitpackPlanes)
            : bits == 33           ? sizeof(BitpackInt33Tile)
                                   : sizeof(BitpackRange);
    EXPECT_EQ(batch.descriptorBytes(), batch.descriptorCount() * stride);
    const CudaStream stream;
    for (const auto& device : devices) {
        device.reset(stream.get());
    }
    ASSERT_FALSE(ZL_isError(batch.launch(stream.get())));
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    for (const auto& device : devices) {
        device.expectCpuParity();
    }
}

TEST(DecodeBitpackCudaTest, CompactsDenseWideWarpsWithIndependentSkews)
{
    for (unsigned bits : { 33u, 64u }) {
        expectWideBatch(bits, 32, 4097);
        expectWideBatch(bits, 128, 4097);
    }
}

TEST(DecodeBitpackCudaTest, MixedWideWarpShardsKeepFullDescriptors)
{
    test::BitpackFixtureEncoder encoder;
    const auto base           = encoder.encode(false, 8, 32, 33, 1);
    const auto differentWidth = encoder.encode(false, 8, 32, 64, 2);
    const auto differentSize  = encoder.encode(false, 8, 128, 33, 3);
    const DeviceRun baseRun(base, 0, 0);
    const DeviceRun widthRun(differentWidth, 0, 0);
    const DeviceRun sizeRun(differentSize, 0, 0);
    const auto info    = baseRun.bound().info;
    const auto kernels = bitpackCudaKernels();
    const auto kernel  = std::find_if(
            kernels.begin(), kernels.end(), [&](const auto& candidate) {
                return candidate.accepts(info);
            });
    ASSERT_NE(kernel, kernels.end());

    const size_t perShard = kBitpackDenseWarpRuns / 2;
    const std::vector<CodecRunInfo> baseShard(perShard, info);
    std::array<ShardMeasure, 2> measures;
    ASSERT_FALSE(ZL_isError(kernel->measure(baseShard, measures[0])));
    for (const auto* other : { &baseRun, &widthRun, &sizeRun }) {
        const std::vector<CodecRunInfo> shard(perShard, other->bound().info);
        ASSERT_FALSE(ZL_isError(kernel->measure(shard, measures[1])));
        BatchChoices choices;
        ASSERT_FALSE(ZL_isError(kernel->choose(measures, choices)));
        EXPECT_EQ(
                choices.descriptorSize,
                other == &baseRun ? sizeof(BitpackPlanes)
                                  : sizeof(BitpackRange));
    }
}

TEST(DecodeBitpackCudaTest, CompactsBulkWideChunksAcrossUnevenShards)
{
    expectWideBatch(33, 16384, 257);
    expectWideBatch(64, 16384, 513);
}

TEST(DecodeBitpackCudaTest, DecodesBulkWideChunksWithPartialEdges)
{
    expectWideBatch(33, 16384, 257, true);
    expectWideBatch(64, 16384, 513, true);
}

TEST(DecodeBitpackCudaTest, MixedSerialWaveKeepsTinyRunsOnWarpsAndTailsOnBlocks)
{
    test::BitpackFixtureEncoder encoder;
    const auto short4 = encoder.encode(true, 1, 127, 4, 3);
    const auto short6 = encoder.encode(true, 1, 129, 6, 4);
    const auto long4  = encoder.encode(true, 1, 36023, 4, 5);
    const auto long6  = encoder.encode(true, 1, 57639, 6, 6);
    for (unsigned src : { 0u, 1u }) {
        for (unsigned dst : { 0u, 1u }) {
            // The two measured shards each contain one short and one long
            // run of the same codec, not just two independent waves.
            const std::array runs{
                DeviceRun(short4, src, dst),
                DeviceRun(long4, src, dst),
                DeviceRun(long6, src, dst),
                DeviceRun(short6, src, dst),
            };
            expectGraphReplays(
                    runs,
                    { { "decodeInterleavedBitpackRuns", 1 },
                      { "decodeBlockBitpackChunks", 24 } });
        }
    }
}

TEST(DecodeBitpackCudaTest, TilesExactPayloadsOnEitherSideOfTheLongRunCutoff)
{
    test::BitpackFixtureEncoder encoder;
    for (const auto& [serial, width, bits, cutoff] : {
                 std::tuple{ true, 1u, 2u, 1024u },
                 std::tuple{ true, 1u, 3u, 2048u },
                 std::tuple{ true, 1u, 4u, 1024u },
                 std::tuple{ true, 1u, 5u, 1024u },
                 std::tuple{ true, 1u, 6u, 1024u },
                 std::tuple{ true, 1u, 7u, 1024u },
                 std::tuple{ false, 2u, 0u, 1024u },
                 std::tuple{ false, 4u, 17u, 2048u },
                 std::tuple{ false, 8u, 33u, 256u },
                 std::tuple{ false, 8u, 63u, 256u },
                 std::tuple{ false, 8u, 64u, 512u },
         }) {
        const auto before = encoder.encode(serial, width, cutoff - 1, bits, 17);
        const auto at     = encoder.encode(serial, width, cutoff, bits, 18);
        const auto after  = encoder.encode(serial, width, cutoff + 1, bits, 19);
        for (const auto& [src, dst] : { std::array{ 0u, 0u },
                                        std::array{ 1u, 0u },
                                        std::array{ 0u, 1u },
                                        std::array{ 1u, 1u } }) {
            const std::array devices{
                DeviceRun(before, src, dst),
                DeviceRun(at, src, dst),
                DeviceRun(after, src, dst),
            };
            const BoundBatch batch(devices);
            EXPECT_EQ(batch.descriptorCount(), 4u);
            const CudaStream stream;
            for (const auto& device : devices) {
                device.reset(stream.get());
            }
            ASSERT_FALSE(ZL_isError(batch.launch(stream.get())));
            ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
            for (const auto& device : devices) {
                device.expectCpuParity();
            }
        }
    }
}

TEST(DecodeBitpackCudaTest, ReusesHostDescriptorsAfterOrdinaryEnqueue)
{
    test::BitpackFixtureEncoder encoder;
    const auto a     = encoder.encode(false, 4, 513, 17, 3);
    const auto b     = encoder.encode(false, 4, 521, 17, 4);
    const auto bytes = encoder.encode(true, 1, 4097, 5, 5);
    const auto wide  = encoder.encode(false, 8, 1031, 33, 6);
    const std::array devices{ DeviceRun(a, 1, 0),
                              DeviceRun(b, 0, 1),
                              DeviceRun(bytes, 1, 0),
                              DeviceRun(wide, 0, 1) };
    const CudaStream stream;
    for (const auto native : { stream.get(), cudaStream_t{} }) {
        BoundBatch batch(devices);
        for (const auto& device : devices) {
            device.reset(native);
        }
        const auto result = batch.launch(native);
        ASSERT_FALSE(ZL_isError(result))
                << ZL_ErrorCode_toString(ZL_errorCode(result));
        batch.overwriteHost();
        ZL_CUDA_CHECK(cudaStreamSynchronize(native));
        for (const auto& device : devices) {
            device.expectCpuParity();
        }
    }
}

TEST(DecodeBitpackCudaTest, RequestsCpuFallbackWhenTileCountDoesNotFit)
{
    if constexpr (sizeof(size_t) < sizeof(uint64_t)) {
        GTEST_SKIP() << "The oversized packed run needs 64-bit sizes";
    }
    // Model one full-width run with 2^32 four-KiB tiles. Only host metadata
    // is needed to verify that the GPU declines the run before binding.
    constexpr uint64_t kTiles =
            uint64_t{ std::numeric_limits<uint32_t>::max() } + 1;
    constexpr size_t bytes = static_cast<size_t>(kTiles * 4096);
    const std::array header{ std::byte{ 0xff } };
    const InputStreamInfo input{ { ZL_Type_serial, bytes, 1 }, { bytes, 0 } };
    const OutputStreamInfo output{ { ZL_Type_numeric, bytes / 8, 8 },
                                   { bytes, 0 } };
    const CodecRunInfo run{
        { trt_standard, ZL_StandardTransformID_bitpack_int },
        3,
        header,
        { &input, 1 },
        { &output, 1 },
    };
    const auto kernels = bitpackCudaKernels();
    const auto kernel  = std::find_if(
            kernels.begin(), kernels.end(), [&](const auto& candidate) {
                return candidate.accepts(run);
            });
    ASSERT_NE(kernel, kernels.end());
    ShardMeasure measure;
    EXPECT_EQ(
            ZL_errorCode(kernel->measure({ &run, 1 }, measure)),
            ZL_ErrorCode_temporaryLibraryLimitation);
}

TEST(DecodeBitpackCudaTest, RejectsInvalidScratchAndAcceptsEmptyRuns)
{
    const auto kernels = bitpackCudaKernels();
    ASSERT_FALSE(kernels.empty());
    const auto& kernel = kernels.front();
    const std::array header{ std::byte{ 7 } };
    const PublicTransformInfo transform{
        trt_standard, ZL_StandardTransformID_bitpack_serial
    };
    const InputStreamInfo input{ { ZL_Type_serial, 1, 1 }, { 1, 0 } };
    const OutputStreamInfo output{ { ZL_Type_serial, 1, 1 }, { 1, 0 } };
    uint8_t src = 0, dst = 0;
    const BoundInputStream srcBinding{ &src };
    const BoundOutputStream dstBinding{ &dst };
    const BoundCodecRun run{
        { transform, 3, header, { &input, 1 }, { &output, 1 } },
        { &srcBinding, 1 },
        { &dstBinding, 1 },
    };
    ShardMeasure measure;
    ASSERT_FALSE(ZL_isError(kernel.measure({ &run.info, 1 }, measure)));
    EXPECT_EQ(measure.scratch.numDescriptors, 1u);
    BatchChoices choices;
    ASSERT_FALSE(ZL_isError(kernel.choose({ &measure, 1 }, choices)));
    ASSERT_EQ(choices.descriptorSize, sizeof(BitpackRange));
    alignas(BitpackRange) std::array<std::byte, sizeof(BitpackRange)>
            descriptors;
    ASSERT_FALSE(
            ZL_isError(kernel.describe(choices, { &run, 1 }, descriptors)));
    alignas(BitpackRange) std::byte scratch[sizeof(BitpackRange) + 1];
    EXPECT_EQ(
            ZL_errorCode(kernel.launch(
                    choices,
                    descriptors,
                    scratch,
                    sizeof(BitpackRange) - 1,
                    {},
                    nullptr)),
            ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(
            ZL_errorCode(kernel.launch(
                    choices,
                    descriptors,
                    scratch + 1,
                    sizeof(BitpackRange),
                    {},
                    nullptr)),
            ZL_ErrorCode_parameter_invalid);
    const InputStreamInfo emptyInput{ { ZL_Type_serial, 0, 1 }, {} };
    const OutputStreamInfo emptyOutput{ { ZL_Type_serial, 0, 1 }, {} };
    const BoundInputStream emptySrc{};
    const BoundOutputStream emptyDst{};
    const BoundCodecRun empty{
        { transform, 3, header, { &emptyInput, 1 }, { &emptyOutput, 1 } },
        { &emptySrc, 1 },
        { &emptyDst, 1 },
    };
    EXPECT_TRUE(kernel.accepts(empty.info));
    EXPECT_FALSE(ZL_isError(kernel.measure({ &empty.info, 1 }, measure)));
    EXPECT_EQ(measure.scratch.numDescriptors, 0u);
    EXPECT_FALSE(ZL_isError(kernel.describe(choices, { &empty, 1 }, {})));
    EXPECT_FALSE(
            ZL_isError(kernel.launch(choices, {}, nullptr, 0, {}, nullptr)));
    EXPECT_NO_THROW(
            BitpackLaunch(BitpackRoute::Warp).launch(nullptr, 0, nullptr));
}

} // namespace
} // namespace openzl::gpu
