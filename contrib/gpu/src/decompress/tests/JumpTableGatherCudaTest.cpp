// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/common/executor.hpp"
#include "contrib/gpu/src/common/jump_table_format.hpp"
#include "contrib/gpu/src/common/result.hpp"
#include "contrib/gpu/src/decompress/gpu_decompress.hpp"
#include "contrib/gpu/src/decompress/jump_table.hpp"
#include "contrib/gpu/src/decompress/jump_table_fetch.hpp"
#include "contrib/gpu/src/decompress/tests/two_stream_zstd_frame.h"
#include "contrib/gpu/src/device/backend.hpp"
#include "contrib/gpu/src/device/cuda_backend.hpp"
#include "contrib/gpu/src/planning/decode_plan.hpp"
#include "contrib/gpu/testkit/cuda_test_device.h"
#include "contrib/gpu/testkit/frame_factory.h"
#include "contrib/gpu/testkit/host_memory_backend.h"
#include "contrib/gpu/testkit/multichunk_frame.h"
#include "openzl/cpp/CParam.hpp"
#include "openzl/openzl.hpp"
#include "openzl/shared/mem.h"
#include "openzl/shared/xxhash.h" // IWYU pragma: keep
#include "openzl/zl_errors.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

namespace jt = jump_table;

/// The CUDA device. A test without a device fails, and the other tests
/// still run.
Device& cudaDevice()
{
    static const std::unique_ptr<Device> device =
            testkit::makeCurrentCudaTestDevice();
    return *device;
}

/// A validated default stream bound to the CUDA device.
Stream cudaStream()
{
    return testkit::bindCudaTestStream(cudaDevice());
}

/// A frame that stores @p size bytes that start at @p value and differ from
/// their neighbors, so a copy from a wrong offset shows.
std::string makeStoredFrame(size_t size, char value)
{
    std::string values(size, '\0');
    for (size_t i = 0; i < size; ++i) {
        values[i] = static_cast<char>(value + (i * 131) % 251);
    }
    Compressor compressor;
    return testkit::makeFrameWithGraph(
            compressor,
            graphs::Store{}(),
            Input::refSerial(values.data(), values.size()));
}

/// A frame of three chunks that store numbers with a codec, so each chunk has
/// transform headers.
std::string makeThreeChunkFrame()
{
    constexpr size_t kEltsPerChunk = 20000;
    std::vector<int32_t> values(3 * kEltsPerChunk);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<int32_t>((i * 7) % 1000);
    }
    Compressor compressor;
    const GraphID bitpack = graphs::Bitpack{}();
    return testkit::makeMultiChunkFrame(
            compressor,
            {
                    testkit::ChunkSpec{ kEltsPerChunk, bitpack },
                    testkit::ChunkSpec{ kEltsPerChunk, bitpack },
                    testkit::ChunkSpec{ kEltsPerChunk, bitpack },
            },
            Input::refNumeric<int32_t>(values.data(), values.size()));
}

poly::span<const std::byte> bytesOf(const std::string& bytes)
{
    return { reinterpret_cast<const std::byte*>(bytes.data()), bytes.size() };
}

/// The writer's table of @p frame. A frame without one fails the test, and
/// the other tests still run.
JumpTable tableOf(const std::string& frame)
{
    Result<JumpTable> table = buildJumpTable(bytesOf(frame));
    if (table.isError()) {
        throw std::runtime_error("The writer cannot build the table");
    }
    return std::move(table).value();
}

/// @p frame followed by the encoding of @p table. A test writes the table of a
/// one-chunk frame too, as another writer can.
std::string withTable(const std::string& frame, const JumpTable& table)
{
    Result<std::vector<std::byte>> const encoded = encodeJumpTable(table);
    if (encoded.isError()) {
        throw std::runtime_error("The writer cannot encode the table");
    }
    const std::vector<std::byte>& trailer = encoded.value();
    return frame
            + std::string(
                    reinterpret_cast<const char*>(trailer.data()),
                    trailer.size());
}

std::string withTable(const std::string& frame)
{
    return withTable(frame, tableOf(frame));
}

/**
 * @p frame followed by a trailer whose only record is a chunk directory with
 * @p entries, written byte by byte, so a test can write a directory that the
 * encoder refuses.
 */
std::string withDirectory(
        const std::string& frame,
        const std::vector<ChunkDirectoryEntry>& entries)
{
    const std::vector<std::byte> payload = encodeChunkDirectoryEntries(
            entries.size(), entries, frame.size() - 1);
    std::vector<std::byte> records(16);
    ZL_writeLE64(records.data(), 0);
    ZL_writeLE64(records.data() + 8, payload.size());
    records.insert(records.end(), payload.begin(), payload.end());
    std::string trailer(12 + records.size() + 20, '\0');
    auto* const pos = reinterpret_cast<std::byte*>(trailer.data());
    ZL_writeLE32(pos, jt::kMagic);
    ZL_writeLE64(pos + 4, records.size());
    std::copy(records.begin(), records.end(), pos + 12);
    std::byte* const tail = pos + 12 + records.size();
    ZL_writeLE64(tail, records.size());
    tail[8] = std::byte{ jt::kVersion };
    ZL_writeLE32(
            tail + 12,
            static_cast<uint32_t>(XXH3_64bits(records.data(), records.size())));
    ZL_writeLE32(tail + 16, jt::kMagic);
    return frame + trailer;
}

/// The directory entries of @p table, for a test to change.
std::vector<ChunkDirectoryEntry> entriesOf(const JumpTable& table)
{
    std::vector<ChunkDirectoryEntry> entries;
    size_t offset = table.frameHeaderSize;
    for (const JumpTable::Chunk& chunk : table.chunks) {
        entries.push_back(
                { .offset                 = offset,
                  .transformHeadersOffset = offset + chunk.formalHeaderSize,
                  .headersSize            = chunk.formalHeaderSize
                          + chunk.transformHeadersSize });
        offset += chunk.size;
    }
    return entries;
}

/**
 * What a gather of heads copies from @p src, the frame @p frame with the table
 * @p table: the trailer, the frame head, the formal header and the transform
 * headers of each chunk, and the end-of-frame marker.
 */
std::string gatheredOf(
        const std::string& src,
        const std::string& frame,
        const JumpTable& table)
{
    std::string gathered = src.substr(frame.size());
    gathered += frame.substr(
            0, std::max<size_t>(table.frameHeaderSize, jt::kFrameHeadMinSize));
    size_t offset = table.frameHeaderSize;
    for (const JumpTable::Chunk& chunk : table.chunks) {
        gathered += frame.substr(
                offset, chunk.formalHeaderSize + chunk.transformHeadersSize);
        offset += chunk.size;
    }
    gathered += frame.back();
    return gathered;
}

/// A frame of 32 chunks of zstd data that compresses well, so its trailer
/// and its headers take more than the first gather reserves for it.
std::string makeManyChunkZstdFrame()
{
    const std::string values(32 * 33000, 'q');
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const testkit::ChunkSpec c{ 33000, graphs::Zstd{ 3 }(compressor) };
    return testkit::makeMultiChunkFrame(
            compressor,
            { c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c,
              c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c },
            Input::refSerial(values.data(), values.size()));
}

/// Fetches @p srcs on @p stream with a pool and an executor of its own.
Result<std::vector<FetchedFrame>> fetchOn(
        const Stream& stream,
        poly::span<const poly::span<const std::byte>> srcs,
        FetchCounts& counts)
{
    DCtxPool pool;
    const Executor executor{ nullptr };
    return fetchJumpTables(stream, srcs, pool, executor, counts);
}

std::string stringOf(poly::span<const std::byte> bytes)
{
    return { reinterpret_cast<const char*>(bytes.data()), bytes.size() };
}

/// Copies @p srcs to one device buffer, each at an odd offset, as frames that
/// a file read lands at any byte.
class DeviceFrames {
   public:
    explicit DeviceFrames(const std::vector<std::string>& srcs)
    {
        size_t size = 0;
        for (const std::string& src : srcs) {
            size += kAlignment + src.size();
        }
        buffer_d_ = deviceAlloc<std::byte>(size);
        if (buffer_d_ == nullptr) {
            throw std::bad_alloc();
        }
        size_t offset = 0;
        for (const std::string& src : srcs) {
            // One byte past an aligned offset, so no read of the frame is
            // aligned by chance.
            offset = (offset + kAlignment - 1) / kAlignment * kAlignment + 1;
            ZL_CUDA_CHECK(cudaMemcpy(
                    buffer_d_.get() + offset,
                    src.data(),
                    src.size(),
                    cudaMemcpyHostToDevice));
            frames_.emplace_back(buffer_d_.get() + offset, src.size());
            offset += src.size();
        }
    }

    poly::span<const poly::span<const std::byte>> frames() const
    {
        return frames_;
    }

    /// Frame @p f for a gather, at @p base with @p capacity bytes, with
    /// @p numRanges ranges from @p firstRange of a gather of ranges.
    jt::GatherFrame gatherFrame(
            size_t f,
            uint64_t base,
            uint64_t capacity,
            uint64_t firstRange = 0,
            uint64_t numRanges  = 0) const
    {
        return { .src_d   = reinterpret_cast<const uint8_t*>(frames_[f].data()),
                 .srcSize = frames_[f].size(),
                 .base    = base,
                 .capacity   = capacity,
                 .firstRange = firstRange,
                 .numRanges  = numRanges };
    }

   private:
    static constexpr size_t kAlignment = 16;

    DevicePtr<std::byte> buffer_d_;
    std::vector<poly::span<const std::byte>> frames_;
};

TEST(JumpTableGatherCudaTest, FetchesFramesAtOddAddressesAsTheHostDeviceDoes)
{
    // The host-memory device follows the kernel's steps for each frame, in
    // both gathers. The batch mixes frames whose planning reads only headers,
    // two zstd frames that also take the gather of stored stream bytes, a
    // frame without a table, a trailer that fails the removal rule, and a
    // table whose formal header size core does not decode. This fails if the
    // kernel copies other bytes, a frame at an odd address reads from a wrong
    // offset, or a frame gets another outcome than on the host device.
    const std::string threeChunks = makeThreeChunkFrame();
    // The end-of-frame marker before the lead-in is not 0.
    std::string notRemovable                = withTable(threeChunks);
    notRemovable.at(threeChunks.size() - 1) = '\x01';
    const std::string zstd                  = test::makeTwoStreamZstdFrame();
    JumpTable mismatched                    = tableOf(threeChunks);
    mismatched.chunks.at(1).formalHeaderSize += 1;
    const std::vector<std::string> srcs = {
        withTable(makeStoredFrame(70000, 'a')),
        withTable(makeStoredFrame(1000, 'b')),
        withTable(threeChunks),
        makeStoredFrame(1000, 'c'),
        notRemovable,
        withTable(zstd),
        withTable(threeChunks, mismatched),
        withTable(zstd),
    };
    const DeviceFrames frames{ srcs };
    std::vector<poly::span<const std::byte>> hostFrames;
    for (const std::string& src : srcs) {
        hostFrames.push_back(bytesOf(src));
    }
    const std::unique_ptr<Device> hostDevice = testkit::makeHostMemoryDevice();
    ASSERT_NE(hostDevice, nullptr);
    FetchCounts counts;
    FetchCounts hostCounts;

    Result<std::vector<FetchedFrame>> const fetched =
            fetchOn(cudaStream(), frames.frames(), counts);

    ASSERT_FALSE(fetched.isError())
            << ZL_ErrorCode_toString(ZL_errorCode(fetched.report()));
    Result<std::vector<FetchedFrame>> const expected =
            fetchOn(hostDevice->unboundStream(), hostFrames, hostCounts);
    ASSERT_FALSE(expected.isError());
    ASSERT_EQ(fetched.value().size(), srcs.size());
    for (size_t f = 0; f < srcs.size(); ++f) {
        const FetchedFrame& frame = fetched.value()[f];
        EXPECT_EQ(frame.outcome, expected.value()[f].outcome) << "frame " << f;
        EXPECT_EQ(frame.table, expected.value()[f].table) << "frame " << f;
        EXPECT_EQ(frame.ranges, expected.value()[f].ranges) << "frame " << f;
        EXPECT_EQ(frame.bytes_h, expected.value()[f].bytes_h) << "frame " << f;
    }
    for (const size_t f : { 0, 1, 2, 5, 7 }) {
        EXPECT_EQ(fetched.value()[f].outcome, FetchOutcome::Gathered)
                << "frame " << f;
    }
    EXPECT_EQ(fetched.value()[3].outcome, FetchOutcome::NoTable);
    EXPECT_EQ(fetched.value()[4].outcome, FetchOutcome::Corrupt);
    EXPECT_EQ(fetched.value()[6].outcome, FetchOutcome::Corrupt);
    EXPECT_EQ(counts.regathered, 0u);
    EXPECT_EQ(counts.readsGathered, 2u);
    EXPECT_EQ(hostCounts.readsGathered, 2u);
}

TEST(JumpTableGatherCudaTest, KernelPacksTheBytesOfEachFrameAtItsBase)
{
    // fetchJumpTables parses this layout. An overflowed frame reports the
    // capacity that it needs, so another gather can size it. This fails if
    // the kernel writes a frame's bytes at a wrong base or reports a wrong
    // size.
    const std::string frame = makeThreeChunkFrame();
    const JumpTable table   = tableOf(frame);
    const std::string src   = withTable(frame, table);
    const DeviceFrames frames{ { src, frame, src } };
    const std::string expected   = gatheredOf(src, frame, table);
    const uint64_t base          = 1000;
    const jt::GatherFrame list[] = {
        frames.gatherFrame(0, base, expected.size()),
        frames.gatherFrame(1, 0, 16),
        frames.gatherFrame(2, 16, expected.size() - 1),
    };
    GatheredJumpTables gathered;

    ZL_Report const result = cudaStream().gatherJumpTables(
            jt::GatherMode::Heads, list, {}, base + expected.size(), gathered);

    ASSERT_FALSE(ZL_isError(result));
    ASSERT_EQ(gathered.slots_h.size(), 3u);
    const jt::GatherSlot& packed = gathered.slots_h[0];
    ASSERT_EQ(packed.status, uint32_t(jt::GatherStatus::Ok));
    EXPECT_EQ(packed.frameSize, frame.size());
    ASSERT_EQ(packed.size, expected.size());
    EXPECT_EQ(stringOf(gathered.data_h.subspan(base, packed.size)), expected);
    EXPECT_EQ(gathered.slots_h[1].status, uint32_t(jt::GatherStatus::NoTable));
    EXPECT_EQ(gathered.slots_h[2].status, uint32_t(jt::GatherStatus::Overflow));
    EXPECT_EQ(gathered.slots_h[2].size, expected.size());
}

TEST(JumpTableGatherCudaTest, GathersNothingOnAStreamThatCapturesWork)
{
    // A stream that captures work records a kernel instead of running it, and
    // the gather must wait for its kernel. The stream starts its capture after
    // the caller wraps it. This fails if the gather succeeds on such a stream
    // or records its kernel into the capture.
    const std::string frame = makeThreeChunkFrame();
    const DeviceFrames frames{ { withTable(frame, tableOf(frame)) } };
    const jt::GatherFrame list[] = { frames.gatherFrame(0, 0, 4096) };
    const CudaStream native;
    const Result<Stream> bound = cudaDevice().bindStream(native.get());
    ASSERT_FALSE(bound.isError());
    ASSERT_EQ(
            cudaStreamBeginCapture(native.get(), cudaStreamCaptureModeRelaxed),
            cudaSuccess);
    GatheredJumpTables gathered;

    ZL_Report const result = bound.value().gatherJumpTables(
            jt::GatherMode::Heads, list, {}, 4096, gathered);

    // No fatal assertion comes between the start and the end of the capture.
    cudaGraph_t graph       = nullptr;
    const cudaError_t ended = cudaStreamEndCapture(native.get(), &graph);
    size_t nodes            = 0;
    if (ended == cudaSuccess) {
        EXPECT_EQ(cudaGraphGetNodes(graph, nullptr, &nodes), cudaSuccess);
        EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    }
    EXPECT_EQ(ended, cudaSuccess);
    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_GENERIC);
    EXPECT_EQ(nodes, 0u);
}

/**
 * A table of 100 chunks for @p frame, with formal headers and transform
 * headers of several sizes. The kernel does not decode the headers, so the
 * table needs only to fill the frame.
 */
JumpTable manyChunksOf(const std::string& frame)
{
    JumpTable table         = tableOf(frame);
    const size_t chunksSize = frame.size() - table.frameHeaderSize - 1;
    table.chunks.clear();
    for (size_t i = 0; i < 100; ++i) {
        table.chunks.push_back(
                { .size                 = i < 99 ? 600 : chunksSize - 99 * 600,
                  .formalHeaderSize     = jt::kMinChunkHeaderSize + i % 37,
                  .transformHeadersSize = i % 5 });
    }
    return table;
}

TEST(JumpTableGatherCudaTest, CopiesTheHeadersOfMoreChunksThanTheLanesOfAWarp)
{
    // The lanes decode the chunk directory in batches of 32, one chunk per
    // lane, so a frame with more chunks crosses batches. The headers have
    // several sizes, so the lanes of a batch copy bytes of different chunks.
    // This fails if a batch drops, repeats, or shifts the headers of a chunk,
    // or if the marker is missing.
    const std::string frame = makeStoredFrame(70000, 'f');
    const JumpTable table   = manyChunksOf(frame);
    const std::string src   = withTable(frame, table);
    const DeviceFrames frames{ { src } };
    const std::string expected   = gatheredOf(src, frame, table);
    const jt::GatherFrame list[] = { frames.gatherFrame(
            0, 0, expected.size()) };
    GatheredJumpTables gathered;

    ZL_Report const result = cudaStream().gatherJumpTables(
            jt::GatherMode::Heads, list, {}, expected.size(), gathered);

    ASSERT_FALSE(ZL_isError(result));
    ASSERT_EQ(gathered.slots_h[0].status, uint32_t(jt::GatherStatus::Ok));
    ASSERT_EQ(gathered.slots_h[0].size, expected.size());
    EXPECT_EQ(stringOf(gathered.data_h.subspan(0, expected.size())), expected);
}

TEST(JumpTableGatherCudaTest, RejectsABadChunkThatAnyLaneChecks)
{
    // The lanes check the chunks of a directory together, one chunk per lane
    // at a time, before the kernel compares the size with the capacity. A
    // formal header below the smallest size, or headers that run past their
    // chunk, make the directory corrupt, whichever lane and batch check it.
    // This fails if the warp misses the result of a lane other than lane 0,
    // or of a later batch.
    const std::string frame = makeStoredFrame(70000, 'f');
    const std::vector<ChunkDirectoryEntry> good =
            entriesOf(manyChunksOf(frame));
    std::vector<std::string> srcs;
    for (const size_t bad : { size_t{ 1 }, size_t{ 70 } }) {
        std::vector<ChunkDirectoryEntry> shortFormal = good;
        shortFormal.at(bad).transformHeadersOffset =
                shortFormal.at(bad).offset + jt::kMinChunkHeaderSize - 1;
        srcs.push_back(withDirectory(frame, shortFormal));
        std::vector<ChunkDirectoryEntry> pastTheChunk = good;
        pastTheChunk.at(bad).headersSize              = 601;
        srcs.push_back(withDirectory(frame, pastTheChunk));
    }
    const DeviceFrames frames{ srcs };
    std::vector<jt::GatherFrame> list;
    for (size_t f = 0; f < srcs.size(); ++f) {
        list.push_back(frames.gatherFrame(f, f * 64, 64));
    }
    GatheredJumpTables gathered;

    ZL_Report const result = cudaStream().gatherJumpTables(
            jt::GatherMode::Heads, list, {}, srcs.size() * 64, gathered);

    ASSERT_FALSE(ZL_isError(result));
    ASSERT_EQ(gathered.slots_h.size(), srcs.size());
    for (size_t f = 0; f < srcs.size(); ++f) {
        EXPECT_EQ(
                gathered.slots_h[f].status, uint32_t(jt::GatherStatus::Corrupt))
                << "frame " << f;
    }
}

TEST(JumpTableGatherCudaTest, GathersTheRangesOfEachFrameBackToBack)
{
    // A gather of ranges copies each frame's ranges, in their order, to the
    // frame's base, with one lane per range, as the host-memory device does.
    // The frames sit at odd addresses, and the first one has more ranges
    // than a warp has lanes. This fails if a range lands at another place, a
    // frame takes another frame's ranges, or the slot gives another size.
    const std::string first  = makeStoredFrame(5000, 'r');
    const std::string second = makeStoredFrame(3000, 's');
    const DeviceFrames frames{ { first, second } };
    std::vector<jt::GatherRange> ranges;
    std::string expected;
    for (uint64_t i = 0; i < 40; ++i) {
        ranges.push_back({ .offset = 4000 - 100 * i, .size = 1 + i % 7 });
        expected += first.substr(4000 - 100 * i, 1 + i % 7);
    }
    const uint64_t firstSize = expected.size();
    ranges.push_back({ .offset = 2990, .size = 10 });
    ranges.push_back({ .offset = 1, .size = 3 });
    expected += second.substr(2990, 10) + second.substr(1, 3);
    const jt::GatherFrame list[] = {
        frames.gatherFrame(0, 0, firstSize, 0, 40),
        frames.gatherFrame(1, firstSize, 13, 40, 2),
    };
    GatheredJumpTables gathered;

    ZL_Report const result = cudaStream().gatherJumpTables(
            jt::GatherMode::Ranges, list, ranges, expected.size(), gathered);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    ASSERT_EQ(gathered.slots_h.size(), 2u);
    EXPECT_EQ(gathered.slots_h[0].status, uint32_t(jt::GatherStatus::Ok));
    EXPECT_EQ(gathered.slots_h[0].size, firstSize);
    EXPECT_EQ(gathered.slots_h[1].status, uint32_t(jt::GatherStatus::Ok));
    EXPECT_EQ(gathered.slots_h[1].size, 13u);
    EXPECT_EQ(stringOf(gathered.data_h.subspan(0, expected.size())), expected);
}

TEST(JumpTableGatherCudaTest, GathersHeadsAgainApartFromTheStoredStreamBytes)
{
    // The trailer and the headers of the first frame take more than the first
    // gather reserves for it, so another gather of heads copies them with
    // their exact size, before the gather of stored stream bytes. This fails
    // if the frame loses bytes, the call fails, or the result differs from
    // the host-memory device.
    const std::string large             = makeManyChunkZstdFrame();
    const std::string zstd              = test::makeTwoStreamZstdFrame();
    const std::vector<std::string> srcs = { withTable(large), withTable(zstd) };
    const DeviceFrames frames{ srcs };
    const std::vector<poly::span<const std::byte>> hostFrames = {
        bytesOf(srcs[0]), bytesOf(srcs[1])
    };
    const std::unique_ptr<Device> hostDevice = testkit::makeHostMemoryDevice();
    ASSERT_NE(hostDevice, nullptr);
    FetchCounts counts;
    FetchCounts hostCounts;

    Result<std::vector<FetchedFrame>> const fetched =
            fetchOn(cudaStream(), frames.frames(), counts);

    ASSERT_FALSE(fetched.isError())
            << ZL_ErrorCode_toString(ZL_errorCode(fetched.report()));
    Result<std::vector<FetchedFrame>> const expected =
            fetchOn(hostDevice->unboundStream(), hostFrames, hostCounts);
    ASSERT_FALSE(expected.isError());
    EXPECT_EQ(counts.regathered, 1u);
    EXPECT_EQ(counts.readsGathered, 2u);
    for (size_t f = 0; f < srcs.size(); ++f) {
        EXPECT_EQ(fetched.value().at(f).outcome, FetchOutcome::Gathered)
                << "frame " << f;
        EXPECT_EQ(fetched.value()[f].ranges, expected.value().at(f).ranges)
                << "frame " << f;
        EXPECT_EQ(fetched.value()[f].bytes_h, expected.value()[f].bytes_h)
                << "frame " << f;
    }
}

} // namespace
} // namespace openzl::gpu
