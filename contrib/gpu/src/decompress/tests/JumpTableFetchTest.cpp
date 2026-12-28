// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <new>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "contrib/gpu/src/common/executor.hpp"
#include "contrib/gpu/src/common/jump_table_format.hpp"
#include "contrib/gpu/src/common/result.hpp"
#include "contrib/gpu/src/decompress/gpu_decompress.hpp"
#include "contrib/gpu/src/decompress/jump_table.hpp"
#include "contrib/gpu/src/decompress/jump_table_fetch.hpp"
#include "contrib/gpu/src/decompress/tests/two_stream_zstd_frame.h"
#include "contrib/gpu/src/device/backend.hpp"
#include "contrib/gpu/src/planning/decode_plan.hpp"
#include "contrib/gpu/testkit/frame_factory.h"
#include "contrib/gpu/testkit/host_frame.h"
#include "contrib/gpu/testkit/host_memory_backend.h"
#include "contrib/gpu/testkit/multichunk_frame.h"
#include "openzl/cpp/CParam.hpp"
#include "openzl/cpp/poly/Span.hpp"
// IWYU pragma: no_include <span>
#include "openzl/openzl.hpp"
#include "openzl/shared/mem.h"
#include "openzl/shared/xxhash.h" // IWYU pragma: keep
#include "openzl/zl_common_types.h"
#include "openzl/zl_compressor.h"
#include "openzl/zl_decompress.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_errors_types.h"
#include "openzl/zl_opaque_types.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

namespace jt = jump_table;

constexpr size_t kEltsPerChunk = 20000;

/// A frame with two chunks: bitpack, then delta to store.
std::string makeTwoChunkFrame()
{
    std::vector<int32_t> values(2 * kEltsPerChunk);
    for (size_t i = 0; i < kEltsPerChunk; ++i) {
        values[i]                 = static_cast<int32_t>(i % 8);
        values[kEltsPerChunk + i] = static_cast<int32_t>(i) * 3;
    }
    const Input input =
            Input::refNumeric<int32_t>(values.data(), values.size());
    Compressor compressor;
    const GraphID bitpack      = graphs::Bitpack{}();
    const GraphID deltaToStore = ZL_Compressor_registerStaticGraph_fromNode1o(
            compressor.get(), nodes::DeltaInt::node, graphs::Store{}());
    return testkit::makeMultiChunkFrame(
            compressor,
            {
                    testkit::ChunkSpec{ kEltsPerChunk, bitpack },
                    testkit::ChunkSpec{ kEltsPerChunk, deltaToStore },
            },
            input);
}

/// A frame of one chunk that stores @p values without a codec, so the host
/// device can decode it.
std::string makeStoredFrame(const std::string& values)
{
    Compressor compressor;
    return testkit::makeFrameWithGraph(
            compressor,
            graphs::Store{}(),
            Input::refSerial(values.data(), values.size()));
}

poly::span<const std::byte> bytesOf(const std::string& frame)
{
    return { reinterpret_cast<const std::byte*>(frame.data()), frame.size() };
}

JumpTable tableOf(const std::string& frame)
{
    Result<JumpTable> table = buildJumpTable(bytesOf(frame));
    if (table.isError()) {
        throw std::runtime_error("The writer cannot build the table");
    }
    return std::move(table).value();
}

/// @p frame followed by the encoding of @p table, as a device frame. A test
/// writes the table of a one-chunk frame too, as another writer can.
std::vector<std::byte> withTable(
        const std::string& frame,
        const JumpTable& table)
{
    std::vector<std::byte> src(bytesOf(frame).begin(), bytesOf(frame).end());
    Result<std::vector<std::byte>> const trailer = encodeJumpTable(table);
    if (trailer.isError()) {
        throw std::runtime_error("The writer cannot encode the table");
    }
    src.insert(src.end(), trailer.value().begin(), trailer.value().end());
    return src;
}

/// @p frame followed by a trailer with @p records, and a lead-in and a tail
/// that describe them.
std::vector<std::byte> withRecords(
        const std::string& frame,
        const std::vector<std::byte>& records)
{
    std::vector<std::byte> src(bytesOf(frame).begin(), bytesOf(frame).end());
    const size_t leadIn = src.size();
    src.resize(leadIn + jt::kLeadInSize + records.size() + jt::kTailSize);
    std::byte* const pos = src.data() + leadIn;
    ZL_writeLE32(pos, jt::kMagic);
    ZL_writeLE64(pos + 4, records.size());
    std::copy(records.begin(), records.end(), pos + jt::kLeadInSize);
    std::byte* const tail = pos + jt::kLeadInSize + records.size();
    ZL_writeLE64(tail, records.size());
    tail[8] = std::byte{ jt::kVersion };
    ZL_writeLE32(
            tail + 12,
            static_cast<uint32_t>(XXH3_64bits(records.data(), records.size())));
    ZL_writeLE32(tail + 16, jt::kMagic);
    return src;
}

/// A record with @p tag and @p payload.
std::vector<std::byte> recordOf(
        uint64_t tag,
        const std::vector<std::byte>& payload)
{
    std::vector<std::byte> record(jt::kRecordHeaderSize);
    ZL_writeLE64(record.data(), tag);
    ZL_writeLE64(record.data() + 8, payload.size());
    record.insert(record.end(), payload.begin(), payload.end());
    return record;
}

/// @p frame followed by a trailer with only an unknown record.
std::vector<std::byte> withUnknownRecordOnly(const std::string& frame)
{
    return withRecords(frame, recordOf(99, { std::byte{ 7 } }));
}

std::vector<std::byte> withTable(const std::string& frame)
{
    return withTable(frame, tableOf(frame));
}

/**
 * A table for @p frame that lists @p numChunks chunks of about equal size,
 * each with a formal header of the fewest bytes and no transform headers.
 * Planning rejects the frame at its first chunk, whose header core cannot
 * decode from these bytes.
 */
JumpTable tableOfManyChunks(const std::string& frame, size_t numChunks)
{
    JumpTable table         = tableOf(frame);
    const size_t chunksSize = frame.size() - table.frameHeaderSize - 1;
    table.chunks.assign(
            numChunks,
            { .size                 = chunksSize / numChunks,
              .formalHeaderSize     = jt::kMinChunkHeaderSize,
              .transformHeadersSize = 0 });
    table.chunks.back().size += chunksSize % numChunks;
    return table;
}

/**
 * @p frame with @p table, as if a fetch had gathered the whole frame. The
 * fetch checks each formal header against the table, and would reject a table
 * that planning must meet, so a test of planning skips it.
 */
FetchedFrame fetchedWholeFrame(const std::string& frame, JumpTable table)
{
    FetchedFrame fetched;
    fetched.outcome = FetchOutcome::Gathered;
    fetched.table   = std::move(table);
    fetched.ranges  = { { .offset = 0, .size = frame.size() } };
    fetched.bytes_h.assign(bytesOf(frame).begin(), bytesOf(frame).end());
    return fetched;
}

/// A frame of two chunks that store @p values without a codec.
std::string makeTwoChunkStoredFrame(const std::string& values)
{
    Compressor compressor;
    const size_t half = values.size() / 2;
    return testkit::makeMultiChunkFrame(
            compressor,
            { testkit::ChunkSpec{ half, graphs::Store{}() },
              testkit::ChunkSpec{ values.size() - half, graphs::Store{}() } },
            Input::refSerial(values.data(), values.size()));
}

/// Sets the end-of-frame marker in the gathered bytes of @p fetched, a frame
/// of @p frameSize bytes, to 1. @returns Whether the bytes hold the marker.
bool breakGatheredMarker(FetchedFrame& fetched, size_t frameSize)
{
    const size_t marker = frameSize - 1;
    size_t pos          = 0;
    bool changed        = false;
    for (const ByteRange& range : fetched.ranges) {
        if (range.offset <= marker && marker < range.offset + range.size) {
            fetched.bytes_h.at(pos + marker - range.offset) = std::byte{ 1 };
            changed                                         = true;
        }
        pos += range.size;
    }
    return changed;
}

/// Checks that the fetched ranges of @p fetched are sorted and apart, and
/// that each holds the bytes of @p frame at its offset.
void expectFrameBytes(const FetchedFrame& fetched, const std::string& frame)
{
    size_t pos = 0;
    for (size_t i = 1; i < fetched.ranges.size(); ++i) {
        EXPECT_GT(
                fetched.ranges[i].offset,
                fetched.ranges[i - 1].offset + fetched.ranges[i - 1].size)
                << "range " << i;
    }
    for (const ByteRange& range : fetched.ranges) {
        ASSERT_LE(range.offset, frame.size());
        ASSERT_LE(range.size, frame.size() - range.offset);
        ASSERT_LE(range.size, fetched.bytes_h.size() - pos);
        EXPECT_EQ(
                std::string(
                        reinterpret_cast<const char*>(fetched.bytes_h.data())
                                + pos,
                        range.size),
                frame.substr(range.offset, range.size))
                << "range at " << range.offset;
        pos += range.size;
    }
    EXPECT_EQ(pos, fetched.bytes_h.size());
}

std::string stringOf(poly::span<const std::byte> bytes)
{
    return { reinterpret_cast<const char*>(bytes.data()), bytes.size() };
}

/// The bytes of @p fetched at @p offset, if one fetched range holds all
/// @p size of them, or an empty string.
std::string fetchedAt(const FetchedFrame& fetched, size_t offset, size_t size)
{
    size_t pos = 0;
    for (const ByteRange& range : fetched.ranges) {
        if (offset >= range.offset
            && offset + size <= range.offset + range.size) {
            return std::string(
                    reinterpret_cast<const char*>(fetched.bytes_h.data()) + pos
                            + (offset - range.offset),
                    size);
        }
        pos += range.size;
    }
    return {};
}

/// Removes range @p index and its bytes from @p fetched.
void dropRange(FetchedFrame& fetched, size_t index)
{
    size_t pos = 0;
    for (size_t i = 0; i < index; ++i) {
        pos += fetched.ranges[i].size;
    }
    const auto first = fetched.bytes_h.begin() + static_cast<ptrdiff_t>(pos);
    fetched.bytes_h.erase(
            first, first + static_cast<ptrdiff_t>(fetched.ranges[index].size));
    fetched.ranges.erase(
            fetched.ranges.begin() + static_cast<ptrdiff_t>(index));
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

/// Checks that @p actual holds what planning reads of each chunk as
/// @p expected holds it: the transform headers and the planning bytes of each
/// stream.
void expectSamePreparation(
        const std::vector<PreparedGPUChunk>& actual,
        const std::vector<PreparedGPUChunk>& expected)
{
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
        const PreparedGPUChunk& a = actual[i];
        const PreparedGPUChunk& e = expected[i];
        EXPECT_EQ(a.transformHeaders_h, e.transformHeaders_h) << "chunk " << i;
        ASSERT_EQ(
                a.streamPlanningBytes_h.size(), e.streamPlanningBytes_h.size())
                << "chunk " << i;
        for (size_t s = 0; s < a.streamPlanningBytes_h.size(); ++s) {
            EXPECT_EQ(
                    stringOf(a.streamPlanningBytes_h[s].prefix_h),
                    stringOf(e.streamPlanningBytes_h[s].prefix_h))
                    << "chunk " << i << " stream " << s;
            EXPECT_EQ(
                    stringOf(a.streamPlanningBytes_h[s].suffix_h),
                    stringOf(e.streamPlanningBytes_h[s].suffix_h))
                    << "chunk " << i << " stream " << s;
        }
    }
}

/// Runs each test on a host-memory device that counts host round trips.
class JumpTableFetchTest : public ::testing::Test {
   protected:
    JumpTableFetchTest()
    {
        if (device_ == nullptr) {
            throw std::bad_alloc();
        }
    }

    Stream stream() const
    {
        return device_->unboundStream();
    }

    Result<std::vector<FetchedFrame>> fetch(
            poly::span<const poly::span<const std::byte>> srcs)
    {
        return fetchJumpTables(stream(), srcs, pool_, executor_, counts);
    }

    /// Prepares @p parsed, which holds fetched frames, for planning.
    Result<std::vector<PreparedGPUChunk>> prepareFetched(
            const ParsedFrames& parsed)
    {
        return prepareChunksForPlanning(parsed, pool_);
    }

    /// Prepares the host frames @p frames for planning, to compare with.
    Result<std::vector<PreparedGPUChunk>> prepareHostFrames(
            const std::vector<std::string>& frames)
    {
        ParsedFrames host;
        for (const std::string& frame : frames) {
            const ZL_Report appended =
                    testkit::appendHostFrame(stream(), bytesOf(frame), host);
            if (ZL_isError(appended)) {
                return appended;
            }
        }
        return prepareChunksForPlanning(host, pool_);
    }

    /// Fetches the device frame @p src_d and prepares it for planning. A
    /// frame without a usable table gets @c temporaryLibraryLimitation, as
    /// @c parseFrames gives it. @p parsed keeps a pointer into @p src_d.
    Result<std::vector<PreparedGPUChunk>> prepareDeviceFrame(
            const std::vector<std::byte>& src_d,
            ParsedFrames& parsed)
    {
        const poly::span<const std::byte> srcs[]  = { src_d };
        Result<std::vector<FetchedFrame>> fetched = fetch(srcs);
        if (fetched.isError()) {
            return fetched.report();
        }
        if (fetched.value().at(0).outcome != FetchOutcome::Gathered) {
            return ZL_returnError(ZL_ErrorCode_temporaryLibraryLimitation);
        }
        const ZL_Report appended = appendFetchedFrame(
                src_d.data(), std::move(fetched.value().at(0)), parsed);
        if (ZL_isError(appended)) {
            return appended;
        }
        return prepareChunksForPlanning(parsed, pool_);
    }

    /// Appends @p frame with @p table, as if a fetch had gathered the whole
    /// frame (see @c fetchedWholeFrame), and prepares it for planning.
    /// @p parsed keeps a pointer into @p src_d, the device copy.
    Result<std::vector<PreparedGPUChunk>> prepareWholeFrame(
            const std::vector<std::byte>& src_d,
            const std::string& frame,
            const JumpTable& table,
            ParsedFrames& parsed)
    {
        const ZL_Report appended = appendFetchedFrame(
                src_d.data(), fetchedWholeFrame(frame, table), parsed);
        if (ZL_isError(appended)) {
            return appended;
        }
        return prepareChunksForPlanning(parsed, pool_);
    }

    /// The core contexts that the fixture's pool holds: every context that
    /// the fetch or planning took and gave back.
    size_t pooledContexts() const
    {
        return pool_.size();
    }

    /// Gives the contexts of @p chunks back to the fixture's pool.
    void giveBack(poly::span<PreparedGPUChunk> chunks)
    {
        pool_.giveBack(chunks);
    }

    /**
     * Decodes a batch six times with the fixture's pool, and returns the size
     * of the pool after each call. The batch holds @p bad, a frame from
     * @p badTable that planning rejects, then three host frames of two stored
     * chunks each. The bad frame skips the fetch (see @c fetchedWholeFrame).
     * If @p breakMarker is set, each call breaks its end-of-frame marker,
     * which planning checks before the first chunk. Each call checks the
     * statuses and the outputs.
     */
    std::vector<size_t> poolSizesOfRepeatedBatches(
            const std::string& bad,
            const JumpTable& badTable,
            bool breakMarker)
    {
        const std::string values  = std::string(80000, 'v');
        const std::string good    = makeTwoChunkStoredFrame(values);
        const uint32_t limitation = ZL_ErrorCode_temporaryLibraryLimitation;
        std::vector<size_t> sizes;
        PerCallDeviceMemoryProvider deviceMemory;
        const std::vector<std::byte> bad_d = withTable(bad, badTable);
        for (int call = 0; call < 6; ++call) {
            FetchedFrame badFrame = fetchedWholeFrame(bad, badTable);
            EXPECT_TRUE(
                    !breakMarker || breakGatheredMarker(badFrame, bad.size()));
            ParsedFrames parsed;
            EXPECT_FALSE(ZL_isError(appendFetchedFrame(
                    bad_d.data(), std::move(badFrame), parsed)));
            for (int g = 0; g < 3; ++g) {
                EXPECT_FALSE(ZL_isError(
                        testkit::appendHostFrame(
                                stream(), bytesOf(good), parsed)));
            }
            std::vector<std::string> decoded(
                    4, std::string(values.size(), 'z'));
            std::vector<poly::span<std::byte>> dsts_d;
            dsts_d.reserve(decoded.size());
            for (std::string& output : decoded) {
                dsts_d.emplace_back(
                        reinterpret_cast<std::byte*>(output.data()),
                        output.size());
            }
            uint64_t failure = 0;
            std::vector<uint32_t> statuses(4, 9);

            ZL_Report const result = decompressChunks(
                    stream(),
                    dsts_d,
                    {},
                    { .failure_d       = &failure,
                      .frameStatuses_d = statuses.data() },
                    parsed,
                    pool_,
                    deviceMemory);

            EXPECT_FALSE(ZL_isError(result)) << "call " << call;
            if (ZL_isError(result)) {
                return sizes;
            }
            EXPECT_EQ(ZL_validResult(result), 3u) << "call " << call;
            EXPECT_EQ(statuses, (std::vector<uint32_t>{ limitation, 0, 0, 0 }))
                    << "call " << call;
            EXPECT_EQ(
                    decoded,
                    (std::vector<std::string>{ std::string(values.size(), 'z'),
                                               values,
                                               values,
                                               values }))
                    << "call " << call;
            sizes.push_back(pool_.size());
        }
        return sizes;
    }

    size_t roundTrips  = 0;
    size_t bytesToHost = 0;
    FetchCounts counts;

   private:
    std::unique_ptr<Device> device_ =
            testkit::makeHostMemoryDevice(&roundTrips, &bytesToHost);
    DCtxPool pool_;
    Executor executor_{ nullptr };
};

TEST_F(JumpTableFetchTest, FetchesFramesThatReadOnlyHeadersInOneGather)
{
    // Planning reads only the headers of these frames: no codec planner reads
    // a stored stream. One gather copies the tables, the formal headers, and
    // the transform headers, and planning decodes each header from these
    // bytes as the host-copy path does. This fails if the batch takes a
    // second gather, a frame comes to the host whole, or the gather misses a
    // byte that planning reads.
    const std::string first  = makeTwoChunkFrame();
    const std::string second = makeTwoChunkStoredFrame(std::string(80000, 'h'));
    const std::vector<std::byte> first_d     = withTable(first);
    const std::vector<std::byte> second_d    = withTable(second);
    const poly::span<const std::byte> srcs[] = { first_d, second_d };

    Result<std::vector<FetchedFrame>> fetched = fetch(srcs);

    ASSERT_FALSE(fetched.isError());
    ASSERT_EQ(fetched.value().size(), 2u);
    EXPECT_EQ(fetched.value()[0].table, tableOf(first));
    EXPECT_EQ(fetched.value()[1].table, tableOf(second));
    for (const FetchedFrame& fetchedFrame : fetched.value()) {
        EXPECT_EQ(fetchedFrame.outcome, FetchOutcome::Gathered);
    }
    expectFrameBytes(fetched.value()[0], first);
    expectFrameBytes(fetched.value()[1], second);
    EXPECT_EQ(roundTrips, 1u);
    EXPECT_EQ(counts.regathered, 0u);
    EXPECT_EQ(counts.readsGathered, 0u);
    EXPECT_LT(bytesToHost, (first.size() + second.size()) / 4);
    ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(appendFetchedFrame(
            first_d.data(), std::move(fetched.value()[0]), parsed)));
    ASSERT_FALSE(ZL_isError(appendFetchedFrame(
            second_d.data(), std::move(fetched.value()[1]), parsed)));
    Result<std::vector<PreparedGPUChunk>> const prepared =
            prepareFetched(parsed);
    ASSERT_FALSE(prepared.isError())
            << ZL_ErrorCode_toString(ZL_errorCode(prepared.report()));
    Result<std::vector<PreparedGPUChunk>> const fromHost =
            prepareHostFrames({ first, second });
    ASSERT_FALSE(fromHost.isError());
    expectSamePreparation(prepared.value(), fromHost.value());
}

TEST_F(JumpTableFetchTest,
       GathersTheFormalAndTheTransformHeadersAsTheirOwnRanges)
{
    // The directory locates the formal header and the transform headers of
    // each chunk apart. The first chunk of this frame has transform headers.
    // The gather copies both slices, which touch, so the fetch keeps them in
    // one range. The test reads each slice on its own: the gathered bytes at
    // each place must be the frame's bytes there, and planning must read the
    // transform headers from the gathered copy. This fails if the gather
    // shifts or drops either slice.
    const std::string frame       = makeTwoChunkFrame();
    const JumpTable table         = tableOf(frame);
    const JumpTable::Chunk& chunk = table.chunks.at(0);
    ASSERT_GT(chunk.transformHeadersSize, 0u);
    const size_t transformHeaders =
            table.frameHeaderSize + chunk.formalHeaderSize;
    const std::vector<std::byte> src_d       = withTable(frame, table);
    const poly::span<const std::byte> srcs[] = { src_d };

    Result<std::vector<FetchedFrame>> fetched = fetch(srcs);

    ASSERT_FALSE(fetched.isError());
    const FetchedFrame& fetchedFrame = fetched.value().at(0);
    EXPECT_EQ(
            fetchedAt(
                    fetchedFrame,
                    table.frameHeaderSize,
                    chunk.formalHeaderSize),
            frame.substr(table.frameHeaderSize, chunk.formalHeaderSize));
    EXPECT_EQ(
            fetchedAt(
                    fetchedFrame, transformHeaders, chunk.transformHeadersSize),
            frame.substr(transformHeaders, chunk.transformHeadersSize));
    ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(appendFetchedFrame(
            src_d.data(), std::move(fetched.value()[0]), parsed)));
    Result<std::vector<PreparedGPUChunk>> const prepared =
            prepareFetched(parsed);
    ASSERT_FALSE(prepared.isError());
    EXPECT_EQ(
            stringOf(prepared.value().at(0).transformHeaders_h),
            frame.substr(transformHeaders, chunk.transformHeadersSize));
}

TEST_F(JumpTableFetchTest, GathersTheStoredStreamBytesOfABatchInASecondGather)
{
    // Codec planners read the first bytes of each zstd stream. The batch
    // holds two different zstd frames in buffers of their own and a frame
    // whose planning reads only headers. One more gather copies the stream
    // bytes of both zstd frames, merged into sorted ranges, and nothing of
    // the frame between them. This fails if the batch takes another gather, a
    // gather copies a frame that needs no reads or reads another frame's
    // source, or planning misses a byte.
    const std::string zstd                = test::makeTwoStreamZstdFrame();
    const std::string headersOnly         = makeTwoChunkFrame();
    const std::string otherZstd           = test::makeTwoStreamZstdFrame(25000);
    const std::vector<std::byte> first_d  = withTable(zstd);
    const std::vector<std::byte> second_d = withTable(headersOnly);
    const std::vector<std::byte> third_d  = withTable(otherZstd);
    const poly::span<const std::byte> srcs[] = { first_d, second_d, third_d };

    Result<std::vector<FetchedFrame>> fetched = fetch(srcs);

    ASSERT_FALSE(fetched.isError());
    EXPECT_EQ(roundTrips, 2u);
    EXPECT_EQ(counts.readsGathered, 2u);
    EXPECT_EQ(counts.regathered, 0u);
    expectFrameBytes(fetched.value().at(0), zstd);
    expectFrameBytes(fetched.value().at(1), headersOnly);
    expectFrameBytes(fetched.value().at(2), otherZstd);
    EXPECT_LT(
            bytesToHost,
            (zstd.size() + headersOnly.size() + otherZstd.size()) / 4);
    ParsedFrames parsed;
    for (size_t f = 0; f < 3; ++f) {
        ASSERT_FALSE(ZL_isError(appendFetchedFrame(
                srcs[f].data(), std::move(fetched.value()[f]), parsed)));
    }
    Result<std::vector<PreparedGPUChunk>> const prepared =
            prepareFetched(parsed);
    ASSERT_FALSE(prepared.isError())
            << ZL_ErrorCode_toString(ZL_errorCode(prepared.report()));
    Result<std::vector<PreparedGPUChunk>> const fromHost =
            prepareHostFrames({ zstd, headersOnly, otherZstd });
    ASSERT_FALSE(fromHost.isError());
    expectSamePreparation(prepared.value(), fromHost.value());
}

TEST_F(JumpTableFetchTest, ChecksTheChunksOfAFrameWithAShortFrameHeader)
{
    // Without checksums, this small zstd frame has a frame header shorter
    // than the bytes that core's header parser reads, and the gather copies
    // those bytes too. The fetch checks the chunk headers from them and
    // gathers the stored stream bytes, so planning accepts the frame, and a
    // table with a wrong transform headers size sends its frame to the CPU.
    // This fails if the fetch decodes the frame header from the header bytes
    // alone, and so skips the checks and the gather of stored stream bytes.
    const std::string frame    = test::makeTwoStreamZstdFrame(40, false);
    const ZL_Report headerSize = ZL_getHeaderSize(frame.data(), frame.size());
    ASSERT_FALSE(ZL_isError(headerSize));
    ASSERT_LT(ZL_validResult(headerSize), size_t{ jt::kFrameHeadMinSize });
    const JumpTable table = tableOf(frame);
    JumpTable wrong       = table;
    wrong.chunks.at(0).transformHeadersSize += 1;
    const std::vector<std::byte> good_d      = withTable(frame, table);
    const std::vector<std::byte> wrong_d     = withTable(frame, wrong);
    const poly::span<const std::byte> srcs[] = { good_d, wrong_d };

    Result<std::vector<FetchedFrame>> fetched = fetch(srcs);

    ASSERT_FALSE(fetched.isError());
    EXPECT_EQ(fetched.value().at(0).outcome, FetchOutcome::Gathered);
    EXPECT_EQ(fetched.value().at(1).outcome, FetchOutcome::Corrupt);
    EXPECT_EQ(counts.readsGathered, 1u);
    ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(appendFetchedFrame(
            good_d.data(), std::move(fetched.value()[0]), parsed)));
    Result<std::vector<PreparedGPUChunk>> const prepared =
            prepareFetched(parsed);
    EXPECT_FALSE(prepared.isError())
            << ZL_ErrorCode_toString(ZL_errorCode(prepared.report()));
}

TEST_F(JumpTableFetchTest, SendsAFrameWhoseGatheredBytesMissAReadToTheCpu)
{
    // The fetch copies exactly the bytes that it finds that planning reads,
    // and takes no third gather. If planning still reads a byte that the
    // fetch did not copy, it rejects the frame with temporaryLibraryLimitation,
    // so the CPU decoder decodes it. The test removes the gathered start of
    // the second zstd stream of the first chunk, a range of its own. This
    // fails if planning reads a byte that was not gathered, or calls the
    // frame broken.
    const std::string frame                   = test::makeTwoStreamZstdFrame();
    const JumpTable table                     = tableOf(frame);
    const std::vector<std::byte> src_d        = withTable(frame, table);
    const poly::span<const std::byte> srcs[]  = { src_d };
    Result<std::vector<FetchedFrame>> fetched = fetch(srcs);
    ASSERT_FALSE(fetched.isError());
    FetchedFrame& fetchedFrame = fetched.value().at(0);
    const size_t headersEnd    = table.frameHeaderSize
            + table.chunks.at(0).formalHeaderSize
            + table.chunks.at(0).transformHeadersSize;
    const size_t secondChunk = table.frameHeaderSize + table.chunks.at(0).size;
    size_t read              = fetchedFrame.ranges.size();
    for (size_t i = 0; i < fetchedFrame.ranges.size(); ++i) {
        if (fetchedFrame.ranges[i].offset > headersEnd
            && fetchedFrame.ranges[i].offset < secondChunk) {
            read = i;
            break;
        }
    }
    ASSERT_LT(read, fetchedFrame.ranges.size());
    dropRange(fetchedFrame, read);
    ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            appendFetchedFrame(src_d.data(), std::move(fetchedFrame), parsed)));

    Result<std::vector<PreparedGPUChunk>> const prepared =
            prepareFetched(parsed);

    ASSERT_TRUE(prepared.isError());
    EXPECT_EQ(
            ZL_errorCode(prepared.report()),
            ZL_ErrorCode_temporaryLibraryLimitation);
    EXPECT_EQ(roundTrips, 2u);
}

TEST_F(JumpTableFetchTest, ReportsEachFrameWithoutAUsableTable)
{
    // The other frames of the batch still fetch. This fails if a frame gets
    // the outcome of another problem, or if a bad table fails the call.
    const std::string frame = makeTwoChunkFrame();
    const std::string tiny(8, 'z');
    const std::vector<std::byte> good = withTable(frame);
    // The tail holds the version at byte 8, the reserved bytes at bytes 9 to
    // 11, and the checksum at byte 12.
    const size_t tail                  = good.size() - jt::kTailSize;
    std::vector<std::byte> badChecksum = good;
    badChecksum[tail + 12] ^= std::byte{ 1 };
    std::vector<std::byte> laterVersion = good;
    laterVersion[tail + 8]              = std::byte{ 2 };
    std::vector<std::byte> zeroVersion  = good;
    zeroVersion[tail + 8]               = std::byte{ 0 };
    std::vector<std::byte> reserved     = good;
    reserved[tail + 10]                 = std::byte{ 1 };
    // The lead-in's magic does not match.
    std::vector<std::byte> notRemovable = good;
    notRemovable[frame.size()] ^= std::byte{ 1 };
    // The second chunk starts after the end-of-frame marker.
    const JumpTable table = tableOf(frame);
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
    entries.back().offset += frame.size();
    const std::vector<std::byte> notFilling = withRecords(
            frame,
            recordOf(
                    static_cast<uint64_t>(jt::Tag::ChunkDirectory),
                    encodeChunkDirectoryEntries(
                            entries.size(), entries, frame.size() - 1)));
    const std::vector<std::byte> unknownOnly = withUnknownRecordOnly(frame);
    // Two chunk directories, which the host finds malformed.
    const std::vector<std::byte> directory = recordOf(
            static_cast<uint64_t>(jt::Tag::ChunkDirectory),
            encodeChunkDirectory(table));
    std::vector<std::byte> twoDirectories = directory;
    twoDirectories.insert(
            twoDirectories.end(), directory.begin(), directory.end());
    const std::vector<std::byte> twice = withRecords(frame, twoDirectories);
    const poly::span<const std::byte> srcs[] = {
        good,         bytesOf(frame), bytesOf(tiny), badChecksum,
        laterVersion, zeroVersion,    reserved,      unknownOnly,
        notFilling,   notRemovable,   twice,         good,
    };

    Result<std::vector<FetchedFrame>> const fetched = fetch(srcs);

    ASSERT_FALSE(fetched.isError());
    std::vector<FetchOutcome> outcomes;
    for (const FetchedFrame& fetchedFrame : fetched.value()) {
        outcomes.push_back(fetchedFrame.outcome);
    }
    const std::vector<FetchOutcome> expected{
        FetchOutcome::Gathered,    FetchOutcome::NoTable,
        FetchOutcome::NoTable,     FetchOutcome::Corrupt,
        FetchOutcome::Unsupported, FetchOutcome::Unsupported,
        FetchOutcome::Unsupported, FetchOutcome::NoTable,
        FetchOutcome::Corrupt,     FetchOutcome::Corrupt,
        FetchOutcome::Corrupt,     FetchOutcome::Gathered,
    };
    EXPECT_EQ(outcomes, expected);
    expectFrameBytes(fetched.value().front(), frame);
    expectFrameBytes(fetched.value().back(), frame);
    EXPECT_EQ(roundTrips, 1u);
}

TEST_F(JumpTableFetchTest, GathersHeadsAgainApartFromTheStoredStreamBytes)
{
    // The trailer and the headers of the first frame take more than the first
    // gather reserves for it, so another gather copies its heads with their
    // exact size. Its zstd streams then take the gather of stored stream
    // bytes, which also serves the other frame. This fails if the frame loses
    // bytes, if the retry and the reads share a gather, or if the batch takes
    // more than these three gathers.
    const std::string large                  = makeManyChunkZstdFrame();
    const std::string zstd                   = test::makeTwoStreamZstdFrame();
    const std::vector<std::byte> large_d     = withTable(large);
    const std::vector<std::byte> zstd_d      = withTable(zstd);
    const poly::span<const std::byte> srcs[] = { large_d, zstd_d };

    Result<std::vector<FetchedFrame>> fetched = fetch(srcs);

    ASSERT_FALSE(fetched.isError());
    EXPECT_EQ(counts.regathered, 1u);
    EXPECT_EQ(counts.readsGathered, 2u);
    EXPECT_EQ(roundTrips, 3u);
    expectFrameBytes(fetched.value().at(0), large);
    expectFrameBytes(fetched.value().at(1), zstd);
    ParsedFrames parsed;
    for (size_t f = 0; f < 2; ++f) {
        ASSERT_EQ(fetched.value()[f].outcome, FetchOutcome::Gathered);
        ASSERT_FALSE(ZL_isError(appendFetchedFrame(
                srcs[f].data(), std::move(fetched.value()[f]), parsed)));
    }
    Result<std::vector<PreparedGPUChunk>> const prepared =
            prepareFetched(parsed);
    ASSERT_FALSE(prepared.isError())
            << ZL_ErrorCode_toString(ZL_errorCode(prepared.report()));
    Result<std::vector<PreparedGPUChunk>> const fromHost =
            prepareHostFrames({ large, zstd });
    ASSERT_FALSE(fromHost.isError());
    expectSamePreparation(prepared.value(), fromHost.value());
}

TEST_F(JumpTableFetchTest, ChecksEachFrameWithOneContextOfThePool)
{
    // The fetch decodes every formal header of a frame with one context, and
    // gives it back to the pool. So a fetch of three frames leaves three
    // contexts in an empty pool, and a second fetch reuses them. This fails
    // if the fetch takes a context per chunk, keeps a context, or creates
    // contexts while the pool holds enough.
    const std::string frame                  = test::makeTwoStreamZstdFrame();
    const std::vector<std::byte> src_d       = withTable(frame);
    const poly::span<const std::byte> srcs[] = { src_d, src_d, src_d };
    ASSERT_EQ(pooledContexts(), 0u);

    ASSERT_FALSE(fetch(srcs).isError());
    EXPECT_EQ(pooledContexts(), 3u);
    ASSERT_FALSE(fetch(srcs).isError());
    EXPECT_EQ(pooledContexts(), 3u);
}

TEST_F(JumpTableFetchTest, AppendsTheChunksThatTheFrameWalkFinds)
{
    // The table replaces the walk, so the appended frame must match the walk's,
    // also in the checksum flags that the device checks read. This fails if
    // the flags do not come from the gathered frame header.
    const std::string frame = makeTwoChunkFrame();
    ParsedFrames walked;
    ASSERT_FALSE(ZL_isError(
            testkit::appendHostFrame(stream(), bytesOf(frame), walked)));
    const std::vector<std::byte> device_d     = withTable(frame);
    const poly::span<const std::byte> srcs[]  = { device_d };
    Result<std::vector<FetchedFrame>> fetched = fetch(srcs);
    ASSERT_FALSE(fetched.isError());
    const size_t numRanges = fetched.value().at(0).ranges.size();
    ParsedFrames fromTable;

    ZL_Report const frameSize = appendFetchedFrame(
            device_d.data(), std::move(fetched.value()[0]), fromTable);

    ASSERT_FALSE(ZL_isError(frameSize));
    EXPECT_EQ(ZL_validResult(frameSize), frame.size());
    ASSERT_EQ(fromTable.frames.size(), 1);
    EXPECT_EQ(
            fromTable.frames[0].frameHeaderSize,
            walked.frames.at(0).frameHeaderSize);
    EXPECT_EQ(fromTable.frames[0].frameSize, frame.size());
    EXPECT_EQ(fromTable.frames[0].src_d, device_d.data());
    EXPECT_TRUE(fromTable.frames[0].fromJumpTable);
    EXPECT_EQ(fromTable.frames[0].ranges_h.size(), numRanges);
    ASSERT_TRUE(walked.frames.at(0).hasCompressedChecksum);
    ASSERT_TRUE(walked.frames.at(0).hasContentChecksum);
    EXPECT_TRUE(fromTable.frames[0].hasCompressedChecksum);
    EXPECT_TRUE(fromTable.frames[0].hasContentChecksum);
    ASSERT_EQ(fromTable.chunks.size(), walked.chunks.size());
    for (size_t i = 0; i < walked.chunks.size(); ++i) {
        EXPECT_EQ(
                fromTable.chunks[i].chunkOffset, walked.chunks[i].chunkOffset);
        EXPECT_EQ(fromTable.chunks[i].chunkSize, walked.chunks[i].chunkSize);
        EXPECT_EQ(
                fromTable.chunks[i].chunkHeaderSize,
                walked.chunks[i].chunkHeaderSize);
    }
}

TEST_F(JumpTableFetchTest, TakesTheChecksumFlagsOfEachFrameFromItsHeader)
{
    // The device checks the checksums that each frame header selects. The
    // frames of one fetch select each pair of the two flags. This fails if
    // a frame takes the flags of another frame, swaps the two flags, or gets
    // flags that do not come from its header.
    const std::string values(70000, 'k');
    std::vector<std::string> frames;
    std::vector<std::vector<std::byte>> srcs_d;
    for (const bool compressed : { false, true }) {
        for (const bool content : { false, true }) {
            Compressor compressor;
            compressor.selectStartingGraph(graphs::Store{}());
            CCtx cctx;
            cctx.refCompressor(compressor);
            cctx.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
            cctx.setParameter(
                    CParam::CompressedChecksum,
                    compressed ? ZL_TernaryParam_enable
                               : ZL_TernaryParam_disable);
            cctx.setParameter(
                    CParam::ContentChecksum,
                    content ? ZL_TernaryParam_enable : ZL_TernaryParam_disable);
            frames.push_back(cctx.compressSerial(values));
            srcs_d.push_back(withTable(frames.back()));
        }
    }
    const std::vector<poly::span<const std::byte>> spans(
            srcs_d.begin(), srcs_d.end());
    Result<std::vector<FetchedFrame>> fetched = fetch(spans);
    ASSERT_FALSE(fetched.isError());
    ParsedFrames walked;
    ParsedFrames fromTable;

    for (size_t f = 0; f < frames.size(); ++f) {
        ASSERT_FALSE(ZL_isError(
                testkit::appendHostFrame(
                        stream(), bytesOf(frames[f]), walked)));
        ASSERT_FALSE(ZL_isError(appendFetchedFrame(
                srcs_d[f].data(), std::move(fetched.value().at(f)), fromTable)))
                << "frame " << f;
    }

    ASSERT_EQ(fromTable.frames.size(), frames.size());
    for (size_t f = 0; f < frames.size(); ++f) {
        EXPECT_EQ(
                fromTable.frames[f].hasCompressedChecksum,
                walked.frames[f].hasCompressedChecksum)
                << "frame " << f;
        EXPECT_EQ(
                fromTable.frames[f].hasContentChecksum,
                walked.frames[f].hasContentChecksum)
                << "frame " << f;
        EXPECT_EQ(walked.frames[f].hasCompressedChecksum, f >= 2)
                << "frame " << f;
        EXPECT_EQ(walked.frames[f].hasContentChecksum, f % 2 == 1)
                << "frame " << f;
    }
}

TEST_F(JumpTableFetchTest, PlansFromTheGatheredBytesAsFromTheWholeFrame)
{
    // Planning reads only the gathered bytes, which are a small part of the
    // frame, and points each chunk into the device copy. This fails if the
    // fetch misses a byte that planning reads, or if the chunks differ from
    // the chunks of the host-copy path.
    const std::string frame               = makeTwoChunkFrame();
    const std::vector<std::byte> device_d = withTable(frame);
    ParsedFrames parsed;

    Result<std::vector<PreparedGPUChunk>> const prepared =
            prepareDeviceFrame(device_d, parsed);

    ASSERT_FALSE(prepared.isError())
            << ZL_ErrorCode_toString(ZL_errorCode(prepared.report()));
    size_t gathered = 0;
    for (const HostRange& range : parsed.frames.at(0).ranges_h) {
        gathered += range.bytes_h.size();
    }
    EXPECT_LT(gathered, frame.size() / 4);
    Result<std::vector<PreparedGPUChunk>> const fromHost =
            prepareHostFrames({ frame });
    ASSERT_FALSE(fromHost.isError());
    expectSamePreparation(prepared.value(), fromHost.value());
    for (size_t i = 0; i < prepared.value().size(); ++i) {
        EXPECT_EQ(
                prepared.value()[i].chunkStart,
                device_d.data() + parsed.chunks[i].chunkOffset);
    }
}

TEST_F(JumpTableFetchTest, PreparesAMixOfHostFramesAndFramesFromTheirTables)
{
    // A batch can hold a frame from its jump table between host frames. This
    // fails if the chunks of the frames shift against each other, or if the
    // preparation differs from the host-copy path.
    const std::string first  = makeTwoChunkFrame();
    const std::string second = makeStoredFrame(std::string(70000, 's'));
    const std::vector<std::byte> good_d       = withTable(first);
    const poly::span<const std::byte> srcs[]  = { good_d };
    Result<std::vector<FetchedFrame>> fetched = fetch(srcs);
    ASSERT_FALSE(fetched.isError());
    ParsedFrames mixed;
    ASSERT_FALSE(ZL_isError(
            testkit::appendHostFrame(stream(), bytesOf(second), mixed)));
    ASSERT_FALSE(ZL_isError(appendFetchedFrame(
            good_d.data(), std::move(fetched.value()[0]), mixed)));
    ASSERT_FALSE(ZL_isError(
            testkit::appendHostFrame(stream(), bytesOf(second), mixed)));

    Result<std::vector<PreparedGPUChunk>> const prepared =
            prepareFetched(mixed);

    ASSERT_FALSE(prepared.isError())
            << ZL_ErrorCode_toString(ZL_errorCode(prepared.report()));
    Result<std::vector<PreparedGPUChunk>> const fromHost =
            prepareHostFrames({ second, first, second });
    ASSERT_FALSE(fromHost.isError());
    expectSamePreparation(prepared.value(), fromHost.value());
}

TEST_F(JumpTableFetchTest, PlanningRejectsAFrameWhoseMarkerIsNotZero)
{
    // Planning reads the end-of-frame marker from the gathered bytes. The test
    // changes the gathered marker after the fetch, which the removal rule
    // already checked on the device copy. This fails if planning accepts a
    // frame without its marker, or calls the frame broken.
    const std::string frame                   = makeTwoChunkFrame();
    const std::vector<std::byte> device_d     = withTable(frame);
    const poly::span<const std::byte> srcs[]  = { device_d };
    Result<std::vector<FetchedFrame>> fetched = fetch(srcs);
    ASSERT_FALSE(fetched.isError());
    FetchedFrame& fetchedFrame = fetched.value().at(0);
    ASSERT_TRUE(breakGatheredMarker(fetchedFrame, frame.size()));
    ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(appendFetchedFrame(
            device_d.data(), std::move(fetchedFrame), parsed)));
    DCtxPool pool;

    Result<std::vector<PreparedGPUChunk>> const prepared =
            prepareChunksForPlanning(parsed, pool);

    EXPECT_EQ(
            ZL_errorCode(prepared.report()),
            ZL_ErrorCode_temporaryLibraryLimitation);
}

TEST_F(JumpTableFetchTest, TakesAContextOnlyForEachChunkThatPlanningReaches)
{
    // A table can list far more chunks than the frame holds: here one chunk
    // per 2 bytes. Planning takes a core context only when it reaches a
    // chunk, and rejects the frame at its first chunk, whose header core
    // cannot decode from 2 bytes. So the frame costs one context, not one per
    // listed chunk. This fails if planning takes a context for each chunk of
    // the table, or calls the frame broken.
    const std::string frame = makeStoredFrame(std::string(70000, 'c'));
    const size_t numChunks = (frame.size() - tableOf(frame).frameHeaderSize - 1)
            / jt::kMinChunkHeaderSize;
    const JumpTable table              = tableOfManyChunks(frame, numChunks);
    const std::vector<std::byte> src_d = withTable(frame, table);
    ParsedFrames parsed;

    Result<std::vector<PreparedGPUChunk>> const prepared =
            prepareWholeFrame(src_d, frame, table, parsed);

    ASSERT_EQ(parsed.chunks.size(), numChunks);
    EXPECT_EQ(
            ZL_errorCode(prepared.report()),
            ZL_ErrorCode_temporaryLibraryLimitation);
    EXPECT_EQ(pooledContexts(), 1u);
    // With pooled contexts, planning lends them to the first chunks, creates
    // none, and gives them all back: the loans that it did not reach refill
    // the pool to its size before the call.
    std::vector<PreparedGPUChunk> pooled(2);
    for (PreparedGPUChunk& chunk : pooled) {
        chunk.dctx.emplace();
    }
    giveBack(pooled);
    ParsedFrames again;
    EXPECT_EQ(
            ZL_errorCode(
                    prepareWholeFrame(src_d, frame, table, again).report()),
            ZL_ErrorCode_temporaryLibraryLimitation);
    EXPECT_EQ(pooledContexts(), 3u);
}

TEST_F(JumpTableFetchTest, RepeatedBatchesWithARejectedFrameKeepThePoolSize)
{
    // The first frame lists about 35,000 chunks, and planning rejects it at
    // its first chunk, a frame of its own planning task. The pool lends its
    // contexts to the first chunks of that frame, so the other frames create
    // contexts. The pool takes back the contexts that planning reached, and
    // the loans that planning did not reach only to refill itself to its size
    // before the call. So it stays at the 7 contexts that one call reaches.
    // This fails if each call adds the new contexts of the other frames to the
    // pool, or if a frame decodes wrong or gets another status.
    const std::string frame = makeStoredFrame(std::string(70000, 'c'));
    const size_t numChunks = (frame.size() - tableOf(frame).frameHeaderSize - 1)
            / jt::kMinChunkHeaderSize;

    const std::vector<size_t> sizes = poolSizesOfRepeatedBatches(
            frame, tableOfManyChunks(frame, numChunks), false);

    EXPECT_EQ(sizes, std::vector<size_t>(6, 7));
}

TEST_F(JumpTableFetchTest, RepeatedBatchesWithAFrameRejectedBeforeItsChunks)
{
    // Planning rejects the first frame before its first chunk, on its broken
    // end-of-frame marker, so every context lent to it goes back unreached.
    // The pool stays at the 6 contexts of the other frames. This fails if the
    // pool grows from call to call, or keeps a loan beyond its size before the
    // call.
    const std::string frame = makeStoredFrame(std::string(70000, 'c'));
    const size_t numChunks = (frame.size() - tableOf(frame).frameHeaderSize - 1)
            / jt::kMinChunkHeaderSize;

    const std::vector<size_t> sizes = poolSizesOfRepeatedBatches(
            frame, tableOfManyChunks(frame, numChunks), true);

    EXPECT_EQ(sizes, std::vector<size_t>(6, 6));
}

TEST_F(JumpTableFetchTest, RepeatedBatchesWhoseFramesPlanAloneKeepThePoolSize)
{
    // The first frame lists 20 chunks, so it shares one planning task with
    // the other frames. Planning rejects it at its first chunk, so the task
    // fails, and each of its frames plans alone, with the contexts that the
    // failed task gave back. The pool stays at the 7 contexts that one call
    // reaches. This fails if the plan-alone retry adds new contexts to the
    // pool from call to call.
    const std::string frame = makeStoredFrame(std::string(70000, 'c'));

    const std::vector<size_t> sizes = poolSizesOfRepeatedBatches(
            frame, tableOfManyChunks(frame, 20), false);

    EXPECT_EQ(sizes, std::vector<size_t>(6, 7));
}

TEST_F(JumpTableFetchTest, PreparesWithAPartialPoolOfUsedContexts)
{
    // Planning lends the pooled contexts, which served an earlier batch, to
    // the first chunks of the batch, and creates a context for each other
    // chunk when it reaches it. The batch holds a frame from its jump table
    // between host frames. This fails if a lent context keeps the state of
    // its earlier chunk, if planning creates a context for a chunk that holds
    // a lent one, or if the preparation differs from the host-copy path with
    // new contexts.
    const std::string first  = makeTwoChunkFrame();
    const std::string second = makeStoredFrame(std::string(70000, 's'));
    Result<std::vector<PreparedGPUChunk>> earlier =
            prepareHostFrames({ first });
    ASSERT_FALSE(earlier.isError());
    std::set<const ZL_DCtx*> used;
    for (const PreparedGPUChunk& chunk : earlier.value()) {
        used.insert(chunk.dctx->get());
    }
    giveBack(earlier.value());
    ASSERT_EQ(pooledContexts(), 2u);
    const std::vector<std::byte> first_d      = withTable(first);
    const poly::span<const std::byte> srcs[]  = { first_d };
    Result<std::vector<FetchedFrame>> fetched = fetch(srcs);
    ASSERT_FALSE(fetched.isError());
    ParsedFrames mixed;
    ASSERT_FALSE(ZL_isError(
            testkit::appendHostFrame(stream(), bytesOf(second), mixed)));
    ASSERT_FALSE(ZL_isError(appendFetchedFrame(
            first_d.data(), std::move(fetched.value()[0]), mixed)));
    ASSERT_FALSE(ZL_isError(
            testkit::appendHostFrame(stream(), bytesOf(second), mixed)));
    ASSERT_EQ(mixed.chunks.size(), 4u);

    Result<std::vector<PreparedGPUChunk>> prepared = prepareFetched(mixed);

    ASSERT_FALSE(prepared.isError())
            << ZL_ErrorCode_toString(ZL_errorCode(prepared.report()));
    std::set<const ZL_DCtx*> contexts;
    for (const PreparedGPUChunk& chunk : prepared.value()) {
        contexts.insert(chunk.dctx->get());
    }
    EXPECT_EQ(contexts.size(), 4u);
    EXPECT_TRUE(
            contexts.count(*used.begin()) == 1
            && contexts.count(*used.rbegin()) == 1);
    EXPECT_EQ(pooledContexts(), 0u);
    ParsedFrames host;
    for (const std::string* frame : { &second, &first, &second }) {
        ASSERT_FALSE(ZL_isError(
                testkit::appendHostFrame(stream(), bytesOf(*frame), host)));
    }
    DCtxPool fresh;
    Result<std::vector<PreparedGPUChunk>> const fromHost =
            prepareChunksForPlanning(host, fresh);
    ASSERT_FALSE(fromHost.isError());
    expectSamePreparation(prepared.value(), fromHost.value());
    giveBack(prepared.value());
    EXPECT_EQ(pooledContexts(), 4u);
}

TEST_F(JumpTableFetchTest, RejectsFetchedRangesWhoseSizesWrap)
{
    // The size check of the fetched bytes must not wrap. This fails if a
    // caller's ranges that wrap to the size of the bytes pass the check.
    const std::string frame = makeTwoChunkFrame();
    FetchedFrame fetched;
    fetched.outcome = FetchOutcome::Gathered;
    fetched.table   = tableOf(frame);
    fetched.ranges  = { { .offset = 0, .size = SIZE_MAX },
                        { .offset = 0, .size = 10 } };
    fetched.bytes_h.resize(9);
    const std::vector<std::byte> device_d = withTable(frame);
    ParsedFrames frames;

    ZL_Report const appended =
            appendFetchedFrame(device_d.data(), std::move(fetched), frames);

    EXPECT_EQ(ZL_errorCode(appended), ZL_ErrorCode_parameter_invalid);
    EXPECT_TRUE(frames.frames.empty());
}

TEST_F(JumpTableFetchTest, SendsAFrameToTheCpuIfItsTableDoesNotMatchTheFrame)
{
    // The fetch checks that core decodes the formal header size and the
    // transform headers size that the directory gives, and planning checks
    // the frame header and the chunk sizes. A table that fails a check sends
    // its frame to the CPU decoder, which decides whether the frame is
    // broken, and the other frames of the batch still plan. Every table here
    // fills the frame, so only these checks can reject it. This fails if a
    // table with a wrong size plans, or if its frame gets another code.
    const std::string frame = makeTwoChunkFrame();
    const JumpTable table   = tableOf(frame);
    ASSERT_GT(table.chunks.at(0).transformHeadersSize, 0u);
    // The fetch rejects these tables.
    std::vector<std::pair<std::string, JumpTable>> fetchRejects;
    const auto withChange =
            [&](std::vector<std::pair<std::string, JumpTable>>& cases,
                const std::string& check,
                auto&& change) {
                JumpTable changed = table;
                change(changed);
                cases.emplace_back(check, std::move(changed));
            };
    withChange(fetchRejects, "a longer formal header", [](JumpTable& t) {
        t.chunks[1].formalHeaderSize += 1;
    });
    withChange(fetchRejects, "a shorter formal header", [](JumpTable& t) {
        t.chunks[1].formalHeaderSize -= 1;
    });
    withChange(fetchRejects, "longer transform headers", [](JumpTable& t) {
        t.chunks[0].transformHeadersSize += 1;
    });
    withChange(fetchRejects, "shorter transform headers", [](JumpTable& t) {
        t.chunks[0].transformHeadersSize -= 1;
    });
    withChange(
            fetchRejects,
            "a formal header that holds the transform headers",
            [](JumpTable& t) {
                t.chunks[0].formalHeaderSize +=
                        t.chunks[0].transformHeadersSize;
                t.chunks[0].transformHeadersSize = 0;
            });
    withChange(
            fetchRejects,
            "chunk sizes that move the second header",
            [](JumpTable& t) {
                t.chunks[0].size += 1;
                t.chunks[1].size -= 1;
            });
    // Planning rejects these tables, whose frame header size differs from the
    // header, before it reads a chunk.
    std::vector<std::pair<std::string, JumpTable>> planningRejects;
    withChange(planningRejects, "a longer frame header", [](JumpTable& t) {
        t.frameHeaderSize += 1;
        t.chunks[0].size -= 1;
    });
    withChange(planningRejects, "a shorter frame header", [](JumpTable& t) {
        t.frameHeaderSize -= 1;
        t.chunks[0].size += 1;
    });
    const std::vector<std::byte> good_d = withTable(frame, table);

    for (const auto& [check, bad] : fetchRejects) {
        const std::vector<std::byte> bad_d        = withTable(frame, bad);
        const poly::span<const std::byte> srcs[]  = { good_d, bad_d, good_d };
        Result<std::vector<FetchedFrame>> fetched = fetch(srcs);
        ASSERT_FALSE(fetched.isError()) << check;
        EXPECT_EQ(fetched.value().at(0).outcome, FetchOutcome::Gathered)
                << check;
        EXPECT_EQ(fetched.value().at(1).outcome, FetchOutcome::Corrupt)
                << check;
        EXPECT_TRUE(fetched.value().at(1).bytes_h.empty()) << check;
        EXPECT_EQ(fetched.value().at(2).outcome, FetchOutcome::Gathered)
                << check;
    }
    for (const auto& [check, bad] : planningRejects) {
        const std::vector<std::byte> bad_d = withTable(frame, bad);
        ParsedFrames parsed;

        const ZL_ErrorCode code =
                ZL_errorCode(prepareDeviceFrame(bad_d, parsed).report());

        // The fetch appended the frame, so planning rejected it.
        EXPECT_EQ(parsed.frames.size(), 1u) << check;
        EXPECT_EQ(code, ZL_ErrorCode_temporaryLibraryLimitation) << check;
    }
    // A frame without its end-of-frame marker fails the removal rule, so the
    // fetch reports it before planning.
    std::string badMarker                    = frame;
    badMarker.back()                         = '\x01';
    const std::vector<std::byte> badMarker_d = withTable(badMarker, table);
    const poly::span<const std::byte> srcs[] = { badMarker_d };
    Result<std::vector<FetchedFrame>> const fetched = fetch(srcs);
    ASSERT_FALSE(fetched.isError());
    EXPECT_EQ(fetched.value().at(0).outcome, FetchOutcome::Corrupt);
}

TEST_F(JumpTableFetchTest, LeavesARealCorruptionToTheCpuDecoder)
{
    // A frame whose own chunk header is broken has the writer's table, which
    // matches the frame, but core rejects the header. The device-only frame
    // goes to the CPU decoder with temporaryLibraryLimitation, and the CPU
    // decoder reports the corruption with core's own code. This fails if the
    // fetch calls such a frame broken.
    const std::string frame = makeTwoChunkFrame();
    const JumpTable table   = tableOf(frame);
    std::string corrupt     = frame;
    corrupt[table.frameHeaderSize + table.chunks.at(0).size] ^= '\xFF';
    const std::vector<std::byte> corrupt_d   = withTable(corrupt, table);
    const poly::span<const std::byte> srcs[] = { corrupt_d };

    Result<std::vector<FetchedFrame>> const fetched = fetch(srcs);

    ASSERT_FALSE(fetched.isError());
    EXPECT_EQ(fetched.value().at(0).outcome, FetchOutcome::Corrupt);
    // The intact frame decodes on the CPU, so only the flipped byte can make
    // the CPU decoder fail.
    EXPECT_NO_THROW(openzl::DCtx{}.decompress(frame));
    std::optional<ZL_ErrorCode> cpu;
    try {
        openzl::DCtx{}.decompress(corrupt);
    } catch (const openzl::Exception& e) {
        cpu = e.code().value_or(ZL_ErrorCode_GENERIC);
    }
    ASSERT_TRUE(cpu.has_value());
    EXPECT_NE(*cpu, ZL_ErrorCode_temporaryLibraryLimitation);
}

TEST_F(JumpTableFetchTest, DecodesADeviceFrameFromItsJumpTable)
{
    // The device checks the checksums of the frame, and reports a mismatch in
    // the status and the failure word, not in the result. This fails if a
    // frame from its table does not decode to its input, or if a check fails.
    const std::string values                  = std::string(70000, 'y');
    const std::string frame                   = makeStoredFrame(values);
    const std::vector<std::byte> device_d     = withTable(frame);
    const poly::span<const std::byte> srcs[]  = { device_d };
    Result<std::vector<FetchedFrame>> fetched = fetch(srcs);
    ASSERT_FALSE(fetched.isError());
    ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(appendFetchedFrame(
            device_d.data(), std::move(fetched.value().at(0)), parsed)));
    std::string decoded(values.size(), '\0');
    const poly::span<std::byte> output{
        reinterpret_cast<std::byte*>(decoded.data()), decoded.size()
    };
    size_t decodedSize = 0;
    uint64_t failure   = 0;
    uint32_t status    = 0;
    DCtxPool pool;
    PerCallDeviceMemoryProvider deviceMemory;

    ZL_Report const result = decompressChunks(
            stream(),
            { &output, 1 },
            { &decodedSize, 1 },
            { .failure_d = &failure, .frameStatuses_d = &status },
            parsed,
            pool,
            deviceMemory);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), 1u);
    EXPECT_EQ(status, 0u);
    EXPECT_EQ(failure, 0u);
    EXPECT_EQ(decodedSize, values.size());
    EXPECT_EQ(decoded, values);
}

} // namespace
} // namespace openzl::gpu
