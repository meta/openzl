// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "contrib/gpu/src/common/jump_table_format.hpp"
#include "contrib/gpu/src/common/result.hpp"
#include "contrib/gpu/src/decompress/gpu_decompress.hpp"
#include "contrib/gpu/src/decompress/gpu_jump_table.h"
#include "contrib/gpu/src/decompress/jump_table.hpp"
#include "contrib/gpu/src/device/backend.hpp"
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
#include "openzl/zl_errors.h"
#include "openzl/zl_errors_types.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

namespace jt = jump_table;

constexpr size_t kEltsPerChunk = 20000;

/// The bytes of @c jump_table::kMagic in a trailer, spelled out for the wire
/// layout test. A new magic changes this line and that constant.
constexpr std::array<uint8_t, 4> kMagicBytes = { 0x5A, 0x4C, 0x54, 0x52 };

std::vector<int32_t> twoChunkValues()
{
    std::vector<int32_t> values(2 * kEltsPerChunk);
    for (size_t i = 0; i < kEltsPerChunk; ++i) {
        values[i]                 = static_cast<int32_t>(i % 8);
        values[kEltsPerChunk + i] = static_cast<int32_t>(i) * 3;
    }
    return values;
}

/// A frame with two chunks: bitpack, then delta to store. @p checksums sets
/// both frame checksums, which add bytes to each chunk.
std::string makeTwoChunkFrame(
        const std::vector<int32_t>& values,
        ZL_TernaryParam checksums = ZL_TernaryParam_enable)
{
    const Input input =
            Input::refNumeric<int32_t>(values.data(), values.size());
    Compressor compressor;
    compressor.setParameter(CParam::ContentChecksum, checksums);
    compressor.setParameter(CParam::CompressedChecksum, checksums);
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

/// A frame with two chunks that store the bytes of @p values as they are, so
/// no chunk has transform headers.
std::string makeStoredTwoChunkFrame(const std::vector<int32_t>& values)
{
    const size_t chunkBytes = kEltsPerChunk * sizeof(int32_t);
    const Input input       = Input::refSerial(values.data(), 2 * chunkBytes);
    Compressor compressor;
    const GraphID store = graphs::Store{}();
    return testkit::makeMultiChunkFrame(
            compressor,
            { testkit::ChunkSpec{ chunkBytes, store },
              testkit::ChunkSpec{ chunkBytes, store } },
            input);
}

poly::span<const std::byte> bytesOf(const std::string& frame)
{
    return { reinterpret_cast<const std::byte*>(frame.data()), frame.size() };
}

poly::span<const std::byte> bytesOf(const std::vector<std::byte>& bytes)
{
    return { bytes.data(), bytes.size() };
}

/// @p frame with @p trailer appended.
std::vector<std::byte> withTrailer(
        const std::string& frame,
        const std::vector<std::byte>& trailer)
{
    std::vector<std::byte> result(bytesOf(frame).begin(), bytesOf(frame).end());
    result.insert(result.end(), trailer.begin(), trailer.end());
    return result;
}

/**
 * A trailer with @p records, and a lead-in and a tail that describe them: the
 * u32 magic and the u64 records size, then the records, then the u64 records
 * size, the version, three reserved bytes, the u32 checksum, and the u32
 * magic.
 */
std::vector<std::byte> trailerOf(
        const std::vector<std::byte>& records,
        uint8_t version                        = jt::kVersion,
        const std::array<uint8_t, 3>& reserved = { 0, 0, 0 })
{
    std::vector<std::byte> trailer(12 + records.size() + 20);
    ZL_writeLE32(trailer.data(), jt::kMagic);
    ZL_writeLE64(trailer.data() + 4, records.size());
    std::copy(records.begin(), records.end(), trailer.begin() + 12);
    std::byte* const tail = trailer.data() + 12 + records.size();
    ZL_writeLE64(tail, records.size());
    tail[8] = static_cast<std::byte>(version);
    for (size_t i = 0; i < reserved.size(); ++i) {
        tail[9 + i] = static_cast<std::byte>(reserved[i]);
    }
    ZL_writeLE32(
            tail + 12,
            static_cast<uint32_t>(XXH3_64bits(records.data(), records.size())));
    ZL_writeLE32(tail + 16, jt::kMagic);
    return trailer;
}

/// The trailer that the writer encodes for @p table.
std::vector<std::byte> encoded(const JumpTable& table)
{
    Result<std::vector<std::byte>> trailer = encodeJumpTable(table);
    if (trailer.isError()) {
        throw std::runtime_error("The writer cannot encode the table");
    }
    return std::move(trailer).value();
}

/// The records of @p trailer, without its lead-in and its tail.
std::vector<std::byte> recordsOf(const std::vector<std::byte>& trailer)
{
    return { trailer.begin() + jt::kLeadInSize, trailer.end() - jt::kTailSize };
}

/// A record with @p tag and @p payload, with a header of a u64 tag and a u64
/// payload size written here.
std::vector<std::byte> recordOf(
        uint64_t tag,
        const std::vector<std::byte>& payload)
{
    std::vector<std::byte> record(16);
    ZL_writeLE64(record.data(), tag);
    ZL_writeLE64(record.data() + 8, payload.size());
    record.insert(record.end(), payload.begin(), payload.end());
    return record;
}

/// A record of an unknown tag, @p tag, with a 3-byte payload.
std::vector<std::byte> unknownRecord(uint64_t tag = 99)
{
    return recordOf(tag, { std::byte{ 1 }, std::byte{ 2 }, std::byte{ 3 } });
}

/// The chunk directory record of @p table.
std::vector<std::byte> directoryOf(const JumpTable& table)
{
    return recordOf(
            static_cast<uint64_t>(jt::Tag::ChunkDirectory),
            encodeChunkDirectory(table));
}

/// The entries of the chunk directory of @p table, for a test to change.
std::vector<ChunkDirectoryEntry> entriesOf(const JumpTable& table)
{
    std::vector<ChunkDirectoryEntry> entries;
    uint64_t offset = table.frameHeaderSize;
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

/// A chunk directory payload with @p entries and their count, and
/// @p chunksEndOffset after them.
std::vector<std::byte> payloadOf(
        const std::vector<ChunkDirectoryEntry>& entries,
        uint64_t chunksEndOffset)
{
    return encodeChunkDirectoryEntries(
            entries.size(), entries, chunksEndOffset);
}

/// A trailer whose only record is a chunk directory with @p payload.
std::vector<std::byte> directoryTrailerOf(const std::vector<std::byte>& payload)
{
    return trailerOf(
            recordOf(static_cast<uint64_t>(jt::Tag::ChunkDirectory), payload));
}

/// @p first followed by @p second.
std::vector<std::byte> concat(
        const std::vector<std::byte>& first,
        const std::vector<std::byte>& second)
{
    std::vector<std::byte> result = first;
    result.insert(result.end(), second.begin(), second.end());
    return result;
}

/// The writer's table of @p frame. The helpers throw on a failure, so a test
/// fails before it uses an empty table.
JumpTable tableOf(const std::string& frame)
{
    Result<JumpTable> table = buildJumpTable(bytesOf(frame));
    if (table.isError()) {
        throw std::runtime_error(
                ZL_ErrorCode_toString(ZL_errorCode(table.report())));
    }
    return std::move(table).value();
}

ZL_ErrorCode readError(const std::vector<std::byte>& src)
{
    return ZL_errorCode(readJumpTable(bytesOf(src)).report());
}

/// A frame older than @c jump_table::kJumpTableMinFormatVersion that stores
/// @p input.
std::string makeOldFrame(const std::string& input)
{
    Compressor compressor;
    compressor.selectStartingGraph(graphs::Store{}());
    CCtx cctx;
    cctx.refCompressor(compressor);
    cctx.setParameter(
            CParam::FormatVersion,
            static_cast<int>(jt::kJumpTableMinFormatVersion) - 1);
    cctx.setParameter(CParam::ContentChecksum, ZL_TernaryParam_disable);
    cctx.setParameter(CParam::CompressedChecksum, ZL_TernaryParam_disable);
    return cctx.compressSerial(input);
}

/// The table that a walk of @p frame and host planning give, as a reference
/// that does not use the writer.
JumpTable walkedTableOf(const std::string& frame)
{
    const std::unique_ptr<Device> device = testkit::makeHostMemoryDevice();
    if (device == nullptr) {
        throw std::bad_alloc();
    }
    ParsedFrames walked;
    if (ZL_isError(
                testkit::appendHostFrame(
                        device->unboundStream(), bytesOf(frame), walked))) {
        throw std::runtime_error("The walk rejects the frame");
    }
    DCtxPool pool;
    Result<std::vector<PreparedGPUChunk>> const prepared =
            prepareChunksForPlanning(walked, pool);
    if (prepared.isError()) {
        throw std::runtime_error("Planning rejects the frame");
    }
    JumpTable table;
    table.frameSize       = frame.size();
    table.frameHeaderSize = walked.frames.at(0).frameHeaderSize;
    for (const PreparedGPUChunk& chunk : prepared.value()) {
        table.chunks.push_back(
                { .size                 = chunk.chunk.chunkSize,
                  .formalHeaderSize     = chunk.chunk.chunkHeaderSize,
                  .transformHeadersSize = chunk.transformHeaders_h.size() });
    }
    return table;
}

TEST(JumpTableTest, ListsTheChunksThatTheFrameWalkFinds)
{
    // The table replaces the walk, so its chunks, formal headers, and
    // transform headers must match what the walk and host planning find, for
    // chunks with and without transform headers. The chunk checksums, when
    // the frame has them, are part of each chunk. This fails if the writer
    // misplaces a chunk or splits its headers wrongly.
    for (const ZL_TernaryParam checksums :
         { ZL_TernaryParam_enable, ZL_TernaryParam_disable }) {
        const std::string frame =
                makeTwoChunkFrame(twoChunkValues(), checksums);

        const JumpTable table = tableOf(frame);

        EXPECT_EQ(table, walkedTableOf(frame)) << "checksums " << checksums;
        ASSERT_EQ(table.chunks.size(), 2u);
        EXPECT_GT(table.chunks[0].transformHeadersSize, 0u);
    }
    const std::string stored    = makeStoredTwoChunkFrame(twoChunkValues());
    const JumpTable storedTable = tableOf(stored);
    EXPECT_EQ(storedTable, walkedTableOf(stored));
    for (const JumpTable::Chunk& chunk : storedTable.chunks) {
        EXPECT_EQ(chunk.transformHeadersSize, 0u);
    }
    const JumpTable checked = tableOf(makeTwoChunkFrame(twoChunkValues()));
    const JumpTable plain   = tableOf(
            makeTwoChunkFrame(twoChunkValues(), ZL_TernaryParam_disable));
    for (size_t i = 0; i < checked.chunks.size(); ++i) {
        EXPECT_GT(checked.chunks[i].size, plain.chunks.at(i).size);
    }
}

TEST(JumpTableTest, RoundTripsThroughOneTrailer)
{
    // A reader gets back what the writer encoded, and the removal rule finds
    // the frame before the one tail. This fails if the encoder and the
    // readers disagree on a field.
    const std::string frame = makeTwoChunkFrame(twoChunkValues());
    const JumpTable table   = tableOf(frame);

    const std::vector<std::byte> src = withTrailer(frame, encoded(table));
    Result<std::optional<JumpTable>> const read = readJumpTable(bytesOf(src));

    ASSERT_FALSE(read.isError());
    ASSERT_TRUE(read.value().has_value());
    EXPECT_EQ(*read.value(), table);
    EXPECT_EQ(frameSizeWithoutJumpTable(bytesOf(src)), frame.size());
}

TEST(JumpTableTest, WritesTheWireLayout)
{
    // Other writers and readers depend on these exact bytes. This fails if a
    // field moves, changes width or byte order, or a reserved byte is not 0.
    JumpTable table;
    table.frameSize       = 36;
    table.frameHeaderSize = 5;
    table.chunks          = {
        { .size = 10, .formalHeaderSize = 3, .transformHeadersSize = 2 },
        { .size = 20, .formalHeaderSize = 4, .transformHeadersSize = 0 }
    };
    // The record header: tag 0 and a payload of 64 bytes. The payload: the
    // chunk count, then each chunk's offset, transform headers offset, and
    // headers size, then the chunks' end offset, the end-of-frame marker at
    // byte 35. All fields are u64.
    const std::vector<uint8_t> records = {
        0,    0, 0, 0, 0, 0, 0, 0, // tag
        0x40, 0, 0, 0, 0, 0, 0, 0, // payload size
        0x02, 0, 0, 0, 0, 0, 0, 0, // chunk count
        0x05, 0, 0, 0, 0, 0, 0, 0, // chunk 0 offset
        0x08, 0, 0, 0, 0, 0, 0, 0, // chunk 0 transform headers offset
        0x05, 0, 0, 0, 0, 0, 0, 0, // chunk 0 headers size
        0x0F, 0, 0, 0, 0, 0, 0, 0, // chunk 1 offset
        0x13, 0, 0, 0, 0, 0, 0, 0, // chunk 1 transform headers offset
        0x04, 0, 0, 0, 0, 0, 0, 0, // chunk 1 headers size
        0x23, 0, 0, 0, 0, 0, 0, 0, // chunks' end offset
    };
    const uint32_t checksum =
            static_cast<uint32_t>(XXH3_64bits(records.data(), records.size()));
    // The lead-in: the magic and the u64 records size, 80.
    std::vector<uint8_t> expected(kMagicBytes.begin(), kMagicBytes.end());
    for (const uint8_t byte : { 0x50, 0, 0, 0, 0, 0, 0, 0 }) {
        expected.push_back(byte);
    }
    expected.insert(expected.end(), records.begin(), records.end());
    // The tail: the u64 records size, version 1, three reserved bytes, the
    // checksum, and the magic.
    for (const uint8_t byte : { 0x50, 0, 0, 0, 0, 0, 0, 0, 0x01, 0, 0, 0 }) {
        expected.push_back(byte);
    }
    for (const uint8_t byte : { static_cast<uint8_t>(checksum),
                                static_cast<uint8_t>(checksum >> 8),
                                static_cast<uint8_t>(checksum >> 16),
                                static_cast<uint8_t>(checksum >> 24) }) {
        expected.push_back(byte);
    }
    expected.insert(expected.end(), kMagicBytes.begin(), kMagicBytes.end());

    const std::vector<std::byte> trailer = encoded(table);

    EXPECT_EQ(trailer.size(), 64 + 24 * table.chunks.size());
    EXPECT_EQ(
            std::vector<uint8_t>(
                    reinterpret_cast<const uint8_t*>(trailer.data()),
                    reinterpret_cast<const uint8_t*>(trailer.data())
                            + trailer.size()),
            expected);
}

TEST(JumpTableTest, RejectsChunkOffsetsThatDoNotFitInASizeT)
{
    // The writer computes each chunk's offset from the sizes before it. This
    // fails if an offset wraps and the writer encodes a directory that no
    // reader accepts.
    JumpTable table;
    table.frameSize       = 100;
    table.frameHeaderSize = 9;
    table.chunks          = {
        { .size = SIZE_MAX, .formalHeaderSize = 2, .transformHeadersSize = 0 },
        { .size = 2, .formalHeaderSize = 2, .transformHeadersSize = 0 }
    };

    Result<std::vector<std::byte>> const trailer = encodeJumpTable(table);

    ASSERT_TRUE(trailer.isError());
    EXPECT_EQ(ZL_errorCode(trailer.report()), ZL_ErrorCode_parameter_invalid);
}

TEST(JumpTableTest, RejectsATableThatNoReaderAccepts)
{
    // The writer checks each value that it encodes, so it writes no value
    // that wraps and no directory that every reader rejects. This fails if
    // the writer encodes any of these tables.
    const JumpTable good = tableOf(makeTwoChunkFrame(twoChunkValues()));
    ASSERT_FALSE(encodeJumpTable(good).isError());
    std::vector<std::pair<std::string, JumpTable>> tables;
    const auto withChange = [&](const std::string& check, auto&& change) {
        JumpTable table = good;
        change(table);
        tables.emplace_back(check, std::move(table));
    };
    // The frame size still matches the sizes, so only the chunk count fails.
    withChange("no chunks", [](JumpTable& t) {
        t.chunks.clear();
        t.frameSize = t.frameHeaderSize + 1;
    });
    withChange("chunks that end before the marker", [](JumpTable& t) {
        t.chunks.back().size -= 1;
    });
    withChange("chunks that end after the marker", [](JumpTable& t) {
        t.chunks.back().size += 1;
    });
    withChange(
            "a formal header shorter than the fewest bytes", [](JumpTable& t) {
                t.chunks[0].formalHeaderSize = jt::kMinChunkHeaderSize - 1;
            });
    withChange("headers larger than their chunk", [](JumpTable& t) {
        t.chunks[0].transformHeadersSize =
                t.chunks[0].size - t.chunks[0].formalHeaderSize + 1;
    });
    withChange("a headers size that wraps", [](JumpTable& t) {
        t.chunks[0].transformHeadersSize = SIZE_MAX;
    });
    withChange("a frame size of 0", [](JumpTable& t) { t.frameSize = 0; });
    // The first chunk takes the frame header's bytes, so the sizes still end
    // at the marker.
    withChange("a frame header size of 0", [](JumpTable& t) {
        t.chunks[0].size += t.frameHeaderSize;
        t.frameHeaderSize = 0;
    });

    for (const auto& [check, table] : tables) {
        EXPECT_EQ(
                ZL_errorCode(encodeJumpTable(table).report()),
                ZL_ErrorCode_parameter_invalid)
                << check;
    }
}

TEST(JumpTableTest, AFrameWithoutATrailerHasNoTable)
{
    // A frame without a trailer, or a source too small for a tail, keeps all
    // its bytes. This fails if a reader finds a table or removes bytes there.
    const std::string frame = makeTwoChunkFrame(twoChunkValues());
    const std::vector<std::byte> tiny(jt::kTailSize - 1, std::byte{ 0x5A });

    Result<std::optional<JumpTable>> const read = readJumpTable(bytesOf(frame));
    ASSERT_FALSE(read.isError());
    EXPECT_FALSE(read.value().has_value());
    EXPECT_EQ(frameSizeWithoutJumpTable(bytesOf(frame)), frame.size());
    Result<std::optional<JumpTable>> const readTiny =
            readJumpTable(bytesOf(tiny));
    ASSERT_FALSE(readTiny.isError());
    EXPECT_FALSE(readTiny.value().has_value());
    EXPECT_EQ(frameSizeWithoutJumpTable(bytesOf(tiny)), tiny.size());
}

TEST(JumpTableTest, ASourceTooShortForATrailerIsNotRemovable)
{
    // A source with the magic of a frame that can have a trailer, a 0 byte,
    // and the trailer magic is shorter than a lead-in and a tail. This fails
    // if the removal rule subtracts past the start of the source, or calls
    // the source broken.
    const std::string frame = makeTwoChunkFrame(twoChunkValues());
    std::vector<std::byte> src(
            bytesOf(frame).begin(), bytesOf(frame).begin() + 4);
    src.push_back(std::byte{ 0 });
    src.resize(src.size() + 4);
    ZL_writeLE32(src.data() + 5, jt::kMagic);

    EXPECT_EQ(
            jt::findJumpTable(
                    reinterpret_cast<const uint8_t*>(src.data()), src.size())
                    .status,
            jt::TrailerStatus::NotRemovable);
    EXPECT_EQ(readError(src), ZL_ErrorCode_temporaryLibraryLimitation);
    EXPECT_EQ(frameSizeWithoutJumpTable(bytesOf(src)), src.size());
}

TEST(JumpTableTest, RejectsAnUnsupportedVersionButRemovesTheTrailer)
{
    // A reader cannot know what a later version means, and version 0 is
    // invalid. The removal rule ignores the version, so a CPU decoder still
    // finds the frame. This fails if a reader uses such records or treats the
    // trailer as absent, or if the removal rule keeps it.
    const std::string frame              = makeTwoChunkFrame(twoChunkValues());
    const std::vector<std::byte> records = recordsOf(encoded(tableOf(frame)));

    for (const uint8_t version : { uint8_t{ 0 }, uint8_t{ 2 } }) {
        const std::vector<std::byte> src =
                withTrailer(frame, trailerOf(records, version));
        EXPECT_EQ(readError(src), ZL_ErrorCode_formatVersion_unsupported)
                << "version " << unsigned{ version };
        EXPECT_EQ(frameSizeWithoutJumpTable(bytesOf(src)), frame.size());
    }
}

TEST(JumpTableTest, RejectsANonzeroReservedByteButRemovesTheTrailer)
{
    // A later format can give the reserved bytes a meaning that this reader
    // does not know. The removal rule ignores them. This fails if a reader
    // skips any of the three bytes, or if the removal rule checks them.
    const std::string frame              = makeTwoChunkFrame(twoChunkValues());
    const std::vector<std::byte> records = recordsOf(encoded(tableOf(frame)));

    for (size_t i = 0; i < jt::kReservedSize; ++i) {
        std::array<uint8_t, 3> reserved = { 0, 0, 0 };
        reserved[i]                     = 1;
        const std::vector<std::byte> src =
                withTrailer(frame, trailerOf(records, jt::kVersion, reserved));
        EXPECT_EQ(readError(src), ZL_ErrorCode_formatVersion_unsupported)
                << "reserved byte " << i;
        EXPECT_EQ(frameSizeWithoutJumpTable(bytesOf(src)), frame.size());
    }
}

TEST(JumpTableTest, RejectsABadChecksum)
{
    // The checksum is the u32 at byte 12 of the tail. The records stay well
    // formed, so only the checksum check can reject them, and the CPU decoder
    // decides.
    const std::string frame        = makeTwoChunkFrame(twoChunkValues());
    std::vector<std::byte> trailer = encoded(tableOf(frame));
    trailer[trailer.size() - jt::kTailSize + 12] ^= std::byte{ 1 };

    EXPECT_EQ(
            readError(withTrailer(frame, trailer)),
            ZL_ErrorCode_temporaryLibraryLimitation);
}

TEST(JumpTableTest, RejectsMalformedRecordFraming)
{
    // Tags strictly increase, and every record header and payload fits in the
    // records. A reader checks the framing of unknown records too. This fails
    // if a reader accepts any of these trailers, or calls the frame broken.
    const std::string frame = makeTwoChunkFrame(twoChunkValues());
    const std::vector<std::byte> directory = directoryOf(tableOf(frame));
    std::vector<std::byte> pastTheEnd      = unknownRecord();
    pastTheEnd.pop_back();
    const std::vector<std::vector<std::byte>> cases = {
        // A second chunk directory.
        concat(directory, directory),
        // A second record of an unknown tag.
        concat(concat(directory, unknownRecord()), unknownRecord()),
        // Tag 2 before tag 0, a tag below the tag before it.
        concat(recordOf(2, { std::byte{ 0 } }), directory),
        // The largest tag, and then any tag, which cannot be greater.
        concat(concat(directory, unknownRecord(UINT64_MAX)), unknownRecord()),
        // A record header that runs past the records.
        concat(directory, { std::byte{ 99 }, std::byte{ 0 }, std::byte{ 0 } }),
        // A payload that runs past the records.
        concat(directory, pastTheEnd),
    };

    for (size_t i = 0; i < cases.size(); ++i) {
        EXPECT_EQ(
                readError(withTrailer(frame, trailerOf(cases[i]))),
                ZL_ErrorCode_temporaryLibraryLimitation)
                << "case " << i;
    }
}

TEST(JumpTableTest, ATrailerWithOnlyUnknownRecordsHasNoTable)
{
    // A later writer can emit a trailer without a chunk directory. The frame
    // then has no table, as a frame without a trailer, and the removal rule
    // still finds the frame. This fails if a reader calls such a trailer
    // malformed.
    const std::string frame = makeTwoChunkFrame(twoChunkValues());
    const std::vector<std::byte> src =
            withTrailer(frame, trailerOf(unknownRecord()));

    Result<std::optional<JumpTable>> const read = readJumpTable(bytesOf(src));

    ASSERT_FALSE(read.isError())
            << ZL_ErrorCode_toString(ZL_errorCode(read.report()));
    EXPECT_FALSE(read.value().has_value());
    EXPECT_EQ(frameSizeWithoutJumpTable(bytesOf(src)), frame.size());
}

TEST(JumpTableTest, SkipsAWellFramedUnknownRecordAfterTheDirectory)
{
    // Readers skip unknown tags by their payload size, so a writer can add
    // records later. This fails if a reader rejects the trailer or reads the
    // unknown payload.
    const std::string frame = makeTwoChunkFrame(twoChunkValues());
    const JumpTable table   = tableOf(frame);
    const std::vector<std::byte> records =
            concat(directoryOf(table), unknownRecord());

    Result<std::optional<JumpTable>> const read =
            readJumpTable(bytesOf(withTrailer(frame, trailerOf(records))));

    ASSERT_FALSE(read.isError());
    ASSERT_TRUE(read.value().has_value());
    EXPECT_EQ(*read.value(), table);
}

TEST(JumpTableTest, RejectsAMalformedChunkDirectory)
{
    // Each case breaks one check of the chunk directory. This fails if a
    // reader accepts such a directory, or calls the frame broken.
    const std::string frame = makeTwoChunkFrame(twoChunkValues());
    const JumpTable table   = tableOf(frame);
    const std::vector<ChunkDirectoryEntry> good = entriesOf(table);
    ASSERT_EQ(good.size(), 2u);
    ASSERT_GT(
            good[0].headersSize,
            good[0].transformHeadersOffset - good[0].offset);
    const uint64_t marker = frame.size() - 1;
    std::vector<std::pair<std::string, std::vector<std::byte>>> payloads;
    const std::vector<std::byte> goodPayload = payloadOf(good, marker);
    payloads.emplace_back(
            "a payload with only the chunk count",
            std::vector<std::byte>(
                    goodPayload.begin(), goodPayload.begin() + 8));
    payloads.emplace_back(
            "a payload without the chunks' end offset",
            std::vector<std::byte>(goodPayload.begin(), goodPayload.end() - 8));
    std::vector<std::byte> partialEntry = goodPayload;
    // Half of the second entry, so the chunks' end offset stays whole.
    partialEntry.erase(
            partialEntry.begin() + 8 + 24, partialEntry.begin() + 8 + 36);
    payloads.emplace_back("a payload with a partial entry", partialEntry);
    payloads.emplace_back(
            "a payload with a byte after the chunks' end offset",
            concat(goodPayload, { std::byte{ 0 } }));
    payloads.emplace_back(
            "a chunk count above the number of entries",
            encodeChunkDirectoryEntries(3, good, marker));
    payloads.emplace_back(
            "a chunk count below the number of entries",
            encodeChunkDirectoryEntries(1, good, marker));
    payloads.emplace_back(
            "a chunk count of 0", encodeChunkDirectoryEntries(0, {}, marker));
    const auto withEntries = [&](const std::string& check, auto&& change) {
        std::vector<ChunkDirectoryEntry> entries = good;
        change(entries);
        payloads.emplace_back(check, payloadOf(entries, marker));
    };
    withEntries("a first offset of 0", [](auto& e) {
        e[0].transformHeadersOffset -= e[0].offset;
        e[0].offset = 0;
    });
    // These cases move the transform headers offset with the chunk offset, so
    // the formal header keeps its size.
    withEntries("offsets that decrease", [](auto& e) {
        e[1].transformHeadersOffset -= e[1].offset - (e[0].offset - 1);
        e[1].offset = e[0].offset - 1;
    });
    withEntries("a chunk that starts at the end-of-frame marker", [&](auto& e) {
        e[1].transformHeadersOffset += marker - e[1].offset;
        e[1].offset = marker;
    });
    withEntries("transform headers that start at the chunk", [](auto& e) {
        e[0].transformHeadersOffset = e[0].offset;
    });
    withEntries("transform headers that start before the chunk", [](auto& e) {
        e[0].transformHeadersOffset = e[0].offset - 1;
    });
    withEntries("a formal header shorter than the fewest bytes", [](auto& e) {
        e[0].transformHeadersOffset = e[0].offset + jt::kMinChunkHeaderSize - 1;
    });
    withEntries(
            "transform headers that start after the headers end", [](auto& e) {
                e[0].transformHeadersOffset =
                        e[0].offset + e[0].headersSize + 1;
            });
    withEntries("headers that overlap the next chunk", [](auto& e) {
        e[0].headersSize = e[1].offset - e[0].offset + 1;
    });
    withEntries("headers of the last chunk past the marker", [&](auto& e) {
        e[1].headersSize = marker - e[1].offset + 1;
    });
    withEntries("a headers size whose sum with the offset wraps", [](auto& e) {
        e[1].headersSize = std::numeric_limits<uint64_t>::max();
    });
    withEntries("a transform headers offset at the largest value", [](auto& e) {
        e[1].transformHeadersOffset = std::numeric_limits<uint64_t>::max();
    });
    withEntries("a first offset at the end-of-frame marker", [&](auto& e) {
        e[0].transformHeadersOffset += marker - e[0].offset;
        e[0].offset = marker;
    });
    payloads.emplace_back(
            "a chunks' end offset at the last chunk's offset",
            payloadOf(good, good[1].offset));
    payloads.emplace_back(
            "a chunks' end offset before the marker",
            payloadOf(good, marker - 1));
    payloads.emplace_back(
            "a chunks' end offset past the marker",
            payloadOf(good, marker + 1));

    for (const auto& [check, payload] : payloads) {
        EXPECT_EQ(
                readError(withTrailer(frame, directoryTrailerOf(payload))),
                ZL_ErrorCode_temporaryLibraryLimitation)
                << check;
    }
    // The same trailer with the writer's payload passes every check.
    EXPECT_EQ(
            readError(withTrailer(frame, directoryTrailerOf(goodPayload))),
            ZL_ErrorCode_no_error);
}

TEST(JumpTableTest, ChecksTheFirstOffsetAndEachChunkOnItsOwn)
{
    // A reader can open a directory and read one chunk without reading the
    // others, so open() and chunk() each make their own checks. This fails
    // if open() accepts a first offset, the frame header size, at the
    // end-of-frame marker, or if chunk() accepts a later chunk at offset 0
    // when a reader reads it alone.
    const std::string frame = makeTwoChunkFrame(twoChunkValues());
    const std::vector<ChunkDirectoryEntry> good  = entriesOf(tableOf(frame));
    const uint64_t marker                        = frame.size() - 1;
    std::vector<ChunkDirectoryEntry> oneAtMarker = { good[0] };
    oneAtMarker[0].transformHeadersOffset += marker - oneAtMarker[0].offset;
    oneAtMarker[0].offset                 = marker;
    const std::vector<std::byte> atMarker = payloadOf(oneAtMarker, marker);
    std::vector<ChunkDirectoryEntry> laterAtZero = good;
    laterAtZero[1].transformHeadersOffset -= laterAtZero[1].offset;
    laterAtZero[1].offset               = 0;
    const std::vector<std::byte> atZero = payloadOf(laterAtZero, marker);
    jt::ChunkDirectory directory;
    jt::DirectoryChunk chunk{};

    EXPECT_FALSE(directory.open(
            reinterpret_cast<const uint8_t*>(atMarker.data()),
            atMarker.size(),
            frame.size()));
    ASSERT_TRUE(directory.open(
            reinterpret_cast<const uint8_t*>(atZero.data()),
            atZero.size(),
            frame.size()));
    EXPECT_FALSE(directory.chunk(1, chunk));
}

TEST(JumpTableTest, RejectsSizesAndOffsetsAboveU32)
{
    // Every field is a u64, so a trailer can declare a value above 2^32. Each
    // case forges one such field in an encoded trailer, so no case allocates
    // for the value. The reader must reject each case as an unusable trailer,
    // without reading past the source. This fails if the reader truncates a
    // field to 32 bits, or sizes a read by an unchecked value.
    const std::string frame           = makeTwoChunkFrame(twoChunkValues());
    const JumpTable table             = tableOf(frame);
    const std::vector<std::byte> good = withTrailer(frame, encoded(table));
    const uint64_t above              = uint64_t{ 1 } << 32;
    const size_t leadIn               = frame.size();
    const size_t tail                 = good.size() - 20;
    const size_t record               = leadIn + 12;
    const size_t payload              = record + 16;
    std::vector<std::pair<std::string, std::vector<std::byte>>> cases;
    const auto forge = [&](const std::string& check,
                           std::initializer_list<size_t> offsets) {
        std::vector<std::byte> src = good;
        for (const size_t offset : offsets) {
            ZL_writeLE64(
                    src.data() + offset,
                    ZL_readLE64(src.data() + offset) + above);
        }
        cases.emplace_back(check, std::move(src));
    };
    forge("the records size in the lead-in and the tail", { leadIn + 4, tail });
    forge("the records size in the lead-in", { leadIn + 4 });
    forge("the records size in the tail", { tail });
    forge("the payload size of the directory", { record + 8 });
    forge("the chunk count", { payload });
    forge("the offset of the last chunk", { payload + 8 + 24 });
    forge("the transform headers offset of a chunk", { payload + 8 + 8 });
    forge("the headers size of a chunk", { payload + 8 + 16 });
    forge("the chunks' end offset", { payload + 8 + 2 * 24 });

    for (auto& [check, src] : cases) {
        // A forged payload changes the checksum, so the host check of the
        // directory runs on a trailer with the matching checksum.
        const std::vector<std::byte> records(
                src.begin() + static_cast<ptrdiff_t>(record),
                src.begin() + static_cast<ptrdiff_t>(tail));
        if (check.find("records size") == std::string::npos) {
            ZL_writeLE32(
                    src.data() + tail + 12,
                    static_cast<uint32_t>(
                            XXH3_64bits(records.data(), records.size())));
        }
        EXPECT_EQ(readError(src), ZL_ErrorCode_temporaryLibraryLimitation)
                << check;
    }
}

TEST(JumpTableTest, GivesTheExtentOfAnyChunkFromItsEntryAndTheNextU64)
{
    // The u64 after each entry is the end of its chunk: the next entry's
    // offset, or the chunks' end offset after the last entry. So a reader
    // finds any chunk, the last one included, from its entry and the u64
    // after it, without a walk of the entries before it.
    // This fails if the chunks' end offset is not the end of the last chunk,
    // or if a chunk's extent depends on another entry.
    const std::string frame              = makeTwoChunkFrame(twoChunkValues());
    const JumpTable walked               = walkedTableOf(frame);
    const std::vector<std::byte> payload = encodeChunkDirectory(tableOf(frame));
    const auto* const bytes = reinterpret_cast<const uint8_t*>(payload.data());
    jt::ChunkDirectory directory;
    ASSERT_TRUE(directory.open(bytes, payload.size(), frame.size()));
    ASSERT_EQ(directory.numChunks(), 2u);

    size_t offset = walked.frameHeaderSize;
    std::vector<size_t> starts;
    for (const JumpTable::Chunk& chunk : walked.chunks) {
        starts.push_back(offset);
        offset += chunk.size;
    }
    // The last chunk first, then the first one.
    for (const uint64_t i : { uint64_t{ 1 }, uint64_t{ 0 } }) {
        const uint8_t* const entry = bytes + 8 + 24 * i;
        jt::DirectoryChunk chunk{};
        ASSERT_TRUE(directory.chunk(i, chunk));
        EXPECT_EQ(jt::readLE64(entry), starts[i]) << "chunk " << i;
        EXPECT_EQ(jt::readLE64(entry + 24), starts[i] + walked.chunks[i].size)
                << "chunk " << i;
        EXPECT_EQ(chunk.offset, starts[i]) << "chunk " << i;
        EXPECT_EQ(chunk.size, walked.chunks[i].size) << "chunk " << i;
        EXPECT_EQ(chunk.formalHeaderSize, walked.chunks[i].formalHeaderSize)
                << "chunk " << i;
        EXPECT_EQ(
                chunk.transformHeadersSize,
                walked.chunks[i].transformHeadersSize)
                << "chunk " << i;
    }
    EXPECT_EQ(starts[1] + walked.chunks[1].size, frame.size() - 1);
}

TEST(JumpTableTest, BoundsTheChunkCountByTheFrameSize)
{
    // The frame header and the end-of-frame marker take one byte each, and
    // each chunk at least the fewest bytes of a chunk header. So the
    // directory rejects a count that the frame cannot hold before a reader
    // walks or reserves the chunks. Two chunks of 2 bytes after 1 byte of
    // frame header need a frame of 6 bytes; the directory does not decode the
    // header. This fails if the count check is
    // missing or loose.
    ASSERT_EQ(jt::kMinChunkHeaderSize, 2u);
    const std::vector<ChunkDirectoryEntry> entries = { { 1, 3, 2 },
                                                       { 3, 5, 2 } };
    // Each payload ends at the marker of its frame, so only the count bound
    // can reject it. The directory points into its payload.
    const std::vector<std::byte> tooSmall = payloadOf(entries, 4);
    const std::vector<std::byte> fits     = payloadOf(entries, 5);
    jt::ChunkDirectory directory;
    jt::DirectoryChunk chunk{};

    EXPECT_FALSE(directory.open(
            reinterpret_cast<const uint8_t*>(tooSmall.data()),
            tooSmall.size(),
            5));
    ASSERT_TRUE(directory.open(
            reinterpret_cast<const uint8_t*>(fits.data()), fits.size(), 6));
    EXPECT_TRUE(directory.chunk(0, chunk));
    EXPECT_TRUE(directory.chunk(1, chunk));
}

TEST(JumpTableTest, ATrailerThatFailsTheRemovalRuleIsNotRemovable)
{
    // A source that ends with the magic has a trailer only if the records
    // size fits, the lead-in at the offset that it gives holds the magic and
    // the same size, and the byte before the lead-in is the 0 of an
    // end-of-frame marker. Otherwise no reader can find the frame's end, so
    // a reader leaves the frame to the CPU decoder. This fails if a
    // reader removes bytes or uses records by a trailer that fails any of
    // these checks, or calls the frame broken.
    const std::string frame              = makeTwoChunkFrame(twoChunkValues());
    const std::vector<std::byte> trailer = encoded(tableOf(frame));
    const std::vector<std::byte> good    = withTrailer(frame, trailer);
    const size_t tail                    = good.size() - jt::kTailSize;
    const size_t leadIn                  = frame.size();
    std::vector<std::vector<std::byte>> cases(5, good);
    // The tail's records size leaves no room for the lead-in and the frame.
    ZL_writeLE64(
            cases[0].data() + tail,
            good.size() - jt::kLeadInSize - jt::kTailSize);
    // The tail's records size points the lead-in into the frame.
    ZL_writeLE64(cases[1].data() + tail, trailer.size() - jt::kTailSize);
    // The lead-in's magic does not match.
    cases[2][leadIn] ^= std::byte{ 1 };
    // The lead-in's records size differs from the tail's.
    cases[3][leadIn + 4] ^= std::byte{ 1 };
    // The byte before the lead-in, the end-of-frame marker, is not 0.
    cases[4][leadIn - 1] = std::byte{ 1 };

    for (size_t i = 0; i < cases.size(); ++i) {
        EXPECT_EQ(
                jt::findJumpTable(
                        reinterpret_cast<const uint8_t*>(cases[i].data()),
                        cases[i].size())
                        .status,
                jt::TrailerStatus::NotRemovable)
                << "case " << i;
        EXPECT_EQ(readError(cases[i]), ZL_ErrorCode_temporaryLibraryLimitation)
                << "case " << i;
        EXPECT_EQ(frameSizeWithoutJumpTable(bytesOf(cases[i])), cases[i].size())
                << "case " << i;
    }
}

TEST(JumpTableTest, ASourceWithoutTheTailMagicHasNoTrailer)
{
    // A reader looks for a trailer only in a source that ends with the magic.
    // A damaged tail magic or a truncated trailer then gives no table, as a
    // frame without a trailer. This fails if a reader finds a table there or
    // removes bytes.
    const std::string frame              = makeTwoChunkFrame(twoChunkValues());
    const std::vector<std::byte> trailer = encoded(tableOf(frame));
    std::vector<std::byte> badMagic      = withTrailer(frame, trailer);
    badMagic.back() ^= std::byte{ 1 };
    std::vector<std::byte> truncated = withTrailer(frame, trailer);
    truncated.pop_back();

    for (const std::vector<std::byte>& src : { badMagic, truncated }) {
        Result<std::optional<JumpTable>> const read =
                readJumpTable(bytesOf(src));
        ASSERT_FALSE(read.isError());
        EXPECT_FALSE(read.value().has_value());
        EXPECT_EQ(frameSizeWithoutJumpTable(bytesOf(src)), src.size());
    }
}

TEST(JumpTableTest, AFrameOlderThanTheFormatGateHasNoTrailer)
{
    // An older frame can end with stored input that looks like a trailer
    // after a 0 byte, lead-in included. Removing it would cut a frame that
    // core decodes, and the writer must not give such a frame a trailer. This
    // fails if a reader, the removal rule, or the writer skips the format
    // gate, or if the gate reads core's magic numbers differently from core.
    const std::string frame              = makeTwoChunkFrame(twoChunkValues());
    const std::vector<std::byte> trailer = encoded(tableOf(frame));
    std::string input(1000, 'i');
    input.push_back('\0');
    input.append(reinterpret_cast<const char*>(trailer.data()), trailer.size());
    const std::string old = makeOldFrame(input);
    ASSERT_EQ(old.substr(old.size() - trailer.size() - 1), input.substr(1000));

    Result<std::optional<JumpTable>> const read = readJumpTable(bytesOf(old));
    ASSERT_FALSE(read.isError());
    EXPECT_FALSE(read.value().has_value());
    EXPECT_EQ(frameSizeWithoutJumpTable(bytesOf(old)), old.size());
    EXPECT_EQ(
            ZL_errorCode(ZL_GPU_jumpTableSize(old.data(), old.size())),
            ZL_ErrorCode_formatVersion_unsupported);
    for (uint32_t version = 0; version <= ZL_MAX_FORMAT_VERSION + 17;
         ++version) {
        uint8_t magic[4];
        ZL_writeLE32(magic, jt::kFrameMagicBase + version);
        const ZL_Report core = ZL_getFormatVersionFromFrame(magic, 4);
        EXPECT_EQ(
                jt::canHaveTrailer(magic, 4),
                !ZL_isError(core)
                        && ZL_validResult(core)
                                >= jt::kJumpTableMinFormatVersion)
                << "version " << version;
    }
}

TEST(JumpTableTest, CoreDecodesTheFrameWithoutItsTrailer)
{
    // Core rejects bytes after the end-of-frame marker, so a CPU decoder must
    // pass the size without the trailer.
    const std::vector<int32_t> values = twoChunkValues();
    const Input input =
            Input::refNumeric<int32_t>(values.data(), values.size());
    const std::string frame              = makeTwoChunkFrame(values);
    const std::vector<std::byte> trailer = encoded(tableOf(frame));
    const std::string src                = frame
            + std::string(reinterpret_cast<const char*>(trailer.data()),
                          trailer.size());

    EXPECT_ANY_THROW(testkit::decompressedEquals(src, input));

    const size_t frameSize = ZL_validResult(
            ZL_GPU_getFrameSizeWithoutJumpTable(src.data(), src.size()));
    ASSERT_EQ(frameSize, frame.size());
    EXPECT_TRUE(testkit::decompressedEquals(src.substr(0, frameSize), input));
}

jt::HeadsGather headsOf(const std::vector<std::byte>& src)
{
    return jt::planHeadsGather(
            reinterpret_cast<const uint8_t*>(src.data()), src.size());
}

TEST(JumpTableTest, HeadsGatherCopiesTheHeadersOfEveryChunk)
{
    // The kernel claims the trailer, the frame head, the formal header and
    // the transform headers of each chunk, and the end-of-frame marker. The
    // chunks of this frame have transform headers. This fails if the plan
    // leaves out the transform headers or the marker, or copies more of a
    // chunk.
    const std::string frame              = makeTwoChunkFrame(twoChunkValues());
    const JumpTable table                = tableOf(frame);
    const std::vector<std::byte> trailer = encoded(table);
    size_t expected                      = trailer.size()
            + std::max<size_t>(table.frameHeaderSize, jt::kFrameHeadMinSize)
            + 1;
    for (const JumpTable::Chunk& chunk : table.chunks) {
        expected += chunk.formalHeaderSize + chunk.transformHeadersSize;
    }

    // The gather points into the source, which must outlive it.
    const std::vector<std::byte> src = withTrailer(frame, trailer);
    const jt::HeadsGather gather     = headsOf(src);

    EXPECT_EQ(gather.status, jt::GatherStatus::Ok);
    EXPECT_EQ(gather.size, expected);
}

TEST(JumpTableTest, HeadsGatherFindsNoTableWithoutAChunkDirectory)
{
    // The gather plan decides what the CUDA kernel and the host-memory device
    // copy. This fails if the plan copies bytes of a frame without a trailer,
    // or of a trailer without a chunk directory.
    const std::string frame = makeTwoChunkFrame(twoChunkValues());
    const std::vector<std::byte> src(
            bytesOf(frame).begin(), bytesOf(frame).end());

    EXPECT_EQ(headsOf(src).status, jt::GatherStatus::NoTable);
    EXPECT_EQ(headsOf({}).status, jt::GatherStatus::NoTable);
    EXPECT_EQ(
            headsOf(withTrailer(frame, trailerOf(unknownRecord()))).status,
            jt::GatherStatus::NoTable);
}

TEST(JumpTableTest, HeadsGatherSkipsATrailerThatTheHostCannotRead)
{
    // The gather plan copies nothing of a trailer of another version, with a
    // nonzero reserved byte, or that is not removable. This fails if the plan
    // copies such a trailer, or reports it as absent.
    const std::string frame              = makeTwoChunkFrame(twoChunkValues());
    const std::vector<std::byte> trailer = encoded(tableOf(frame));
    const std::vector<std::byte> records = recordsOf(trailer);
    std::vector<std::byte> notRemovable  = withTrailer(frame, trailer);
    notRemovable[frame.size() - 1]       = std::byte{ 1 };

    EXPECT_EQ(
            headsOf(withTrailer(frame, trailerOf(records, jt::kVersion + 1)))
                    .status,
            jt::GatherStatus::Unsupported);
    EXPECT_EQ(
            headsOf(withTrailer(
                            frame,
                            trailerOf(records, jt::kVersion, { 0, 1, 0 })))
                    .status,
            jt::GatherStatus::Unsupported);
    EXPECT_EQ(headsOf(notRemovable).status, jt::GatherStatus::Corrupt);
}

TEST(JumpTableTest, HeadsGatherReadsOnlyTheFirstRecord)
{
    // Tags strictly increase, so a chunk directory is the first record if the
    // trailer has one. The kernel reads only that record and leaves the
    // framing of the later records to the host, which reads the gathered
    // copy. This fails if the kernel walks a second record, takes a first
    // record of another tag as the directory, or accepts a malformed first
    // record or a chunk count that differs from the entries.
    const std::string frame = makeTwoChunkFrame(twoChunkValues());
    const JumpTable table   = tableOf(frame);
    const std::vector<std::byte> directory = directoryOf(table);
    std::vector<std::byte> pastTheEnd      = unknownRecord();
    pastTheEnd.pop_back();
    const std::vector<std::byte> badCount = recordOf(
            static_cast<uint64_t>(jt::Tag::ChunkDirectory),
            encodeChunkDirectoryEntries(
                    3, entriesOf(table), table.frameSize - 1));

    // A second record that the host rejects, and the host's own walk.
    for (const std::vector<std::byte>& records :
         { concat(directory, directory), concat(directory, pastTheEnd) }) {
        const std::vector<std::byte> src =
                withTrailer(frame, trailerOf(records));
        EXPECT_EQ(headsOf(src).status, jt::GatherStatus::Ok);
        EXPECT_EQ(readError(src), ZL_ErrorCode_temporaryLibraryLimitation);
    }
    // A first record of another tag: the trailer has no chunk directory.
    EXPECT_EQ(
            headsOf(withTrailer(
                            frame,
                            trailerOf(concat(unknownRecord(1), directory))))
                    .status,
            jt::GatherStatus::NoTable);
    for (const std::vector<std::byte>& records :
         { concat(recordOf(0, {}), directory),
           std::vector<std::byte>(directory.begin(), directory.begin() + 15),
           badCount }) {
        EXPECT_EQ(
                headsOf(withTrailer(frame, trailerOf(records))).status,
                jt::GatherStatus::Corrupt);
    }
}

TEST(JumpTableTest, HeadsGatherRejectsAHeadOutsideTheFrame)
{
    // The kernel reads the headers of each chunk from device memory at the
    // offsets that the directory gives. This fails if a chunk that runs past
    // the end-of-frame marker, or headers larger than their chunk, get a
    // copy.
    const std::string frame = makeTwoChunkFrame(twoChunkValues());
    std::vector<ChunkDirectoryEntry> pastTheEnd  = entriesOf(tableOf(frame));
    pastTheEnd.back().offset                     = frame.size();
    std::vector<ChunkDirectoryEntry> largeHeader = entriesOf(tableOf(frame));
    largeHeader.back().headersSize = frame.size() - largeHeader.back().offset;

    for (const std::vector<ChunkDirectoryEntry>& entries :
         { pastTheEnd, largeHeader }) {
        EXPECT_EQ(
                headsOf(withTrailer(
                                frame,
                                directoryTrailerOf(
                                        payloadOf(entries, frame.size() - 1))))
                        .status,
                jt::GatherStatus::Corrupt);
    }
}

TEST(JumpTableTest, HeadsGatherRejectsSizesAndOffsetsAboveU32)
{
    // The kernel reads the u64 fields of the trailer from device memory. This
    // fails if it truncates one to 32 bits, or sizes a copy by a records
    // size, a payload size, a chunk count, or an offset above 2^32.
    const std::string frame = makeTwoChunkFrame(twoChunkValues());
    const std::vector<std::byte> good =
            withTrailer(frame, encoded(tableOf(frame)));
    const uint64_t above = uint64_t{ 1 } << 32;
    const size_t leadIn  = frame.size();
    const size_t record  = leadIn + 12;
    const size_t payload = record + 16;
    for (const std::vector<size_t>& offsets :
         std::vector<std::vector<size_t>>{ { leadIn + 4, good.size() - 20 },
                                           { record + 8 },
                                           { payload },
                                           { payload + 8 + 24 },
                                           { payload + 8 + 2 * 24 } }) {
        std::vector<std::byte> src = good;
        for (const size_t offset : offsets) {
            ZL_writeLE64(
                    src.data() + offset,
                    ZL_readLE64(src.data() + offset) + above);
        }
        EXPECT_EQ(headsOf(src).status, jt::GatherStatus::Corrupt)
                << "field at " << offsets.front();
    }
}

TEST(JumpTableTest, CApiWritesTheTableThatItSizes)
{
    // A caller sizes the buffer with one call and writes with the other. This
    // fails if the two disagree, or if the writer writes any byte of a short
    // buffer.
    const std::string frame = makeTwoChunkFrame(twoChunkValues());
    ZL_Report const sized   = ZL_GPU_jumpTableSize(frame.data(), frame.size());
    ASSERT_FALSE(ZL_isError(sized));
    const size_t size = ZL_validResult(sized);
    ASSERT_GT(size, 0u);
    const std::vector<std::byte> untouched(size - 1, std::byte{ 0xEE });
    std::vector<std::byte> shortBuffer = untouched;
    std::vector<std::byte> trailer(size);

    EXPECT_EQ(
            ZL_errorCode(ZL_GPU_writeJumpTable(
                    shortBuffer.data(),
                    shortBuffer.size(),
                    frame.data(),
                    frame.size())),
            ZL_ErrorCode_dstCapacity_tooSmall);
    EXPECT_EQ(shortBuffer, untouched);
    ZL_Report const written = ZL_GPU_writeJumpTable(
            trailer.data(), size, frame.data(), frame.size());
    ASSERT_FALSE(ZL_isError(written));
    EXPECT_EQ(ZL_validResult(written), size);
    EXPECT_EQ(trailer, encoded(tableOf(frame)));
}

TEST(JumpTableTest, CApiWritesNoTableForAFrameOfOneChunk)
{
    // A reader finds the only chunk of such a frame right after the frame
    // header, so the frame gets no trailer. This fails if the writer appends
    // one.
    const std::string values(5000, 'v');
    Compressor compressor;
    const std::string frame = testkit::makeFrameWithGraph(
            compressor,
            graphs::Store{}(),
            Input::refSerial(values.data(), values.size()));
    ASSERT_EQ(tableOf(frame).chunks.size(), 1u);

    ZL_Report const sized = ZL_GPU_jumpTableSize(frame.data(), frame.size());
    ZL_Report const written =
            ZL_GPU_writeJumpTable(nullptr, 0, frame.data(), frame.size());

    ASSERT_FALSE(ZL_isError(sized));
    EXPECT_EQ(ZL_validResult(sized), 0u);
    ASSERT_FALSE(ZL_isError(written));
    EXPECT_EQ(ZL_validResult(written), 0u);
}

TEST(JumpTableTest, CApiGivesTheWalkCodeToInputThatIsNoFrame)
{
    // formatVersion_unsupported names a frame older than the trailer format,
    // so a caller can skip the table for it. Input too short for a frame
    // magic, or with a magic of no OpenZL frame, gets the code of the frame
    // walk. This fails if such input gets formatVersion_unsupported or
    // another code than the walk gives.
    const std::vector<uint8_t> tooShort = { 0xC0, 0xA5, 0xB1 };
    const std::vector<uint8_t> notAFrame(64, 0x11);

    for (const std::vector<uint8_t>& src : { tooShort, notAFrame }) {
        const ZL_Report sized = ZL_GPU_jumpTableSize(src.data(), src.size());
        const ZL_ErrorCode walked = ZL_errorCode(
                parseHostFrame(
                        { reinterpret_cast<const std::byte*>(src.data()),
                          src.size() })
                        .report());
        ASSERT_TRUE(ZL_isError(sized)) << "size " << src.size();
        EXPECT_NE(ZL_errorCode(sized), ZL_ErrorCode_formatVersion_unsupported)
                << "size " << src.size();
        EXPECT_EQ(ZL_errorCode(sized), walked) << "size " << src.size();
    }
}

TEST(JumpTableTest, CApiGivesTheWalkCodeToAFrameWithACorruptChunkHeader)
{
    // Core rejects the second chunk header of this frame during the walk. The
    // C API must return the code of the walk. This fails if the writer
    // changes or replaces that code.
    const std::string frame = makeTwoChunkFrame(twoChunkValues());
    const JumpTable table   = tableOf(frame);
    std::string corrupt     = frame;
    corrupt[table.frameHeaderSize + table.chunks.at(0).size] ^= '\xFF';

    const ZL_Report sized =
            ZL_GPU_jumpTableSize(corrupt.data(), corrupt.size());

    ASSERT_TRUE(ZL_isError(sized));
    EXPECT_EQ(
            ZL_errorCode(sized),
            ZL_errorCode(parseHostFrame(bytesOf(corrupt)).report()));
}

TEST(JumpTableTest, CApiRejectsAFrameThatHasATrailer)
{
    // A frame has at most one trailer. This fails if the writer sizes or
    // writes a second one.
    const std::string frame = makeTwoChunkFrame(twoChunkValues());
    const std::vector<std::byte> src =
            withTrailer(frame, encoded(tableOf(frame)));
    std::vector<std::byte> dst(src.size());

    EXPECT_TRUE(ZL_isError(ZL_GPU_jumpTableSize(src.data(), src.size())));
    EXPECT_TRUE(ZL_isError(ZL_GPU_writeJumpTable(
            dst.data(), dst.size(), src.data(), src.size())));
}

} // namespace
} // namespace openzl::gpu
