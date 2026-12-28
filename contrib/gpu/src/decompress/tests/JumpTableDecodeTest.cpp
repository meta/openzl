// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "contrib/gpu/src/common/gpu_executor.h"
#include "contrib/gpu/src/common/jump_table_format.hpp"
#include "contrib/gpu/src/common/result.hpp"
#include "contrib/gpu/src/decompress/gpu_decompress.h"
#include "contrib/gpu/src/decompress/gpu_decompress.hpp"
#include "contrib/gpu/src/decompress/jump_table.hpp"
#include "contrib/gpu/src/device/device.hpp"
#include "contrib/gpu/testkit/frame_factory.h"
#include "contrib/gpu/testkit/host_memory_device.h"
#include "contrib/gpu/testkit/multichunk_frame.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/CParam.hpp"
#include "openzl/cpp/poly/Span.hpp"
// IWYU pragma: no_include <span>
#include "openzl/openzl.hpp"
#include "openzl/shared/mem.h"
#include "openzl/shared/xxhash.h" // IWYU pragma: keep
#include "openzl/zl_common_types.h"
#include "openzl/zl_decompress.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_errors_types.h"
#include "openzl/zl_version.h"

namespace openzl::gpu {
namespace {

std::string patternOf(size_t size, unsigned step)
{
    std::string values(size, '\0');
    for (size_t i = 0; i < size; ++i) {
        values[i] = static_cast<char>((i * step) % 251);
    }
    return values;
}

/// A frame that stores @p values without a codec, so the host device can
/// decode it.
std::string makeStoredFrame(const std::string& values)
{
    Compressor compressor;
    return testkit::makeFrameWithGraph(
            compressor,
            graphs::Store{}(),
            Input::refSerial(values.data(), values.size()));
}

/// A frame of two stored chunks, each at least core's minimum chunk size.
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

/// @p frame followed by a trailer with only an unknown record.
std::string withUnknownRecordOnly(const std::string& frame)
{
    // The u64 tag 99, the u64 payload size 1, and a payload of one byte.
    std::string records(17, '\0');
    ZL_writeLE64(records.data(), 99);
    ZL_writeLE64(records.data() + 8, 1);
    records[16] = 7;
    std::string trailer(
            jump_table::kLeadInSize + records.size() + jump_table::kTailSize,
            '\0');
    ZL_writeLE32(trailer.data(), jump_table::kMagic);
    ZL_writeLE64(trailer.data() + 4, records.size());
    trailer.replace(jump_table::kLeadInSize, records.size(), records);
    char* const tail =
            trailer.data() + jump_table::kLeadInSize + records.size();
    ZL_writeLE64(tail, records.size());
    tail[8] = static_cast<char>(jump_table::kVersion);
    ZL_writeLE32(
            tail + 12,
            static_cast<uint32_t>(XXH3_64bits(records.data(), records.size())));
    ZL_writeLE32(tail + 16, jump_table::kMagic);
    return frame + trailer;
}

/**
 * A two-chunk stored frame of @p values with its trailer, with one byte
 * flipped in the middle of the second chunk's stored data, which planning
 * does not read. Both of the frame's checksums then fail.
 */
std::string withCorruptSecondChunk(const std::string& values)
{
    const std::string frame = makeTwoChunkStoredFrame(values);
    const JumpTable table   = tableOf(frame);
    std::string src         = withTable(frame, table);
    const size_t second     = table.frameHeaderSize + table.chunks.at(0).size;
    src.at(second + table.chunks.at(1).size / 2) ^= 1;
    return src;
}

/**
 * The frame of @c withCorruptSecondChunk, with the compressed checksum of the
 * second chunk computed again over its changed bytes, so only the content
 * checksum fails. The compressed checksum is the last 4 bytes of a chunk, and
 * it covers the chunk's bytes before it.
 */
std::string withWrongContentChecksum(const std::string& values)
{
    std::string src         = withCorruptSecondChunk(values);
    const JumpTable table   = tableOf(makeTwoChunkStoredFrame(values));
    const size_t second     = table.frameHeaderSize + table.chunks.at(0).size;
    const size_t hashedSize = table.chunks.at(1).size - 4;
    ZL_writeLE32(
            src.data() + second + hashedSize,
            static_cast<uint32_t>(
                    XXH3_64bits(src.data() + second, hashedSize)));
    return src;
}

/// An executor that runs every task on the calling thread, or, in its next
/// @c failures calls, throws std::runtime_error, which no step of a decode
/// catches.
struct ThrowingExecutor {
    ZL_GPU_Executor executor()
    {
        return { this,
                 [](void* opaque, ZL_GPU_Task task, void* state, size_t n) {
                     auto* const self = static_cast<ThrowingExecutor*>(opaque);
                     if (self->failures > 0) {
                         --self->failures;
                         throw std::runtime_error("The test executor fails");
                     }
                     for (size_t i = 0; i < n; ++i) {
                         task(state, i);
                     }
                 } };
    }

    size_t failures = 0;
};

/// The unsigned LEB128 bytes of @p value, as a chunk header holds a size.
std::string varintOf(uint64_t value)
{
    std::string bytes;
    do {
        uint8_t byte = value & 0x7F;
        value >>= 7;
        if (value != 0) {
            byte |= 0x80;
        }
        bytes.push_back(static_cast<char>(byte));
    } while (value != 0);
    return bytes;
}

/// A provider whose memory comes from the device's stream, or which fails
/// every request while @c fail is set.
class SwitchableProvider final : public DeviceMemoryProvider {
   public:
    ZL_Report acquire(
            const Stream& stream,
            size_t size,
            size_t alignment,
            std::byte*& block_d) override
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        ++requests;
        ZL_ERR_IF(fail, allocation, "The test provider gives no memory");
        return perCall_.acquire(stream, size, alignment, block_d);
    }

    void release(const Stream& stream, std::byte* block_d) noexcept override
    {
        perCall_.release(stream, block_d);
    }

    bool fail       = false;
    size_t requests = 0;

   private:
    PerCallDeviceMemoryProvider perCall_;
};

/// Device frames, each with its expected output, decoded with one call.
class JumpTableDecodeTest : public ::testing::Test {
   protected:
    JumpTableDecodeTest()
    {
        if (device_ == nullptr) {
            throw std::bad_alloc();
        }
        EXPECT_FALSE(ZL_isError(dctx_.refDevice(*device_)));
    }

    /// Adds a frame with only a device copy, @p src, that decodes to
    /// @p values.
    void addDeviceFrame(std::string src, std::string values)
    {
        srcs_.push_back(std::move(src));
        values_.push_back(std::move(values));
    }

    std::vector<ZL_GPU_Frame> frames() const
    {
        std::vector<ZL_GPU_Frame> frames;
        frames.reserve(srcs_.size());
        for (const std::string& src : srcs_) {
            frames.push_back(
                    { .src_d   = src.data(),
                      .src_h   = nullptr,
                      .srcSize = src.size() });
        }
        return frames;
    }

    /// Buffers of the expected sizes, one byte smaller for frame
    /// @p shortFrame.
    void makeOutputs(size_t shortFrame = SIZE_MAX)
    {
        decoded_.clear();
        dsts_.clear();
        for (size_t f = 0; f < values_.size(); ++f) {
            decoded_.emplace_back(
                    values_[f].size() - (f == shortFrame ? 1 : 0), '\0');
        }
        for (std::string& output : decoded_) {
            dsts_.emplace_back(
                    reinterpret_cast<std::byte*>(output.data()), output.size());
        }
        // The call writes every entry of both arrays, so a stale value shows.
        statuses_.assign(values_.size(), UINT32_MAX);
        cpuFallback_.assign(values_.size(), UINT32_MAX);
        failure_ = 0;
    }

    ZL_GPU_DecodeStatus status()
    {
        return { .failure_d       = &failure_,
                 .frameStatuses_d = statuses_.data(),
                 .cpuFallback_h   = cpuFallback_.data() };
    }

    /// Decodes every frame with one call.
    ZL_Report decompress()
    {
        makeOutputs();
        const std::vector<ZL_GPU_Frame> sources = frames();
        return dctx_.decompress(dsts_, {}, status(), sources, nullptr);
    }

    size_t roundTrips  = 0;
    size_t bytesToHost = 0;
    std::unique_ptr<Device> device_ =
            testkit::makeHostMemoryDevice(&roundTrips, &bytesToHost);
    /// Declared before the context, so they outlive the context that
    /// references them.
    SwitchableProvider provider_;
    ThrowingExecutor throwing_;
    DCtx dctx_;
    std::vector<std::string> srcs_;
    std::vector<std::string> values_;
    std::vector<std::string> decoded_;
    std::vector<poly::span<std::byte>> dsts_;
    std::vector<uint32_t> statuses_;
    std::vector<uint32_t> cpuFallback_;
    uint64_t failure_ = 0;
};

TEST_F(JumpTableDecodeTest,
       DecodesDeviceFramesThatReadOnlyHeadersInOneRoundTrip)
{
    // The frames have one chunk and a table from another writer, which the
    // decoder uses. Planning of a stored chunk reads only its headers, so one
    // gather copies every byte that planning reads. This fails if a frame
    // does not decode to its input or fails a check, if a frame comes to the
    // host whole, or if planning takes another round trip.
    size_t srcBytes = 0;
    for (unsigned step : { 3u, 5u }) {
        const std::string values = patternOf(40000 + step * 1000, step);
        addDeviceFrame(withTable(makeStoredFrame(values)), values);
        srcBytes += srcs_.back().size();
    }

    ZL_Report const result = decompress();

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), 2u);
    EXPECT_EQ(statuses_, std::vector<uint32_t>(2, 0));
    EXPECT_EQ(failure_, 0u);
    EXPECT_EQ(decoded_, values_);
    EXPECT_EQ(roundTrips, 1u);
    EXPECT_LT(bytesToHost, srcBytes / 4);
}

TEST_F(JumpTableDecodeTest, DecodesADeviceFrameWithAShortFrameHeader)
{
    // Without checksums, a small frame's header is shorter than the bytes
    // that core's header parser needs, so planning must read past the header.
    // This fails if the gather copies only the frame header, so planning
    // rejects the frame with temporaryLibraryLimitation.
    const std::string values = patternOf(100, 3);
    Compressor compressor;
    compressor.selectStartingGraph(graphs::Store{}());
    CCtx cctx;
    cctx.refCompressor(compressor);
    cctx.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    cctx.setParameter(CParam::ContentChecksum, ZL_TernaryParam_disable);
    cctx.setParameter(CParam::CompressedChecksum, ZL_TernaryParam_disable);
    const std::string frame    = cctx.compressSerial(values);
    const ZL_Report headerSize = ZL_getHeaderSize(frame.data(), frame.size());
    ASSERT_FALSE(ZL_isError(headerSize));
    ASSERT_LT(ZL_validResult(headerSize), size_t{ FRAME_HEADER_SIZE_MIN });
    addDeviceFrame(withTable(frame), values);

    ZL_Report const result = decompress();

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(statuses_, std::vector<uint32_t>{ 0 });
    EXPECT_EQ(decoded_, values_);
}

TEST_F(JumpTableDecodeTest, SendsEachFrameWithoutAUsableTableToTheCpu)
{
    // Each code says why the frame has no usable table. The frame goes to the
    // CPU, and the other frames of the call still decode. This fails if a bad
    // table fails the call, makes a frame broken, or gives another code.
    const std::string values = patternOf(40000, 7);
    const std::string frame  = makeStoredFrame(values);
    const std::string good   = withTable(frame);
    // The 20-byte tail holds the version at byte 8, the reserved bytes at
    // bytes 9 to 11, and the checksum at byte 12.
    const size_t tail       = good.size() - jump_table::kTailSize;
    std::string badChecksum = good;
    badChecksum[tail + 12] ^= 1;
    std::string laterVersion = good;
    laterVersion[tail + 8]   = 2;
    std::string zeroVersion  = good;
    zeroVersion[tail + 8]    = 0;
    std::string reserved     = good;
    reserved[tail + 11]      = 1;
    // The end-of-frame marker before the lead-in is not 0.
    std::string notRemovable       = good;
    notRemovable[frame.size() - 1] = 1;
    for (const std::string& src : { good,
                                    frame,
                                    badChecksum,
                                    laterVersion,
                                    zeroVersion,
                                    reserved,
                                    withUnknownRecordOnly(frame),
                                    notRemovable }) {
        addDeviceFrame(src, values);
    }

    ZL_Report const result = decompress();

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), 1u);
    EXPECT_EQ(decoded_[0], values_[0]);
    const std::vector<uint32_t> expected{
        0,
        ZL_ErrorCode_temporaryLibraryLimitation,
        ZL_ErrorCode_temporaryLibraryLimitation,
        ZL_ErrorCode_formatVersion_unsupported,
        ZL_ErrorCode_formatVersion_unsupported,
        ZL_ErrorCode_formatVersion_unsupported,
        ZL_ErrorCode_temporaryLibraryLimitation,
        ZL_ErrorCode_temporaryLibraryLimitation,
    };
    EXPECT_EQ(statuses_, expected);
    EXPECT_EQ(cpuFallback_, expected);
    EXPECT_EQ(failure_, 0u);
    // Only the first frame has a usable table.
    EXPECT_EQ(roundTrips, 1u);
}

TEST_F(JumpTableDecodeTest, SendsAFrameToTheCpuIfItsTableDoesNotMatchTheFrame)
{
    // The fetch and planning decode the headers from the gathered bytes and
    // check them against the table. A table whose sizes disagree with the
    // headers sends the frame to the CPU, which decides whether the frame is
    // broken. The other frames still decode. Every table here fills the
    // frame, so only these checks can reject it. This fails if the decoder
    // accepts such a table, calls the frame broken, or rejects another frame.
    const std::string values = patternOf(80000, 11);
    const std::string frame  = makeTwoChunkStoredFrame(values);
    const JumpTable table    = tableOf(frame);
    ASSERT_EQ(table.chunks.size(), 2u);
    std::vector<JumpTable> tables(4, table);
    tables[0].chunks[0].formalHeaderSize =
            tables[0].chunks[0].size - tables[0].chunks[0].transformHeadersSize;
    tables[1].chunks[0].size += 1;
    tables[1].chunks[1].size -= 1;
    tables[2].frameHeaderSize += 1;
    tables[2].chunks[0].size -= 1;
    tables[3].chunks[1].formalHeaderSize += 1;
    tables.push_back(table);
    tables[4].chunks[1].formalHeaderSize -= 1;
    tables.push_back(table);
    tables[5].frameHeaderSize -= 1;
    tables[5].chunks[0].size += 1;
    tables.push_back(table);
    tables[6].chunks[0].transformHeadersSize += 1;
    addDeviceFrame(withTable(frame, table), values);
    for (const JumpTable& wrong : tables) {
        addDeviceFrame(withTable(frame, wrong), values);
    }

    ZL_Report const result = decompress();

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), 1u);
    EXPECT_EQ(decoded_[0], values_[0]);
    std::vector<uint32_t> expected(
            values_.size(), ZL_ErrorCode_temporaryLibraryLimitation);
    expected[0] = 0;
    EXPECT_EQ(statuses_, expected);
    EXPECT_EQ(cpuFallback_, expected);
    EXPECT_EQ(failure_, 0u);
}

TEST_F(JumpTableDecodeTest, PreparesThenDecodesWithoutAnotherRoundTrip)
{
    // The prepare phase reports each frame's size and status, and only it
    // waits for the device. This fails if the decompress phase reads from the
    // device again.
    for (unsigned step : { 3u, 5u }) {
        const std::string values = patternOf(40000 + step * 1000, step);
        addDeviceFrame(withTable(makeStoredFrame(values)), values);
    }
    const std::vector<ZL_GPU_Frame> sources = frames();
    std::vector<size_t> sizes(sources.size());
    std::vector<uint32_t> prepareStatuses(sources.size(), 1);

    ZL_Report const prepared =
            dctx_.prepareFrames(sizes, prepareStatuses, sources, nullptr);
    const size_t prepareRoundTrips = roundTrips;
    makeOutputs();
    ZL_Report const result =
            dctx_.decompressPrepared(dsts_, {}, status(), nullptr);

    ASSERT_FALSE(ZL_isError(prepared))
            << ZL_ErrorCode_toString(ZL_errorCode(prepared));
    EXPECT_EQ(ZL_validResult(prepared), 2u);
    EXPECT_EQ(
            sizes,
            (std::vector<size_t>{ values_[0].size(), values_[1].size() }));
    EXPECT_EQ(prepareStatuses, std::vector<uint32_t>(2, 0));
    EXPECT_EQ(prepareRoundTrips, 1u);
    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), 2u);
    EXPECT_EQ(roundTrips, prepareRoundTrips);
    EXPECT_EQ(decoded_, values_);
}

TEST_F(JumpTableDecodeTest, PreparedDecodeRejectsAFrameWhoseBufferIsTooSmall)
{
    // The plan did not know the buffers, so the decode checks them. A buffer
    // that is too small rejects its frame, and the other frames decode. The
    // short buffer of frame 1 lies inside a whole output that holds a
    // sentinel. This fails if the decode writes to the rejected output or
    // past its buffer, fails the call, or rejects another frame.
    for (unsigned step : { 3u, 5u }) {
        const std::string values = patternOf(40000 + step * 1000, step);
        addDeviceFrame(withTable(makeStoredFrame(values)), values);
    }
    const std::vector<ZL_GPU_Frame> sources = frames();
    ASSERT_FALSE(ZL_isError(dctx_.prepareFrames({}, {}, sources, nullptr)));
    makeOutputs();
    std::fill(decoded_[1].begin(), decoded_[1].end(), 's');
    dsts_[1] = dsts_[1].subspan(0, dsts_[1].size() - 1);

    ZL_Report const result =
            dctx_.decompressPrepared(dsts_, {}, status(), nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), 1u);
    EXPECT_EQ(decoded_[0], values_[0]);
    EXPECT_EQ(statuses_[1], uint32_t{ ZL_ErrorCode_dstCapacity_tooSmall });
    EXPECT_EQ(decoded_[1], std::string(values_[1].size(), 's'));
}

TEST_F(JumpTableDecodeTest, PreparedPlanDecodesOnceAndSurvivesACallError)
{
    // An error before the launch enqueues work leaves the plan of
    // prepareFrames, so the caller can pass other buffers. Both frames share
    // one planning task, so the too-small buffer of frame 0 makes the call
    // plan again, and the provider then fails. A decode uses the plan up.
    // This fails if the provider's failure drops the plan, if the next call
    // decodes from the new plan, which rejects frame 0, or if a decode keeps
    // the plan.
    for (unsigned step : { 3u, 5u }) {
        const std::string values = patternOf(40000 + step * 1000, step);
        addDeviceFrame(withTable(makeStoredFrame(values)), values);
    }
    const std::vector<ZL_GPU_Frame> sources = frames();
    SwitchableProvider& provider            = provider_;
    dctx_.refMemoryProvider(&provider);
    makeOutputs();

    ZL_Report const unprepared =
            dctx_.decompressPrepared(dsts_, {}, status(), nullptr);
    ASSERT_FALSE(ZL_isError(dctx_.prepareFrames({}, {}, sources, nullptr)));
    const poly::span<std::byte> shortBuffers[] = {
        dsts_[0].subspan(0, dsts_[0].size() - 1),
        dsts_[1],
    };
    provider.fail = true;
    ZL_Report const failed =
            dctx_.decompressPrepared(shortBuffers, {}, status(), nullptr);
    const size_t failedRequests = provider.requests;
    provider.fail               = false;
    makeOutputs();
    ZL_Report const first =
            dctx_.decompressPrepared(dsts_, {}, status(), nullptr);
    const std::vector<uint32_t> firstStatuses = statuses_;
    ZL_Report const second =
            dctx_.decompressPrepared(dsts_, {}, status(), nullptr);

    EXPECT_EQ(ZL_errorCode(unprepared), ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(ZL_errorCode(failed), ZL_ErrorCode_allocation);
    EXPECT_EQ(failedRequests, 1u);
    ASSERT_FALSE(ZL_isError(first))
            << ZL_ErrorCode_toString(ZL_errorCode(first));
    EXPECT_EQ(ZL_validResult(first), 2u);
    EXPECT_EQ(firstStatuses, std::vector<uint32_t>(2, 0));
    EXPECT_EQ(decoded_, values_);
    EXPECT_EQ(ZL_errorCode(second), ZL_ErrorCode_parameter_invalid);
}

TEST_F(JumpTableDecodeTest, ReportsTheCodesAndTheFailedFrameOfTheHostCopyPath)
{
    // The decode checks the checksums of a frame that it plans from its
    // table, in the device copy of each chunk. It reports the code of each
    // frame, and the lowest failed frame in the failure word, as for the same
    // frames with host copies. Frames 2 and 3 have a changed second chunk:
    // both checksums of frame 2 fail, and only the content checksum of frame
    // 3. Frame 1 has no table, so the table path sends it to the CPU decoder
    // with temporaryLibraryLimitation by design, and the failure word does
    // not name it; with a host copy it decodes. Both paths plan every frame
    // that they decode, so the device checks the chunks. This fails if the
    // table path skips a check, gives a frame another code, names another
    // frame in the failure word, or rejects a corrupt frame in planning.
    const std::string first  = patternOf(30000, 3);
    const std::string second = patternOf(30000, 5);
    const std::string third  = patternOf(80000, 13);
    const std::string fourth = patternOf(80000, 17);
    addDeviceFrame(withTable(makeStoredFrame(first)), first);
    addDeviceFrame(makeStoredFrame(second), second);
    addDeviceFrame(withCorruptSecondChunk(third), third);
    addDeviceFrame(withWrongContentChecksum(fourth), fourth);

    ZL_Report const deviceOnly                 = decompress();
    const std::vector<uint32_t> deviceStatuses = statuses_;
    const uint64_t deviceFailure               = failure_;
    makeOutputs();
    std::vector<ZL_GPU_Frame> withHostCopies;
    withHostCopies.reserve(srcs_.size());
    for (const std::string& src : srcs_) {
        withHostCopies.push_back(
                { .src_d   = src.data(),
                  .src_h   = src.data(),
                  .srcSize = src.size() });
    }
    ZL_Report const hostCopies =
            dctx_.decompress(dsts_, {}, status(), withHostCopies, nullptr);

    ASSERT_FALSE(ZL_isError(deviceOnly))
            << ZL_ErrorCode_toString(ZL_errorCode(deviceOnly));
    ASSERT_FALSE(ZL_isError(hostCopies))
            << ZL_ErrorCode_toString(ZL_errorCode(hostCopies));
    const uint32_t wrong   = ZL_ErrorCode_compressedChecksumWrong;
    const uint32_t content = ZL_ErrorCode_contentChecksumWrong;
    EXPECT_EQ(ZL_validResult(deviceOnly), 3u);
    EXPECT_EQ(ZL_validResult(hostCopies), 4u);
    EXPECT_EQ(
            deviceStatuses,
            (std::vector<uint32_t>{ 0,
                                    ZL_ErrorCode_temporaryLibraryLimitation,
                                    wrong,
                                    content }));
    EXPECT_EQ(statuses_, (std::vector<uint32_t>{ 0, 0, wrong, content }));
    EXPECT_EQ(ZL_GPU_failureFrameIndex(deviceFailure), 2u);
    EXPECT_EQ(ZL_GPU_failureCode(deviceFailure), wrong);
    EXPECT_EQ(failure_, deviceFailure);
}

TEST_F(JumpTableDecodeTest, PreparedDecodeChecksTheChecksumsOfTheParameters)
{
    // The two phases check the checksums that the parameters select when the
    // prepare phase runs, as one call does, also if a parameter changes
    // before the decode, and reset the parameters after the decode. Both
    // checksums of the frame fail. This fails if the phases ignore either
    // parameter, skip a check, read the checksum parameters when the decode
    // runs, or keep a parameter that is not sticky.
    const std::string values = patternOf(80000, 13);
    addDeviceFrame(withCorruptSecondChunk(values), values);
    const std::vector<ZL_GPU_Frame> sources = frames();
    const auto prepare                      = [&] {
        EXPECT_FALSE(ZL_isError(dctx_.prepareFrames({}, {}, sources, nullptr)));
    };
    const auto decode = [&] {
        makeOutputs();
        ZL_Report const result =
                dctx_.decompressPrepared(dsts_, {}, status(), nullptr);
        EXPECT_FALSE(ZL_isError(result));
        return statuses_;
    };
    const auto disable = [&](DParam param) {
        EXPECT_FALSE(
                ZL_isError(dctx_.setParameter(param, ZL_TernaryParam_disable)));
    };

    disable(DParam::CheckCompressedChecksum);
    prepare();
    const std::vector<uint32_t> withoutCompressed = decode();
    const int afterDecode = dctx_.getParameter(DParam::CheckCompressedChecksum);
    disable(DParam::CheckCompressedChecksum);
    disable(DParam::CheckContentChecksum);
    prepare();
    const std::vector<uint32_t> withoutBoth = decode();
    const int contentAfterDecode =
            dctx_.getParameter(DParam::CheckContentChecksum);
    disable(DParam::CheckCompressedChecksum);
    prepare();
    disable(DParam::CheckContentChecksum);
    const std::vector<uint32_t> contentChangedAfterPrepare = decode();
    prepare();
    const std::vector<uint32_t> withDefaults = decode();
    prepare();
    disable(DParam::CheckCompressedChecksum);
    const std::vector<uint32_t> changedAfterPrepare = decode();

    EXPECT_EQ(
            withoutCompressed,
            std::vector<uint32_t>{ ZL_ErrorCode_contentChecksumWrong });
    EXPECT_EQ(afterDecode, 0);
    EXPECT_EQ(withoutBoth, std::vector<uint32_t>{ 0 });
    EXPECT_EQ(contentAfterDecode, 0);
    EXPECT_EQ(
            contentChangedAfterPrepare,
            std::vector<uint32_t>{ ZL_ErrorCode_contentChecksumWrong });
    EXPECT_EQ(
            withDefaults,
            std::vector<uint32_t>{ ZL_ErrorCode_compressedChecksumWrong });
    EXPECT_EQ(
            changedAfterPrepare,
            std::vector<uint32_t>{ ZL_ErrorCode_compressedChecksumWrong });
}

TEST_F(JumpTableDecodeTest, PreparedDecodeReadsTheStickySettingWhenItRuns)
{
    // As in core, the call that resets the parameters reads the sticky
    // setting. A caller can set it, and other parameters, between the two
    // phases. This fails if the decode resets the parameters by the sticky
    // setting of the prepare phase.
    const std::string values = patternOf(40000, 3);
    addDeviceFrame(withTable(makeStoredFrame(values)), values);
    const std::vector<ZL_GPU_Frame> sources = frames();
    ASSERT_FALSE(ZL_isError(dctx_.prepareFrames({}, {}, sources, nullptr)));
    ASSERT_FALSE(ZL_isError(dctx_.setParameter(DParam::StickyParameters, 1)));
    ASSERT_FALSE(ZL_isError(dctx_.setParameter(
            DParam::CheckCompressedChecksum, ZL_TernaryParam_disable)));
    makeOutputs();

    ZL_Report const result =
            dctx_.decompressPrepared(dsts_, {}, status(), nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(dctx_.getParameter(DParam::StickyParameters), 1);
    EXPECT_EQ(
            dctx_.getParameter(DParam::CheckCompressedChecksum),
            ZL_TernaryParam_disable);
}

TEST_F(JumpTableDecodeTest, RejectsAChunkWhoseStreamsDoNotFillIt)
{
    // The second chunk's header gives its stored stream one byte less, then
    // one byte more, than the chunk holds, so the stream and the checksums do
    // not fill the chunk. The jump-table path takes the chunk size from the
    // directory, and the host path from the header. This protects the size
    // check of the prepared path: it fails if the jump-table path plans the
    // chunk or decodes the frame, or if it reports a broken code for a size
    // that only the table gives.
    const std::string values = patternOf(80000, 13);
    const std::string frame  = makeTwoChunkStoredFrame(values);
    const JumpTable table    = tableOf(frame);
    const size_t second      = table.frameHeaderSize + table.chunks.at(0).size;
    const std::string header =
            frame.substr(second, table.chunks.at(1).formalHeaderSize);
    const std::string size = varintOf(values.size() - values.size() / 2);
    const size_t at        = header.find(size);
    ASSERT_NE(at, std::string::npos);
    ASSERT_EQ(header.find(size, at + 1), std::string::npos);
    // The low 7 bits of the first byte change, and the varint keeps its
    // length.
    ASSERT_GT(static_cast<uint8_t>(size[0]) & 0x7F, 0);
    ASSERT_LT(static_cast<uint8_t>(size[0]) & 0x7F, 0x7F);
    std::vector<std::string> edited;
    edited.reserve(2);
    for (const int delta : { -1, 1 }) {
        std::string src     = frame;
        src.at(second + at) = static_cast<char>(
                static_cast<uint8_t>(src[second + at]) + delta);
        std::string cpuOutput(values.size(), '\0');
        ASSERT_TRUE(ZL_isError(ZL_decompress(
                cpuOutput.data(), cpuOutput.size(), src.data(), src.size())));
        addDeviceFrame(withTable(src, table), values);
        edited.push_back(std::move(src));
    }

    ZL_Report const deviceOnly                 = decompress();
    const std::vector<uint32_t> deviceStatuses = statuses_;
    makeOutputs();
    std::vector<ZL_GPU_Frame> hostCopies;
    hostCopies.reserve(edited.size());
    for (const std::string& src : edited) {
        hostCopies.push_back(
                { .src_d   = src.data(),
                  .src_h   = src.data(),
                  .srcSize = src.size() });
    }
    ZL_Report const hostPath =
            dctx_.decompress(dsts_, {}, status(), hostCopies, nullptr);

    ASSERT_FALSE(ZL_isError(deviceOnly))
            << ZL_ErrorCode_toString(ZL_errorCode(deviceOnly));
    ASSERT_FALSE(ZL_isError(hostPath))
            << ZL_ErrorCode_toString(ZL_errorCode(hostPath));
    EXPECT_EQ(ZL_validResult(deviceOnly), 0u);
    EXPECT_EQ(ZL_validResult(hostPath), 0u);
    for (size_t f = 0; f < edited.size(); ++f) {
        EXPECT_TRUE(isBrokenFrameCode(statuses_[f])) << "frame " << f;
        // The table gives the chunk size that the edited header contradicts,
        // so the jump-table path cannot tell whether the frame or the table
        // is wrong.
        EXPECT_EQ(deviceStatuses[f], ZL_ErrorCode_temporaryLibraryLimitation)
                << "frame " << f << ", host path " << statuses_[f];
    }
}

TEST_F(JumpTableDecodeTest, APreparedPlanHoldsNoCoreContexts)
{
    // The launch reads no core context, so prepareFrames gives the contexts
    // of its plan back to the pool, and the new plan for a buffer that is too
    // small takes them again. This fails if a prepared plan holds its
    // contexts, so each new plan creates more.
    for (unsigned step : { 3u, 5u }) {
        const std::string values = patternOf(80000 + step * 1000, step);
        addDeviceFrame(withTable(makeTwoChunkStoredFrame(values)), values);
    }
    const std::vector<ZL_GPU_Frame> sources = frames();

    ASSERT_FALSE(ZL_isError(dctx_.prepareFrames({}, {}, sources, nullptr)));
    const size_t afterPrepare = dctx_.pooledContexts();
    makeOutputs(0);
    ZL_Report const result =
            dctx_.decompressPrepared(dsts_, {}, status(), nullptr);

    EXPECT_EQ(afterPrepare, 4u);
    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(
            statuses_,
            (std::vector<uint32_t>{ ZL_ErrorCode_dstCapacity_tooSmall, 0 }));
    EXPECT_EQ(dctx_.pooledContexts(), 4u);
}

TEST_F(JumpTableDecodeTest, APreparedPlanStaysUntilTheCallSubmitsWork)
{
    // A throw before the call submits work keeps the plan of prepareFrames.
    // Once the call submits work, a throw uses up the plan, so a retry cannot
    // decode the frames again while that work can still run. The frames take
    // two planning tasks, so the executor runs in the new plan for a short
    // buffer, before any submission, and in the binding of the decodes, after
    // the first submission. It throws once in each call. This fails if the
    // throw before the first submission drops the plan, or if the throw after
    // it keeps the plan.
    for (size_t f = 0; f <= kChunksPerPlanningTask; ++f) {
        const std::string values = patternOf(100, 3 + f % 7);
        addDeviceFrame(withTable(makeStoredFrame(values)), values);
    }
    const std::vector<ZL_GPU_Frame> sources = frames();
    const ZL_GPU_Executor executor          = throwing_.executor();
    dctx_.refExecutor(&executor);
    ASSERT_FALSE(ZL_isError(dctx_.prepareFrames({}, {}, sources, nullptr)));
    makeOutputs();
    std::vector<poly::span<std::byte>> shortBuffers = dsts_;
    shortBuffers[0] = dsts_[0].subspan(0, dsts_[0].size() - 1);

    throwing_.failures = 1;
    EXPECT_THROW(
            (void)dctx_.decompressPrepared(shortBuffers, {}, status(), nullptr),
            std::runtime_error);
    throwing_.failures = 1;
    EXPECT_THROW(
            (void)dctx_.decompressPrepared(dsts_, {}, status(), nullptr),
            std::runtime_error);
    ZL_Report const retry =
            dctx_.decompressPrepared(dsts_, {}, status(), nullptr);

    EXPECT_EQ(ZL_errorCode(retry), ZL_ErrorCode_parameter_invalid);
}

TEST(JumpTableDecodeCApiTest, PreparesThenDecodes)
{
    // This fails if the C API loses the sizes or the statuses of either half.
    const std::string values = patternOf(40000, 9);
    const std::string src    = withTable(makeStoredFrame(values));
    const ZL_GPU_Frame source{
        .src_d   = src.data(),
        .src_h   = nullptr,
        .srcSize = src.size(),
    };
    // The device must outlive the context that references it.
    ZL_GPU_Device_s device{ testkit::makeHostMemoryDevice() };
    ASSERT_NE(device.device, nullptr);
    const std::unique_ptr<ZL_GPU_DCtx, decltype(&ZL_GPU_DCtx_free)> owned{
        ZL_GPU_DCtx_create(), ZL_GPU_DCtx_free
    };
    ZL_GPU_DCtx* const dctx = owned.get();
    ASSERT_NE(dctx, nullptr);
    ASSERT_FALSE(ZL_isError(ZL_GPU_DCtx_refDevice(dctx, &device)));
    size_t decompressedSize = 0;
    uint32_t planStatus     = 1;

    ZL_Report const prepared = ZL_GPU_DCtx_prepareFrames(
            dctx, &decompressedSize, &planStatus, &source, 1, nullptr);
    std::string decoded(decompressedSize, '\0');
    void* const dsts_d[]  = { decoded.data() };
    const size_t capacity = decoded.size();
    size_t dstSize        = 0;
    uint64_t failure      = 0;
    uint32_t frameStatus  = 1;
    const ZL_GPU_DecodeStatus status{ .failure_d       = &failure,
                                      .frameStatuses_d = &frameStatus };
    ZL_Report const result = ZL_GPU_DCtx_decompressPrepared(
            dctx, dsts_d, &capacity, &dstSize, 1, &status, nullptr);

    ASSERT_FALSE(ZL_isError(prepared));
    EXPECT_EQ(ZL_validResult(prepared), 1u);
    EXPECT_EQ(planStatus, 0u);
    ASSERT_FALSE(ZL_isError(result));
    EXPECT_EQ(ZL_validResult(result), 1u);
    EXPECT_EQ(dstSize, values.size());
    EXPECT_EQ(decoded, values);
    EXPECT_EQ(frameStatus, 0u);
}

TEST_F(JumpTableDecodeTest, RejectsChangingOrDetachingDeviceWhilePrepared)
{
    const std::string values = patternOf(40000, 5);
    addDeviceFrame(withTable(makeStoredFrame(values)), values);
    const std::vector<ZL_GPU_Frame> sources = frames();
    ASSERT_FALSE(ZL_isError(dctx_.prepareFrames({}, {}, sources, nullptr)));

    // Reattaching the same device while prepared succeeds without dropping the
    // plan.
    EXPECT_FALSE(ZL_isError(dctx_.refDevice(*device_)));

    // Detaching or switching to another device while prepared returns
    // parameter_invalid and preserves both the attached device and the plan.
    const std::unique_ptr<Device> other = testkit::makeHostMemoryDevice();
    ASSERT_NE(other, nullptr);
    EXPECT_EQ(
            ZL_errorCode(dctx_.refDevice(nullptr)),
            ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(
            ZL_errorCode(dctx_.refDevice(*other)),
            ZL_ErrorCode_parameter_invalid);

    // Finishing the original prepared plan still succeeds.
    makeOutputs();
    const ZL_Report decoded =
            dctx_.decompressPrepared(dsts_, {}, status(), nullptr);
    ASSERT_FALSE(ZL_isError(decoded))
            << ZL_ErrorCode_toString(ZL_errorCode(decoded));
    EXPECT_EQ(ZL_validResult(decoded), 1u);
    EXPECT_EQ(decoded_[0], values_[0]);

    // Once idle, detaching and switching devices succeed.
    EXPECT_FALSE(ZL_isError(dctx_.refDevice(nullptr)));
    EXPECT_FALSE(ZL_isError(dctx_.refDevice(*other)));
    EXPECT_FALSE(ZL_isError(dctx_.refDevice(*device_)));
}

} // namespace
} // namespace openzl::gpu
