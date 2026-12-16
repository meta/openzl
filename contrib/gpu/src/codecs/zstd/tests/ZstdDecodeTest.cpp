// Copyright (c) Meta Platforms, Inc. and affiliates.

// Differential test of the CUDA zstd decoder against libzstd. Run it under
// compute-sanitizer to check the memory accesses.

#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "contrib/gpu/src/codecs/zstd/tests/zstd_corpus.h"
#include "contrib/gpu/src/codecs/zstd/zstd_decode_cuda.hpp"
#include "contrib/gpu/src/codecs/zstd/zstd_decode_kernels.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/common/failure_word.cuh"
#include "contrib/gpu/src/common/tests/unread_frame_statuses.h"

namespace openzl::gpu {
namespace {

using test::compressLibzstd;
using test::DataKind;
using test::HostFrame;
using test::LibzstdParams;
using test::makeData;

struct GpuResult {
    ZL_Report report;
    std::vector<ZstdFrameStatus> statuses;
    std::vector<std::vector<uint8_t>> outputs;
    std::vector<uint64_t> reports;
};

/// The OpenZL frame index and report rank of zstd frame i in decodeOnGpuWith.
constexpr uint32_t kFirstFrameIndex = 1000;
constexpr uint64_t kFirstReportRank = 100;

/**
 * Checks the report words of @p r. Every zstd frame whose status is not ok
 * reports corruption at its frame index and report rank; every ok frame leaves
 * its report word at kNoReport. This check fails if a failed frame writes no
 * report, or writes another frame index, rank, or code.
 */
void expectFailureReportsMatchStatuses(const GpuResult& r)
{
    ASSERT_GE(
            r.reports.size(),
            failure_report::kFirstReportWord + kFirstFrameIndex
                    + r.statuses.size());
    for (size_t i = 0; i < r.statuses.size(); ++i) {
        const uint64_t got = r.reports
                                     [failure_report::kFirstReportWord
                                      + kFirstFrameIndex + i];
        if (r.statuses[i] == ZstdFrameStatus::ok) {
            EXPECT_EQ(got, failure_report::kNoReport) << "frame " << i;
        } else {
            EXPECT_EQ(
                    got,
                    failure_report::reportOf(
                            kFirstReportRank + i, ZL_ErrorCode_corruption))
                    << "frame " << i;
        }
    }
}

/**
 * Every source and destination gets its own exact-size allocation, so
 * compute-sanitizer sees any access outside a frame. With @p unaligned,
 * frame i starts i % 8 bytes into its allocation.
 */
GpuResult decodeOnGpuWith(
        const std::vector<HostFrame>& frames,
        const std::vector<size_t>& dstSizes,
        bool unaligned)
{
    const size_t n = frames.size();
    std::vector<DevicePtr<uint8_t>> srcs;
    std::vector<DevicePtr<uint8_t>> dsts;
    std::vector<ZstdFrame> descs;
    for (size_t i = 0; i < n; ++i) {
        const size_t prefix = unaligned ? i % 8 : 0;
        const size_t size   = frames[i].frame.size();
        srcs.push_back(
                deviceAlloc<uint8_t>(prefix + size + (prefix + size == 0)));
        ZL_CUDA_CHECK(cudaMemcpy(
                srcs.back().get() + prefix,
                frames[i].frame.data(),
                size,
                cudaMemcpyHostToDevice));
        dsts.push_back(deviceAlloc<uint8_t>(dstSizes[i] + (dstSizes[i] == 0)));
        descs.push_back(
                ZstdFrame{ srcs.back().get() + prefix,
                           size,
                           dsts.back().get(),
                           dstSizes[i],
                           frames[i].magicless,
                           kFirstFrameIndex + static_cast<uint32_t>(i),
                           kFirstReportRank + i });
    }
    const DevicePtr<ZstdFrameStatus> statuses_d =
            deviceAlloc<ZstdFrameStatus>(n + 1);
    const DevicePtr<uint64_t> failure_d = deviceAlloc<uint64_t>(1);
    ZL_CUDA_CHECK(cudaMemset(failure_d.get(), 0, sizeof(uint64_t)));
    const size_t reportWords            = reportsWordsOf(kFirstFrameIndex + n);
    const DevicePtr<uint64_t> reports_d = deviceAlloc<uint64_t>(reportWords);
    ZL_CUDA_CHECK(
            cudaMemset(reports_d.get(), 0xFF, reportWords * sizeof(uint64_t)));
    FailureOutputs failure = testkit::withUnreadFrameStatuses(failure_d.get());
    failure.reports_d      = reports_d.get();
    const size_t scratchBytes          = zstdDecodeScratchBytes(descs);
    const DevicePtr<uint8_t> scratch_d = deviceAlloc<uint8_t>(scratchBytes + 1);
    GpuResult r;
    r.report = decodeZstdFramesCuda(
            descs, statuses_d.get(), failure, scratch_d.get(), scratchBytes, 0);
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    r.statuses.resize(n);
    ZL_CUDA_CHECK(cudaMemcpy(
            r.statuses.data(),
            statuses_d.get(),
            n * sizeof(ZstdFrameStatus),
            cudaMemcpyDeviceToHost));
    r.reports.resize(reportWords);
    ZL_CUDA_CHECK(cudaMemcpy(
            r.reports.data(),
            reports_d.get(),
            reportWords * sizeof(uint64_t),
            cudaMemcpyDeviceToHost));
    if (!ZL_isError(r.report)) {
        expectFailureReportsMatchStatuses(r);
    }
    r.outputs.resize(n);
    for (size_t i = 0; i < n; ++i) {
        // The destination of a failed frame has unspecified content, which
        // the decoder may never write.
        if (r.statuses[i] != ZstdFrameStatus::ok) {
            continue;
        }
        r.outputs[i].resize(dstSizes[i]);
        ZL_CUDA_CHECK(cudaMemcpy(
                r.outputs[i].data(),
                dsts[i].get(),
                dstSizes[i],
                cudaMemcpyDeviceToHost));
    }
    return r;
}

/// Decodes with all three decode paths and expects the same results.
/// @returns the pipeline's result.
GpuResult decodeOnGpu(
        const std::vector<HostFrame>& frames,
        const std::vector<size_t>& dstSizes,
        bool unaligned)
{
    zstd::setDecodePathForTesting(zstd::DecodePath::warpPerFrame);
    const GpuResult warp = decodeOnGpuWith(frames, dstSizes, unaligned);
    zstd::setDecodePathForTesting(zstd::DecodePath::twoWarp);
    const GpuResult twoWarp = decodeOnGpuWith(frames, dstSizes, unaligned);
    zstd::setDecodePathForTesting(zstd::DecodePath::pipeline);
    GpuResult pipe = decodeOnGpuWith(frames, dstSizes, unaligned);
    zstd::setDecodePathForTesting(zstd::DecodePath::automatic);
    for (const auto& [name, other] : { std::pair{ "two-warp kernel", &twoWarp },
                                       std::pair{ "warp kernel", &warp } }) {
        EXPECT_EQ(ZL_isError(other->report), ZL_isError(pipe.report)) << name;
        for (size_t i = 0; i < frames.size(); ++i) {
            EXPECT_EQ(pipe.statuses[i], other->statuses[i])
                    << "frame " << i << ": pipeline "
                    << zstdFrameStatusName(pipe.statuses[i]) << ", " << name
                    << " " << zstdFrameStatusName(other->statuses[i]);
            if (pipe.statuses[i] == ZstdFrameStatus::ok
                && other->statuses[i] == ZstdFrameStatus::ok) {
                EXPECT_TRUE(pipe.outputs[i] == other->outputs[i])
                        << "frame " << i << ", " << name;
            }
        }
    }
    return pipe;
}

std::vector<size_t> contentSizes(const std::vector<HostFrame>& frames)
{
    std::vector<size_t> sizes;
    for (const HostFrame& f : frames) {
        sizes.push_back(f.content.size());
    }
    return sizes;
}

HostFrame libzstdFrame(std::vector<uint8_t> data, const LibzstdParams& params)
{
    HostFrame f;
    f.frame     = compressLibzstd(data.data(), data.size(), params);
    f.content   = std::move(data);
    f.magicless = params.magicless;
    return f;
}

/// Dictionary excerpts separated by short runs of 'a': once matches cover the
/// excerpts, the literals are all 'a', so later blocks have RLE literals.
std::vector<uint8_t> rleLiteralData(size_t size)
{
    const std::vector<uint8_t> dict = makeData(DataKind::random, 8192, 99);
    std::mt19937_64 rng(5);
    std::vector<uint8_t> out(dict);
    while (out.size() < size) {
        out.insert(out.end(), 1 + rng() % 3, (uint8_t)'a');
        const size_t len = 16 + rng() % 200;
        const size_t pos = rng() % (dict.size() - len);
        out.insert(out.end(), dict.begin() + pos, dict.begin() + pos + len);
    }
    out.resize(size);
    return out;
}

/// Skewed random bytes with a 64-byte repeat every 8 KiB: blocks with about
/// 16 sequences and almost 128 KiB of literals.
std::vector<uint8_t> literalHeavyData(size_t size, uint64_t seed)
{
    std::mt19937_64 rng(seed);
    std::geometric_distribution<int> skew(0.02);
    std::vector<uint8_t> out(size);
    for (uint8_t& b : out) {
        b = (uint8_t)(skew(rng) & 0xFF);
    }
    for (size_t pos = 8192; pos + 64 <= size; pos += 8192) {
        std::copy(
                out.begin() + (pos - 4096),
                out.begin() + (pos - 4096 + 64),
                out.begin() + pos);
    }
    return out;
}

/// Text followed by zeros, so the later blocks are RLE blocks.
std::vector<uint8_t> rleBlockData()
{
    std::vector<uint8_t> out = makeData(DataKind::text, 100000, 7);
    out.insert(out.end(), 400000, (uint8_t)0);
    return out;
}

std::vector<HostFrame> buildLibzstdCorpus()
{
    std::vector<HostFrame> corpus;
    const DataKind kinds[] = { DataKind::lowEntropyInts,
                               DataKind::text,
                               DataKind::bf16,
                               DataKind::highlyCompressible,
                               DataKind::nearIncompressible,
                               DataKind::random };
    const size_t sizes[] = { 0, 1, 7, 100, 1000, 5000, 65536, 300000, 1 << 20 };
    uint64_t seed        = 1;
    for (const DataKind kind : kinds) {
        for (const size_t size : sizes) {
            for (const int level : { 1, 3, 19 }) {
                if (level == 19 && size > 300000) {
                    continue; // keeps the test fast
                }
                LibzstdParams p;
                p.level = level;
                corpus.push_back(libzstdFrame(makeData(kind, size, seed++), p));
            }
        }
    }
    const std::vector<uint8_t> text = makeData(DataKind::text, 1 << 20, 1234);
    LibzstdParams checksum;
    checksum.checksum = true;
    corpus.push_back(libzstdFrame(text, checksum));
    LibzstdParams smallWindow; // not single-segment
    smallWindow.windowLog = 17;
    corpus.push_back(libzstdFrame(text, smallWindow));
    LibzstdParams rawLiterals;
    rawLiterals.rawLiterals = true;
    corpus.push_back(libzstdFrame(text, rawLiterals));
    LibzstdParams smallBlocks; // many blocks: treeless literals, repeat tables
    smallBlocks.flushEvery = 4096;
    corpus.push_back(libzstdFrame(text, smallBlocks));
    smallBlocks.level = 19;
    corpus.push_back(
            libzstdFrame(makeData(DataKind::text, 300000, 77), smallBlocks));
    LibzstdParams fast;
    fast.level = -5;
    corpus.push_back(libzstdFrame(text, fast));
    for (const int level : { 3, 19 }) {
        LibzstdParams p;
        p.level = level;
        corpus.push_back(libzstdFrame(rleLiteralData(256 * 1024), p));
        corpus.push_back(libzstdFrame(rleBlockData(), p));
    }
    const std::vector<uint8_t> bf16 = makeData(DataKind::bf16, 4 << 20, 4321);
    const std::vector<uint8_t> heavyData = literalHeavyData(1 << 20, 4322);
    LibzstdParams heavy;
    heavy.level = 3;
    corpus.push_back(libzstdFrame(bf16, heavy));
    corpus.push_back(libzstdFrame(heavyData, heavy));
    heavy.rawLiterals = true;
    corpus.push_back(libzstdFrame(bf16, heavy));
    corpus.push_back(libzstdFrame(heavyData, heavy));
    return corpus;
}

class ZstdDecodeTest : public ::testing::Test {
   protected:
    static void SetUpTestSuite()
    {
        corpus_ = new std::vector<HostFrame>(buildLibzstdCorpus());
    }
    static void TearDownTestSuite()
    {
        delete corpus_;
        corpus_ = nullptr;
    }
    static std::vector<HostFrame>* corpus_;
};

std::vector<HostFrame>* ZstdDecodeTest::corpus_ = nullptr;

void expectDecodesExactly(const std::vector<HostFrame>& frames)
{
    const GpuResult r = decodeOnGpu(frames, contentSizes(frames), true);
    ASSERT_FALSE(ZL_isError(r.report));
    for (size_t i = 0; i < frames.size(); ++i) {
        EXPECT_EQ(r.statuses[i], ZstdFrameStatus::ok)
                << "frame " << i << ": " << zstdFrameStatusName(r.statuses[i]);
        EXPECT_TRUE(r.outputs[i] == frames[i].content) << "frame " << i;
    }
}

TEST_F(ZstdDecodeTest, LibzstdFramesDecodeByteExact)
{
    for (const HostFrame& f : *corpus_) {
        std::vector<uint8_t> cpu;
        ASSERT_TRUE(
                test::decompressLibzstd(
                        f.frame.data(),
                        f.frame.size(),
                        f.magicless,
                        f.content.size(),
                        cpu));
    }
    expectDecodesExactly(*corpus_);
}

TEST_F(ZstdDecodeTest, CorpusCoversFormatFeatures)
{
    test::FrameFeatures f;
    for (const HostFrame& h : *corpus_) {
        ASSERT_TRUE(
                test::inspectFrame(
                        h.frame.data(), h.frame.size(), h.magicless, f));
    }
    EXPECT_GT(f.rawBlocks, 0u);
    EXPECT_GT(f.rleBlocks, 0u);
    EXPECT_GT(f.compressedBlocks, 0u);
    EXPECT_GT(f.rawLiterals, 0u);
    EXPECT_GT(f.rleLiterals, 0u);
    EXPECT_GT(f.huf1Stream, 0u);
    EXPECT_GT(f.huf4Streams, 0u);
    EXPECT_GT(f.treeless, 0u);
    EXPECT_GT(f.zeroSeqBlocks, 0u);
    EXPECT_GT(f.seqMode[0], 0u); // predefined
    EXPECT_GT(f.seqMode[1], 0u); // RLE
    EXPECT_GT(f.seqMode[2], 0u); // FSE-compressed
    EXPECT_GT(f.seqMode[3], 0u); // repeat
    EXPECT_GT(f.singleSegment, 0u);
    EXPECT_GT(f.windowDescriptor, 0u);
    EXPECT_GT(f.checksum, 0u);
    EXPECT_GT(f.multiBlockFrames, 0u);
    EXPECT_GT(f.literalHeavyBlocks, 0u);
}

TEST_F(ZstdDecodeTest, StandardFramesWithMagicDecode)
{
    std::vector<HostFrame> frames;
    for (size_t i = 0; i < corpus_->size(); i += 7) {
        HostFrame f = (*corpus_)[i];
        f.frame     = test::withMagic(f.frame);
        f.magicless = false;
        frames.push_back(std::move(f));
    }
    expectDecodesExactly(frames);
}

/// Random literal runs, each followed by a match of the same length from 1, 7,
/// or 4096 bytes back, for lengths on both sides of 32 and 256 bytes.
/// Literals take 7-bit values, so libzstd codes them with Huffman unless a
/// frame asks for raw literals.
std::vector<uint8_t> copyLimitData()
{
    std::mt19937_64 rng(11);
    std::vector<uint8_t> out(8192);
    for (uint8_t& b : out) {
        b = (uint8_t)(rng() & 0x7f);
    }
    for (const uint32_t len :
         { 30u, 31u, 32u, 33u, 34u, 255u, 256u, 257u, 258u, 600u }) {
        for (const uint32_t offset : { 1u, 7u, 4096u }) {
            for (uint32_t i = 0; i < len; ++i) {
                out.push_back((uint8_t)(rng() & 0x7f));
            }
            const size_t from = out.size() - offset;
            for (uint32_t i = 0; i < len; ++i) {
                const uint8_t b = out[from + i];
                out.push_back(b);
            }
        }
    }
    // 70 sequences of one literal and a 32-byte match at offset 7, then 70
    // with a 33-byte match. 32 of these sequences fill less than half the
    // window, so whole sub-batches of the first group take the window, and
    // those of the second group do not.
    for (const uint32_t len : { 32u, 33u }) {
        for (int k = 0; k < 70; ++k) {
            out.push_back((uint8_t)(rng() & 0x7f));
            const size_t from = out.size() - 7;
            for (uint32_t i = 0; i < len; ++i) {
                const uint8_t b = out[from + i];
                out.push_back(b);
            }
        }
    }
    return out;
}

// Protects the run-length limits of the execute stage: a literal run or a
// match of up to 256 bytes copies on one lane, a longer one on the whole warp,
// and only sub-batches whose runs are all 32 bytes or shorter use the window.
// The data has runs on both sides of each limit, and whole sub-batches of
// 32-byte and of 33-byte matches at a near offset. Its block has more than 32
// sequences, so the execute stage copies the literals, from Huffman-coded and
// from raw literal sections. It fails if a copy decodes a run at its limit
// wrongly, takes a run past its limit, or lets two runs of one sub-batch
// overlap when their lanes copy at the same time.
TEST(ZstdDecodeCopyTest, RunsAtTheCopyLimitsDecodeByteExact)
{
    const std::vector<uint8_t> data = copyLimitData();
    std::vector<HostFrame> frames;
    test::FrameFeatures huffman;
    test::FrameFeatures raw;
    for (const int level : { 1, 19 }) {
        LibzstdParams p;
        p.level = level;
        frames.push_back(libzstdFrame(data, p));
        p.rawLiterals = true;
        frames.push_back(libzstdFrame(data, p));
        for (const bool rawLiterals : { false, true }) {
            const HostFrame& f = frames[frames.size() - 2 + rawLiterals];
            ASSERT_TRUE(
                    test::inspectFrame(
                            f.frame.data(),
                            f.frame.size(),
                            f.magicless,
                            rawLiterals ? raw : huffman));
        }
    }
    ASSERT_EQ(huffman.literalHeavyBlocks + raw.literalHeavyBlocks, 0u);
    ASSERT_GE(huffman.huf1Stream + huffman.huf4Streams, 2u);
    ASSERT_EQ(raw.huf1Stream + raw.huf4Streams, 0u);

    expectDecodesExactly(frames);
}

TEST(ZstdDecodeOpenZLTest, OpenZLZstdStreamsDecodeByteExact)
{
    std::vector<HostFrame> frames;
    for (const int level : { 1, 6, 19 }) {
        for (HostFrame& f : test::openzlZstdFrames(
                     makeData(DataKind::text, 200000, level), 1, level)) {
            frames.push_back(std::move(f));
        }
        for (HostFrame& f : test::openzlZstdFrames(
                     makeData(DataKind::lowEntropyInts, 200000, level),
                     4,
                     level)) {
            frames.push_back(std::move(f));
        }
        for (HostFrame& f : test::openzlBf16DeconstructZstdFrames(
                     makeData(DataKind::bf16, 200000, level), level)) {
            frames.push_back(std::move(f));
        }
    }
    ASSERT_GE(frames.size(), 9u);
    test::FrameFeatures features;
    for (const HostFrame& f : frames) {
        ASSERT_TRUE(
                test::inspectFrame(
                        f.frame.data(), f.frame.size(), true, features));
    }
    // OpenZL's zstd encoder leaves the zstd content checksum off.
    EXPECT_EQ(features.checksum, 0u);
    expectDecodesExactly(frames);
}

/// zstdDecodeScratchBytes of @p frames, which reads only the content sizes.
size_t scratchBytesOf(const std::vector<HostFrame>& frames)
{
    std::vector<ZstdFrame> descs;
    for (const HostFrame& f : frames) {
        descs.push_back(
                ZstdFrame{ nullptr,
                           f.frame.size(),
                           nullptr,
                           f.content.size(),
                           f.magicless });
    }
    return zstdDecodeScratchBytes(descs);
}

TEST(ZstdDecodeScratchTest, EachFrameTakesTheScratchOfItsOwnSize)
{
    // Protects the per-frame scratch rule: a small frame takes the scratch of
    // its own size, also next to a large frame, and decodes in it on every
    // path. The test fails if every frame takes the budget of the largest
    // frame of the batch, which gives this batch about 64 times the scratch
    // of the large frame.
    const HostFrame large = libzstdFrame(
            makeData(DataKind::text, 1 << 20, 21), LibzstdParams{});
    std::vector<HostFrame> small;
    for (uint64_t seed = 0; seed < 63; ++seed) {
        small.push_back(libzstdFrame(
                makeData(DataKind::text, 1000, 100 + seed), LibzstdParams{}));
    }
    std::vector<HostFrame> batch = small;
    batch.insert(batch.begin() + 31, large);

    EXPECT_LE(
            scratchBytesOf(batch),
            scratchBytesOf({ large }) + scratchBytesOf(small));
    expectDecodesExactly(batch);
}

TEST(ZstdDecodeScratchTest, FrameWithMoreBlocksThanItsBudgetDecodes)
{
    // Protects the fallback of a valid frame that has more blocks than the
    // budget of its own size: the warp-per-frame kernel decodes it, and the
    // frames after it keep their blocks. The test fails if the scan writes
    // past the blocks of the frame, or loses the frame.
    LibzstdParams oneBlockPer64Bytes;
    oneBlockPer64Bytes.flushEvery = 64;
    const HostFrame manyBlocks    = libzstdFrame(
            makeData(DataKind::text, 4096, 31), oneBlockPer64Bytes);
    test::FrameFeatures features;
    ASSERT_TRUE(
            test::inspectFrame(
                    manyBlocks.frame.data(),
                    manyBlocks.frame.size(),
                    true,
                    features));
    ASSERT_GT(
            features.maxBlocksInFrame,
            zstdFrameScratchBudget(manyBlocks.content.size()).blocks);
    const HostFrame large = libzstdFrame(
            makeData(DataKind::text, 1 << 20, 32), LibzstdParams{});
    const HostFrame small =
            libzstdFrame(makeData(DataKind::text, 1000, 33), LibzstdParams{});

    expectDecodesExactly({ small, manyBlocks, small, large, small });
}

/// A magicless frame header with the given descriptor, window byte, and
/// content-size field, followed by one empty raw last block.
HostFrame handMadeFrame(
        uint8_t fhd,
        const std::vector<uint8_t>& afterDescriptor,
        size_t contentSize)
{
    HostFrame f;
    f.frame.push_back(fhd);
    f.frame.insert(
            f.frame.end(), afterDescriptor.begin(), afterDescriptor.end());
    f.frame.insert(
            f.frame.end(), { 0x01, 0x00, 0x00 }); // last raw block, size 0
    f.content.assign(contentSize, 0);
    f.magicless = true;
    return f;
}

TEST(ZstdDecodeErrorTest, UnsupportedAndMalformedFramesReportStatus)
{
    const std::vector<uint8_t> data = makeData(DataKind::text, 5000, 3);
    LibzstdParams p;
    const HostFrame valid = libzstdFrame(data, p);
    ASSERT_EQ(valid.frame[0] & 0x23, 0x20); // single segment, no dictionary ID

    std::vector<HostFrame> frames;
    std::vector<ZstdFrameStatus> expected;
    std::vector<size_t> dstSizes;
    auto add = [&](HostFrame f, ZstdFrameStatus s, size_t dstSize) {
        frames.push_back(std::move(f));
        expected.push_back(s);
        dstSizes.push_back(dstSize);
    };

    // A one-byte dictionary ID after the descriptor of a single-segment frame.
    HostFrame dict = valid;
    dict.frame[0] |= 1;
    dict.frame.insert(dict.frame.begin() + 1, 0x2A);
    add(dict, ZstdFrameStatus::unsupportedDictionary, data.size());

    HostFrame skippable;
    skippable.frame     = { 0x50, 0x2A, 0x4D, 0x18, 4, 0, 0, 0, 1, 2, 3, 4 };
    skippable.magicless = false;
    add(skippable, ZstdFrameStatus::unsupportedSkippableFrame, 0);

    LibzstdParams noSize;
    noSize.contentSize = false;
    add(libzstdFrame(data, noSize),
        ZstdFrameStatus::unsupportedUnknownContentSize,
        data.size());

    // 8-byte all-ones content size is ZSTD_CONTENTSIZE_UNKNOWN in libzstd;
    // fails if parseFrameHeader reports contentSizeMismatch instead.
    add(handMadeFrame(
                0xE0, { 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF }, 0),
        ZstdFrameStatus::unsupportedUnknownContentSize,
        0);

    // Window log 32: exponent 22. A 2-byte content size of 256 + 0.
    add(handMadeFrame(0x40, { 22 << 3, 0, 0 }, 256),
        ZstdFrameStatus::unsupportedWindowSize,
        256);

    add(valid, ZstdFrameStatus::contentSizeMismatch, data.size() + 1);

    HostFrame trailing = valid;
    trailing.frame.push_back(0);
    add(trailing, ZstdFrameStatus::trailingBytes, data.size());

    HostFrame reserved = valid;
    reserved.frame[0] |= 0x08;
    add(reserved, ZstdFrameStatus::corruption, data.size());

    HostFrame wrongMagic = valid;
    wrongMagic.frame     = test::withMagic(valid.frame);
    wrongMagic.frame[0] ^= 1;
    wrongMagic.magicless = false;
    add(wrongMagic, ZstdFrameStatus::corruption, data.size());

    // Empty frames: content size 0 with an empty raw block.
    add(handMadeFrame(0x20, { 0 }, 0), ZstdFrameStatus::ok, 0);

    const GpuResult r = decodeOnGpu(frames, dstSizes, false);
    ASSERT_FALSE(ZL_isError(r.report));
    for (size_t i = 0; i < frames.size(); ++i) {
        EXPECT_EQ(r.statuses[i], expected[i])
                << "case " << i << ": got "
                << zstdFrameStatusName(r.statuses[i]);
    }
}

/// Appends Huffman codes LSB first, as libzstd's bit container does.
struct BitWriter {
    std::vector<uint8_t> bytes;
    uint64_t acc = 0;
    int accBits  = 0;

    void add(uint32_t value, int nbBits)
    {
        acc |= (uint64_t)value << accBits;
        accBits += nbBits;
        while (accBits >= 8) {
            bytes.push_back((uint8_t)acc);
            acc >>= 8;
            accBits -= 8;
        }
    }

    std::vector<uint8_t> finish()
    {
        add(1, 1); // end mark
        if (accBits > 0) {
            bytes.push_back((uint8_t)acc);
        }
        return bytes;
    }
};

/**
 * Huffman literals with table log 12, which libzstd accepts but never writes.
 * Symbol k has weight k for k >= 2, and symbols 0 and 1 have weight 1, so the
 * codes are 1 (1 bit) for symbol 12 down to 1 and 0 (12 bits) for 1 and 0.
 */
HostFrame huffmanLog12Frame(size_t numLiterals)
{
    std::mt19937_64 rng(3);
    std::geometric_distribution<int> pick(0.45);
    std::vector<uint8_t> literals(numLiterals);
    for (uint8_t& l : literals) {
        l = (uint8_t)(12 - std::min(pick(rng), 12));
    }
    BitWriter bw;
    for (size_t i = numLiterals; i-- > 0;) {
        const int k = literals[i];
        bw.add(k == 0 ? 0u : 1u, k <= 1 ? 12 : 13 - k);
    }
    const std::vector<uint8_t> stream = bw.finish();
    // Direct weights of symbols 0..11; the weight of symbol 12 is implied.
    const std::vector<uint8_t> tree = { 127 + 12, 0x11, 0x23, 0x45,
                                        0x67,     0x89, 0xAB };
    const uint32_t cSize            = (uint32_t)(tree.size() + stream.size());
    const uint32_t litHdr =
            2 | (0 << 2) | ((uint32_t)numLiterals << 4) | (cSize << 14);
    std::vector<uint8_t> block = { (uint8_t)litHdr,
                                   (uint8_t)(litHdr >> 8),
                                   (uint8_t)(litHdr >> 16) };
    block.insert(block.end(), tree.begin(), tree.end());
    block.insert(block.end(), stream.begin(), stream.end());
    block.push_back(0); // no sequences
    HostFrame f;
    const uint32_t fcs = (uint32_t)numLiterals - 256;
    f.frame            = { 0x60,
                           (uint8_t)fcs,
                           (uint8_t)(fcs >> 8) }; // single segment, 2-byte size
    const uint32_t bh  = 1 | (2 << 1) | ((uint32_t)block.size() << 3);
    f.frame.insert(
            f.frame.end(),
            { (uint8_t)bh, (uint8_t)(bh >> 8), (uint8_t)(bh >> 16) });
    f.frame.insert(f.frame.end(), block.begin(), block.end());
    f.content   = literals;
    f.magicless = true;
    return f;
}

TEST(ZstdDecodeErrorTest, TrailingFramesDecodeWhereLibzstdDecodesThem)
{
    // Core gives libzstd the stream from the first frame on, with an output
    // of exactly the first frame's content, and libzstd checks checksums.
    // libzstd then decodes the stream only if every later frame decodes to no
    // bytes. Each case appends bytes to a valid frame, and names whether
    // libzstd decodes the result. Every path must decode a case that libzstd
    // decodes, and report one that libzstd rejects. This fails if a path
    // reports trailing frames that libzstd decodes, or accepts trailing bytes
    // that libzstd rejects.
    struct Case {
        const char* name;
        bool magicless;
        std::vector<uint8_t> tail;
        bool libzstdDecodes;
    };
    const auto join = [](std::initializer_list<std::vector<uint8_t>> parts) {
        std::vector<uint8_t> out;
        for (const std::vector<uint8_t>& part : parts) {
            out.insert(out.end(), part.begin(), part.end());
        }
        return out;
    };
    const std::vector<uint8_t> data = makeData(DataKind::text, 5000, 3);
    LibzstdParams p;
    const HostFrame valid = libzstdFrame(data, p);
    const std::vector<uint8_t> ones(8, 0xFF);
    // Single-segment frames of content size 0, with an empty last raw block.
    const std::vector<uint8_t> empty{ 0x20, 0x00, 0x01, 0x00, 0x00 };
    const std::vector<uint8_t> emptyChecksum{ 0x24, 0x00, 0x01, 0x00, 0x00,
                                              0x99, 0xE9, 0xD8, 0x51 };
    // Frames with a 1 KiB window and no content size, and one last compressed
    // block of the given header and content.
    const auto compressed = [&](std::vector<uint8_t> block) {
        const uint32_t header = 1 | (2 << 1) | ((uint32_t)block.size() << 3);
        return join(
                { { 0x00, 0x00 },
                  { (uint8_t)header,
                    (uint8_t)(header >> 8),
                    (uint8_t)(header >> 16) },
                  block });
    };
    // Huffman literals of size 0 with the tree of weights 2 and 1 and a
    // stream that holds only its end mark, and treeless literals of size 0.
    const std::vector<uint8_t> hufEmpty{ 0x02, 0xC0, 0x00, 0x81,
                                         0x21, 0x01, 0x00 };
    const std::vector<uint8_t> treelessEmpty{ 0x03, 0x40, 0x00, 0x01, 0x00 };
    std::vector<uint8_t> hufThenTreeless = compressed(hufEmpty);
    hufThenTreeless[2] &= ~1; // not the last block
    hufThenTreeless.insert(hufThenTreeless.end(), { 0x2D, 0x00, 0x00 });
    hufThenTreeless.insert(
            hufThenTreeless.end(), treelessEmpty.begin(), treelessEmpty.end());
    const std::vector<uint8_t> magic{ 0x28, 0xB5, 0x2F, 0xFD };
    const std::vector<Case> cases{
        { "empty frame", true, empty, true },
        { "two empty frames", true, join({ empty, empty }), true },
        { "checksum of no bytes", true, emptyChecksum, true },
        { "wrong checksum",
          true,
          { 0x24, 0x00, 0x01, 0x00, 0x00, 0x98, 0xE9, 0xD8, 0x51 },
          false },
        { "empty RLE block",
          true,
          { 0x20, 0x00, 0x03, 0x00, 0x00, 0x61 },
          true },
        { "window log 27", true, { 0x00, 0x88, 0x01, 0x00, 0x00 }, true },
        { "window log 31", true, { 0x00, 0xA8, 0x01, 0x00, 0x00 }, true },
        { "window log 32", true, { 0x00, 0xB0, 0x01, 0x00, 0x00 }, false },
        { "dictionary ID 0", true, { 0x21, 0, 0, 0x01, 0x00, 0x00 }, true },
        { "dictionary ID 5", true, { 0x21, 5, 0, 0x01, 0x00, 0x00 }, false },
        { "unknown size",
          true,
          join({ { 0xC0, 0x00 }, ones, { 0x01, 0x00, 0x00 } }),
          true },
        { "unknown size, single segment",
          true,
          join({ { 0xE0 }, ones, { 0x01, 0x00, 0x00 } }),
          true },
        { "4-byte content size 2^32 - 1",
          true,
          { 0x80, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x01, 0x00, 0x00 },
          false },
        { "2-byte compressed block", true, compressed({ 0x00, 0x00 }), true },
        { "2-byte raw literals header",
          true,
          compressed({ 0x04, 0x00, 0x00 }),
          true },
        { "RLE literals", true, compressed({ 0x01, 0x61, 0x00 }), true },
        { "2-byte sequence count",
          true,
          compressed({ 0x00, 0x80, 0x00 }),
          true },
        { "RLE literals, 2-byte sequence count",
          true,
          compressed({ 0x01, 0x61, 0x80, 0x00 }),
          true },
        { "Huffman literals", true, compressed(hufEmpty), true },
        { "Huffman, then treeless literals", true, hufThenTreeless, true },
        // A single-segment frame has a window of its content size. So no
        // compressed block fits in a frame of content size 0, and a frame of
        // unknown size takes blocks up to the largest block size, 128 KiB.
        { "compressed block, no window",
          true,
          { 0x20, 0x00, 0x15, 0x00, 0x00, 0x00, 0x00 },
          false },
        { "compressed block, unknown size, single segment",
          true,
          join({ { 0xE0 }, ones, { 0x15, 0x00, 0x00, 0x00, 0x00 } }),
          true },
        { "treeless literals without a tree",
          true,
          compressed(treelessEmpty),
          false },
        // Weights 3 and 1 leave a remainder that is not a power of 2.
        { "invalid Huffman tree",
          true,
          compressed({ 0x02, 0xC0, 0x00, 0x81, 0x31, 0x01, 0x00 }),
          false },
        { "Huffman stream with bits after its end mark",
          true,
          compressed({ 0x02, 0xC0, 0x00, 0x81, 0x21, 0x03, 0x00 }),
          false },
        // Four streams need at least 6 literals.
        { "Huffman literals in four streams",
          true,
          compressed({ 0x06, 0xC0, 0x00, 0x81, 0x21, 0x01, 0x00 }),
          false },
        { "one sequence", true, compressed({ 0x00, 0x01 }), false },
        { "byte after the sequence count",
          true,
          compressed({ 0x00, 0x00, 0x00 }),
          false },
        { "frame with content", true, valid.frame, false },
        { "one zero byte", true, { 0x00 }, false },
        { "skippable frame",
          false,
          { 0x50, 0x2A, 0x4D, 0x18, 4, 0, 0, 0, 1, 2, 3, 4 },
          true },
        { "empty skippable frame",
          false,
          { 0x5F, 0x2A, 0x4D, 0x18, 0, 0, 0, 0 },
          true },
        { "empty frame with a magic number",
          false,
          join({ magic, empty }),
          true },
        { "empty frame without a magic number", false, empty, false },
        { "3 bytes of a magic number", false, { 0x28, 0xB5, 0x2F }, false },
        { "skippable frame larger than the stream",
          false,
          { 0x50, 0x2A, 0x4D, 0x18, 0xFF, 0xFF, 0xFF, 0xFF },
          false },
    };
    std::vector<HostFrame> frames;
    for (const Case& c : cases) {
        HostFrame f = valid;
        if (!c.magicless) {
            f.frame     = test::withMagic(valid.frame);
            f.magicless = false;
        }
        f.frame.insert(f.frame.end(), c.tail.begin(), c.tail.end());
        frames.push_back(std::move(f));
    }
    const std::vector<size_t> dstSizes(frames.size(), data.size());

    // decodeOnGpu runs every path and requires them to agree.
    const GpuResult r = decodeOnGpu(frames, dstSizes, false);

    ASSERT_FALSE(ZL_isError(r.report));
    for (size_t i = 0; i < frames.size(); ++i) {
        std::vector<uint8_t> cpu;
        const bool cpuOk = test::decompressLibzstdWithChecksums(
                frames[i].frame.data(),
                frames[i].frame.size(),
                frames[i].magicless,
                data.size(),
                cpu);
        ASSERT_EQ(cpuOk, cases[i].libzstdDecodes) << cases[i].name;
        EXPECT_EQ(r.statuses[i] == ZstdFrameStatus::ok, cpuOk) << cases[i].name;
        if (cpuOk) {
            EXPECT_TRUE(r.outputs[i] == data) << cases[i].name;
        }
    }
}

/// Builds a standard zstd frame of 4 bytes `{0, 1, 2, 3}` whose Huffman
/// weights are FSE-compressed with @p tableLog (5 or 6) and @p lastSymbol
/// (>= 3). The FSE table gives weight 1 count (2^tableLog - 1) and @p
/// lastSymbol count -1, and the bitstream visits only weight 1, decoding
/// weights {1, 1, 1} (+ implied 1 = a valid 4-symbol tree).
std::vector<uint8_t> hufWeightBoundaryFrame(int tableLog, int lastSymbol)
{
    std::vector<uint8_t> ncount;
    uint64_t bitBuf = 0;
    int bitCnt      = 0;
    auto putBits    = [&](uint32_t val, int n) {
        bitBuf |= uint64_t{ val } << bitCnt;
        bitCnt += n;
        while (bitCnt >= 8) {
            ncount.push_back(static_cast<uint8_t>(bitBuf & 0xFF));
            bitBuf >>= 8;
            bitCnt -= 8;
        }
    };
    const int threshold = 1 << tableLog;
    const int max0      = threshold - 2; // 2*threshold - 1 - (threshold + 1)
    // Header: tableLog - 5 (4 bits).
    putBits(static_cast<uint32_t>(tableLog - 5), 4);
    // Symbol 0: count 0 (c = 1 < max0) in tableLog bits, then 0 zero repeats.
    putBits(1u, tableLog);
    putBits(0u, 2);
    // Symbol 1: count (threshold - 1), c = threshold >= max0 -> threshold +
    // max0 in (tableLog + 1) bits. Remaining becomes 2 (nbBits = 2, max = 1).
    putBits(static_cast<uint32_t>(threshold + max0), tableLog + 1);
    // Symbol 2: count 0 (c = 1 >= max(1), < threshold(2)) in 2 bits.
    putBits(1u, 2);
    // Skip (lastSymbol - 3) zero symbols in 2-bit repeat chunks.
    int zeros = lastSymbol - 3;
    while (zeros >= 3) {
        putBits(3u, 2);
        zeros -= 3;
    }
    putBits(static_cast<uint32_t>(zeros), 2);
    // Symbol lastSymbol: count -1 (c = 0 < max(1)) in 1 bit. Remaining = 1.
    putBits(0u, 1);
    if (bitCnt > 0) {
        ncount.push_back(static_cast<uint8_t>(bitBuf & 0xFF));
    }

    // 2-state backward FSE weight stream: state1 = 1, state2 = 0, sentinel 1.
    // Read order from MSB is state1 (tableLog bits), then state2 (tableLog
    // bits).
    const uint64_t fseVal = (uint64_t{ 1 } << (2 * tableLog))
            | (uint64_t{ 1 } << tableLog) | uint64_t{ 0 };
    const size_t fseBytes = (2 * static_cast<size_t>(tableLog) + 1 + 7) / 8;
    std::vector<uint8_t> tree;
    tree.push_back(static_cast<uint8_t>(ncount.size() + fseBytes));
    tree.insert(tree.end(), ncount.begin(), ncount.end());
    for (size_t i = 0; i < fseBytes; ++i) {
        tree.push_back(static_cast<uint8_t>((fseVal >> (8 * i)) & 0xFF));
    }

    // 4-symbol canonical Huffman codes (tableLog = 2): 0->00, 1->01, 2->10,
    // 3->11. 16 copies of {0, 1, 2, 3} = 64 literals in 16 payload bytes +
    // sentinel 1, so litCSize < litRegen even for the 10-byte tableLog-5 NCount
    // header.
    std::vector<uint8_t> hufPayload(16, 0x1Bu);
    hufPayload.push_back(0x01u);
    const size_t litCSize = tree.size() + hufPayload.size();
    const uint32_t lhc    = 2u | (0u << 2) | (64u << 4)
            | (static_cast<uint32_t>(litCSize) << 14);
    std::vector<uint8_t> block;
    block.push_back(static_cast<uint8_t>(lhc & 0xFF));
    block.push_back(static_cast<uint8_t>((lhc >> 8) & 0xFF));
    block.push_back(static_cast<uint8_t>((lhc >> 16) & 0xFF));
    block.insert(block.end(), tree.begin(), tree.end());
    block.insert(block.end(), hufPayload.begin(), hufPayload.end());
    block.push_back(0u); // 0 sequences

    // Standard zstd frame: magic, FHD = 0x20 (single segment, 1-byte FCS = 4),
    // last compressed block.
    std::vector<uint8_t> frame = { 0x28, 0xB5, 0x2F, 0xFD, 0x20, 64u };
    const uint32_t bh =
            1u | (2u << 1) | (static_cast<uint32_t>(block.size()) << 3);
    frame.push_back(static_cast<uint8_t>(bh & 0xFF));
    frame.push_back(static_cast<uint8_t>((bh >> 8) & 0xFF));
    frame.push_back(static_cast<uint8_t>((bh >> 16) & 0xFF));
    frame.insert(frame.end(), block.begin(), block.end());
    return frame;
}

TEST(ZstdDecodeHuffmanTest, WeightNCountWorkspaceLimitMatchesLibzstd)
{
    // Protects parity with libzstd's HUF_READ_STATS_WORKSPACE_SIZE check in
    // FSE_decompress_wksp_body: at tableLog 6 libzstd accepts lastSymbol 11
    // and rejects 12; at tableLog 5 it accepts 91 and rejects 92. This fails
    // if the GPU accepts a malformed Huffman weight distribution that libzstd
    // rejects, or rejects one that libzstd decodes.
    struct Case {
        int tableLog;
        int lastSymbol;
        bool expectOk;
    };
    std::vector<uint8_t> expected;
    for (int i = 0; i < 16; ++i) {
        expected.insert(expected.end(), { 0, 1, 2, 3 });
    }
    for (const Case c : { Case{ 6, 11, true },
                          Case{ 6, 12, false },
                          Case{ 5, 91, true },
                          Case{ 5, 92, false } }) {
        const std::vector<uint8_t> frame =
                hufWeightBoundaryFrame(c.tableLog, c.lastSymbol);
        std::vector<uint8_t> cpu;
        const bool cpuOk = test::decompressLibzstd(
                frame.data(), frame.size(), false, expected.size(), cpu);
        ASSERT_EQ(cpuOk, c.expectOk)
                << "tableLog=" << c.tableLog << " lastSymbol=" << c.lastSymbol;
        if (c.expectOk) {
            ASSERT_EQ(cpu, expected);
        }
        const HostFrame hf{ frame, expected, false };
        const GpuResult gpu = decodeOnGpu({ hf }, { expected.size() }, false);
        ASSERT_FALSE(ZL_isError(gpu.report));
        if (c.expectOk) {
            EXPECT_EQ(gpu.statuses[0], ZstdFrameStatus::ok)
                    << "tableLog=" << c.tableLog
                    << " lastSymbol=" << c.lastSymbol;
            EXPECT_EQ(gpu.outputs[0], expected)
                    << "tableLog=" << c.tableLog
                    << " lastSymbol=" << c.lastSymbol;
        } else {
            EXPECT_NE(gpu.statuses[0], ZstdFrameStatus::ok)
                    << "tableLog=" << c.tableLog
                    << " lastSymbol=" << c.lastSymbol;
        }
    }
}

TEST(ZstdDecodeHuffmanTest, TableLog12UsesCanonicalDecode)
{
    const HostFrame f = huffmanLog12Frame(1000);
    std::vector<uint8_t> cpu;
    ASSERT_TRUE(
            test::decompressLibzstd(
                    f.frame.data(),
                    f.frame.size(),
                    true,
                    f.content.size(),
                    cpu));
    ASSERT_TRUE(cpu == f.content);
    expectDecodesExactly({ f });
}

TEST(ZstdDecodeErrorTest, EveryPathReportsAFrameThatFailsAlone)
{
    // Each batch holds a valid frame and one frame that fails. The failing
    // frames fail in different stages: a header that the scan accepts with a
    // content size that the blocks do not fill, and random byte changes in
    // frames of sequences, Huffman literals, and long matches, which most
    // often fail after the scan. decodeOnGpu decodes each batch with every
    // path, and expectFailureWordMatchesStatuses then requires the word to
    // name the failed frame. This fails if a stage that these frames reach
    // writes a failed status without a report. Random changes do not reach
    // every stage, so a stage that they miss is not covered.
    std::mt19937_64 rng(7);
    std::vector<HostFrame> sources;
    for (const DataKind kind : { DataKind::text, DataKind::lowEntropyInts }) {
        LibzstdParams p;
        p.level = 19;
        sources.push_back(libzstdFrame(makeData(kind, 70000, 5), p));
    }
    LibzstdParams literalHeavy;
    literalHeavy.level = 3;
    sources.push_back(libzstdFrame(literalHeavyData(200000, 5), literalHeavy));
    const HostFrame& valid = sources.front();
    std::vector<std::pair<HostFrame, size_t>> failing{
        { handMadeFrame(0x20, { 5 }, 5), 5 },
    };
    for (const HostFrame& source : sources) {
        for (int k = 0; k < 12; ++k) {
            HostFrame f = source;
            f.frame[rng() % f.frame.size()] ^= (uint8_t)(1 + rng() % 255);
            failing.emplace_back(std::move(f), source.content.size());
        }
    }
    size_t failed = 0;
    for (const auto& [frame, dstSize] : failing) {
        const GpuResult r = decodeOnGpu(
                { valid, frame }, { valid.content.size(), dstSize }, false);

        ASSERT_FALSE(ZL_isError(r.report));
        EXPECT_EQ(r.statuses[0], ZstdFrameStatus::ok);
        failed += r.statuses[1] != ZstdFrameStatus::ok ? 1 : 0;
    }
    EXPECT_GT(failed, failing.size() / 2);
}

TEST(ZstdDecodeErrorTest, TruncatedFramesAreRejected)
{
    std::vector<HostFrame> frames;
    std::vector<size_t> dstSizes;
    for (const DataKind kind : { DataKind::text, DataKind::lowEntropyInts }) {
        LibzstdParams p;
        p.level              = 19;
        const HostFrame full = libzstdFrame(makeData(kind, 3000, 5), p);
        for (size_t len = 0; len < full.frame.size(); ++len) {
            HostFrame f = full;
            f.frame.resize(len);
            frames.push_back(std::move(f));
            dstSizes.push_back(full.content.size());
        }
    }
    const GpuResult r = decodeOnGpu(frames, dstSizes, false);
    ASSERT_FALSE(ZL_isError(r.report));
    for (size_t i = 0; i < frames.size(); ++i) {
        EXPECT_NE(r.statuses[i], ZstdFrameStatus::ok) << "prefix " << i;
    }
}

TEST(ZstdDecodeErrorTest, CorruptFramesNeverDecodeWhereLibzstdFails)
{
    std::mt19937_64 rng(42);
    std::vector<HostFrame> frames;
    std::vector<size_t> dstSizes;
    const auto addCorruptCopies = [&](const HostFrame& full) {
        for (int k = 0; k < 150; ++k) {
            HostFrame f     = full;
            const int flips = 1 + (int)(rng() % 3);
            for (int j = 0; j < flips; ++j) {
                f.frame[rng() % f.frame.size()] ^= (uint8_t)(1 + rng() % 255);
            }
            frames.push_back(std::move(f));
            dstSizes.push_back(full.content.size());
        }
    };
    for (const DataKind kind : { DataKind::text,
                                 DataKind::lowEntropyInts,
                                 DataKind::highlyCompressible }) {
        for (const int level : { 1, 19 }) {
            LibzstdParams p;
            p.level = level;
            addCorruptCopies(libzstdFrame(makeData(kind, 70000, 11), p));
        }
    }
    for (const int level : { 3, 19 }) {
        LibzstdParams p;
        p.level              = level;
        const HostFrame full = libzstdFrame(literalHeavyData(200000, 11), p);
        if (level == 3) {
            test::FrameFeatures features;
            ASSERT_TRUE(
                    test::inspectFrame(
                            full.frame.data(),
                            full.frame.size(),
                            true,
                            features));
            EXPECT_GT(features.literalHeavyBlocks, 0u);
        }
        addCorruptCopies(full);
    }
    const GpuResult r = decodeOnGpu(frames, dstSizes, false);
    ASSERT_FALSE(ZL_isError(r.report));
    size_t gpuOk = 0;
    for (size_t i = 0; i < frames.size(); ++i) {
        if (r.statuses[i] != ZstdFrameStatus::ok) {
            continue;
        }
        ++gpuOk;
        std::vector<uint8_t> cpu;
        const bool cpuOk = test::decompressLibzstd(
                frames[i].frame.data(),
                frames[i].frame.size(),
                true,
                dstSizes[i],
                cpu);
        EXPECT_TRUE(cpuOk) << "the GPU accepted frame " << i
                           << " but libzstd did not";
        if (cpuOk) {
            EXPECT_TRUE(cpu == r.outputs[i]) << "frame " << i;
        }
    }
    RecordProperty("gpu_ok_corrupt_frames", (int)gpuOk);
}

TEST(ZstdDecodeApiTest, EmptyBatchSucceeds)
{
    EXPECT_FALSE(ZL_isError(decodeZstdFramesCuda(
            {}, nullptr, FailureOutputs{}, nullptr, 0, 0)));
}

TEST(ZstdDecodeApiTest, SmallScratchIsRejected)
{
    const ZstdFrame frame{ nullptr, 0, nullptr, 0, true };
    const std::vector<ZstdFrame> frames(3, frame);
    const DevicePtr<uint8_t> scratch_d = deviceAlloc<uint8_t>(1024);
    const DevicePtr<ZstdFrameStatus> statuses_d =
            deviceAlloc<ZstdFrameStatus>(3);
    const DevicePtr<uint64_t> failure_d = deviceAlloc<uint64_t>(1);
    const DevicePtr<uint64_t> reports_d =
            deviceAlloc<uint64_t>(reportsWordsOf(frames.size()));
    FailureOutputs failure = testkit::withUnreadFrameStatuses(failure_d.get());
    failure.reports_d      = reports_d.get();
    const ZL_Report r      = decodeZstdFramesCuda(
            frames, statuses_d.get(), failure, scratch_d.get(), 8, 0);
    ASSERT_TRUE(ZL_isError(r));
    EXPECT_EQ(ZL_errorCode(r), ZL_ErrorCode_internalBuffer_tooSmall);
}

TEST(ZstdDecodeTwoWarpTest,
     AutomaticPathFallsBackWhenDeviceSharedMemoryIsTooSmall)
{
    // Protects automatic two-warp dispatch on devices whose opt-in dynamic
    // shared memory cannot hold TwoWarpSmem, while keeping explicit forced
    // two-warp selection unchanged. Fails if automatic picks two-warp below
    // the shared-memory requirement or if forced two-warp silently falls back.
    const int needed = static_cast<int>(zstd::twoWarpSmemBytesForTesting());
    ASSERT_GT(needed, 0);
    EXPECT_TRUE(
            zstd::shouldUseTwoWarpForTesting(
                    zstd::DecodePath::automatic, 1, 1024, 108, 8, needed));
    EXPECT_FALSE(
            zstd::shouldUseTwoWarpForTesting(
                    zstd::DecodePath::automatic, 1, 1024, 108, 8, needed - 1));
    EXPECT_FALSE(
            zstd::shouldUseTwoWarpForTesting(
                    zstd::DecodePath::automatic, 1, 1024, 108, 8, 0));
    EXPECT_TRUE(
            zstd::shouldUseTwoWarpForTesting(
                    zstd::DecodePath::twoWarp, 1, 1024, 108, 8, needed - 1));
    EXPECT_FALSE(
            zstd::shouldUseTwoWarpForTesting(
                    zstd::DecodePath::pipeline, 1, 1024, 108, 8, needed));
    EXPECT_FALSE(
            zstd::shouldUseTwoWarpForTesting(
                    zstd::DecodePath::warpPerFrame, 1, 1024, 108, 8, needed));
}

TEST(ZstdDecodeTwoWarpTest, LaunchesKeepTheSharedMemoryLimitOfTheDevice)
{
    // The shared-memory limit applies to every launch: see launchTwoWarp.
    int device = 0;
    int optin  = 0;
    ZL_CUDA_CHECK(cudaGetDevice(&device));
    ZL_CUDA_CHECK(cudaDeviceGetAttribute(
            &optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    const HostFrame frame =
            libzstdFrame(makeData(DataKind::text, 1000, 3), LibzstdParams{});
    std::vector<int> limits;

    zstd::setDecodePathForTesting(zstd::DecodePath::twoWarp);
    for (const size_t numFrames : { 1, 300 }) {
        const std::vector<HostFrame> frames(numFrames, frame);
        const GpuResult result =
                decodeOnGpuWith(frames, contentSizes(frames), false);
        EXPECT_FALSE(ZL_isError(result.report)) << numFrames << " frames";
        cudaFuncAttributes attributes{};
        ZL_CUDA_CHECK(zstd::getTwoWarpKernelAttributesForTesting(attributes));
        limits.push_back(attributes.maxDynamicSharedSizeBytes);
    }
    zstd::setDecodePathForTesting(zstd::DecodePath::automatic);

    EXPECT_EQ(limits, (std::vector<int>{ optin, optin }));
}

void CUDART_CB holdStream(void*)
{
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
}

struct PinnedFree {
    void operator()(ZstdFrame* frames) const
    {
        cudaFreeHost(frames);
    }
};

struct StreamDestroy {
    void operator()(cudaStream_t stream) const
    {
        cudaStreamDestroy(stream);
    }
};

TEST(ZstdDecodeApiTest, PinnedDescriptorsCanBeReusedOnReturn)
{
    // The busy stream delays a copy from pinned memory until after the caller
    // zeroes the descriptor.
    const HostFrame frame =
            libzstdFrame(makeData(DataKind::text, 100000, 3), LibzstdParams{});
    const DevicePtr<uint8_t> src_d = deviceAlloc<uint8_t>(frame.frame.size());
    ZL_CUDA_CHECK(cudaMemcpy(
            src_d.get(),
            frame.frame.data(),
            frame.frame.size(),
            cudaMemcpyHostToDevice));
    const DevicePtr<uint8_t> dst_d = deviceAlloc<uint8_t>(frame.content.size());
    ZstdFrame* pinned              = nullptr;
    ZL_CUDA_CHECK(cudaMallocHost(&pinned, sizeof(ZstdFrame)));
    const std::unique_ptr<ZstdFrame, PinnedFree> pinnedOwner{ pinned };
    *pinned = ZstdFrame{ src_d.get(),
                         frame.frame.size(),
                         dst_d.get(),
                         frame.content.size(),
                         frame.magicless };
    const poly::span<const ZstdFrame> frames{ pinned, 1 };
    const DevicePtr<ZstdFrameStatus> status_d = deviceAlloc<ZstdFrameStatus>(1);
    const DevicePtr<uint64_t> failure_d       = deviceAlloc<uint64_t>(1);
    const size_t scratchBytes                 = zstdDecodeScratchBytes(frames);
    const DevicePtr<uint8_t> scratch_d = deviceAlloc<uint8_t>(scratchBytes);
    cudaStream_t stream                = nullptr;
    ZL_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const std::unique_ptr<CUstream_st, StreamDestroy> streamOwner{ stream };
    ZL_CUDA_CHECK(
            cudaMemsetAsync(failure_d.get(), 0, sizeof(uint64_t), stream));
    const DevicePtr<uint64_t> reports_d =
            deviceAlloc<uint64_t>(reportsWordsOf(1));
    ZL_CUDA_CHECK(cudaMemset(
            reports_d.get(), 0xFF, reportsWordsOf(1) * sizeof(uint64_t)));
    // withUnreadFrameStatuses waits for the device, so the test takes it
    // before the stream is busy. Both decodes get a valid frame, so they can
    // share it.
    FailureOutputs failure = testkit::withUnreadFrameStatuses(failure_d.get());
    failure.reports_d      = reports_d.get();
    // The first launch of a kernel can load its module, and loading can wait
    // for the device. A first decode loads them before the stream is busy.
    ASSERT_FALSE(ZL_isError(decodeZstdFramesCuda(
            frames,
            status_d.get(),
            failure,
            scratch_d.get(),
            scratchBytes,
            stream)));
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream));
    ZL_CUDA_CHECK(
            cudaMemsetAsync(dst_d.get(), 0, frame.content.size(), stream));
    ZL_CUDA_CHECK(cudaLaunchHostFunc(stream, holdStream, nullptr));

    const ZL_Report r = decodeZstdFramesCuda(
            frames,
            status_d.get(),
            failure,
            scratch_d.get(),
            scratchBytes,
            stream);
    *pinned = ZstdFrame{};
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream));

    ASSERT_FALSE(ZL_isError(r));
    ZstdFrameStatus status{};
    ZL_CUDA_CHECK(cudaMemcpy(
            &status, status_d.get(), sizeof(status), cudaMemcpyDeviceToHost));
    EXPECT_EQ(status, ZstdFrameStatus::ok) << zstdFrameStatusName(status);
    std::vector<uint8_t> output(frame.content.size());
    ZL_CUDA_CHECK(cudaMemcpy(
            output.data(), dst_d.get(), output.size(), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(output == frame.content);
}

} // namespace
} // namespace openzl::gpu
