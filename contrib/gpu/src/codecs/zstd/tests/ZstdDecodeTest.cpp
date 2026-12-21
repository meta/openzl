// Copyright (c) Meta Platforms, Inc. and affiliates.

// Differential test of the CUDA zstd decoder against libzstd. Run it under
// compute-sanitizer to check the memory accesses.

#include <gtest/gtest.h>

#include <cuda_runtime.h>

#ifndef ZSTD_STATIC_LINKING_ONLY
#    define ZSTD_STATIC_LINKING_ONLY // ZSTD_compressSequences
#endif
#include <zstd.h>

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
 * frame i starts i % 8 bytes into its allocation. The block pipeline
 * resolves the matches of each frame of at least @p jumpMinBytes content
 * bytes by pointer jumping.
 */
GpuResult decodeOnGpuWith(
        const std::vector<HostFrame>& frames,
        const std::vector<size_t>& dstSizes,
        bool unaligned,
        uint64_t jumpMinBytes  = kZstdNoPointerJump,
        bool complementOutputs = false)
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
        const auto& expected = frames[i].content;
        if (complementOutputs && dstSizes[i] == expected.size()
            && !expected.empty()) {
            // A reused allocation can contain correct bytes from an earlier
            // decode. Make every byte wrong so a missed write fails the test.
            std::vector<uint8_t> initial_h(expected.size());
            std::transform(
                    expected.begin(),
                    expected.end(),
                    initial_h.begin(),
                    [](uint8_t byte) { return static_cast<uint8_t>(~byte); });
            ZL_CUDA_CHECK(cudaMemcpy(
                    dsts.back().get(),
                    initial_h.data(),
                    initial_h.size(),
                    cudaMemcpyHostToDevice));
        }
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
    const size_t scratchBytes = zstdDecodeScratchBytes(descs, jumpMinBytes);
    const DevicePtr<uint8_t> scratch_d = deviceAlloc<uint8_t>(scratchBytes + 1);
    if (complementOutputs && scratchBytes > 0) {
        // Jumping frames stage some Huffman literals in scratch. Poison it
        // so stale bytes cannot hide a missed write to those literals.
        ZL_CUDA_CHECK(cudaMemset(scratch_d.get(), 0xFF, scratchBytes));
    }
    GpuResult r;
    r.report = decodeZstdFramesCuda(
            descs,
            statuses_d.get(),
            failure,
            scratch_d.get(),
            scratchBytes,
            0,
            jumpMinBytes);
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

/// Decodes with all three decode paths, and in the pipeline both serially and
/// with pointer jumping for every frame, and expects the same results.
/// @returns the pipeline's serial result.
GpuResult decodeOnGpu(
        const std::vector<HostFrame>& frames,
        const std::vector<size_t>& dstSizes,
        bool unaligned,
        bool checkMissedWrites = false)
{
    zstd::setDecodePathForTesting(zstd::DecodePath::warpPerFrame);
    const GpuResult warp = decodeOnGpuWith(
            frames, dstSizes, unaligned, kZstdNoPointerJump, checkMissedWrites);
    zstd::setDecodePathForTesting(zstd::DecodePath::twoWarp);
    const GpuResult twoWarp = decodeOnGpuWith(
            frames, dstSizes, unaligned, kZstdNoPointerJump, checkMissedWrites);
    zstd::setDecodePathForTesting(zstd::DecodePath::pipeline);
    GpuResult pipe = decodeOnGpuWith(
            frames, dstSizes, unaligned, kZstdNoPointerJump, checkMissedWrites);
    const GpuResult jump = decodeOnGpuWith(
            frames, dstSizes, unaligned, /*jumpMinBytes=*/0, checkMissedWrites);
    zstd::setDecodePathForTesting(zstd::DecodePath::automatic);
    for (const auto& [name, other] :
         { std::pair{ "two-warp kernel", &twoWarp },
           std::pair{ "warp kernel", &warp },
           std::pair{ "pipeline with pointer jumping", &jump } }) {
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

/// Each 64-byte segment repeats the previous one with its first byte
/// changed, so each match copies the bytes of the previous match: one chain
/// of matches through the whole frame.
std::vector<uint8_t> matchChainData(size_t size, uint64_t seed)
{
    std::mt19937_64 rng(seed);
    std::vector<uint8_t> out = makeData(DataKind::random, 64, seed);
    while (out.size() < size) {
        std::vector<uint8_t> segment(out.end() - 64, out.end());
        segment[0] = (uint8_t)rng();
        out.insert(out.end(), segment.begin(), segment.end());
    }
    out.resize(size);
    return out;
}

/// Random literals between runs of a pattern of 1 to 15 bytes: matches with
/// an offset below their length, many longer than 256 bytes, and one run of
/// 300000 bytes of one byte.
std::vector<uint8_t> overlapData(size_t size, uint64_t seed)
{
    std::mt19937_64 rng(seed);
    std::vector<uint8_t> out;
    out.insert(out.end(), 300000, (uint8_t)rng());
    while (out.size() < size) {
        std::vector<uint8_t> pattern(1 + rng() % 15);
        for (uint8_t& b : pattern) {
            b = (uint8_t)rng();
        }
        const size_t reps = 2 + rng() % 4000 / pattern.size();
        for (size_t r = 0; r < reps; ++r) {
            out.insert(out.end(), pattern.begin(), pattern.end());
        }
        for (int k = 0; k < 8; ++k) {
            out.push_back((uint8_t)rng());
        }
    }
    out.resize(size);
    return out;
}

/// 700000 random bytes, then copies of parts of them: matches of up to the
/// largest length whose sources lie many blocks back and cross block
/// boundaries.
std::vector<uint8_t> farMatchData(uint64_t seed)
{
    constexpr size_t kBase   = 700000;
    std::vector<uint8_t> out = makeData(DataKind::random, kBase, seed);
    std::mt19937_64 rng(seed);
    for (int k = 0; k < 12; ++k) {
        const size_t len = 20000 + rng() % 120000;
        const size_t pos = rng() % (kBase - len);
        std::vector<uint8_t> part(out.begin() + pos, out.begin() + pos + len);
        out.insert(out.end(), part.begin(), part.end());
        out.push_back((uint8_t)rng());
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

void expectDecodesExactly(
        const std::vector<HostFrame>& frames,
        bool checkMissedWrites = false)
{
    const GpuResult r =
            decodeOnGpu(frames, contentSizes(frames), true, checkMissedWrites);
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

TEST(ZstdDecodeMatchTest, AdversarialMatchesDecodeByteExact)
{
    // Frames whose matches stress the match resolution: a chain of one match
    // per 64 bytes through the whole frame (also in 4 KiB blocks, which
    // start each block with a repeat offset from the previous block),
    // overlapping matches with offsets 1 to 15, and long matches whose
    // sources lie many blocks back. Every decode path and both match
    // resolutions of the pipeline must give the original bytes. This fails
    // if a pointer chain ends at a wrong byte, if an overlapping match reads
    // its own unwritten bytes, or if a repeat offset or a source in an
    // earlier block resolves to another position.
    LibzstdParams fast;
    fast.level     = 1;
    fast.windowLog = 22;
    LibzstdParams strong;
    strong.level     = 19;
    strong.windowLog = 22;
    LibzstdParams smallBlocks;
    smallBlocks.windowLog  = 22;
    smallBlocks.flushEvery = 4096;
    std::vector<HostFrame> frames{
        libzstdFrame(matchChainData(1 << 20, 11), fast),
        libzstdFrame(makeData(DataKind::text, 1 << 20, 17), fast),
        libzstdFrame(matchChainData(200000, 13), strong),
        libzstdFrame(overlapData(1 << 20, 14), fast),
        libzstdFrame(overlapData(700000, 15), strong),
        libzstdFrame(farMatchData(16), fast),
    };
    // If all blocks have fewer than 4096 sequences, their total cannot
    // exceed 4095 times the number of compressed blocks.
    constexpr uint64_t kMaxShortSequences = 4095;
    bool hasLongStream                    = false;
    for (const HostFrame& frame : frames) {
        test::FrameFeatures features;
        ASSERT_TRUE(
                test::inspectFrame(
                        frame.frame.data(),
                        frame.frame.size(),
                        frame.magicless,
                        features));
        hasLongStream |= features.sequences
                > kMaxShortSequences * features.compressedBlocks;
    }
    ASSERT_TRUE(hasLongStream) << "fixture must include a long sequence stream";

    frames.push_back(libzstdFrame(matchChainData(4 << 20, 12), smallBlocks));
    const HostFrame& shortStreams = frames.back();
    test::FrameFeatures shortFeatures;
    ASSERT_TRUE(
            test::inspectFrame(
                    shortStreams.frame.data(),
                    shortStreams.frame.size(),
                    shortStreams.magicless,
                    shortFeatures));
    // A 4 KiB block cannot hold 4096 sequences. Keep enough nonempty blocks
    // to exceed the B200 small-list cutoff, without checking GPU dispatch.
    constexpr uint64_t kMinShortBlocks = 768;
    ASSERT_GE(
            shortFeatures.compressedBlocks - shortFeatures.zeroSeqBlocks,
            kMinShortBlocks);
    // Exceeding the block budget takes the fallback path.
    ASSERT_LE(
            shortFeatures.maxBlocksInFrame,
            zstdFrameScratchBudget(shortStreams.content.size()).blocks);
    expectDecodesExactly(frames, /*checkMissedWrites=*/true);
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
// The data has runs on both sides of each limit. It uses both Huffman and
// raw literals in blocks with matches. The byte comparison fails if a copy
// crosses a run boundary or a staged Huffman literal is lost.
TEST(ZstdDecodeCopyTest, RunsAtTheCopyLimitsDecodeByteExact)
{
    const std::vector<uint8_t> data = copyLimitData();
    std::vector<HostFrame> frames;
    test::FrameFeatures huffman;
    test::FrameFeatures raw;
    bool hasUnplacedHuffmanBlock = false;
    for (const int level : { 1, 19 }) {
        LibzstdParams p;
        p.level = level;
        frames.push_back(libzstdFrame(data, p));
        p.rawLiterals = true;
        frames.push_back(libzstdFrame(data, p));
        for (const bool rawLiterals : { false, true }) {
            const HostFrame& f = frames[frames.size() - 2 + rawLiterals];
            test::FrameFeatures features;
            ASSERT_TRUE(
                    test::inspectFrame(
                            f.frame.data(),
                            f.frame.size(),
                            f.magicless,
                            features));
            (rawLiterals ? raw : huffman).add(features);
            // More than 32 sequences in a single Huffman block prevent
            // placement.
            hasUnplacedHuffmanBlock |= features.compressedBlocks == 1u
                    && features.huf1Stream + features.huf4Streams == 1u
                    && features.sequences > 32u;
        }
    }
    ASSERT_EQ(huffman.literalHeavyBlocks + raw.literalHeavyBlocks, 0u);
    ASSERT_GE(huffman.huf1Stream + huffman.huf4Streams, 2u);
    ASSERT_TRUE(hasUnplacedHuffmanBlock);
    ASSERT_EQ(raw.huf1Stream + raw.huf4Streams, 0u);

    expectDecodesExactly(frames, /*checkMissedWrites=*/true);
}

// The Huffman decoder writes the literals three bytes above their final
// positions. If lane 3 overwrites the first literal before lane 0 reads it,
// the output starts with the fourth literal instead of the first. This
// checks the result of the overlapping copy, not the order of lane accesses.
TEST(ZstdDecodeCopyTest, OverlappingHuffmanHeadPreservesFirstLiteral)
{
    constexpr unsigned kLiterals = 8192;
    HostFrame f;
    std::mt19937_64 rng(42);
    f.content.resize(kLiterals + 3);
    for (unsigned i = 0; i < kLiterals; ++i) {
        f.content[i] = (uint8_t)('A' + rng() % 40);
    }
    f.content[0] = 'A';
    f.content[3] = 'B';
    std::copy_n(
            f.content.data() + kLiterals - 64, 3, f.content.data() + kLiterals);

    std::unique_ptr<ZSTD_CCtx, decltype(&ZSTD_freeCCtx)> ctx(
            ZSTD_createCCtx(), ZSTD_freeCCtx);
    ASSERT_NE(ctx, nullptr);
    ASSERT_FALSE(ZSTD_isError(
            ZSTD_CCtx_setParameter(ctx.get(), ZSTD_c_minMatch, 3)));
    ASSERT_FALSE(ZSTD_isError(ZSTD_CCtx_setParameter(
            ctx.get(), ZSTD_c_format, ZSTD_f_zstd1_magicless)));
    const ZSTD_Sequence seq{ 64, kLiterals, 3, 0 };
    f.frame.resize(ZSTD_compressBound(f.content.size()));
    const size_t n = ZSTD_compressSequences(
            ctx.get(),
            f.frame.data(),
            f.frame.size(),
            &seq,
            1,
            f.content.data(),
            f.content.size());
    ASSERT_FALSE(ZSTD_isError(n)) << ZSTD_getErrorName(n);
    f.frame.resize(n);
    test::FrameFeatures features;
    ASSERT_TRUE(
            test::inspectFrame(
                    f.frame.data(), f.frame.size(), f.magicless, features));
    ASSERT_EQ(features.huf4Streams, 1u);
    ASSERT_EQ(features.literalHeavyBlocks, 1u);
    ASSERT_EQ(features.sequences, 1u);
    expectDecodesExactly({ f });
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
size_t scratchBytesOf(
        const std::vector<HostFrame>& frames,
        uint64_t jumpMinBytes = kZstdNoPointerJump)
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
    return zstdDecodeScratchBytes(descs, jumpMinBytes);
}

TEST(ZstdDecodeScratchTest, PointerJumpStateFollowsTheJumpBudget)
{
    // Protects the size of the pointer-jump state: 4 bytes per position (the
    // content size of each frame, rounded up to 4), plus one base per frame.
    // The test fails if the state is sized above that bound, is sized from the
    // sequence budget, or charges serial decodes.
    std::vector<HostFrame> frames;
    for (uint64_t seed = 0; seed < 64; ++seed) {
        frames.push_back(libzstdFrame(
                makeData(DataKind::text, 1001, 300 + seed), LibzstdParams{}));
    }
    frames.push_back(libzstdFrame(
            makeData(DataKind::text, (1 << 20) + 1, 31), LibzstdParams{}));
    size_t positions = 0;
    for (const HostFrame& f : frames) {
        const size_t size = f.content.size();
        positions += (size + 3) / 4 * 4;
    }

    const size_t serial = scratchBytesOf(frames);
    const size_t jump   = scratchBytesOf(frames, /*jumpMinBytes=*/0);

    const auto alignUp = [](size_t bytes) {
        return (bytes + kZstdScratchAlignment - 1) / kZstdScratchAlignment
                * kZstdScratchAlignment;
    };
    const size_t exact =
            alignUp(4 * positions) + alignUp(4 * (frames.size() + 1));
    EXPECT_EQ(jump - serial, exact);
}

TEST(ZstdDecodeScratchTest, FramesBelowTheJumpMinimumTakeNoJumpPositions)
{
    // Protects the jump minimum of a launch: a frame below it takes no
    // positions of the pointer-jump state and executes serially, and a frame
    // at it takes its content size. With a minimum of 0, an empty frame takes
    // 4 positions. The test fails if the minimum is off by one, or if a frame
    // below it takes positions.
    EXPECT_EQ(
            zstdFrameScratchBudget(
                    kZstdPointerJumpMinBytes - 1, kZstdPointerJumpMinBytes)
                    .jumpPositions,
            0u);
    EXPECT_EQ(
            zstdFrameScratchBudget(
                    kZstdPointerJumpMinBytes, kZstdPointerJumpMinBytes)
                    .jumpPositions,
            kZstdPointerJumpMinBytes);
    EXPECT_EQ(
            zstdFrameScratchBudget(0, kZstdPointerJumpMinBytes).jumpPositions,
            0u);
    EXPECT_EQ(zstdFrameScratchBudget(0, 0).jumpPositions, 4u);
    EXPECT_EQ(zstdFrameScratchBudget(1 << 20).jumpPositions, 0u);
}

TEST(ZstdDecodeMatchTest, FramesBelowTheJumpMinimumDecodeNextToJumpingFrames)
{
    // Protects pointer jumping with the default minimum: thousands of small
    // frames with empty jump ranges lie between frames just below, at, and
    // above kZstdPointerJumpMinBytes, in one pipeline launch. The test fails
    // if the resolve kernel finds the wrong frame for a position past the
    // empty ranges, or if a frame decodes to other bytes.
    // 200000 is not a multiple of kJumpTile (4096), so the tile that ends
    // frame 1500 crosses the 999 empty-range frames into frame 2500 and
    // exercises jumpFrameAt's mid-tile search.
    const std::vector<size_t> large = { kZstdPointerJumpMinBytes - 1,
                                        200000,
                                        kZstdPointerJumpMinBytes };
    std::vector<HostFrame> frames;
    for (size_t i = 0; i < 3000; ++i) {
        if (i % 1000 == 500) {
            frames.push_back(libzstdFrame(
                    makeData(DataKind::text, large[i / 1000], 700 + i),
                    LibzstdParams{}));
        } else {
            frames.push_back(libzstdFrame(
                    makeData(DataKind::text, 300 + i % 97, 900 + i),
                    LibzstdParams{}));
        }
    }
    zstd::setDecodePathForTesting(zstd::DecodePath::pipeline);

    const GpuResult r = decodeOnGpuWith(
            frames, contentSizes(frames), false, kZstdPointerJumpMinBytes);

    zstd::setDecodePathForTesting(zstd::DecodePath::automatic);
    ASSERT_FALSE(ZL_isError(r.report));
    for (size_t i = 0; i < frames.size(); ++i) {
        EXPECT_EQ(r.statuses[i], ZstdFrameStatus::ok)
                << "frame " << i << ": " << zstdFrameStatusName(r.statuses[i]);
        EXPECT_TRUE(r.outputs[i] == frames[i].content) << "frame " << i;
    }
}

TEST(ZstdDecodeScratchTest, JumpPositionsPastThirtyTwoBitsTakeTheSerialScratch)
{
    // Protects the fallback of pointer jumping to serial execution: a pointer
    // holds 32 bits, so a budget with 2^32 - 4096 jump positions or more
    // reserves no pointer-jump state, also when the count wraps in 64 bits.
    // The test fails if such a budget reserves the state, whose positions
    // the pointers cannot address.
    ZstdScratchBudget budget = zstdFrameScratchBudget(1 << 20);
    const size_t serial      = zstdDecodeDeviceScratchBytes(1, budget);

    budget.jumpPositions = (uint64_t{ 1 } << 32) - 4100;
    EXPECT_GT(zstdDecodeDeviceScratchBytes(1, budget), serial);
    budget.jumpPositions = (uint64_t{ 1 } << 32) - 4096;
    EXPECT_EQ(zstdDecodeDeviceScratchBytes(1, budget), serial);
    budget.jumpPositions = UINT64_MAX - 3;
    EXPECT_EQ(zstdDecodeDeviceScratchBytes(1, budget), serial);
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

/// Appends bits LSB first for a zstd reverse bitstream.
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

// The raw block supplies a three-byte seed. Each sequence copies its match
// at distance three and consumes no literals.
HostFrame denseSequenceFrame(uint32_t count, uint8_t seed, uint8_t mlCode)
{
    const uint32_t size = 3 + count * (3 + mlCode);
    HostFrame f;
    f.frame = {
        0x60, (uint8_t)(size - 256), (uint8_t)((size - 256) >> 8), 24, 0, 0,
        seed, (uint8_t)(seed + 1),   (uint8_t)(seed + 2)
    };
    BitWriter bits;
    for (uint32_t i = 0; i < count; ++i) {
        bits.add(2, 2);
    }
    const auto stream    = bits.finish();
    const uint32_t block = ((7 + (uint32_t)stream.size()) << 3) | 5;
    f.frame.insert(
            f.frame.end(),
            { (uint8_t)block,
              (uint8_t)(block >> 8),
              (uint8_t)(block >> 16),
              0,
              (uint8_t)(0x80 + (count >> 8)),
              (uint8_t)count,
              0x54,
              0,
              2,
              mlCode });
    f.frame.insert(f.frame.end(), stream.begin(), stream.end());
    for (uint32_t i = 0; i < size; ++i) {
        f.content.push_back((uint8_t)(seed + i % 3));
    }
    return f;
}

// A dense frame exceeds its own sequence budget. Normal siblings supply
// enough slots for some dense frames but not all of them. The test fails if
// pool allocation or fallback drops a frame or overwrites a sibling's bytes.
TEST(ZstdDecodeScratchTest, DenseFramesShareSequenceSlotsAndFallBack)
{
    constexpr uint32_t kSequences = 4096;
    std::vector<HostFrame> frames;
    for (uint8_t mlCode = 0; mlCode < 3; ++mlCode) {
        auto f = denseSequenceFrame(
                kSequences, (uint8_t)(11 * (mlCode + 1)), mlCode);
        std::vector<uint8_t> cpu;
        ASSERT_TRUE(
                test::decompressLibzstd(
                        f.frame.data(),
                        f.frame.size(),
                        f.magicless,
                        f.content.size(),
                        cpu));
        ASSERT_TRUE(cpu == f.content);
        ASSERT_GT(kSequences, zstdFrameScratchBudget(f.content.size()).seqs);
        frames.push_back(std::move(f));
    }
    const auto normal = libzstdFrame(
            makeData(DataKind::random, 16 * 1024, 47), LibzstdParams{});
    test::FrameFeatures features;
    ASSERT_TRUE(
            test::inspectFrame(
                    normal.frame.data(),
                    normal.frame.size(),
                    normal.magicless,
                    features));
    ASSERT_EQ(features.compressedBlocks, 0u);
    uint64_t pool = zstdFrameScratchBudget(normal.content.size()).seqs;
    for (const auto& frame : frames) {
        pool += zstdFrameScratchBudget(frame.content.size()).seqs;
    }
    ASSERT_GE(pool, 2 * kSequences);
    ASSERT_LT(pool, 3 * kSequences);
    expectDecodesExactly({ frames.front() }, /*checkMissedWrites=*/true);
    frames.insert(frames.begin() + 1, normal);
    expectDecodesExactly(frames, /*checkMissedWrites=*/true);
}

HostFrame fourStreamHuffmanFrame(uint32_t size, bool periodic);

// A frame with an impossible sequence count must report corruption.
// Valid siblings must retain their own output even if the bad frame is first.
TEST(ZstdDecodeScratchTest, ImpossibleSequenceCountDoesNotAffectSiblings)
{
    HostFrame malformed;
    malformed.content.resize(16);
    // Single-segment frame, one compressed block, no literals, 65,536
    // sequences with RLE tables. The declared output cannot hold the matches.
    malformed.frame = {
        0x20, 16, 0x4d, 0, 0, 0, 0xff, 0, 0x81, 0x54, 0, 2, 0, 1
    };
    // A 128 KiB window allows this block, but the 16 KiB frame cannot hold
    // its literals. Keep a leading raw block to exercise the warp scan.
    constexpr uint32_t kLiterals = 130973;
    const auto literals          = fourStreamHuffmanFrame(kLiterals, false);
    HostFrame oversized;
    oversized.content.resize(16 * 1024);
    oversized.frame = { 0x40, 0x38, 0, 0x3f, 24, 0, 0, 'a', 'b', 'c' };
    BitWriter bits;
    for (int i = 0; i < 33; ++i) {
        bits.add(2, 2);
    }
    const auto stream = bits.finish();
    const uint32_t block =
            ((uint32_t)(literals.frame.size() - 9 + 5 + stream.size()) << 3)
            | 5;
    oversized.frame.insert(
            oversized.frame.end(),
            { (uint8_t)block, (uint8_t)(block >> 8), (uint8_t)(block >> 16) });
    oversized.frame.insert(
            oversized.frame.end(),
            literals.frame.begin() + 8,
            literals.frame.end() - 1);
    oversized.frame.insert(oversized.frame.end(), { 33, 0x54, 0, 2, 0 });
    oversized.frame.insert(oversized.frame.end(), stream.begin(), stream.end());
    const std::vector<HostFrame> frames{
        malformed,
        oversized,
        denseSequenceFrame(4096, 11, 0),
        denseSequenceFrame(4096, 22, 1),
    };
    const auto r = decodeOnGpu(frames, contentSizes(frames), true, true);
    ASSERT_FALSE(ZL_isError(r.report));
    ASSERT_EQ(r.statuses.at(0), ZstdFrameStatus::corruption);
    ASSERT_EQ(r.statuses.at(1), ZstdFrameStatus::corruption);
    for (size_t i = 2; i < frames.size(); ++i) {
        EXPECT_EQ(r.statuses.at(i), ZstdFrameStatus::ok) << i;
        EXPECT_TRUE(r.outputs.at(i) == frames[i].content) << i;
    }
}

// Every sequence copies eight new literals and then three bytes from a
// repeat offset. Values 2 and 3 rotate different entries into the first slot.
// The RLE tables have zero-bit state updates. Each sequence reads one offset
// bit.
HostFrame
repeatOffsetFrame(uint32_t count, uint8_t mlCode = 0, uint32_t pattern = 0)
{
    const uint32_t literalSize = 8 * count;
    const uint32_t outputSize  = literalSize + (3 + mlCode) * count;
    const uint32_t litHeader   = (literalSize << 4) | 12;
    std::vector<uint8_t> block = { (uint8_t)litHeader,
                                   (uint8_t)(litHeader >> 8),
                                   (uint8_t)(litHeader >> 16) };
    for (uint32_t i = 0; i < literalSize; ++i) {
        block.push_back((uint8_t)i);
    }
    block.insert(
            block.end(),
            { (uint8_t)(0x80 + (count >> 8)),
              (uint8_t)count,
              0x54,
              8,
              1,
              mlCode });
    BitWriter bits;
    for (uint32_t i = count; i-- > 0;) {
        bits.add((i + pattern) % 3 == 0, 1);
    }
    const auto stream = bits.finish();
    block.insert(block.end(), stream.begin(), stream.end());
    const uint32_t bh  = ((uint32_t)block.size() << 3) | 5;
    const uint32_t fcs = outputSize - 256;
    HostFrame f;
    f.frame = { 0x60,        (uint8_t)fcs,       (uint8_t)(fcs >> 8),
                (uint8_t)bh, (uint8_t)(bh >> 8), (uint8_t)(bh >> 16) };
    f.frame.insert(f.frame.end(), block.begin(), block.end());
    return f;
}

// A tile boundary must preserve repeat history. The byte comparison fails
// if the decoder rotates the history incorrectly or loses the final sequence.
TEST(ZstdDecodeMatchTest, RepeatOffsetsSurviveFullAndPartialTiles)
{
    std::vector<HostFrame> frames;
    // The two-warp path starts with 32 sequences. At 4128 sequences, the
    // rest of the stream ends on a full 128-sequence tile.
    for (uint32_t count : { 4095u, 4096u, 4128u, 4097u }) {
        auto f = repeatOffsetFrame(count);
        ASSERT_TRUE(
                test::decompressLibzstd(
                        f.frame.data(),
                        f.frame.size(),
                        true,
                        11 * count,
                        f.content));
        frames.push_back(std::move(f));
    }
    expectDecodesExactly(frames, /*checkMissedWrites=*/true);

    // Move the end mark up one bit without changing the section size. A
    // decoder that accepts an unconsumed bit would report success here.
    frames.back().frame.back() <<= 1;
    const auto r = decodeOnGpu(frames, contentSizes(frames), true);
    ASSERT_FALSE(ZL_isError(r.report));
    EXPECT_EQ(r.statuses.at(0), ZstdFrameStatus::ok);
    EXPECT_EQ(r.statuses.at(1), ZstdFrameStatus::ok);
    EXPECT_EQ(r.statuses.at(2), ZstdFrameStatus::ok);
    EXPECT_EQ(r.statuses.at(3), ZstdFrameStatus::corruption);
}

// Mix short, medium, and long streams, with more medium blocks than wide
// slots. The byte comparison fails if promotion or spillover drops a block,
// uses another block's tables, or writes to the wrong sequence region.
TEST(ZstdDecodeMatchTest, MediumStreamsDecodeWithWideAndCompactTables)
{
    int device = 0;
    int numSMs = 0;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    ASSERT_EQ(
            cudaDeviceGetAttribute(
                    &numSMs, cudaDevAttrMultiProcessorCount, device),
            cudaSuccess);
    ASSERT_GT(numSMs, 0);
    // At most 32 CTAs per SM can be resident. Each compact CTA takes eight
    // blocks in its first wave. Use short streams to exceed that capacity
    // without making the batch large in bytes.
    std::vector<HostFrame> frames;
    for (uint32_t count : { 128u, 1024u, 4095u, 4096u }) {
        const size_t copies = count == 128u ? 256u * numSMs
                : count == 1024u            ? 4u * numSMs + 1u
                                            : 1u;
        std::vector<HostFrame> variants;
        for (uint8_t mlCode = 0; mlCode < 4; ++mlCode) {
            auto f = repeatOffsetFrame(count, mlCode, mlCode + count);
            ASSERT_TRUE(
                    test::decompressLibzstd(
                            f.frame.data(),
                            f.frame.size(),
                            f.magicless,
                            (11 + mlCode) * count,
                            f.content));
            variants.push_back(std::move(f));
        }
        for (size_t i = 0; i < copies; ++i) {
            frames.push_back(variants[i % variants.size()]);
        }
    }
    zstd::setDecodePathForTesting(zstd::DecodePath::pipeline);
    const auto r = decodeOnGpuWith(
            frames,
            contentSizes(frames),
            true,
            /*jumpMinBytes=*/0,
            /*complementOutputs=*/true);
    zstd::setDecodePathForTesting(zstd::DecodePath::automatic);
    ASSERT_FALSE(ZL_isError(r.report));
    for (size_t i = 0; i < frames.size(); ++i) {
        EXPECT_EQ(r.statuses[i], ZstdFrameStatus::ok) << i;
        EXPECT_TRUE(r.outputs[i] == frames[i].content) << i;
    }
}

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

/**
 * A single-segment frame of one 128 KiB block whose literal lengths add up to
 * 2^32: 32672 RLE literals and 32800 sequences of RLE codes (literal length
 * code 35, offset code 0, match length code 0). The first 32768 sequences
 * take 131008 literals each and the last 32 take 65536, and each sequence has
 * a match of 3 bytes at offset 1. A 32-bit literal cursor wraps to 0, and the
 * 98400 match bytes and the 32672 literals fill the block, so only the
 * literal checks of the execution can reject the frame.
 */
HostFrame wrappingLiteralsFrame()
{
    constexpr uint32_t kContent  = 128 * 1024;
    constexpr uint32_t kLiterals = 32672;
    constexpr uint32_t kSeqs     = 32800;
    BitWriter bw;
    // The decoder reads the first sequence from the end of the stream. Each
    // sequence has only the 16 extra bits of its literal length.
    for (uint32_t i = kSeqs; i-- > 0;) {
        bw.add(i < 32768 ? 131008 - 65536 : 0, 16);
    }
    const std::vector<uint8_t> stream = bw.finish();
    const uint32_t litHdr             = 1 | (3 << 2) | (kLiterals << 4);
    const uint32_t seqCount           = kSeqs - 0x7F00;
    std::vector<uint8_t> block        = {
        (uint8_t)litHdr,
        (uint8_t)(litHdr >> 8),
        (uint8_t)(litHdr >> 16),
        'a', // the RLE literal byte
        0xFF,
        (uint8_t)seqCount,
        (uint8_t)(seqCount >> 8),
        0x54, // RLE modes for the three codes
        35,
        0,
        0,
    };
    block.insert(block.end(), stream.begin(), stream.end());
    HostFrame f;
    // Single segment, 4-byte content size.
    f.frame           = { 0xA0,
                          (uint8_t)kContent,
                          (uint8_t)(kContent >> 8),
                          (uint8_t)(kContent >> 16),
                          (uint8_t)(kContent >> 24) };
    const uint32_t bh = 1 | (2 << 1) | ((uint32_t)block.size() << 3);
    f.frame.insert(
            f.frame.end(),
            { (uint8_t)bh, (uint8_t)(bh >> 8), (uint8_t)(bh >> 16) });
    f.frame.insert(f.frame.end(), block.begin(), block.end());
    f.magicless = true;
    return f;
}

TEST(ZstdDecodeMatchTest, LiteralLengthsPastTwoToThe32AreCorrupt)
{
    // Protects the stop of each execution at the first failed sub-batch of a
    // block. The literal lengths of this frame add up to 2^32. A kernel
    // that adds them after a failed check wraps its 32-bit cursors back into
    // the block, passes the checks of a later sub-batch, and writes far
    // outside the frame. The test fails if a path decodes the frame, or if a
    // write outside the frame faults.
    // The raw sibling contributes sequence slots without using them.
    constexpr uint32_t kSize = 128 * 1024;
    HostFrame raw;
    raw.content          = makeData(DataKind::random, kSize, 93);
    const uint32_t block = (kSize << 3) | 1;
    raw.frame            = { 0xA0,
                             0,
                             0,
                             2,
                             0,
                             (uint8_t)block,
                             (uint8_t)(block >> 8),
                             (uint8_t)(block >> 16) };
    raw.frame.insert(raw.frame.end(), raw.content.begin(), raw.content.end());
    const GpuResult r = decodeOnGpu(
            { wrappingLiteralsFrame(), raw }, { kSize, kSize }, false, true);

    ASSERT_FALSE(ZL_isError(r.report));
    EXPECT_EQ(r.statuses.at(0), ZstdFrameStatus::corruption);
    EXPECT_EQ(r.statuses.at(1), ZstdFrameStatus::ok);
    EXPECT_TRUE(r.outputs.at(1) == raw.content);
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

HostFrame fourStreamHuffmanFrame(uint32_t size, bool periodic)
{
    const uint32_t kSize    = size;
    const uint32_t kSegment = (kSize + 3) / 4;
    HostFrame f;
    f.content.resize(kSize);
    // Weights 1, 1, 2, 2 and implied 2 give codes 000, 001, 01, 10, 11.
    std::vector<uint8_t> payload = { 131, 0x11, 0x22, 0, 0, 0, 0, 0, 0 };
    std::mt19937_64 rng(17);
    for (uint32_t s = 0; s < 4; ++s) {
        BitWriter bits;
        const uint32_t end = std::min(kSize, (s + 1) * kSegment);
        for (uint32_t i = end; i-- > s * kSegment;) {
            const uint8_t symbol =
                    periodic && s == 3 ? 3 : (uint8_t)(rng() % 5);
            f.content[i] = symbol;
            bits.add(symbol < 2 ? symbol : symbol - 1, symbol < 2 ? 3 : 2);
        }
        const auto bytes = bits.finish();
        if (s < 3) {
            payload[3 + 2 * s] = (uint8_t)bytes.size();
            payload[4 + 2 * s] = (uint8_t)(bytes.size() >> 8);
        }
        payload.insert(payload.end(), bytes.begin(), bytes.end());
    }
    // Single segment, last compressed block, four-stream literals, no matches.
    const uint32_t bh = ((uint32_t)(5 + payload.size() + 1) << 3) | 5;
    const uint64_t lh = ((uint64_t)payload.size() << 22) | (kSize << 4) | 14;
    f.frame           = {
        0xA0, (uint8_t)kSize, (uint8_t)(kSize >> 8), (uint8_t)(kSize >> 16),
        0,    (uint8_t)bh,    (uint8_t)(bh >> 8),    (uint8_t)(bh >> 16)
    };
    for (int shift = 0; shift < 40; shift += 8) {
        f.frame.push_back((uint8_t)(lh >> shift));
    }
    f.frame.insert(f.frame.end(), payload.begin(), payload.end());
    f.frame.push_back(0);
    return f;
}

// In this tree, 10 and 01 are distinct two-bit codes. Starting one bit late
// in a run of 10s gives valid symbols but never reaches a true boundary.
// A decoder that trusts that suffix writes 2 instead of 3. The other three
// streams use mixed code lengths and must retain their output positions.
TEST(ZstdDecodeHuffmanTest, PeriodicStreamNextToVariableLengthStreams)
{
    constexpr uint32_t kSize = 128 * 1024 - 1;
    const HostFrame f        = fourStreamHuffmanFrame(kSize, true);
    std::vector<uint8_t> cpu;
    ASSERT_TRUE(
            test::decompressLibzstd(
                    f.frame.data(), f.frame.size(), true, kSize, cpu));
    ASSERT_TRUE(cpu == f.content);
    expectDecodesExactly({ f }, /*checkMissedWrites=*/true);

    // A missing end mark in the periodic stream must fail only its frame.
    auto corrupt                            = f;
    corrupt.frame[corrupt.frame.size() - 2] = 0;
    const auto r = decodeOnGpu({ f, corrupt }, { kSize, kSize }, true);
    ASSERT_FALSE(ZL_isError(r.report));
    EXPECT_EQ(r.statuses.at(0), ZstdFrameStatus::ok);
    EXPECT_TRUE(r.outputs.at(0) == f.content);
    EXPECT_EQ(r.statuses.at(1), ZstdFrameStatus::corruption);
}

// A batch mixes short blocks and medium blocks with variable-length and
// periodic streams. If a split loses bytes or a bad end mark affects a
// sibling frame, the bytes or the frame status differ from the oracle.
TEST(ZstdDecodeHuffmanTest, MediumAndShortStreamsDecodeNextToCorruption)
{
    std::vector<HostFrame> frames{
        fourStreamHuffmanFrame(6 * 1024, false),
        fourStreamHuffmanFrame(7 * 1024, true),
        fourStreamHuffmanFrame(9 * 1024, false),
        fourStreamHuffmanFrame(8 * 1024, false),
        fourStreamHuffmanFrame(16 * 1024, false),
        fourStreamHuffmanFrame(28 * 1024 + 4, true),
    };
    for (const HostFrame& f : frames) {
        std::vector<uint8_t> cpu;
        ASSERT_TRUE(
                test::decompressLibzstd(
                        f.frame.data(),
                        f.frame.size(),
                        f.magicless,
                        f.content.size(),
                        cpu));
        ASSERT_TRUE(cpu == f.content);
    }
    frames.push_back(frames.back());
    frames.back().frame[frames.back().frame.size() - 2] = 0;
    frames[1].frame[frames[1].frame.size() - 2]         = 0;
    const auto r = decodeOnGpu(frames, contentSizes(frames), true, true);
    ASSERT_FALSE(ZL_isError(r.report));
    for (size_t i = 0; i + 1 < frames.size(); ++i) {
        if (i == 1) {
            EXPECT_EQ(r.statuses[i], ZstdFrameStatus::corruption);
            continue;
        }
        EXPECT_EQ(r.statuses[i], ZstdFrameStatus::ok) << i;
        EXPECT_TRUE(r.outputs[i] == frames[i].content) << i;
    }
    EXPECT_EQ(r.statuses.back(), ZstdFrameStatus::corruption);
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

struct MultiblockCarryStats {
    uint32_t numBlocks         = 0;
    uint32_t rawBlocks         = 0;
    uint32_t rleBlocks         = 0;
    uint32_t chunk1CompBlocks  = 0;
    uint32_t cross31To32Huf    = 0;
    uint32_t cross63To64Huf    = 0;
    uint32_t cross31To32Fse[3] = {};
    uint32_t cross63To64Fse[3] = {};
};

/// Audits a magicless zstd frame's block headers and counts treeless Huffman
/// and Repeat_Mode FSE table carries across the 31->32 and 63->64 block
/// boundaries (zero-indexed 32-block warp-scan chunks).
bool inspectMultiblockCarries(
        const std::vector<uint8_t>& buf,
        MultiblockCarryStats& out)
{
    out            = MultiblockCarryStats{};
    const size_t n = buf.size();
    if (n < 4) {
        return false;
    }
    const uint8_t fhd        = buf[0];
    const uint32_t didFlag   = fhd & 3u;
    const uint32_t singleSeg = (fhd >> 5) & 1u;
    const uint32_t fcsFlag   = fhd >> 6;
    const size_t didSize     = didFlag == 3u ? 4u : didFlag;
    const size_t fcsSize =
            fcsFlag == 0u ? (singleSeg ? 1u : 0u) : (1u << fcsFlag);
    size_t pos = 1u + (singleSeg ? 0u : 1u) + didSize + fcsSize;

    int lastTree   = -1;
    int lastFse[3] = { -1, -1, -1 };
    uint32_t bi    = 0;
    for (;;) {
        if (pos > n || n - pos < 3) {
            return false;
        }
        const uint32_t bh = (uint32_t)buf[pos] | ((uint32_t)buf[pos + 1] << 8)
                | ((uint32_t)buf[pos + 2] << 16);
        const bool isLast    = (bh & 1u) != 0;
        const uint32_t btype = (bh >> 1) & 3u;
        const uint32_t bsize = bh >> 3;
        pos += 3;
        const uint32_t csize = btype == 1u ? 1u : bsize;
        if (btype == 3u || csize > n - pos) {
            return false;
        }
        const uint32_t chunk = bi / 32u;
        if (btype == 0u) {
            ++out.rawBlocks;
        } else if (btype == 1u) {
            ++out.rleBlocks;
        } else {
            if (chunk == 1u) {
                ++out.chunk1CompBlocks;
            }
            if (csize == 0) {
                return false;
            }
            const size_t end     = pos + csize;
            const uint8_t b0     = buf[pos];
            const uint32_t ltype = b0 & 3u;
            const uint32_t sfmt  = (b0 >> 2) & 3u;
            size_t lsec          = 0;
            if (ltype <= 1u) {
                const size_t headerSize = sfmt == 3u ? 3u
                        : sfmt == 1u                 ? 2u
                                                     : 1u;
                if (csize < headerSize) {
                    return false;
                }

                uint32_t lsize = b0 >> 3;
                if (sfmt == 1u) {
                    lsize = ((uint32_t)buf[pos] | ((uint32_t)buf[pos + 1] << 8))
                            >> 4;
                } else if (sfmt == 3u) {
                    lsize = ((uint32_t)buf[pos] | ((uint32_t)buf[pos + 1] << 8)
                             | ((uint32_t)buf[pos + 2] << 16))
                            >> 4;
                }
                lsec = headerSize + (ltype == 0u ? lsize : 1u);
            } else {
                const size_t headerSize = sfmt < 2u ? 3u : sfmt + 2u;
                if (csize < headerSize) {
                    return false;
                }
                const uint32_t lhc = (uint32_t)buf[pos]
                        | ((uint32_t)buf[pos + 1] << 8)
                        | ((uint32_t)buf[pos + 2] << 16)
                        | (headerSize >= 4u ? ((uint32_t)buf[pos + 3] << 24)
                                            : 0u);

                uint32_t lcsize = (lhc >> 14) & 0x3FFu;
                if (sfmt == 2u) {
                    lcsize = lhc >> 18;
                } else if (sfmt == 3u) {
                    lcsize = (lhc >> 22) + ((uint32_t)buf[pos + 4] << 10);
                }
                lsec = headerSize + lcsize;
            }
            if (ltype == 2u) {
                lastTree = (int)bi;
            } else if (ltype == 3u) {
                if (lastTree < 0) {
                    return false;
                }
                if (chunk == 1u && (uint32_t)(lastTree / 32) < chunk) {
                    ++out.cross31To32Huf;
                } else if (chunk >= 2u && (uint32_t)(lastTree / 32) < 2u) {
                    ++out.cross63To64Huf;
                }
            }
            if (lsec >= csize) {
                return false;
            }
            size_t sp   = pos + lsec;
            uint32_t nb = buf[sp++];
            if (nb > 0x7Fu) {
                if (end - sp < (nb == 0xFFu ? 2u : 1u)) {
                    return false;
                }
                if (nb == 0xFFu) {
                    nb = ((uint32_t)buf[sp] | ((uint32_t)buf[sp + 1] << 8))
                            + 0x7F00u;
                    sp += 2;
                } else {
                    nb = ((nb - 0x80u) << 8) + buf[sp++];
                }
            }
            if (nb > 0u) {
                if (sp == end) {
                    return false;
                }
                const uint8_t m         = buf[sp];
                const uint32_t modes[3] = { (uint32_t)(m >> 6),
                                            (uint32_t)((m >> 4) & 3u),
                                            (uint32_t)((m >> 2) & 3u) };
                for (int t = 0; t < 3; ++t) {
                    if (modes[t] == 3u) {
                        if (lastFse[t] < 0) {
                            return false;
                        }
                        if (chunk == 1u
                            && (uint32_t)(lastFse[t] / 32) < chunk) {
                            ++out.cross31To32Fse[t];
                        } else if (
                                chunk >= 2u
                                && (uint32_t)(lastFse[t] / 32) < 2u) {
                            ++out.cross63To64Fse[t];
                        }
                    } else {
                        lastFse[t] = (int)bi;
                    }
                }
            }
        }
        pos += csize;
        ++bi;
        if (isLast) {
            break;
        }
    }
    out.numBlocks = bi;
    return true;
}

std::vector<uint8_t> carryProfileBlock(size_t size, uint64_t seed, int profile)
{
    std::vector<uint8_t> alpha(24);
    const uint8_t baseCh = profile == 0 ? (uint8_t)'a' : (uint8_t)0x80u;
    for (size_t i = 0; i < 24; ++i) {
        alpha[i] = (uint8_t)(baseCh + i);
    }
    std::vector<uint8_t> pool;
    for (size_t i = 0; i < 24; ++i) {
        pool.insert(pool.end(), std::max<size_t>(1, (24 - i) / 2), alpha[i]);
    }
    std::mt19937_64 vrng(profile == 0 ? 101u : 202u);
    const size_t tokLen = profile == 0 ? 12u : 10u;
    std::vector<std::vector<uint8_t>> vocab(20, std::vector<uint8_t>(tokLen));
    for (auto& tok : vocab) {
        for (uint8_t& b : tok) {
            b = alpha[vrng() % alpha.size()];
        }
    }
    std::mt19937_64 rng(seed);
    std::vector<uint8_t> out;
    out.reserve(size);
    const size_t minLit  = profile == 0 ? 4u : 5u;
    const size_t litSpan = profile == 0 ? 9u : 10u;
    while (out.size() < size) {
        const auto& tok = vocab[rng() % vocab.size()];
        out.insert(out.end(), tok.begin(), tok.end());
        const size_t nlit = minLit + (rng() % litSpan);
        for (size_t j = 0; j < nlit && out.size() < size; ++j) {
            out.push_back(pool[rng() % pool.size()]);
        }
    }
    out.resize(size);
    return out;
}

HostFrame compressFlushedBlocks(const std::vector<std::vector<uint8_t>>& chunks)
{
    size_t total = 0;
    for (const auto& c : chunks) {
        total += c.size();
    }
    const std::unique_ptr<ZSTD_CCtx, decltype(&ZSTD_freeCCtx)> ctx(
            ZSTD_createCCtx(), ZSTD_freeCCtx);
    if (ctx == nullptr) {
        ADD_FAILURE() << "Could not allocate the compression context";
        return {};
    }
    EXPECT_FALSE(ZSTD_isError(
            ZSTD_CCtx_setParameter(ctx.get(), ZSTD_c_compressionLevel, 6)));
    EXPECT_FALSE(ZSTD_isError(
            ZSTD_CCtx_setParameter(ctx.get(), ZSTD_c_windowLog, 20)));
    EXPECT_FALSE(ZSTD_isError(
            ZSTD_CCtx_setParameter(ctx.get(), ZSTD_c_minMatch, 7)));
    EXPECT_FALSE(ZSTD_isError(
            ZSTD_CCtx_setParameter(ctx.get(), ZSTD_c_contentSizeFlag, 1)));
    EXPECT_FALSE(ZSTD_isError(ZSTD_CCtx_setParameter(
            ctx.get(), ZSTD_c_format, ZSTD_f_zstd1_magicless)));
    EXPECT_FALSE(ZSTD_isError(ZSTD_CCtx_setPledgedSrcSize(ctx.get(), total)));

    HostFrame hf;
    hf.content.reserve(total);
    std::vector<uint8_t> tmp(65536);
    for (size_t i = 0; i < chunks.size(); ++i) {
        hf.content.insert(hf.content.end(), chunks[i].begin(), chunks[i].end());
        ZSTD_inBuffer inp{ chunks[i].data(), chunks[i].size(), 0 };
        const ZSTD_EndDirective op =
                (i + 1 == chunks.size()) ? ZSTD_e_end : ZSTD_e_flush;
        for (;;) {
            ZSTD_outBuffer out{ tmp.data(), tmp.size(), 0 };
            const size_t rem = ZSTD_compressStream2(ctx.get(), &out, &inp, op);
            if (ZSTD_isError(rem)) {
                ADD_FAILURE() << ZSTD_getErrorName(rem);
                return {};
            }
            if (out.pos > 0) {
                hf.frame.insert(
                        hf.frame.end(), tmp.data(), tmp.data() + out.pos);
            }
            if (rem == 0 && inp.pos == inp.size) {
                break;
            }
        }
    }
    return hf;
}

// Builds one dense sequence block after a raw history. The long case adds
// long literal and match runs with distant sources to the same block.
HostFrame sequenceWalkFrame(bool longLengths, uint32_t firstWide = 0)
{
    constexpr uint32_t kHistory   = 3u << 20;
    constexpr uint32_t kBlock     = 128u << 10;
    constexpr uint32_t kSequences = 4160;
    HostFrame f;
    f.content = makeData(DataKind::random, kHistory, 91);
    std::mt19937_64 rng(91);
    std::vector<ZSTD_Sequence> seqs(
            kHistory / kBlock, ZSTD_Sequence{ 0, kBlock, 0, 0 });
    for (uint32_t i = 0; i < kSequences; ++i) {
        const bool wide   = longLengths && i >= firstWide && i - firstWide < 3;
        const uint32_t ll = wide ? 16384u : rng() % 4;
        const uint32_t ml = wide ? 16387u : 4u + rng() % 5;
        for (uint32_t j = 0; j < ll; ++j) {
            f.content.push_back(static_cast<uint8_t>(rng() & 7));
        }
        // Vary offset codes while keeping matches non-overlapping and
        // inside the 4 MiB window.
        const uint32_t pos    = f.content.size();
        const uint32_t shift  = 12 + rng() % 9;
        const uint32_t jitter = rng() % 1024;
        const uint32_t distance =
                wide ? (1u << 21) + i : (1u << shift) + jitter;
        const uint32_t from = pos - distance;
        const std::vector<uint8_t> bytes(
                f.content.begin() + from, f.content.begin() + from + ml);
        f.content.insert(f.content.end(), bytes.begin(), bytes.end());
        seqs.push_back({ distance, ll, ml, 0 });
    }
    seqs.push_back({ 0, 0, 0, 0 });
    std::unique_ptr<ZSTD_CCtx, decltype(&ZSTD_freeCCtx)> ctx(
            ZSTD_createCCtx(), ZSTD_freeCCtx);
    if (!ctx) {
        ADD_FAILURE() << "Could not allocate the compression context";
        return {};
    }
    for (const auto& [param, value] :
         { std::pair{ ZSTD_c_compressionLevel, 6 },
           std::pair{ ZSTD_c_windowLog, 22 },
           std::pair{ ZSTD_c_minMatch, 4 },
           std::pair{ ZSTD_c_format, (int)ZSTD_f_zstd1_magicless },
           std::pair{ ZSTD_c_blockDelimiters,
                      (int)ZSTD_sf_explicitBlockDelimiters },
           std::pair{ ZSTD_c_validateSequences, 1 } }) {
        const size_t result = ZSTD_CCtx_setParameter(ctx.get(), param, value);
        if (ZSTD_isError(result)) {
            ADD_FAILURE() << ZSTD_getErrorName(result);
            return {};
        }
    }
    f.frame.resize(ZSTD_compressBound(f.content.size()));
    const size_t size = ZSTD_compressSequences(
            ctx.get(),
            f.frame.data(),
            f.frame.size(),
            seqs.data(),
            seqs.size(),
            f.content.data(),
            f.content.size());
    if (ZSTD_isError(size)) {
        ADD_FAILURE() << ZSTD_getErrorName(size);
        return {};
    }
    f.frame.resize(size);
    return f;
}

// Inspect only the layout emitted for sequenceWalkFrame: raw history and
// one compressed block with three explicit FSE distributions.
bool inspectSequenceWalk(const HostFrame& f, uint32_t& count, uint32_t& maxStep)
{
    ZSTD_FrameHeader header{};
    const auto& bytes = f.frame;
    if (ZSTD_getFrameHeader_advanced(
                &header, bytes.data(), bytes.size(), ZSTD_f_zstd1_magicless)
        != 0) {
        return false;
    }
    const auto word = [&](size_t pos, size_t n) {
        uint64_t value = 0;
        for (size_t i = 0; i < n; ++i) {
            value |= uint64_t{ bytes[pos + i] } << (8 * i);
        }
        return value;
    };
    size_t pos = header.headerSize;
    while (pos <= bytes.size() && bytes.size() - pos >= 3) {
        const uint32_t block = word(pos, 3);
        pos += 3;
        const size_t size = block >> 3;
        if (size > bytes.size() - pos) {
            return false;
        }
        if ((block & 7u) == 0u) {
            pos += size;
            continue;
        }
        if ((block & 7u) != 5u || size < 5 || (bytes[pos] & 11u) != 10u) {
            return false;
        }
        const size_t end = pos + size;
        // The four-stream fixture uses a four- or five-byte literals header.
        if ((bytes[pos] & 4u) == 0) {
            pos += 4 + (word(pos, 4) >> 18);
        } else {
            pos += 5 + (word(pos, 5) >> 22);
        }
        if (pos > end || end - pos < 3 || bytes[pos] < 128 || bytes[pos] == 255
            || bytes[pos + 2] != 0xA8) {
            return false;
        }
        count = ((bytes[pos] - 128u) << 8) + bytes[pos + 1];
        pos += 3;
        maxStep = 0;
        // Extra-bit widths from the Zstandard sequence format.
        constexpr uint8_t kLiteralExtra[] = { 1,  1,  1,  1,  2,  2, 3,
                                              3,  4,  6,  7,  8,  9, 10,
                                              11, 12, 13, 14, 15, 16 };
        constexpr uint8_t kMatchExtra[]   = { 1,  1,  1,  1,  2,  2,  3,
                                              3,  4,  4,  5,  7,  8,  9,
                                              10, 11, 12, 13, 14, 15, 16 };
        for (int kind = 0; kind < 3; ++kind) {
            size_t bit      = 0;
            const auto peek = [&](int n) {
                uint32_t value = 0;
                for (int i = 0; i < n; ++i) {
                    const size_t j = bit + i;
                    if (j / 8 < end - pos) {
                        value |= uint32_t((bytes[pos + j / 8] >> (j % 8)) & 1u)
                                << i;
                    }
                }
                return value;
            };
            const int log = 5 + peek(4);
            if (log > 9) {
                return false;
            }
            bit                 = 4;
            int remaining       = (1 << log) + 1;
            int tableMax        = 0;
            const int maxSymbol = kind == 0 ? 35 : kind == 1 ? 31 : 52;
            for (int symbol = 0; remaining > 1 && symbol <= maxSymbol;
                 ++symbol) {
                int width = 0;
                for (int n = remaining; n != 0; n >>= 1) {
                    ++width;
                }
                const int threshold = 1 << (width - 1);
                const int limit     = 2 * threshold - 1 - remaining;
                int value           = peek(width - 1);
                if (value < limit) {
                    bit += width - 1;
                } else {
                    value = peek(width);
                    value -= value >= threshold ? limit : 0;
                    bit += width;
                }
                if (value == 1) {
                    int skip;
                    do {
                        skip = peek(2);
                        bit += 2;
                        symbol += skip;
                    } while (skip == 3 && symbol <= maxSymbol);
                } else {
                    const int weight = value == 0 ? 1 : value - 1;
                    remaining -= weight;
                    // The first cell for a symbol needs the most state bits.
                    int stateBits = log;
                    for (int n = weight; n > 1; n >>= 1) {
                        --stateBits;
                    }
                    const int extra = kind == 1 ? symbol
                            : kind == 0
                            ? (symbol < 16 ? 0 : kLiteralExtra[symbol - 16])
                            : (symbol < 32 ? 0 : kMatchExtra[symbol - 32]);
                    tableMax        = std::max(tableMax, stateBits + extra);
                }
                if (bit > (end - pos) * 8) {
                    return false;
                }
            }
            if (remaining != 1) {
                return false;
            }
            pos += (bit + 7) / 8;
            maxStep += tableMax;
        }
        return pos < end;
    }
    return false;
}

// Protect both sequence-walk paths. The byte comparison fails if either
// path reads the wrong state bits or misses a sequence at a tile boundary.
TEST(ZstdDecodeMatchTest, ParallelSeqWalkCoversMaxStepAboveSixtyFour)
{
    const std::vector<HostFrame> frames{ sequenceWalkFrame(false),
                                         sequenceWalkFrame(true, 1) };
    for (size_t i = 0; i < frames.size(); ++i) {
        const HostFrame& f = frames[i];
        uint32_t count     = 0;
        uint32_t maxStep   = 0;
        ASSERT_TRUE(inspectSequenceWalk(f, count, maxStep)) << "frame " << i;
        ASSERT_GE(count, 4096u);
        ASSERT_EQ(maxStep > 64u, i != 0) << maxStep;
        std::vector<uint8_t> cpu;
        ASSERT_TRUE(
                test::decompressLibzstd(
                        f.frame.data(),
                        f.frame.size(),
                        f.magicless,
                        f.content.size(),
                        cpu));
        ASSERT_TRUE(cpu == f.content);
    }
    expectDecodesExactly(frames, /*checkMissedWrites=*/true);
}

// Check that Huffman and FSE tables carry across groups of 32 blocks,
// even when a group contains only raw and RLE blocks. The byte comparison
// fails if decoding loses a table, uses the wrong table, or skips literals.
TEST(ZstdDecodeMatchTest, MultiBlockCarryAcrossWarpChunksDecodesByteExact)
{
    std::mt19937_64 rrng(777);
    std::vector<std::vector<uint8_t>> switchChunks;
    for (int i = 0; i < 72; ++i) {
        if (i == 8 || i == 40) {
            std::vector<uint8_t> raw(5120);
            for (uint8_t& b : raw) {
                b = (uint8_t)rrng();
            }
            switchChunks.push_back(std::move(raw));
        } else if (i == 9 || i == 41) {
            switchChunks.push_back(
                    std::vector<uint8_t>(5120, (uint8_t)(0x55 + i)));
        } else {
            switchChunks.push_back(carryProfileBlock(
                    5120, 3100u + (uint64_t)i, i < 36 ? 0 : 1));
        }
    }
    const HostFrame fSwitch = compressFlushedBlocks(switchChunks);

    std::vector<std::vector<uint8_t>> emptyMidChunks;
    for (int i = 0; i < 72; ++i) {
        if (i < 32) {
            emptyMidChunks.push_back(
                    carryProfileBlock(5120, 5100u + (uint64_t)i, 0));
        } else if (i < 64) {
            if (i % 2 == 0) {
                std::vector<uint8_t> raw(4608);
                for (uint8_t& b : raw) {
                    b = (uint8_t)rrng();
                }
                emptyMidChunks.push_back(std::move(raw));
            } else {
                emptyMidChunks.push_back(
                        std::vector<uint8_t>(4608, (uint8_t)(0x20 + (i % 32))));
            }
        } else {
            emptyMidChunks.push_back(
                    carryProfileBlock(5120, 5300u + (uint64_t)i, 0));
        }
    }
    const HostFrame fEmptyMid = compressFlushedBlocks(emptyMidChunks);

    MultiblockCarryStats s0;
    MultiblockCarryStats s1;
    ASSERT_TRUE(inspectMultiblockCarries(fSwitch.frame, s0));
    ASSERT_TRUE(inspectMultiblockCarries(fEmptyMid.frame, s1));
    ASSERT_GT(s0.numBlocks, 64u);
    ASSERT_LE(
            s0.numBlocks,
            zstdFrameScratchBudget(fSwitch.content.size()).blocks);
    ASSERT_GE(s0.rawBlocks, 2u);
    ASSERT_GE(s0.rleBlocks, 2u);
    ASSERT_GE(s0.cross31To32Huf, 1u);
    ASSERT_GE(s0.cross63To64Huf, 1u);
    for (int t = 0; t < 3; ++t) {
        ASSERT_GE(s0.cross31To32Fse[t], 1u) << "FSE type " << t;
        ASSERT_GE(s0.cross63To64Fse[t], 1u) << "FSE type " << t;
    }
    ASSERT_GT(s1.numBlocks, 64u);
    ASSERT_LE(
            s1.numBlocks,
            zstdFrameScratchBudget(fEmptyMid.content.size()).blocks);
    ASSERT_EQ(s1.chunk1CompBlocks, 0u);
    ASSERT_GE(s1.cross63To64Huf, 1u);
    ASSERT_GE(
            s1.cross63To64Fse[0] + s1.cross63To64Fse[1] + s1.cross63To64Fse[2],
            1u);

    expectDecodesExactly({ fSwitch, fEmptyMid }, /*checkMissedWrites=*/true);
}

} // namespace
} // namespace openzl::gpu
