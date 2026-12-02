// Copyright (c) Meta Platforms, Inc. and affiliates.

// Differential test of the CUDA zstd decoder against libzstd: real libzstd and
// OpenZL frames must decode byte-exact, and unsupported or corrupt frames must
// produce a per-frame status without out-of-bounds access. Run it under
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
};

/**
 * Decodes @p frames on the device. Every source and destination gets its own
 * allocation of the exact size, so compute-sanitizer sees any access outside
 * a frame. With @p unaligned, frame i starts i % 8 bytes into its allocation.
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
                           frames[i].magicless });
    }
    const DevicePtr<ZstdFrameStatus> statuses_d =
            deviceAlloc<ZstdFrameStatus>(n + 1);
    const size_t scratchBytes          = zstdDecodeScratchBytes(descs);
    const DevicePtr<uint8_t> scratch_d = deviceAlloc<uint8_t>(scratchBytes + 1);
    GpuResult r;
    r.report = decodeZstdFramesCuda(
            descs, statuses_d.get(), scratch_d.get(), scratchBytes, 0);
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    r.statuses.resize(n);
    ZL_CUDA_CHECK(cudaMemcpy(
            r.statuses.data(),
            statuses_d.get(),
            n * sizeof(ZstdFrameStatus),
            cudaMemcpyDeviceToHost));
    r.outputs.resize(n);
    for (size_t i = 0; i < n; ++i) {
        r.outputs[i].resize(dstSizes[i]);
        ZL_CUDA_CHECK(cudaMemcpy(
                r.outputs[i].data(),
                dsts[i].get(),
                dstSizes[i],
                cudaMemcpyDeviceToHost));
    }
    return r;
}

/**
 * Decodes with the warp-per-frame kernel, the block pipeline, and the
 * two-warp kernel, and expects the same statuses and outputs from all three.
 * @returns the pipeline's result.
 */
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

/// Excerpts of a random dictionary separated by short runs of 'a'. Once the
/// dictionary has been seen, the matches cover the excerpts and the literals
/// are only 'a', so later blocks have RLE literals.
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

/// Random bytes with a skewed distribution (Huffman coding pays off, long
/// matches are rare) and a repeat of 64 earlier bytes every 8 KiB: blocks
/// with about 16 sequences and almost 128 KiB of literals.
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
    // Literal-heavy blocks: few sequences, Huffman or raw literals.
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
 * A frame with one compressed block whose literals use a Huffman table of
 * log 12: libzstd accepts it, but its encoder never writes one. Symbol k has
 * weight k for k >= 2, and symbols 0 and 1 have weight 1, so the codes are
 * 1 (1 bit) for symbol 12 down to 1 and 0 (12 bits) for symbols 1 and 0.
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
            // The literal-heavy frames have literal-heavy blocks at level 3.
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
    EXPECT_FALSE(ZL_isError(decodeZstdFramesCuda({}, nullptr, nullptr, 0, 0)));
}

TEST(ZstdDecodeApiTest, SmallScratchIsRejected)
{
    const ZstdFrame frame{ nullptr, 0, nullptr, 0, true };
    const std::vector<ZstdFrame> frames(3, frame);
    const DevicePtr<uint8_t> scratch_d = deviceAlloc<uint8_t>(1024);
    const DevicePtr<ZstdFrameStatus> statuses_d =
            deviceAlloc<ZstdFrameStatus>(3);
    const ZL_Report r = decodeZstdFramesCuda(
            frames, statuses_d.get(), scratch_d.get(), 8, 0);
    ASSERT_TRUE(ZL_isError(r));
    EXPECT_EQ(ZL_errorCode(r), ZL_ErrorCode_internalBuffer_tooSmall);
}

/// Keeps a stream busy, so a copy enqueued behind it has not run when the call
/// that enqueued it returns.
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
    // A copy from pinned memory reads its source only when the stream reaches
    // it, and the stream is busy here. The caller zeroes the descriptor as soon
    // as the call returns. This fails if the decode reads the caller's
    // descriptor after the call returns.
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
    const size_t scratchBytes                 = zstdDecodeScratchBytes(frames);
    const DevicePtr<uint8_t> scratch_d = deviceAlloc<uint8_t>(scratchBytes);
    cudaStream_t stream                = nullptr;
    ZL_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const std::unique_ptr<CUstream_st, StreamDestroy> streamOwner{ stream };
    // The first launch of a kernel can load its module, and loading can wait
    // for the device. A first decode loads them before the stream is busy.
    ASSERT_FALSE(ZL_isError(decodeZstdFramesCuda(
            frames, status_d.get(), scratch_d.get(), scratchBytes, stream)));
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream));
    ZL_CUDA_CHECK(
            cudaMemsetAsync(dst_d.get(), 0, frame.content.size(), stream));
    ZL_CUDA_CHECK(cudaLaunchHostFunc(stream, holdStream, nullptr));

    const ZL_Report r = decodeZstdFramesCuda(
            frames, status_d.get(), scratch_d.get(), scratchBytes, stream);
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
