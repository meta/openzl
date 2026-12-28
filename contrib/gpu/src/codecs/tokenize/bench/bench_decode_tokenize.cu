// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "contrib/gpu/src/bench/gpu_bench.cuh"
#include "contrib/gpu/src/codecs/tokenize/decode_tokenize.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "openzl/codecs/tokenize/decode_tokenize_kernel.h"

namespace openzl::gpu::bench {
namespace {

struct Run {
    size_t alphabet;
    size_t indices;
    size_t output;
    size_t numElts;
};

size_t roundUp16(size_t size)
{
    return (size + 15) & ~size_t{ 15 };
}

size_t roundUp32(size_t size)
{
    return (size + 31) & ~size_t{ 31 };
}

// Stages one independent dictionary per run. Input offsets are added only on
// the device, so the CPU can use its ordinary aligned index loads.
class TokenizeCase : public KernelCase {
   public:
    TokenizeCase(
            const std::vector<size_t>& sizes,
            size_t eltWidth,
            size_t indexWidth,
            size_t alphabetSize,
            size_t inputOffset,
            size_t hotPrefix)
            : eltWidth_(eltWidth),
              indexWidth_(indexWidth),
              alphabetSize_(alphabetSize),
              inputOffset_(inputOffset)
    {
        runs_.reserve(sizes.size());
        size_t alphabetBytes = 0;
        size_t indexBytes    = 0;
        for (const size_t numElts : sizes) {
            runs_.push_back(
                    { alphabetBytes, indexBytes, outputBytes_, numElts });
            alphabetBytes += roundUp16(alphabetSize * eltWidth);
            indexBytes += roundUp16(numElts * indexWidth);
            // Align each run's destination to 32 bytes so every run satisfies
            // sector-store output alignment.
            outputBytes_ += roundUp32(numElts * eltWidth);
            totalElts_ += numElts;
        }
        alphabet_.resize(alphabetBytes);
        indices_.resize(indexBytes);
        std::mt19937 rng(1234);
        for (auto& byte : alphabet_) {
            byte = static_cast<uint8_t>(rng());
        }
        for (const Run& run : runs_) {
            for (size_t i = 0; i < run.numElts; ++i) {
                const bool hot = hotPrefix != 0 && rng() % 10 != 0;
                const uint64_t index =
                        rng() % (hot ? hotPrefix : alphabetSize_);
                std::memcpy(
                        indices_.data() + run.indices + i * indexWidth_,
                        &index,
                        indexWidth_);
            }
        }
    }

    std::string name() const override
    {
        return inputOffset_ == 0 ? "aligned" : "unaligned";
    }

    void setup() override
    {
        if (tokenizeSectorStoresPreferredOnCurrentDevice()) {
            launchRuns_  = launchTokenizeRuns<true>;
            launchTiles_ = launchTokenizeTiles<true>;
            runInfo_     = tokenizeDecodeLaunchInfo<true>;
            tileInfo_    = tokenizeTileLaunchInfo<true>;
        }
        alphabet_d_ = deviceAlloc<uint8_t>(alphabet_.size() + inputOffset_);
        indices_d_  = deviceAlloc<uint8_t>(indices_.size() + inputOffset_);
        output_d_   = deviceAlloc<uint8_t>(outputBytes_);
        // Poison output_d_ with the bitwise complement of each expected byte
        // before the untimed verification launch so reused GPU memory cannot
        // mask missing writes.
        if (outputBytes_ != 0) {
            std::vector<uint8_t> poison_h(outputBytes_, 0x55);
            for (const Run& run : runs_) {
                const size_t runBytes = run.numElts * eltWidth_;
                uint8_t* const dst    = poison_h.data() + run.output;
                if (!ZS_tokenizeDecode(
                            dst,
                            alphabet_.data() + run.alphabet,
                            alphabetSize_,
                            indices_.data() + run.indices,
                            run.numElts,
                            eltWidth_,
                            indexWidth_)) {
                    throw std::runtime_error(
                            "CPU reference decode failed while initializing output buffer");
                }
                for (size_t i = 0; i < runBytes; ++i) {
                    dst[i] = static_cast<uint8_t>(~dst[i]);
                }
            }
            // Stream 0 matches runKernelBench's untimed verification launch.
            ZL_CUDA_CHECK(cudaMemcpyAsync(
                    output_d_.get(),
                    poison_h.data(),
                    poison_h.size(),
                    cudaMemcpyHostToDevice,
                    0));
            ZL_CUDA_CHECK(cudaStreamSynchronize(0));
        }
        ZL_CUDA_CHECK(cudaMemcpy(
                alphabet_d_.get() + inputOffset_,
                alphabet_.data(),
                alphabet_.size(),
                cudaMemcpyHostToDevice));
        ZL_CUDA_CHECK(cudaMemcpy(
                indices_d_.get() + inputOffset_,
                indices_.data(),
                indices_.size(),
                cudaMemcpyHostToDevice));

        std::vector<TokenizeRange> runs;
        std::vector<TokenizeRange> tiles;
        runs.reserve(runs_.size());
        const size_t threshold = tokenizeSplitThreshold(totalElts_);
        for (const Run& run : runs_) {
            describeTokenizeRange(
                    {
                            alphabet_d_.get() + inputOffset_ + run.alphabet,
                            indices_d_.get() + inputOffset_ + run.indices,
                            output_d_.get() + run.output,
                            alphabetSize_,
                            run.numElts,
                            eltWidth_,
                            indexWidth_,
                    },
                    threshold,
                    [&](const TokenizeRange& range) {
                        (range.tiled ? tiles : runs).push_back(range);
                    });
        }
        size_t compactRuns  = 0;
        uint64_t shortFlags = 0;
        for (const auto& run : runs) {
            compactRuns += isCompactFixed2Run(
                    run.nbElts, run.eltWidth, run.indexWidth, run.alphabetSize);
            shortFlags |= tokenizeShortFlags(
                    run.nbElts, run.eltWidth, run.indexWidth, run.alphabetSize);
        }
        shortPath_ =
                chooseTokenizeShortPath(runs.size(), compactRuns, shortFlags);
        if (useTokenizeLatencyTiles(
                    runs.size(), runs.size() + tiles.size(), shortFlags)) {
            tilePath_ = TokenizeTilePath::lowLatency;
            runs.insert(runs.end(), tiles.begin(), tiles.end());
            tiles.swap(runs);
            runs.clear();
        } else if (
                !tiles.empty()
                && std::all_of(
                        tiles.begin(), tiles.end(), [](const TokenizeRange& r) {
                            return isSmallFixed2Tile(
                                    r.nbElts,
                                    r.eltWidth,
                                    r.indexWidth,
                                    r.alphabetSize);
                        })) {
            tilePath_ = TokenizeTilePath::smallFixed2;
        }
        shortRuns_d_ = upload(runs);
        tiles_d_     = upload(tiles);
        shortCount_  = static_cast<uint32_t>(runs.size());
        tileCount_   = static_cast<uint32_t>(tiles.size());
        std::printf(
                "  %s: %u warp runs, %u block ranges (split threshold %zu elements)\n",
                name().c_str(),
                shortCount_,
                tileCount_,
                threshold);
    }

    void launch(cudaStream_t stream) override
    {
        launchRuns_(shortRuns_d_.get(), shortCount_, stream, shortPath_);
        launchTiles_(tiles_d_.get(), tileCount_, stream, tilePath_);
    }

    Workload workload() const override
    {
        // Logical index and dictionary reads plus output writes. Physical
        // traffic can be lower when lookups reuse cached dictionary bytes.
        return { totalElts_ * (indexWidth_ + 2 * eltWidth_), totalElts_ };
    }

    bool verify() override
    {
        std::vector<uint8_t> output(outputBytes_);
        ZL_CUDA_CHECK(cudaMemcpy(
                output.data(),
                output_d_.get(),
                output.size(),
                cudaMemcpyDeviceToHost));
        std::vector<uint8_t> expected;
        for (const Run& run : runs_) {
            expected.resize(run.numElts * eltWidth_);
            if (!ZS_tokenizeDecode(
                        expected.data(),
                        alphabet_.data() + run.alphabet,
                        alphabetSize_,
                        indices_.data() + run.indices,
                        run.numElts,
                        eltWidth_,
                        indexWidth_)
                || !std::equal(
                        expected.begin(),
                        expected.end(),
                        output.data() + run.output)) {
                return false;
            }
        }
        return true;
    }

    int blockSize() const override
    {
        return (tileCount_ == 0 ? runInfo_(shortPath_) : tileInfo_(tilePath_))
                .blockSize;
    }

    int maxActiveBlocksPerSM() const override
    {
        if (shortCount_ != 0 && tileCount_ != 0) {
            return 0;
        }
        return (tileCount_ == 0 ? runInfo_(shortPath_) : tileInfo_(tilePath_))
                .maxActiveBlocksPerSM;
    }

   private:
    static DevicePtr<TokenizeRange> upload(
            const std::vector<TokenizeRange>& ranges_h)
    {
        if (ranges_h.empty()) {
            return {};
        }
        if (ranges_h.size() > std::numeric_limits<uint32_t>::max()) {
            throw std::length_error("too many benchmark tokenize descriptors");
        }
        auto ranges_d = deviceAlloc<TokenizeRange>(ranges_h.size());
        ZL_CUDA_CHECK(cudaMemcpy(
                ranges_d.get(),
                ranges_h.data(),
                ranges_h.size() * sizeof(TokenizeRange),
                cudaMemcpyHostToDevice));
        return ranges_d;
    }

    size_t eltWidth_;
    size_t indexWidth_;
    size_t alphabetSize_;
    size_t inputOffset_;
    size_t totalElts_   = 0;
    size_t outputBytes_ = 0;
    std::vector<Run> runs_;
    std::vector<uint8_t> alphabet_;
    std::vector<uint8_t> indices_;
    DevicePtr<uint8_t> alphabet_d_;
    DevicePtr<uint8_t> indices_d_;
    DevicePtr<uint8_t> output_d_;
    DevicePtr<TokenizeRange> shortRuns_d_;
    DevicePtr<TokenizeRange> tiles_d_;
    uint32_t shortCount_         = 0;
    uint32_t tileCount_          = 0;
    TokenizeShortPath shortPath_ = TokenizeShortPath::generic;
    TokenizeTilePath tilePath_   = TokenizeTilePath::generic;
    decltype(&launchTokenizeRuns<false>) launchRuns_ =
            launchTokenizeRuns<false>;
    decltype(&launchTokenizeTiles<false>) launchTiles_ =
            launchTokenizeTiles<false>;
    decltype(&tokenizeDecodeLaunchInfo<false>) runInfo_ =
            tokenizeDecodeLaunchInfo<false>;
    decltype(&tokenizeTileLaunchInfo<false>) tileInfo_ =
            tokenizeTileLaunchInfo<false>;
};

bool runShape(
        const char* name,
        size_t eltWidth,
        size_t indexWidth,
        size_t alphabetSize,
        const std::vector<size_t>& sizes,
        bool profileOnly,
        size_t hotPrefix = 0)
{
    const size_t numElts =
            std::accumulate(sizes.begin(), sizes.end(), size_t{ 0 });
    const size_t inputBytes =
            sizes.size() * alphabetSize * eltWidth + numElts * indexWidth;
    std::printf(
            "%s: value=%zu B, index=%zu B, dictionary=%zu entries, %zu runs, "
            "input=%zu B, output=%zu B\n",
            name,
            eltWidth,
            indexWidth,
            alphabetSize,
            sizes.size(),
            inputBytes,
            numElts * eltWidth);
    if (hotPrefix != 0) {
        std::printf(
                "90%% of draws select from the first %zu entries\n", hotPrefix);
    }
    BenchConfig config;
    if (profileOnly) {
        // Keep the verified launch, but don't profile the timing samples.
        config.maxSamples = 0;
    }
    std::vector<BenchResult> results;
    results.reserve(2);
    // Run one alignment case at a time so device allocations for the first
    // case are released before allocating the second.
    for (const size_t offset : { size_t{ 0 }, size_t{ 1 } }) {
        std::vector<std::unique_ptr<KernelCase>> singleCase;
        singleCase.push_back(
                std::make_unique<TokenizeCase>(
                        sizes,
                        eltWidth,
                        indexWidth,
                        alphabetSize,
                        offset,
                        hotPrefix));
        auto caseResults = runKernelBench(singleCase, config);
        results.push_back(std::move(caseResults.front()));
    }
    if (!profileOnly) {
        printResults(name, results);
    }
    for (const auto& result : results) {
        if (profileOnly) {
            std::printf(
                    "  %s: %s\n",
                    result.name.c_str(),
                    result.correct ? "OK" : "FAIL");
        } else {
            std::printf(
                    "  %s decoded: %.1f GB/s\n",
                    result.name.c_str(),
                    result.gElemPerS * eltWidth);
        }
    }
    return std::all_of(results.begin(), results.end(), [](const auto& result) {
        return result.correct;
    });
}

void printUsage(const char* program)
{
    std::printf(
            "Usage: %s [--input-bytes N] [--chunk-bytes C | --chunk-range MIN:MAX] "
            "[--value-bytes 4|8] "
            "[--index-bytes 1|2|4] [--dictionary-entries E] "
            "[--wide-dictionary] [--hot-prefix H] [--profile]\n"
            "  --input-bytes N  Total dictionary and index bytes for a numeric batch.\n"
            "  --chunk-bytes C  Bytes per independent dictionary + index run "
            "(default: N); C must divide N.\n"
            "  --chunk-range MIN:MAX  Deterministically mix sizes in this byte "
            "range from 1, 2, 4, 8, 16, and 32 KiB.\n"
            "                   The smallest selected size must divide N.\n"
            "  --value-bytes    Value width for the sized run (default: 4).\n"
            "  --dictionary-entries E  Entries per run (default: 64).\n"
            "  --index-bytes    Index width (default: smallest that fits the dictionary).\n"
            "  --wide-dictionary  Shorthand for --dictionary-entries 32768 --index-bytes 2.\n"
            "  --hot-prefix H   Draw 90%% of indices from the first H entries.\n"
            "  --profile        Verify one decode per alignment without timing "
            "repeats (mixed batches can launch two kernels).\n",
            program);
}

bool parseByteCount(std::string_view text, size_t& bytes)
{
    const auto end    = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, bytes);
    return parsed.ec == std::errc{} && parsed.ptr == end && bytes != 0;
}

std::vector<size_t> sampleChunks(
        size_t inputBytes,
        const std::vector<size_t>& chunkSizes,
        size_t alphabetBytes,
        size_t indexWidth)
{
    if (chunkSizes.size() == 1) {
        return std::vector<size_t>(
                inputBytes / chunkSizes.front(),
                (chunkSizes.front() - alphabetBytes) / indexWidth);
    }
    std::vector<size_t> sizes;
    std::vector<size_t> counts(chunkSizes.size());
    std::mt19937 rng(1234);
    for (size_t remaining = inputBytes; remaining != 0;) {
        // All sizes are multiples of the smallest one. The caller checked
        // that the total is too, so there is always a chunk that fits.
        const size_t choices =
                std::upper_bound(
                        chunkSizes.begin(), chunkSizes.end(), remaining)
                - chunkSizes.begin();
        const size_t choice =
                std::uniform_int_distribution<size_t>(0, choices - 1)(rng);
        const size_t bytes = chunkSizes[choice];
        ++counts[choice];
        sizes.push_back((bytes - alphabetBytes) / indexWidth);
        remaining -= bytes;
    }
    std::printf("Chunk histogram (encoded bytes: runs; seed 1234):");
    for (size_t i = 0; i < chunkSizes.size(); ++i) {
        std::printf(" %zu:%zu", chunkSizes[i], counts[i]);
    }
    std::printf("\n");
    return sizes;
}

int run(int argc, char** argv)
{
    size_t inputBytes    = 0;
    size_t chunkBytes    = 0;
    size_t minChunkBytes = 0;
    size_t maxChunkBytes = 0;
    size_t eltWidth      = 0;
    size_t indexWidth    = 0;
    size_t alphabetSize  = 0;
    size_t hotPrefix     = 0;
    bool profileOnly     = false;
    bool wide            = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view option(argv[i]);
        if (option == "--help" || option == "-h") {
            printUsage(argv[0]);
            return 0;
        }
        if (option == "--profile") {
            profileOnly = true;
        } else if (option == "--wide-dictionary") {
            wide = true;
        } else if (option == "--value-bytes" && i + 1 < argc && eltWidth == 0) {
            const std::string_view value(argv[++i]);
            if (value != "4" && value != "8") {
                std::fprintf(stderr, "--value-bytes must be 4 or 8\n");
                return 2;
            }
            eltWidth = value == "4" ? 4 : 8;
        } else if (
                option == "--index-bytes" && i + 1 < argc && indexWidth == 0) {
            if (!parseByteCount(argv[++i], indexWidth)
                || (indexWidth != 1 && indexWidth != 2 && indexWidth != 4)) {
                std::fprintf(stderr, "--index-bytes must be 1, 2 or 4\n");
                return 2;
            }
        } else if (
                (option == "--input-bytes" || option == "--chunk-bytes"
                 || option == "--dictionary-entries"
                 || option == "--hot-prefix")
                && i + 1 < argc) {
            auto& number = option == "--input-bytes" ? inputBytes
                    : option == "--chunk-bytes"      ? chunkBytes
                    : option == "--hot-prefix"       ? hotPrefix
                                                     : alphabetSize;
            const std::string_view value(argv[++i]);
            if (number != 0 || !parseByteCount(value, number)) {
                std::fprintf(
                        stderr,
                        "%.*s requires one positive integer\n",
                        static_cast<int>(option.size()),
                        option.data());
                return 2;
            }
        } else if (
                option == "--chunk-range" && i + 1 < argc
                && minChunkBytes == 0) {
            const std::string_view value(argv[++i]);
            const size_t colon = value.find(':');
            if (colon == std::string_view::npos
                || !parseByteCount(value.substr(0, colon), minChunkBytes)
                || !parseByteCount(value.substr(colon + 1), maxChunkBytes)
                || maxChunkBytes < minChunkBytes) {
                std::fprintf(
                        stderr, "--chunk-range requires MIN:MAX in bytes\n");
                return 2;
            }
        } else {
            std::fprintf(
                    stderr,
                    "Unexpected, repeated, or incomplete option: %s\n",
                    argv[i]);
            printUsage(argv[0]);
            return 2;
        }
    }
    if (chunkBytes != 0 && minChunkBytes != 0) {
        std::fprintf(stderr, "Use either --chunk-bytes or --chunk-range\n");
        return 2;
    }
    if (inputBytes == 0
        && (wide || eltWidth != 0 || indexWidth != 0 || alphabetSize != 0
            || chunkBytes != 0 || minChunkBytes != 0 || hotPrefix != 0)) {
        std::fprintf(
                stderr,
                "Chunk size, distribution, width, and dictionary options "
                "require --input-bytes\n");
        return 2;
    }
    if (eltWidth == 0) {
        eltWidth = 4;
    }
    if (wide) {
        if (indexWidth != 0 || alphabetSize != 0) {
            std::fprintf(
                    stderr,
                    "--wide-dictionary cannot be combined with "
                    "--dictionary-entries or --index-bytes\n");
            return 2;
        }
        indexWidth   = 2;
        alphabetSize = 32768;
    }
    if (alphabetSize == 0) {
        alphabetSize = 64;
    }
    if (indexWidth == 0) {
        indexWidth = alphabetSize <= 256 ? 1 : alphabetSize <= 65536 ? 2 : 4;
    }
    if (alphabetSize > (uint64_t{ 1 } << (8 * indexWidth))
        || alphabetSize > std::numeric_limits<size_t>::max() / eltWidth) {
        std::fprintf(
                stderr,
                "Dictionary does not fit the configured index width or allocation size\n");
        return 2;
    }
    if (hotPrefix > alphabetSize) {
        std::fprintf(stderr, "--hot-prefix must fit the dictionary\n");
        return 2;
    }
    const size_t alphabetBytes = alphabetSize * eltWidth;

    std::vector<size_t> chunkSizes;
    if (inputBytes != 0) {
        const auto fits = [=](size_t bytes) {
            return bytes > alphabetBytes
                    && (bytes - alphabetBytes) % indexWidth == 0;
        };
        if (minChunkBytes != 0) {
            for (size_t bytes = 1024; bytes <= 32768; bytes *= 2) {
                if (bytes >= minChunkBytes && bytes <= maxChunkBytes
                    && fits(bytes)) {
                    chunkSizes.push_back(bytes);
                }
            }
        } else {
            const size_t bytes = chunkBytes == 0 ? inputBytes : chunkBytes;
            if (fits(bytes)) {
                chunkSizes.push_back(bytes);
            }
        }
        if (chunkSizes.empty() || inputBytes % chunkSizes.front() != 0
            || inputBytes / chunkSizes.front()
                    > std::numeric_limits<uint32_t>::max()
            || inputBytes
                    > std::numeric_limits<size_t>::max() / (1 + 2 * eltWidth)) {
            std::fprintf(
                    stderr,
                    "--input-bytes must fit whole chunks with a dictionary "
                    "and whole indices in each chunk\n");
            return 2;
        }
    }

    int device = 0;
    cudaDeviceProp properties{};
    ZL_CUDA_CHECK(cudaGetDevice(&device));
    ZL_CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    std::printf(
            "GPU: %s | %s\n",
            properties.name,
            profileOnly
                    ? "one verified decode per alignment (mixed batches can launch two kernels)"
                    : "cold-cache kernel time, GB/s counts logical bytes");

    if (inputBytes != 0) {
        const auto sizes =
                sampleChunks(inputBytes, chunkSizes, alphabetBytes, indexWidth);
        const bool wideGather = eltWidth == 4
                ? isWideDictionaryGather<uint32_t>(
                          eltWidth, indexWidth, alphabetSize)
                : isWideDictionaryGather<uint64_t>(
                          eltWidth, indexWidth, alphabetSize);
        const bool correct    = runShape(
                eltWidth == 4 ? (wideGather ? "u32-wide" : "u32-batch")
                              : (wideGather ? "u64-wide" : "u64-batch"),
                eltWidth,
                indexWidth,
                alphabetSize,
                sizes,
                profileOnly,
                hotPrefix);
        return correct ? 0 : 1;
    }

    std::vector<size_t> mixed;
    for (size_t i = 0; i < 4096; ++i) {
        mixed.insert(mixed.end(), { 1024, 2048, 4096 });
    }
    bool correct = runShape("u32-mixed", 4, 1, 64, mixed, profileOnly);
    correct &= runShape(
            "u32-wide",
            4,
            2,
            32768,
            std::vector<size_t>(512, 32768),
            profileOnly);
    correct &= runShape(
            "fixed2-small",
            2,
            1,
            24,
            std::vector<size_t>(16384, 128),
            profileOnly);

    std::vector<size_t> jagged{ 16384 };
    for (size_t i = 0; i < 4096; ++i) {
        jagged.push_back(1 + (31 * i) % 2048);
    }
    correct &= runShape("fixed3-jagged", 3, 1, 62, jagged, profileOnly);
    return correct ? 0 : 1;
}

} // namespace
} // namespace openzl::gpu::bench

int main(int argc, char** argv)
{
    try {
        return openzl::gpu::bench::run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "bench_decode_tokenize: %s\n", e.what());
        return 1;
    }
}
