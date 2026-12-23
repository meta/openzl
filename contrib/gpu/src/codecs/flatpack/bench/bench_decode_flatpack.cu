// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <vector>

#include <cuda_runtime_api.h>

#include "contrib/gpu/src/bench/gpu_bench.cuh"
#include "contrib/gpu/src/codecs/flatpack/decode_flatpack.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "openzl/codecs/flatpack/common_flatpack.h"
#include "openzl/codecs/flatpack/encode_flatpack_kernel.h"

namespace openzl::gpu::bench {
namespace {

constexpr std::array<size_t, 11> kChunkBytes{
    32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768,
};
constexpr unsigned kSizeSeed = 1234;
constexpr unsigned kDataSeed = 5678;
constexpr uint8_t kGuard     = 0xda;
constexpr size_t kAlignment  = 32;

struct Options {
    unsigned bits              = 5;
    size_t inputBytes          = size_t{ 128 } << 20;
    size_t minChunk            = 512;
    size_t maxChunk            = 16384;
    size_t samples             = 20;
    std::string_view alignment = "aligned";
    size_t outputOffsetBytes   = 1;
    bool profile               = false;
    bool raw                   = false;

    size_t outputOffset() const
    {
        return alignment == "output-offset" || alignment == "both-offset"
                ? outputOffsetBytes
                : 0;
    }

    size_t alphabetSize() const
    {
        // 255 distinct values still exercise 8-bit decode but allow a
        // complete alphabet and at least one of each index in a 512 B run.
        return std::min(size_t{ 1 } << bits, size_t{ 255 });
    }
};

size_t number(std::string_view text)
{
    size_t value      = 0;
    const auto* end_h = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end_h, value);
    if (result.ec != std::errc{} || result.ptr != end_h || value == 0) {
        throw std::invalid_argument("expected a positive integer");
    }
    return value;
}

Options parse(int argc, char** argv)
{
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view option = argv[i];
        if (option == "--profile") {
            options.profile = true;
            continue;
        }
        if (option == "--raw") {
            options.raw = true;
            continue;
        }
        if (++i == argc) {
            throw std::invalid_argument("missing option value");
        }
        const std::string_view value = argv[i];
        if (option == "--bits") {
            const size_t bits = number(value);
            if (bits > 8) {
                throw std::invalid_argument("bits must be in [1, 8]");
            }
            options.bits = static_cast<unsigned>(bits);
        } else if (option == "--input-bytes") {
            options.inputBytes = number(value);
        } else if (option == "--samples") {
            options.samples = number(value);
        } else if (option == "--alignment") {
            options.alignment = value;
        } else if (option == "--output-offset-bytes") {
            options.outputOffsetBytes = number(value);
        } else if (option == "--chunk-range") {
            const auto colon = value.find(':');
            if (colon == std::string_view::npos) {
                throw std::invalid_argument("chunk range must be MIN:MAX");
            }
            options.minChunk = number(value.substr(0, colon));
            options.maxChunk = number(value.substr(colon + 1));
        } else {
            throw std::invalid_argument("unknown benchmark option");
        }
    }
    if (options.minChunk > options.maxChunk
        || !std::binary_search(
                kChunkBytes.begin(), kChunkBytes.end(), options.minChunk)
        || !std::binary_search(
                kChunkBytes.begin(), kChunkBytes.end(), options.maxChunk)
        || options.inputBytes % options.minChunk != 0
        || options.inputBytes / options.minChunk > UINT32_MAX
        || options.inputBytes > std::numeric_limits<size_t>::max() / 16) {
        throw std::invalid_argument("invalid chunk range or input byte budget");
    }
    const size_t entries = options.alphabetSize();
    if (options.minChunk < entries
                + ZS_FlatPack_packedSize(ZS_FlatPackSize{ entries }, entries)) {
        throw std::invalid_argument(
                "minimum chunk cannot hold all alphabet entries and their indices");
    }
    if (options.alignment != "aligned" && options.alignment != "input-offset"
        && options.alignment != "output-offset"
        && options.alignment != "both-offset") {
        throw std::invalid_argument("unknown alignment");
    }
    if (options.outputOffsetBytes >= kAlignment
        || (options.outputOffsetBytes != 1 && options.outputOffset() == 0)) {
        throw std::invalid_argument(
                "non-default output skew requires an output-offset placement and must be below 32");
    }
    return options;
}

template <typename T>
DevicePtr<T> upload(const std::vector<T>& values_h)
{
    auto values_d = deviceAlloc<T>(values_h.size());
    ZL_CUDA_CHECK(cudaMemcpy(
            values_d.get(),
            values_h.data(),
            values_h.size() * sizeof(T),
            cudaMemcpyHostToDevice));
    return values_d;
}

struct Chunk {
    size_t alphabet;
    size_t packed;
    size_t packedBytes;
    size_t output;
    size_t count;
};

size_t append(std::vector<uint8_t>& storage_h, size_t bytes, size_t offset)
{
    // Guard bytes and allocation padding are deliberately outside the wire
    // budget. The initial output guard and each trailing guard stay intact.
    const size_t start =
            ((storage_h.size() + kAlignment - 1) & ~(kAlignment - 1)) + offset;
    storage_h.resize(start + bytes + 1, kGuard);
    return start;
}

struct Fixture {
    std::vector<uint8_t> input_h;
    std::vector<uint8_t> expected_h;
    std::vector<Chunk> chunks;
    std::array<size_t, kChunkBytes.size()> histogram{};
    size_t inputBytes  = 0;
    size_t outputBytes = 0;
};

Fixture makeFixture(const Options& options)
{
    const bool skewInput = options.alignment == "input-offset"
            || options.alignment == "both-offset";
    const auto first = std::lower_bound(
            kChunkBytes.begin(), kChunkBytes.end(), options.minChunk);
    const auto last =
            std::upper_bound(first, kChunkBytes.end(), options.maxChunk);
    const size_t entries = options.alphabetSize();
    const size_t maxRuns = options.inputBytes / options.minChunk;
    std::mt19937 sizes(kSizeSeed);
    std::mt19937_64 data(kDataSeed);
    Fixture fixture;
    fixture.expected_h.resize(kAlignment, kGuard);
    fixture.input_h.reserve(
            options.inputBytes + 2 * (kAlignment + 1) * maxRuns);
    fixture.expected_h.reserve(
            options.inputBytes * 8 / options.bits + (kAlignment + 1) * maxRuns);
    for (size_t remaining = options.inputBytes; remaining != 0;) {
        // The smallest bucket divides every other bucket and the budget,
        // so independently picked buckets always fill the budget exactly.
        const auto end     = std::upper_bound(first, last, remaining);
        const auto chosen  = first + sizes() % static_cast<size_t>(end - first);
        const size_t bytes = *chosen;
        const size_t packedBytes = bytes - entries;
        // Find the possible decoded lengths for this packed size, including
        // the encoder's one-bit end marker. Exercise more than one marker
        // position where possible without changing the encoded histogram.
        const size_t fullBits = 8 * (packedBytes - 1);
        const size_t minCount =
                std::max(entries, (fullBits + options.bits - 1) / options.bits);
        const size_t maxCount = (fullBits + 7) / options.bits;
        const size_t count    = minCount + data() % (maxCount - minCount + 1);

        // Offset only the packed source for input-offset. Alphabet and
        // packed stream offsets are exercised independently by CUDA tests.
        const size_t alphabet = append(fixture.input_h, entries, 0);
        const size_t packed   = append(fixture.input_h, packedBytes, skewInput);
        const size_t output =
                append(fixture.expected_h, count, options.outputOffset());
        auto* const original_h = fixture.expected_h.data() + output;
        const uint8_t base     = static_cast<uint8_t>(data());
        const uint8_t stride   = static_cast<uint8_t>(data() | 1);
        for (size_t i = 0; i < count; ++i) {
            // An odd stride permutes bytes. Ensure the CPU encoder sees
            // every symbol before filling the rest with random indices.
            const size_t index = i < entries ? i : data() % entries;
            original_h[i]      = static_cast<uint8_t>(base + stride * index);
        }
        const auto encoded = ZS_flatpackEncode(
                fixture.input_h.data() + alphabet,
                entries,
                fixture.input_h.data() + packed,
                packedBytes,
                original_h,
                count);
        if (ZS_FlatPack_isError(encoded)
            || ZS_FlatPack_alphabetSize(encoded) != entries
            || ZS_FlatPack_nbBits(encoded) != options.bits
            || ZS_FlatPack_packedSize(encoded, count) != packedBytes) {
            throw std::runtime_error(
                    "CPU Flatpack encoder missed the fixture shape");
        }
        fixture.chunks.push_back(
                { alphabet, packed, packedBytes, output, count });
        fixture.inputBytes += ZS_FlatPack_alphabetSize(encoded)
                + ZS_FlatPack_packedSize(encoded, count);
        fixture.outputBytes += count;
        ++fixture.histogram[static_cast<size_t>(chosen - kChunkBytes.begin())];
        remaining -= bytes;
    }
    if (fixture.inputBytes != options.inputBytes || fixture.outputBytes == 0
        || fixture.chunks.empty()) {
        throw std::runtime_error("incorrect Flatpack fixture totals");
    }
    return fixture;
}

void verify(const std::vector<uint8_t>& expected_h, const uint8_t* output_d)
{
    // The 1-bit fixture expands up to 8x. Verify in blocks instead of
    // making a second full host copy of the output.
    std::vector<uint8_t> actual_h(
            std::min(expected_h.size(), size_t{ 8 } << 20));
    for (size_t offset = 0; offset < expected_h.size();) {
        const size_t bytes =
                std::min(expected_h.size() - offset, actual_h.size());
        ZL_CUDA_CHECK(cudaMemcpy(
                actual_h.data(),
                output_d + offset,
                bytes,
                cudaMemcpyDeviceToHost));
        if (!std::equal(
                    actual_h.data(),
                    actual_h.data() + bytes,
                    expected_h.data() + offset)) {
            throw std::runtime_error("CPU/GPU output or guard bytes differ");
        }
        offset += bytes;
    }
}

struct RouteStats {
    uint32_t descriptors = 0;
    uint32_t blocks      = 0;
};

void print(
        const Options& options,
        const Fixture& fixture,
        const std::vector<double>& timesUs,
        RouteStats warp,
        RouteStats cta)
{
    const size_t descriptors  = size_t{ warp.descriptors } + cta.descriptors;
    const size_t blocks       = size_t{ warp.blocks } + cta.blocks;
    const unsigned launches   = (warp.blocks != 0) + (cta.blocks != 0);
    const int alignmentLength = static_cast<int>(options.alignment.size());
    const double medianUs = timesUs.empty() ? 0. : timesUs[timesUs.size() / 2];
    const double decodedTBps = medianUs > 0.
            ? static_cast<double>(fixture.outputBytes) / (1e6 * medianUs)
            : 0.;
    const double logicalTBps = medianUs > 0.
            ? (static_cast<double>(fixture.inputBytes) + fixture.outputBytes)
                    / (1e6 * medianUs)
            : 0.;
    if (options.raw) {
        std::printf(
                "width=1 bits=%u alignment=%.*s runs=%zu input_bytes=%zu output_bytes=%zu check=ok",
                options.bits,
                alignmentLength,
                options.alignment.data(),
                fixture.chunks.size(),
                fixture.inputBytes,
                fixture.outputBytes);
        std::printf(
                " output_offset=%zu descriptors=%zu blocks=%zu launches=%u warp_descriptors=%u cta_descriptors=%u",
                options.outputOffset(),
                descriptors,
                blocks,
                launches,
                warp.descriptors,
                cta.descriptors);
        if (!timesUs.empty()) {
            std::printf(
                    " median_us=%.3f decoded_TBps=%.3f logical_TBps=%.3f",
                    medianUs,
                    decodedTBps,
                    logicalTBps);
        }
        std::printf("\n");
        return;
    }

    int device = 0;
    cudaDeviceProp properties{};
    ZL_CUDA_CHECK(cudaGetDevice(&device));
    ZL_CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    std::printf(
            "GPU: %s | %s\n",
            properties.name,
            options.profile ? "one verified decode wave"
                            : "cold-cache kernel time");
    std::printf("Chunk histogram (encoded bytes: runs; seed %u):", kSizeSeed);
    for (size_t i = 0; i < fixture.histogram.size(); ++i) {
        if (fixture.histogram[i] != 0) {
            std::printf(" %zu:%zu", kChunkBytes[i], fixture.histogram[i]);
        }
    }
    std::printf(
            "\nflatpack: value=1 B, bits=%u, %zu runs, input=%zu B, output=%zu B\n",
            options.bits,
            fixture.chunks.size(),
            fixture.inputBytes,
            fixture.outputBytes);
    std::printf(
            "Plan: %zu descriptors (%u warp, %u CTA), %zu blocks, %u launches\n",
            descriptors,
            warp.descriptors,
            cta.descriptors,
            blocks,
            launches);
    if (timesUs.empty()) {
        std::printf("  %.*s: OK\n", alignmentLength, options.alignment.data());
    } else {
        std::printf(
                "flatpack | %-13.*s | OK   | median %8.3f ms | n=%zu\n",
                alignmentLength,
                options.alignment.data(),
                medianUs / 1000.,
                timesUs.size());
        std::printf(
                "  %.*s decoded: %.1f GB/s (%.3f TB/s)\n",
                alignmentLength,
                options.alignment.data(),
                decodedTBps * 1000.,
                decodedTBps);
        std::printf("  Encoded + decoded: %.3f TB/s\n", logicalTBps);
    }
}

void run(const Options& options)
{
    const auto fixture  = makeFixture(options);
    const auto input_d  = upload(fixture.input_h);
    const auto output_d = deviceAlloc<uint8_t>(fixture.expected_h.size());
    struct Group {
        FlatpackRoute route;
        FlatpackRouteLaunch launch;
        std::vector<FlatpackRange> descriptors_h;
        DevicePtr<FlatpackRange> descriptors_d;
        RouteStats stats;

        explicit Group(FlatpackRoute route_) : route(route_), launch(route_) {}
    };
    Group warp(FlatpackRoute::Warp), cta(FlatpackRoute::Cta);
    const bool warpFirst =
            flatpackRoute(fixture.chunks.front().count) == FlatpackRoute::Warp;
    const std::array<Group*, 2> groups =
            warpFirst ? std::array{ &warp, &cta } : std::array{ &cta, &warp };
    bool hasLargeTile = false;
    for (const auto& chunk : fixture.chunks) {
        const FlatpackRange run{ input_d.get() + chunk.alphabet,
                                 input_d.get() + chunk.packed,
                                 output_d.get() + chunk.output,
                                 chunk.packedBytes,
                                 chunk.count,
                                 static_cast<uint32_t>(options.alphabetSize()),
                                 options.bits,
                                 0,
                                 static_cast<uint32_t>(
                                         chunk.count * options.bits % 8) };
        if (flatpackRoute(chunk.count) == FlatpackRoute::Warp) {
            warp.descriptors_h.push_back(run);
        } else {
            hasLargeTile |= run.numElts >= kFlatpackTileElts;
            for (size_t i = 0; i < flatpackTileCount(chunk.count); ++i) {
                cta.descriptors_h.push_back(
                        flatpackTile(run, i * kFlatpackTileElts));
            }
        }
    }
    cta.launch = FlatpackRouteLaunch(FlatpackRoute::Cta, hasLargeTile);
    for (auto* group_h : groups) {
        if (group_h->descriptors_h.size()
            > flatpackMaxDescriptors(group_h->route)) {
            throw std::runtime_error(
                    "too many Flatpack descriptors in a route");
        }
        const auto numDescriptors =
                static_cast<uint32_t>(group_h->descriptors_h.size());
        group_h->stats = { numDescriptors,
                           group_h->launch.blocks(numDescriptors) };
        if (numDescriptors != 0) {
            group_h->descriptors_d = upload(group_h->descriptors_h);
        }
    }
    const size_t flushBytes = l2FlushBytes({});
    const auto flush_d      = deviceAlloc<uint8_t>(flushBytes);
    const CudaStream stream;
    const auto reset = [&] {
        ZL_CUDA_CHECK(cudaMemsetAsync(
                output_d.get(),
                kGuard,
                fixture.expected_h.size(),
                stream.get()));
    };
    const auto evict = [&] {
        ZL_CUDA_CHECK(
                cudaMemsetAsync(flush_d.get(), 0, flushBytes, stream.get()));
    };
    const auto decode = [&] {
        for (const auto* group_h : groups) {
            group_h->launch.launch(
                    group_h->descriptors_d.get(),
                    group_h->stats.descriptors,
                    stream.get());
        }
    };

    reset();
    evict();
    decode();
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    if (options.profile) {
        verify(fixture.expected_h, output_d.get());
        print(options, fixture, {}, warp.stats, cta.stats);
        return;
    }

    std::vector<double> timesUs;
    timesUs.reserve(options.samples);
    CudaEvent start, stop;
    for (size_t i = 0; i < options.samples; ++i) {
        if (i + 1 == options.samples) {
            // Do not let a correctly written warmup mask a missing store.
            reset();
        }
        evict();
        start.record(stream.get());
        decode();
        stop.record(stream.get());
        ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        timesUs.push_back(stop.elapsedMsSince(start) * 1000.);
    }
    verify(fixture.expected_h, output_d.get());
    std::sort(timesUs.begin(), timesUs.end());
    if (timesUs[timesUs.size() / 2] <= 0.) {
        throw std::runtime_error(
                "CUDA event resolution cannot time this fixture");
    }
    print(options, fixture, timesUs, warp.stats, cta.stats);
}

} // namespace
} // namespace openzl::gpu::bench

int main(int argc, char** argv)
{
    using namespace openzl::gpu::bench;
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::printf(
                "Usage: %s [--bits 1..8] [--input-bytes N] [--chunk-range MIN:MAX]\n"
                "  [--alignment aligned|input-offset|output-offset|both-offset]\n"
                "  [--output-offset-bytes N]\n"
                "  [--samples N|--profile] [--raw]\n"
                "  Defaults: 5 bits, 128 MiB encoded, 512:16384, aligned, 20 samples.\n"
                "  Encoded bytes include the alphabet and the packed stream's marker/padding.\n"
                "  MIN/MAX: powers of two from 32 to 32768 that fit the alphabet;\n"
                "  N must be divisible by MIN. Offsets default to one byte (packed plane, output).\n"
                "  --profile  One verified decode wave, no event timing.\n"
                "  --raw      One key=value result line.\n",
                argv[0]);
        return 0;
    }
    try {
        run(parse(argc, argv));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
