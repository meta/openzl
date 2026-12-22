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
#include <cstring>
#include <exception>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <vector>

#include "contrib/gpu/src/bench/gpu_bench.cuh"
#include "contrib/gpu/src/codecs/delta/decode_delta.cuh"
#include "contrib/gpu/src/codecs/delta/decode_delta_cuda.hpp"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "openzl/codecs/delta/encode_delta_kernel.h"
#include "openzl/shared/mem.h"

namespace openzl::gpu::bench {
namespace {

constexpr std::array<size_t, 17> kChunkBytes{
    64,    128,   256,    512,    1024,   2048,    4096,    8192,    16384,
    32768, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304,
};
constexpr uint8_t kGuard    = 0xda;
constexpr size_t kAlignment = 32;

struct Options {
    size_t width               = 2;
    size_t inputBytes          = size_t{ 128 } << 20;
    size_t minChunk            = 512;
    size_t maxChunk            = 16384;
    size_t samples             = 20;
    std::string_view alignment = "aligned";
    bool profile               = false;
    bool raw                   = false;
};

size_t number(std::string_view text)
{
    size_t value      = 0;
    const auto end    = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value == 0) {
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
        if (option == "--value-bytes") {
            options.width = number(value);
        } else if (option == "--input-bytes") {
            options.inputBytes = number(value);
        } else if (option == "--samples") {
            options.samples = number(value);
        } else if (option == "--alignment") {
            options.alignment = value;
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
    if (options.width != 1 && options.width != 2 && options.width != 4
        && options.width != 8) {
        throw std::invalid_argument("value width must be 1, 2, 4, or 8");
    }
    if (options.minChunk > options.maxChunk
        || !std::binary_search(
                kChunkBytes.begin(), kChunkBytes.end(), options.minChunk)
        || !std::binary_search(
                kChunkBytes.begin(), kChunkBytes.end(), options.maxChunk)
        || options.inputBytes % options.minChunk != 0
        || options.inputBytes > std::numeric_limits<size_t>::max() / 2
        || options.inputBytes / options.minChunk > UINT32_MAX) {
        throw std::invalid_argument("invalid chunk range or input byte budget");
    }
    if (options.alignment != "aligned" && options.alignment != "input-offset"
        && options.alignment != "output-offset"
        && options.alignment != "both-offset") {
        throw std::invalid_argument("unknown alignment");
    }
    return options;
}

template <typename T>
DevicePtr<T> upload(const std::vector<T>& values)
{
    auto device = deviceAlloc<T>(values.size());
    if (!values.empty()) {
        ZL_CUDA_CHECK(cudaMemcpy(
                device.get(),
                values.data(),
                values.size() * sizeof(T),
                cudaMemcpyHostToDevice));
    }
    return device;
}

// The CPU kernel takes native numeric arrays, but CUDA reads/writes
// little-endian. Offset the finished bytes, not the encoder's pointers.
template <typename T>
void copyNumeric(uint8_t* dst_h, const std::vector<T>& values, size_t count)
{
    if (ZL_isLittleEndian()) {
        std::memcpy(dst_h, values.data(), count * sizeof(T));
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        for (size_t j = 0; j < sizeof(T); ++j) {
            dst_h[i * sizeof(T) + j] =
                    static_cast<uint8_t>(values[i] >> (8 * j));
        }
    }
}

struct Chunk {
    size_t src;
    size_t dst;
    size_t numElts;
    uint64_t seed;
};

struct Batch {
    std::vector<uint8_t> input;
    std::vector<uint8_t> expected;
    std::vector<Chunk> chunks;
    std::array<size_t, kChunkBytes.size()> histogram{};
    size_t outputBytes = 0;
};

size_t append(std::vector<uint8_t>& bytes, size_t size, bool offset)
{
    // Include space for canaries before and after each output.
    const size_t start = (bytes.size() + kAlignment - 1) & ~(kAlignment - 1);
    bytes.resize(start + offset + size + 1, kGuard);
    return start + offset;
}

template <typename T>
Batch makeBatch(const Options& options)
{
    const bool skewInput = options.alignment == "input-offset"
            || options.alignment == "both-offset";
    const bool skewOutput = options.alignment == "output-offset"
            || options.alignment == "both-offset";
    const auto first = std::lower_bound(
            kChunkBytes.begin(), kChunkBytes.end(), options.minChunk);
    const auto last =
            std::upper_bound(first, kChunkBytes.end(), options.maxChunk);
    const size_t slots = options.inputBytes / options.minChunk;
    Batch batch;
    batch.input.reserve(options.inputBytes + slots * (kAlignment + 1));
    batch.expected.reserve(
            kAlignment + options.inputBytes
            + slots * (sizeof(T) + kAlignment + 1));
    batch.expected.resize(kAlignment, kGuard);
    std::vector<T> original(1 + options.maxChunk / sizeof(T));
    std::vector<T> deltas(options.maxChunk / sizeof(T));
    std::mt19937 sizes(1234);
    std::mt19937_64 data(5678);
    for (size_t remaining = options.inputBytes; remaining != 0;) {
        // Every bucket and the budget are multiples of the smallest bucket.
        const auto end     = std::upper_bound(first, last, remaining);
        const auto chosen  = first + sizes() % static_cast<size_t>(end - first);
        const size_t bytes = *chosen;
        ++batch.histogram[static_cast<size_t>(chosen - kChunkBytes.begin())];
        remaining -= bytes;

        const size_t count       = 1 + bytes / sizeof(T);
        const size_t outputBytes = count * sizeof(T);
        const size_t src         = append(batch.input, bytes, skewInput);
        const size_t dst = append(batch.expected, outputBytes, skewOutput);
        std::array<uint8_t, sizeof(uint64_t)> header{};
        std::generate_n(
                original.data(), count, [&] { return static_cast<T>(data()); });
        ZS_deltaEncode(
                header.data(),
                deltas.data(),
                original.data(),
                count,
                sizeof(T));
        copyNumeric(batch.input.data() + src, deltas, count - 1);
        copyNumeric(batch.expected.data() + dst, original, count);
        batch.chunks.push_back({ src, dst, count, ZL_readLE64(header.data()) });
        batch.outputBytes += outputBytes;
    }
    return batch;
}

Batch makeBatch(const Options& options)
{
    switch (options.width) {
        case 1:
            return makeBatch<uint8_t>(options);
        case 2:
            return makeBatch<uint16_t>(options);
        case 4:
            return makeBatch<uint32_t>(options);
        case 8:
            return makeBatch<uint64_t>(options);
    }
    throw std::logic_error("invalid width");
}

void run(const Options& options)
{
    const auto batch   = makeBatch(options);
    const auto& chunks = batch.chunks;
    if (chunks.empty()
        || batch.outputBytes
                != options.inputBytes + chunks.size() * options.width) {
        throw std::logic_error("unexpected delta fixture size");
    }
    const auto input_d  = upload(batch.input);
    const auto output_d = deviceAlloc<uint8_t>(batch.expected.size());
    std::vector<DeltaRange> ranges;
    std::vector<DeltaExtent> extents;
    size_t maxRegularTiles   = 0;
    size_t mediumRuns        = 0;
    size_t smallMixRuns      = 0;
    size_t denseExtentRuns   = 0;
    size_t maxDenseTiles     = 0;
    bool denseExtentsAligned = true;
    const auto mode          = deltaCudaModeOnCurrentDevice();
    const bool widePackets   = mode == DeltaCudaMode::widePackets;
    const auto smallRunBytes = deltaSmallRunBytes(options.width, mode);
    const auto maxWarpBytes  = deltaMaxWarpRunBytes(options.width);
    ranges.reserve(chunks.size());
    for (const auto& chunk : chunks) {
        const DeltaRange range{
            input_d.get() + chunk.src,
            output_d.get() + chunk.dst,
            chunk.numElts,
            chunk.seed,
            static_cast<uint8_t>(options.width),
            true,
        };
        const size_t bytes = (chunk.numElts - 1) * options.width;
        if (bytes <= maxWarpBytes) {
            ranges.push_back(range);
            smallMixRuns +=
                    canTileSmallDeltaMixRun(chunk.numElts, options.width, mode);
            if (bytes > smallRunBytes) {
                ++mediumRuns;
                maxRegularTiles = std::max(
                        maxRegularTiles,
                        deltaTileCount(chunk.numElts, options.width));
            }
        } else {
            const size_t tiles = deltaTileCount(chunk.numElts, options.width);
            if (canUseDenseDeltaWarpExtent(
                        chunk.numElts, options.width, mode)) {
                ++denseExtentRuns;
                maxDenseTiles       = std::max(maxDenseTiles, tiles);
                denseExtentsAligned = denseExtentsAligned
                        && hasDenseDeltaWarpAlignment(range, mode);
            }
            const size_t count = deltaExtentCount(tiles);
            if (count
                > size_t(INT32_MAX) / kDeltaTilesPerExtent - extents.size()) {
                throw std::length_error("too many extents");
            }
            for (size_t i = 0; i < count; ++i) {
                extents.push_back(
                        { range,
                          static_cast<uint32_t>(i * kDeltaTilesPerExtent) });
            }
        }
    }
    std::vector<DeltaRange> denseExtents;
    if (useDenseDeltaWarpExtents(
                extents.size(), denseExtentRuns, maxDenseTiles, mode)) {
        denseExtents.reserve(extents.size());
        for (const auto& extent : extents) {
            denseExtents.push_back(extent.run);
        }
        extents.clear();
    }
    const auto ranges_d         = upload(ranges);
    const auto extents_d        = upload(extents);
    const auto denseExtents_d   = upload(denseExtents);
    const auto denseCount       = static_cast<uint32_t>(denseExtents.size());
    const auto count            = static_cast<uint32_t>(ranges.size());
    const auto numExtents       = static_cast<uint32_t>(extents.size());
    const unsigned regularShift = deltaTileShift(maxRegularTiles);
    const size_t regularTiles =
            tileSparseDeltaRuns(count, mediumRuns, regularShift, mode)
                    || tileSmallDeltaMix(count, mediumRuns, smallMixRuns)
            ? size_t{ count } << regularShift
            : 0;
    const auto tailRuns = static_cast<uint32_t>(
            regularTiles == 0 && tileDeltaTail(count, mediumRuns, mode)
                    ? mediumRuns
                    : 0);
    const bool compactTail =
            tailRuns != 0 && !inlineDeltaExtents(tailRuns, count);
    DeltaInlineExtents inlineTail{};
    if (tailRuns != 0 && !compactTail) {
        size_t at = 0;
        for (const auto& range : ranges) {
            if ((range.nbElts - 1) * options.width > smallRunBytes) {
                inlineTail.extents[at++].run = range;
            }
        }
    }
    const auto tail_d =
            deviceAlloc<DeltaRange>(compactTail ? tailRuns : size_t{ 0 });
    const size_t tailTiles   = size_t{ tailRuns } << regularShift;
    const size_t extentTiles = size_t{ numExtents } << kDeltaExtentTileShift;
    const size_t denseTiles  = denseExtentsAligned
             ? 0
             : size_t{ denseCount } << kDeltaExtentTileShift;
    const size_t denseBlocks = denseExtentsAligned ? 0
                                                   : size_t{ denseCount }
                    << deltaDenseExtentTileShift(denseCount, widePackets);
    const size_t numTiles =
            std::max({ regularTiles, tailTiles, extentTiles, denseTiles });
    const auto aggregates_d = deviceAlloc<uint64_t>(numTiles);
    const auto inclusives_d = deviceAlloc<uint64_t>(numTiles);
    const auto flags_d      = deviceAlloc<uint32_t>(numTiles + 1 + compactTail);
    const CudaStream stream;
    const auto resetOutput = [&] {
        ZL_CUDA_CHECK(cudaMemsetAsync(
                output_d.get(), kGuard, batch.expected.size(), stream.get()));
    };
    const auto resetTileState = [&](size_t tiles) {
        ZL_CUDA_CHECK(cudaMemsetAsync(
                flags_d.get(),
                0,
                (tiles + 1 + compactTail) * sizeof(uint32_t),
                stream.get()));
        return DeltaTileState{ aggregates_d.get(),
                               inclusives_d.get(),
                               flags_d.get(),
                               flags_d.get() + tiles };
    };
    const auto launch = [&] {
        const auto tailState =
                tailRuns != 0 ? resetTileState(tailTiles) : DeltaTileState{};
        if (regularTiles != 0) {
            launchDeltaTiledRuns(
                    ranges_d.get(),
                    resetTileState(regularTiles),
                    count,
                    regularShift,
                    widePackets,
                    stream.get());
        } else {
            launchDeltaRuns(
                    ranges_d.get(),
                    count,
                    mode,
                    stream.get(),
                    tailRuns != 0,
                    compactTail ? DeltaWarpTail{ tail_d.get(),
                                                 tailState.next_d + 1 }
                                : DeltaWarpTail{});
        }
        if (compactTail) {
            launchDeltaTiledRuns(
                    tail_d.get(),
                    tailState,
                    tailRuns,
                    regularShift,
                    widePackets,
                    stream.get());
        } else if (tailRuns != 0) {
            launchInlineDeltaExtents(
                    inlineTail,
                    tailState,
                    tailRuns,
                    regularShift,
                    widePackets,
                    stream.get());
        }
        if (denseTiles != 0) {
            launchDeltaTiledRuns(
                    denseExtents_d.get(),
                    resetTileState(denseTiles),
                    denseCount,
                    kDeltaExtentTileShift,
                    widePackets,
                    stream.get(),
                    /* denseWideExtents */ true);
        } else if (denseCount != 0) {
            launchDeltaRuns(
                    denseExtents_d.get(), denseCount, mode, stream.get());
        } else if (numExtents != 0) {
            launchDeltaExtents(
                    extents_d.get(),
                    resetTileState(extentTiles),
                    numExtents,
                    kDeltaExtentTileShift,
                    widePackets,
                    stream.get());
        }
    };
    const size_t flushBytes = l2FlushBytes({});
    const auto flush        = deviceAlloc<uint8_t>(flushBytes);
    const auto flushL2      = [&] {
        ZL_CUDA_CHECK(
                cudaMemsetAsync(flush.get(), 0, flushBytes, stream.get()));
    };
    resetOutput();
    std::vector<double> timesUs;
    if (options.profile) {
        flushL2();
        launch();
    } else {
        launch(); // Untimed warm-up.
        CudaEvent start, stop;
        timesUs.reserve(options.samples);
        for (size_t i = 0; i < options.samples; ++i) {
            if (i + 1 == options.samples) {
                // Verify a timed launch without reusing warm-up output.
                resetOutput();
            }
            flushL2();
            start.record(stream.get());
            launch();
            stop.record(stream.get());
            ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
            timesUs.push_back(stop.elapsedMsSince(start) * 1000.);
        }
    }
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    std::vector<uint8_t> actual(batch.expected.size());
    ZL_CUDA_CHECK(cudaMemcpy(
            actual.data(),
            output_d.get(),
            actual.size(),
            cudaMemcpyDeviceToHost));
    if (actual != batch.expected) {
        throw std::runtime_error("CPU/GPU output or guard bytes differ");
    }

    const auto alignLength = static_cast<int>(options.alignment.size());
    const auto* alignment  = options.alignment.data();
    std::sort(timesUs.begin(), timesUs.end());
    const double medianUs = timesUs.empty() ? 0. : timesUs[timesUs.size() / 2];
    if (!options.profile && medianUs <= 0.) {
        throw std::runtime_error(
                "CUDA timer did not measure a positive duration");
    }
    const double decodedTBps = medianUs > 0.
            ? static_cast<double>(batch.outputBytes) / (1e6 * medianUs)
            : 0.;
    if (options.raw) {
        std::printf(
                "width=%zu alignment=%.*s runs=%zu input_bytes=%zu output_bytes=%zu check=ok warp_runs=%u tile_slots=%zu",
                options.width,
                alignLength,
                alignment,
                chunks.size(),
                options.inputBytes,
                batch.outputBytes,
                (denseExtentsAligned ? denseCount : 0)
                        + (regularTiles == 0 ? count - tailRuns : 0),
                regularTiles + tailTiles + extentTiles + denseBlocks);
        if (!options.profile) {
            std::printf(
                    " median_us=%.3f decoded_TBps=%.3f", medianUs, decodedTBps);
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
            options.profile         ? "one verified decode"
                    : numTiles != 0 ? "cold-cache decode and tile reset"
                                    : "cold-cache kernel time");
    std::printf("Chunk histogram (encoded payload bytes: runs; seed 1234):");
    for (size_t i = 0; i < batch.histogram.size(); ++i) {
        if (batch.histogram[i] != 0) {
            std::printf(" %zu:%zu", kChunkBytes[i], batch.histogram[i]);
        }
    }
    std::printf(
            "\ndelta_int: value=%zu B, %zu runs, input=%zu B (deltas only), output=%zu B\n",
            options.width,
            chunks.size(),
            options.inputBytes,
            batch.outputBytes);
    if (options.profile) {
        std::printf("  %.*s: OK\n", alignLength, alignment);
    } else {
        std::printf(
                "delta_int | %-13.*s | OK | median %8.3f ms | n=%zu\n",
                alignLength,
                alignment,
                medianUs / 1000.,
                timesUs.size());
        std::printf(
                "  %.*s decoded: %.1f GB/s (%.3f TB/s)\n",
                alignLength,
                alignment,
                decodedTBps * 1000.,
                decodedTBps);
    }
}

} // namespace
} // namespace openzl::gpu::bench

int main(int argc, char** argv)
{
    using namespace openzl::gpu::bench;
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::printf(
                "Usage: %s [--value-bytes 1|2|4|8] [--input-bytes N]\n"
                "  [--chunk-range MIN:MAX] [--alignment aligned|input-offset|output-offset|both-offset]\n"
                "  [--samples N|--profile] [--raw]\n"
                "  Chunk sizes are powers of two from 64 bytes to 4 MiB.\n"
                "  Input budget must be a multiple of MIN and counts only encoded\n"
                "  deltas, excluding seeds, descriptors, guards and padding.\n",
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
