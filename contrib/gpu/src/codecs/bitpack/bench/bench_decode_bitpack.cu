// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <map>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <vector>

#include "contrib/gpu/src/bench/gpu_bench.cuh"
#include "contrib/gpu/src/codecs/bitpack/decode_bitpack.cuh"
#include "contrib/gpu/src/codecs/bitpack/decode_bitpack_optimized.cuh"
#include "contrib/gpu/src/codecs/bitpack/tests/bitpack_test_frames.hpp"
#include "contrib/gpu/src/common/cuda_raii.cuh"

namespace openzl::gpu::bench {
namespace {

constexpr uint8_t kGuard     = 0xda;
constexpr size_t kAlignment  = 32;
constexpr size_t kCheckBlock = size_t{ 4 } << 20;

struct Options {
    std::string_view codec     = "serial";
    std::string_view alignment = "aligned";
    size_t width               = 0;
    size_t bits                = 0;
    size_t inputBytes          = size_t{ 128 } << 20;
    size_t minChunk            = 512;
    size_t maxChunk            = 16384;
    size_t samples             = 20;
    size_t outputSkew          = 0;
    std::vector<size_t> runElements;
    bool profile  = false;
    bool raw      = false;
    bool haveBits = false;

    bool serial() const
    {
        return codec == "serial";
    }

    size_t inputOffset() const
    {
        return alignment == "input-offset" || alignment == "both-offset";
    }

    bool skewOutput() const
    {
        return alignment == "output-offset" || alignment == "both-offset";
    }
};

size_t number(std::string_view text, bool allowZero = false)
{
    size_t value      = 0;
    const auto end    = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end
        || (!allowZero && value == 0)) {
        throw std::invalid_argument("expected an integer in range");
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
        if (option == "--codec") {
            options.codec = value;
        } else if (option == "--value-bytes") {
            options.width = number(value);
        } else if (option == "--bits") {
            options.bits     = number(value, true);
            options.haveBits = true;
        } else if (option == "--input-bytes") {
            options.inputBytes = number(value);
        } else if (option == "--samples") {
            options.samples = number(value);
        } else if (option == "--run-elements") {
            options.runElements.push_back(number(value));
        } else if (option == "--alignment") {
            options.alignment = value;
        } else if (option == "--output-offset-bytes") {
            options.outputSkew = number(value);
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
    if (!options.serial() && options.codec != "int") {
        throw std::invalid_argument("codec must be serial or int");
    }
    if (options.width == 0) {
        options.width = options.serial() ? 1 : 4;
    }
    if (options.width != 1 && options.width != 2 && options.width != 4
        && options.width != 8) {
        throw std::invalid_argument("value width must be 1, 2, 4, or 8");
    }
    if (options.serial() && options.width != 1) {
        throw std::invalid_argument("serial bitpack requires one-byte values");
    }
    if (!options.haveBits) {
        options.bits =
                options.serial() ? 3 : std::min<size_t>(17, 8 * options.width);
    }
    if (options.bits > 8 * options.width) {
        throw std::invalid_argument("packed bits exceed the value width");
    }
    if (options.inputBytes > std::numeric_limits<size_t>::max() / 128) {
        throw std::invalid_argument("input byte budget is too large");
    }
    if (options.alignment != "aligned" && options.alignment != "input-offset"
        && options.alignment != "output-offset"
        && options.alignment != "both-offset") {
        throw std::invalid_argument("unknown alignment");
    }
    if (options.outputSkew != 0
        && (!options.skewOutput() || options.outputSkew >= kAlignment)) {
        throw std::invalid_argument(
                "output offset must be 1..31 and requires an offset output");
    }
    if (options.skewOutput() && options.outputSkew == 0) {
        options.outputSkew = 1;
    }
    return options;
}

template <typename T>
DevicePtr<T> upload(const std::vector<T>& values)
{
    auto device = deviceAlloc<T>(values.size());
    ZL_CUDA_CHECK(cudaMemcpy(
            device.get(),
            values.data(),
            values.size() * sizeof(T),
            cudaMemcpyHostToDevice));
    return device;
}

size_t append(
        std::vector<uint8_t>& bytes,
        const std::vector<uint8_t>& payload,
        size_t skew)
{
    // Align each run independently, with canaries between destinations.
    const size_t start =
            ((bytes.size() + kAlignment - 1) & ~(kAlignment - 1)) + skew;
    bytes.resize(start, kGuard);
    bytes.insert(bytes.end(), payload.begin(), payload.end());
    bytes.push_back(kGuard);
    return start;
}

struct Chunk {
    size_t src;
    size_t dst;
    size_t inputBytes;
    size_t numElts;
};

std::vector<test::BitpackBenchChunk> chunkShapes(
        const Options& options,
        unsigned bits)
{
    if (options.runElements.empty()) {
        return test::bitpackBenchChunks(
                options.inputBytes, options.minChunk, options.maxChunk, bits);
    }
    std::vector<test::BitpackBenchChunk> shapes;
    for (const auto elts : options.runElements) {
        if (elts > (std::numeric_limits<size_t>::max() - 7) / 64) {
            throw std::invalid_argument("run is too large");
        }
        shapes.push_back({ (elts * bits + 7) / 8, elts });
    }
    return shapes;
}

struct RouteBatch {
    RouteBatch(BitpackRoute kind, unsigned format)
            : route(kind), launch(kind), stagedFormat(format)
    {
    }

    BitpackRoute route;
    BitpackLaunch launch;
    unsigned stagedFormat;
    std::vector<BitpackRange> descriptors;
    DevicePtr<BitpackRange> descriptors_d;
    std::vector<BitpackPacketTile> packets;
    DevicePtr<BitpackPacketTile> packets_d;
    size_t runs = 0;
};

void verify(const uint8_t* output_d, const std::vector<uint8_t>& expected)
{
    std::vector<uint8_t> actual(std::min(kCheckBlock, expected.size()));
    for (size_t offset = 0; offset < expected.size(); offset += actual.size()) {
        const size_t bytes = std::min(actual.size(), expected.size() - offset);
        ZL_CUDA_CHECK(cudaMemcpy(
                actual.data(),
                output_d + offset,
                bytes,
                cudaMemcpyDeviceToHost));
        if (!std::equal(
                    actual.data(),
                    actual.data() + bytes,
                    expected.data() + offset)) {
            throw std::runtime_error("CPU/GPU output or guard bytes differ");
        }
    }
}

void run(const Options& options)
{
    const auto requestedBits = static_cast<unsigned>(options.bits);
    const auto bits          = std::max(1u, requestedBits);
    const auto shapes        = chunkShapes(options, bits);
    if (shapes.size() > UINT32_MAX) {
        throw std::invalid_argument("too many bitpack runs");
    }
    test::BitpackFixtureEncoder encoder;
    std::vector<uint8_t> input, expected(kAlignment, kGuard);
    std::vector<Chunk> chunks;
    chunks.reserve(shapes.size());
    std::map<size_t, size_t> histogram;
    size_t inputBytes  = 0;
    size_t outputBytes = 0;
    for (const auto& shape : shapes) {
        const auto fixture = encoder.encode(
                options.serial(),
                options.width,
                shape.numElts,
                requestedBits,
                5678 + chunks.size());
        if (fixture.packed.size() != shape.encodedBytes
            || fixture.nbBits != bits
            || fixture.decoded.size() != shape.numElts * options.width) {
            throw std::runtime_error(
                    "CPU encoder returned unexpected fixture bytes");
        }
        ++histogram[fixture.packed.size()];
        inputBytes += fixture.packed.size();
        outputBytes += fixture.decoded.size();
        chunks.push_back(
                {
                        append(input, fixture.packed, options.inputOffset()),
                        append(expected, fixture.decoded, options.outputSkew),
                        fixture.packed.size(),
                        fixture.output.numElts,
                });
    }

    const auto input_d  = upload(input);
    const auto output_d = deviceAlloc<uint8_t>(expected.size());
    std::vector<RouteBatch> batches;
    for (const auto& chunk : chunks) {
        const BitpackRange range{
            input_d.get() + chunk.src,
            output_d.get() + chunk.dst,
            chunk.inputBytes,
            chunk.numElts,
            static_cast<uint32_t>(options.width),
            bits,
        };
        const BitpackTiles tiles(range.nbElts, range.eltWidth, range.nbBits);
        auto batch = std::find_if(
                batches.begin(), batches.end(), [&](const auto& b) {
                    return b.route == tiles.route();
                });
        if (batch == batches.end()) {
            const auto stagedFormat = tiles.route() == BitpackRoute::Block
                    ? stagedPacketFormat(range.eltWidth, bits)
                    : 0;
            batches.emplace_back(tiles.route(), stagedFormat);
            batch = batches.end() - 1;
        }
        ++batch->runs;
        for (size_t i = 0; i < tiles.size(); ++i) {
            const auto tile = tiles.at(range, i);
            if (batch->stagedFormat != 0) {
                batch->packets.push_back(bitpackPacketTile(tile));
            } else {
                batch->descriptors.push_back(tile);
                batch->launch.addRun(tile);
            }
        }
    }
    size_t warpRuns    = 0;
    size_t blockRuns   = 0;
    size_t descriptors = 0;
    for (auto& batch : batches) {
        const size_t count = batch.descriptors.size() + batch.packets.size();
        if (count > UINT32_MAX) {
            throw std::invalid_argument("too many bitpack descriptors");
        }
        if (batch.stagedFormat != 0) {
            batch.packets_d = upload(batch.packets);
        } else {
            batch.descriptors_d = upload(batch.descriptors);
        }
        descriptors += count;
        if (isBitpackWarp(batch.route)) {
            warpRuns += batch.runs;
        } else {
            blockRuns += batch.runs;
        }
    }
    const CudaStream stream;
    const auto launch = [&] {
        for (const auto& batch : batches) {
            if (batch.stagedFormat != 0) {
                launchStagedBitpackPackets(
                        batch.packets_d.get(),
                        static_cast<uint32_t>(batch.packets.size()),
                        stagedPacketWidth(batch.stagedFormat),
                        stagedPacketBits(batch.stagedFormat),
                        stream.get());
            } else {
                batch.launch.launch(
                        batch.descriptors_d.get(),
                        static_cast<uint32_t>(batch.descriptors.size()),
                        stream.get());
            }
        }
    };
    ZL_CUDA_CHECK(cudaMemsetAsync(
            output_d.get(), kGuard, expected.size(), stream.get()));
    launch();
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));

    std::vector<double> timesUs;
    if (!options.profile) {
        const size_t flushBytes = l2FlushBytes({});
        const auto flush        = deviceAlloc<uint8_t>(flushBytes);
        CudaEvent start, stop;
        timesUs.reserve(options.samples);
        for (size_t i = 0; i < options.samples; ++i) {
            ZL_CUDA_CHECK(
                    cudaMemsetAsync(flush.get(), 0, flushBytes, stream.get()));
            start.record(stream.get());
            launch();
            stop.record(stream.get());
            ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
            timesUs.push_back(stop.elapsedMsSince(start) * 1000.);
        }
        std::sort(timesUs.begin(), timesUs.end());
        if (timesUs[timesUs.size() / 2] <= 0.) {
            throw std::runtime_error("nonpositive GPU event median");
        }
    }
    verify(output_d.get(), expected);

    const int codecLength     = static_cast<int>(options.codec.size());
    const int alignmentLength = static_cast<int>(options.alignment.size());
    const double medianUs = timesUs.empty() ? 0. : timesUs[timesUs.size() / 2];
    const double decodedTBps = medianUs > 0.
            ? static_cast<double>(outputBytes) / (1e6 * medianUs)
            : 0.;
    const double logicalTBps = medianUs > 0.
            ? (static_cast<double>(inputBytes)
               + static_cast<double>(outputBytes))
                    / (1e6 * medianUs)
            : 0.;
    if (options.raw) {
        std::printf(
                "codec=%.*s width=%zu bits=%u alignment=%.*s runs=%zu input_bytes=%zu output_bytes=%zu check=ok"
                " forced_bits=1 value_bits=%u descriptors=%zu input_offset=%zu output_offset=%zu requested_input_bytes=%zu"
                " warp_runs=%zu block_runs=%zu launches=%zu",
                codecLength,
                options.codec.data(),
                options.width,
                bits,
                alignmentLength,
                options.alignment.data(),
                chunks.size(),
                inputBytes,
                outputBytes,
                requestedBits,
                descriptors,
                options.inputOffset(),
                options.outputSkew,
                options.runElements.empty() ? options.inputBytes : inputBytes,
                warpRuns,
                blockRuns,
                batches.size());
        if (!options.profile) {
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
            options.profile ? "one verified batch" : "cold-cache kernel time");
    std::printf("Chunk histogram (encoded bytes: runs; seed 1234):");
    for (const auto& [bytes, runs] : histogram) {
        std::printf(" %zu:%zu", bytes, runs);
    }
    std::printf(
            "\nbitpack_%.*s: value=%zu B, bits=%u (forced input range),"
            " %zu runs, input=%zu B, output=%zu B, offsets=%zu/%zu B\n",
            codecLength,
            options.codec.data(),
            options.width,
            bits,
            chunks.size(),
            inputBytes,
            outputBytes,
            options.inputOffset(),
            options.outputSkew);
    if (options.runElements.empty() && inputBytes != options.inputBytes) {
        std::printf("  requested input: %zu B\n", options.inputBytes);
    }
    std::printf(
            "  %zu warp runs, %zu block runs, %zu descriptors, %zu launches\n",
            warpRuns,
            blockRuns,
            descriptors,
            batches.size());
    if (options.profile) {
        std::printf("  %.*s: OK\n", alignmentLength, options.alignment.data());
    } else {
        std::printf(
                "bitpack_%.*s | %-13.*s | OK | median %8.3f ms | n=%zu\n",
                codecLength,
                options.codec.data(),
                alignmentLength,
                options.alignment.data(),
                medianUs / 1000.,
                timesUs.size());
        std::printf(
                "  %.*s decoded: %.1f GB/s (%.3f TB/s); logical: %.3f TB/s\n",
                alignmentLength,
                options.alignment.data(),
                decodedTBps * 1000.,
                decodedTBps,
                logicalTBps);
    }
}

} // namespace
} // namespace openzl::gpu::bench

int main(int argc, char** argv)
{
    using namespace openzl::gpu::bench;
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::printf(
                "Usage: %s [--codec serial|int] [--value-bytes 1|2|4|8] [--bits B]\n"
                "  [--input-bytes N] [--chunk-range MIN:MAX]\n"
                "  [--run-elements N ...] (one entry per run; replaces byte budget)\n"
                "  [--alignment aligned|input-offset|output-offset|both-offset]\n"
                "  [--output-offset-bytes N] [--samples N|--profile] [--raw]\n"
                "  Default: serial, 128 MiB encoded, 512:16384, aligned, 20 samples.\n"
                "  --bits 0 uses zero values (the wire format still uses 1 bit).\n"
                "  Offsets are one byte unless an output offset is supplied (16 for split stores).\n"
                "  --profile  Verify one decode batch without timing samples.\n"
                "  --raw      Print one key=value line for scripts.\n",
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
