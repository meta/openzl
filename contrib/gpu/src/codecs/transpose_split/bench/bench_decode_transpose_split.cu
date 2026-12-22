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
#include <utility>
#include <vector>

#include "contrib/gpu/src/bench/gpu_bench.cuh"
#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split.cuh"
#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_cuda.hpp"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "openzl/codecs/transpose/encode_transpose_kernel.h"
#include "openzl/common/limits.h"
#include "openzl/zl_version.h"

namespace openzl::gpu::bench {
namespace {

constexpr std::array<size_t, 7> kChunkBytes{
    512, 1024, 2048, 4096, 8192, 16384, 32768,
};
constexpr uint8_t kGuard    = 0xda;
constexpr size_t kAlignment = 32;

struct Options {
    size_t width      = 4;
    size_t inputBytes = size_t{ 128 } << 20;
    size_t minChunk   = 512;
    size_t maxChunk   = 16384;
    size_t samples    = 20;
    size_t repeat     = 1;
    std::vector<size_t> runElements;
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
    bool randomSizesRequested = false;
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
            options.inputBytes   = number(value);
            randomSizesRequested = true;
        } else if (option == "--samples") {
            options.samples = number(value);
        } else if (option == "--alignment") {
            options.alignment = value;
        } else if (option == "--run-elements") {
            for (auto rest = value;;) {
                const auto comma = rest.find(',');
                options.runElements.push_back(number(rest.substr(0, comma)));
                if (comma == std::string_view::npos) {
                    break;
                }
                rest.remove_prefix(comma + 1);
            }
        } else if (option == "--repeat") {
            options.repeat = number(value);
        } else if (option == "--chunk-range") {
            randomSizesRequested = true;
            const auto colon     = value.find(':');
            if (colon == std::string_view::npos) {
                throw std::invalid_argument("chunk range must be MIN:MAX");
            }
            options.minChunk = number(value.substr(0, colon));
            options.maxChunk = number(value.substr(colon + 1));
        } else {
            throw std::invalid_argument("unknown benchmark option");
        }
    }
    if (options.width > ZL_transformOutStreamsLimit(ZL_MAX_FORMAT_VERSION)) {
        throw std::invalid_argument("value width exceeds the wire limit");
    }
    constexpr size_t maxBytes = std::numeric_limits<size_t>::max() / 2;
    if (!options.runElements.empty()) {
        if (randomSizesRequested) {
            throw std::invalid_argument(
                    "--run-elements cannot be combined with a chunk range or byte budget");
        }
        size_t bytes = 0;
        for (const size_t count : options.runElements) {
            if (count > (maxBytes - bytes) / options.width) {
                throw std::invalid_argument("run list is too large");
            }
            bytes += count * options.width;
        }
        if (options.repeat > maxBytes / bytes) {
            throw std::invalid_argument("repeated run list is too large");
        }
        options.inputBytes = bytes * options.repeat;
    } else if (
            options.repeat != 1 || options.minChunk > options.maxChunk
            || !std::binary_search(
                    kChunkBytes.begin(), kChunkBytes.end(), options.minChunk)
            || !std::binary_search(
                    kChunkBytes.begin(), kChunkBytes.end(), options.maxChunk)
            || options.minChunk % options.width != 0
            || options.inputBytes % options.minChunk != 0
            || options.inputBytes > maxBytes) {
        throw std::invalid_argument("invalid chunk range or input byte budget");
    }
    if (options.alignment != "aligned" && options.alignment != "input-offset"
        && options.alignment != "output-offset"
        && options.alignment != "both-offset"
        && options.alignment != "independent-input") {
        throw std::invalid_argument("unknown alignment");
    }
    return options;
}

template <typename T>
DevicePtr<T> upload(const std::vector<T>& bytes_h)
{
    auto device_d = deviceAlloc<T>(bytes_h.size());
    ZL_CUDA_CHECK(cudaMemcpy(
            device_d.get(),
            bytes_h.data(),
            bytes_h.size() * sizeof(T),
            cudaMemcpyHostToDevice));
    return device_d;
}

struct Chunk {
    size_t dst;
    size_t numElts;
    std::vector<size_t> planes;
};

struct Batch {
    DevicePtr<std::byte> descriptors_d;
    size_t stride;
    uint32_t count;
    TransposeSplitLaunch plan;
};

void check(ZL_Report result)
{
    if (ZL_isError(result)) {
        throw std::runtime_error(ZL_ErrorCode_toString(ZL_errorCode(result)));
    }
}

size_t append(std::vector<uint8_t>& bytes, size_t size, size_t offset)
{
    const size_t start = (bytes.size() + kAlignment - 1) & ~(kAlignment - 1);
    bytes.resize(start + offset + size + 1, kGuard);
    return start + offset;
}

void run(const Options& options)
{
    const bool skewInput = options.alignment == "input-offset"
            || options.alignment == "both-offset";
    const bool skewOutput = options.alignment == "output-offset"
            || options.alignment == "both-offset";
    const bool independent = options.alignment == "independent-input";
    const auto first       = std::lower_bound(
            kChunkBytes.begin(), kChunkBytes.end(), options.minChunk);
    const auto last =
            std::upper_bound(first, kChunkBytes.end(), options.maxChunk);
    std::mt19937 sizes(1234);
    std::mt19937_64 data(5678);
    std::vector<uint8_t> input, expected(kAlignment, kGuard);
    input.reserve(options.inputBytes);
    expected.reserve(options.inputBytes);
    std::vector<Chunk> chunks;
    std::array<size_t, kChunkBytes.size()> histogram{};
    for (size_t remaining = options.inputBytes; remaining != 0;) {
        size_t bytes;
        if (options.runElements.empty()) {
            const auto end = std::upper_bound(first, last, remaining);
            const auto chosen =
                    first + sizes() % static_cast<size_t>(end - first);
            bytes = *chosen;
            ++histogram[static_cast<size_t>(chosen - kChunkBytes.begin())];
        } else {
            bytes = options.runElements
                            [chunks.size() % options.runElements.size()]
                    * options.width;
        }
        remaining -= bytes;

        Chunk chunk{};
        chunk.dst              = append(expected, bytes, skewOutput);
        chunk.numElts          = bytes / options.width;
        auto* const original_h = expected.data() + chunk.dst;
        std::generate_n(original_h, bytes, [&] {
            return static_cast<uint8_t>(data());
        });
        chunk.planes.reserve(options.width);
        for (size_t p = 0; p < options.width; ++p) {
            const size_t offset = independent ? (1 + 3 * p) % 16 : skewInput;
            chunk.planes.push_back(append(input, chunk.numElts, offset));
        }
        std::vector<uint8_t*> planes_h(options.width);
        for (size_t p = 0; p < options.width; ++p) {
            planes_h[p] = input.data() + chunk.planes[p];
        }
        ZS_splitTransposeEncode(
                planes_h.data(), original_h, chunk.numElts, options.width);
        chunks.push_back(std::move(chunk));
    }

    const auto input_d  = upload(input);
    const auto output_d = deviceAlloc<uint8_t>(expected.size());
    std::vector<InputStreamInfo> inputs(chunks.size() * options.width);
    std::vector<BoundInputStream> boundInputs(inputs.size());
    std::vector<OutputStreamInfo> outputs(chunks.size());
    std::vector<BoundOutputStream> boundOutputs(chunks.size());
    std::vector<BoundCodecRun> runs;
    runs.reserve(chunks.size());
    for (size_t i = 0; i < chunks.size(); ++i) {
        const auto& chunk = chunks[i];
        const size_t base = i * options.width;
        for (size_t p = 0; p < options.width; ++p) {
            inputs[base + p]      = { { ZL_Type_serial, chunk.numElts, 1 },
                                      { chunk.numElts, 0 },
                                      {},
                                      {} };
            boundInputs[base + p] = { input_d.get() + chunk.planes[p] };
        }
        outputs[i]      = { { ZL_Type_struct, chunk.numElts, options.width },
                            { chunk.numElts * options.width, 0 } };
        boundOutputs[i] = { output_d.get() + chunk.dst };
        runs.push_back(
                {
                        { { trt_standard,
                            ZL_StandardTransformID_transpose_split },
                          ZL_MAX_FORMAT_VERSION,
                          {},
                          { inputs.data() + base, options.width },
                          { outputs.data() + i, 1 } },
                        { boundInputs.data() + base, options.width },
                        { boundOutputs.data() + i, 1 },
                });
    }
    const bool wideStores = transposeSplitWideStoresOnCurrentDevice();
    std::vector<Batch> batches;
    size_t described = 0;
    for (const auto& kernel : transposeSplitCudaKernels(wideStores)) {
        std::vector<CodecRunInfo> info;
        std::vector<BoundCodecRun> bound;
        for (const auto& run : runs) {
            if (kernel.accepts(run.info)) {
                info.push_back(run.info);
                bound.push_back(run);
            }
        }
        if (info.empty()) {
            continue;
        }
        ShardMeasure measure;
        check(kernel.measure(info, measure));
        BatchChoices choices;
        check(kernel.choose({ &measure, 1 }, choices));
        std::vector<std::byte> slots(
                measure.scratch.numDescriptors * choices.descriptorSize);
        check(kernel.describe(choices, bound, slots));
        batches.push_back(
                {
                        upload(slots),
                        choices.descriptorSize,
                        static_cast<uint32_t>(measure.scratch.numDescriptors),
                        planDescribedTransposeSplitLaunch(
                                choices, slots, wideStores),
                });
        described += bound.size();
    }
    if (described != runs.size()) {
        throw std::runtime_error("not every transpose_split run was scheduled");
    }
    const CudaStream stream;
    const auto launch = [&] {
        for (const auto& batch : batches) {
            launchTransposeSplit(
                    batch.plan,
                    { batch.descriptors_d.get(), batch.stride, batch.count },
                    stream.get());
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
    }

    std::vector<uint8_t> actual(expected.size());
    ZL_CUDA_CHECK(cudaMemcpy(
            actual.data(),
            output_d.get(),
            actual.size(),
            cudaMemcpyDeviceToHost));
    if (actual != expected) {
        throw std::runtime_error("CPU/GPU output or guard bytes differ");
    }
    const int alignmentLength = static_cast<int>(options.alignment.size());
    std::sort(timesUs.begin(), timesUs.end());
    double medianUs = 0.;
    if (!timesUs.empty()) {
        const size_t mid = timesUs.size() / 2;
        medianUs         = timesUs.size() % 2 == 0
                        ? 0.5 * (timesUs[mid - 1] + timesUs[mid])
                        : timesUs[mid];
    }
    const double decodedTBps = medianUs > 0.
            ? static_cast<double>(options.inputBytes) / (1e6 * medianUs)
            : 0.;
    const auto printLaunches = [&] {
        for (const auto& batch : batches) {
            const auto route =
                    batch.plan.schedule == TransposeSplitSchedule::Block
                    ? "block"
                    : "warp";
            std::printf(
                    " %s=%u-descriptors/%u-CTAs",
                    route,
                    batch.count,
                    batch.plan.blocks);
        }
    };
    if (options.raw) {
        std::printf(
                "width=%zu alignment=%.*s runs=%zu input_bytes=%zu check=ok",
                options.width,
                alignmentLength,
                options.alignment.data(),
                chunks.size(),
                options.inputBytes);
        printLaunches();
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
            options.profile
                    ? "one verified launch"
                    : "cold-cache kernel section (descriptor uploads excluded)");
    if (options.runElements.empty()) {
        std::printf("Chunk histogram (encoded bytes: runs; seed 1234):");
        for (size_t i = 0; i < histogram.size(); ++i) {
            if (histogram[i] != 0) {
                std::printf(" %zu:%zu", kChunkBytes[i], histogram[i]);
            }
        }
        std::printf("\n");
    }
    std::printf(
            "\ntranspose_split: value=%zu B, %zu runs, input=%zu B, output=%zu B\n",
            options.width,
            chunks.size(),
            options.inputBytes,
            options.inputBytes);
    std::printf("Launches:");
    printLaunches();
    std::printf("\n");
    if (options.profile) {
        std::printf("  %.*s: OK\n", alignmentLength, options.alignment.data());
    } else {
        std::printf(
                "transpose_split | %-13.*s | OK   | median %8.3f ms | n=%zu\n",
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
    }
}

} // namespace
} // namespace openzl::gpu::bench

int main(int argc, char** argv)
{
    using namespace openzl::gpu::bench;
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::printf(
                "Usage: %s [--value-bytes N]\n"
                "  [--input-bytes N --chunk-range MIN:MAX | --run-elements N[,N...] --repeat N]\n"
                "  [--alignment aligned|input-offset|output-offset|both-offset|independent-input]\n"
                "  [--samples N|--profile] [--raw]\n"
                "  --raw  Print a single key=value line for scripts.\n",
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
