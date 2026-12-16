// Copyright (c) Meta Platforms, Inc. and affiliates.

// Times the checksum kernel on synthetic inputs, as one batch of the decode
// engine: the GPU time of the batch (its descriptor copy and its kernel), and
// the host time to plan, describe and launch it, as medians over the timed
// calls. A host XXH3_64bits pass over the same bytes is the reference, and
// gives the stored checksums.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/checksum/checksum_batch.hpp"
#include "contrib/gpu/src/checksum/cuda_checksum.hpp"
#include "contrib/gpu/src/checksum/host_xxh3.hpp"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_launch.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"

namespace openzl::gpu {
namespace {

struct Shape {
    std::string name;
    std::vector<size_t> sizes;
};

/// Sizes between @p lo and @p hi, uniform in log2, up to @p total bytes.
std::vector<size_t>
logUniform(size_t lo, size_t hi, size_t total, uint32_t seed)
{
    std::mt19937_64 rng{ seed };
    std::uniform_real_distribution<double> exponent(
            std::log2(double(lo)), std::log2(double(hi)));
    std::vector<size_t> sizes;
    size_t sum = 0;
    while (sum < total) {
        const size_t size = size_t(std::exp2(exponent(rng)));
        sizes.push_back(size);
        sum += size;
    }
    return sizes;
}

/// Keeps its stream busy for about @p cycles clock cycles, so the work that
/// the host enqueues behind it runs back to back.
__global__ void holdStream(long long cycles)
{
    const long long start = clock64();
    while (clock64() - start < cycles) {
    }
}

double median(std::vector<double> values)
{
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

void run(const Shape& shape, size_t shift, int reps)
{
    size_t total = 0;
    for (const size_t size : shape.sizes) {
        total += size + 16;
    }
    std::vector<std::byte> bytes_h(total);
    std::mt19937 rng{ 7 };
    for (std::byte& b : bytes_h) {
        b = static_cast<std::byte>(rng());
    }
    // Each input stores its checksum in the 4 bytes after it.
    size_t hashed = 0;
    size_t offset = 0;
    const auto h0 = std::chrono::steady_clock::now();
    for (const size_t size : shape.sizes) {
        const auto checksum = static_cast<uint32_t>(
                hostXxh3(bytes_h.data() + offset + shift, size));
        for (unsigned b = 0; b < 4; ++b) {
            bytes_h[offset + shift + size + b] =
                    static_cast<std::byte>(checksum >> (8 * b));
        }
        offset += size + 16;
        hashed += size;
    }
    const double hostHashMs = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - h0)
                                      .count();
    DevicePtr<std::byte> bytes_d = deviceAlloc<std::byte>(total);
    ZL_CUDA_CHECK(cudaMemcpy(
            bytes_d.get(), bytes_h.data(), total, cudaMemcpyHostToDevice));
    std::vector<ChecksumDescriptor> checks;
    offset = 0;
    for (const size_t size : shape.sizes) {
        const std::byte* const data_d = bytes_d.get() + offset + shift;
        checks.push_back(
                { .data_d     = data_d,
                  .size       = size,
                  .expected_d = data_d + size,
                  .frameIndex = static_cast<uint32_t>(checks.size()) });
        offset += size + 16;
    }
    const DecodeKernel& kernel =
            cudaChecksumKernel(ZL_ErrorCode_compressedChecksumWrong);
    ChecksumBatch batch;
    if (ZL_isError(planChecksumBatch(kernel, checks, 1, batch))) {
        std::fprintf(stderr, "planning the checks failed\n");
        std::exit(1);
    }
    DevicePtr<std::byte> scratch_d =
            deviceAlloc<std::byte>(std::max<size_t>(batch.scratchBytes, 1));
    DevicePtr<uint64_t> word_d     = deviceAlloc<uint64_t>(1);
    DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(checks.size());
    ZL_CUDA_CHECK(cudaMemset(word_d.get(), 0, sizeof(uint64_t)));
    ZL_CUDA_CHECK(
            cudaMemset(statuses_d.get(), 0, checks.size() * sizeof(uint32_t)));
    // Every check passes, so the report state stays as 0xFF bytes clear it.
    DevicePtr<uint64_t> reports_d =
            deviceAlloc<uint64_t>(reportsWordsOf(checks.size()));
    ZL_CUDA_CHECK(cudaMemset(
            reports_d.get(),
            0xFF,
            reportsWordsOf(checks.size()) * sizeof(uint64_t)));
    CudaStream stream;
    CudaEvent start;
    CudaEvent stop;
    const auto launch = [&](const ChecksumBatch& launched) {
        if (ZL_isError(kernel.launch(
                    launched.choices,
                    launched.descriptors_h,
                    scratch_d.get(),
                    launched.scratchBytes,
                    { .word_d          = word_d.get(),
                      .frameStatuses_d = statuses_d.get(),
                      .reports_d       = reports_d.get() },
                    stream.get()))) {
            std::fprintf(stderr, "launching the checks failed\n");
            std::exit(1);
        }
    };
    std::vector<double> gpuMs;
    std::vector<double> hostUs;
    for (int r = 0; r < reps + 2; ++r) {
        // Timed on the device: the hold kernel covers the host work of the
        // launch, so the events measure the descriptor copy and the kernel.
        ZL_CUDA_CHECK(
                launchKernel(holdStream, 1, 1, 0, stream.get(), 2'000'000LL));
        start.record(stream.get());
        launch(batch);
        stop.record(stream.get());
        ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        const float gpu = stop.elapsedMsSince(start);
        // Timed on the host, on an idle stream: the plan, the descriptors and
        // the launch.
        const auto t0 = std::chrono::steady_clock::now();
        ChecksumBatch planned;
        if (ZL_isError(planChecksumBatch(kernel, checks, 1, planned))) {
            std::exit(1);
        }
        launch(planned);
        const auto t1 = std::chrono::steady_clock::now();
        ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        if (r >= 2) {
            gpuMs.push_back(gpu);
            hostUs.push_back(
                    std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
    }
    std::vector<uint32_t> statuses(checks.size());
    ZL_CUDA_CHECK(cudaMemcpy(
            statuses.data(),
            statuses_d.get(),
            statuses.size() * sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
    const size_t wrong = static_cast<size_t>(
            std::count_if(statuses.begin(), statuses.end(), [](uint32_t s) {
                return s != 0;
            }));
    const double gpu = median(gpuMs);
    std::printf(
            "%-22s shift %2zu  checks %6zu  MB %8.2f"
            "  gpu_ms %8.4f  GB/s %7.1f  host_us %7.1f  scratch_MB %6.2f"
            "  host_xxh3_ms %8.3f  wrong %zu\n",
            shape.name.c_str(),
            shift,
            checks.size(),
            hashed / 1e6,
            gpu,
            hashed / 1e6 / gpu,
            median(hostUs),
            batch.scratchBytes / 1e6,
            hostHashMs,
            wrong);
}

} // namespace
} // namespace openzl::gpu

int main(int argc, char** argv)
{
    using openzl::gpu::Shape;
    const int reps = argc > 1 ? std::atoi(argv[1]) : 20;
    if (reps < 1) {
        std::fprintf(stderr, "usage: bench_checksum [timed calls >= 1]\n");
        return 1;
    }
    constexpr size_t kKiB           = 1024;
    constexpr size_t kMiB           = 1024 * kKiB;
    const std::vector<Shape> shapes = {
        { "10000 x 64 B", std::vector<size_t>(10000, 64) },
        { "10000 x 240 B", std::vector<size_t>(10000, 240) },
        { "10000 x 4 KiB", std::vector<size_t>(10000, 4 * kKiB) },
        { "10000 x 18 KiB", std::vector<size_t>(10000, 18 * kKiB) },
        { "10000 x 64 KiB", std::vector<size_t>(10000, 64 * kKiB) },
        { "mix 64 B-4 MiB 180 MB",
          openzl::gpu::logUniform(64, 4 * kMiB, 180'000'000, 1) },
        { "1 x 1 MiB", { 1 * kMiB } },
        { "1 x 4 MiB", { 4 * kMiB } },
        { "1 x 16 MiB", { 16 * kMiB } },
        { "1 x 32 MiB", { 32 * kMiB } },
        { "1 x 256 MiB", { 256 * kMiB } },
        { "64 x 4 MiB", std::vector<size_t>(64, 4 * kMiB) },
        { "16 x 16 MiB", std::vector<size_t>(16, 16 * kMiB) },
        { "8 x 32 MiB", std::vector<size_t>(8, 32 * kMiB) },
    };
    for (const Shape& shape : shapes) {
        for (const size_t shift : { size_t{ 0 }, size_t{ 3 } }) {
            openzl::gpu::run(shape, shift, reps);
        }
    }
    return 0;
}
