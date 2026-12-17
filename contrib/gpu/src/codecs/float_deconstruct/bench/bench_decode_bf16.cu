// Copyright (c) Meta Platforms, Inc. and affiliates.

// Benchmark for the bf16 float_deconstruct GPU decode kernel.
//
// Uses the kernel-agnostic driver in bench/gpu_bench.cuh: for each workload
// shape we stage the ranges on the device twice (DeviceBf16DeconElementRanges),
// once on aligned buffers and once on misaligned buffers, then benchmark the
// decode kernel on each and report latency, throughput, %peak, and occupancy.
// Aligned slices take the vector path and misaligned slices the element path.
// Each case verifies itself before timing, and a single-threaded CPU baseline
// is printed for reference. A device-to-device copy (PeakBandwidthCase) is run
// once up front to sanity-check the reported %peak.
//
// Decode is branchless, so input *values* do not affect timing (only sizes) --
// synthetic random bytes are sufficient here.

#include <cstdint>
#include <cstdio>
#include <ctime>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/bench/gpu_bench.cuh"
#include "contrib/gpu/src/codecs/float_deconstruct/bf16_decode_launch.cuh"
#include "contrib/gpu/src/codecs/float_deconstruct/bf16_decon_element_ranges.cuh"
#include "contrib/gpu/src/common/cuda_error.cuh"

// Forward-declared instead of including its header, which pulls in SIMD
// intrinsics nvcc cannot compile; linked from the core OpenZL library.
extern "C" void FLTDECON_bfloat16_deconstruct_decode(
        uint16_t* dst16,
        const uint8_t* exponent,
        const uint8_t* signFrac,
        size_t nbElts);

using openzl::gpu::DeviceBf16DeconElementRanges;
using openzl::gpu::ElementRangeOffsets;
using openzl::gpu::OwnedHostBf16DeconElementRange;
using openzl::gpu::toHostElementRanges;
using openzl::gpu::bench::KernelCase;
using openzl::gpu::bench::PeakBandwidthCase;
using openzl::gpu::bench::printResults;
using openzl::gpu::bench::runKernelBench;
using openzl::gpu::bench::Workload;

namespace {

constexpr unsigned kRngSeed        = 1234;
constexpr size_t kBytesPerElt      = 4;
constexpr size_t kMinMidRangeElts  = 16384;
constexpr size_t kSanityCopyBytes  = 256ull * 1024 * 1024;
constexpr size_t kBatchedSweepElts = 32ull * 1024 * 1024;
// Inputs and outputs misaligned for the kernel's vector loads and stores.
constexpr ElementRangeOffsets kMisaligned{ .exponentBytes = 1,
                                           .signFracBytes = 3,
                                           .dstElts       = 1 };

// Host-side random source bytes for one set of ranges; kept for the CPU
// baseline and for verification.
struct HostData {
    size_t totalElts = 0;
    std::vector<OwnedHostBf16DeconElementRange> ranges;
};

HostData makeHostData(const std::vector<size_t>& sizes, std::mt19937& rng)
{
    HostData d;
    d.ranges.resize(sizes.size());
    std::uniform_int_distribution<int> byteDist(0, 255);
    for (size_t c = 0; c < sizes.size(); ++c) {
        const size_t nb = sizes[c];
        d.totalElts += nb;
        d.ranges[c].exponent.resize(nb);
        d.ranges[c].signFrac.resize(nb);
        for (size_t i = 0; i < nb; ++i) {
            d.ranges[c].exponent[i] = (uint8_t)byteDist(rng);
            d.ranges[c].signFrac[i] = (uint8_t)byteDist(rng);
        }
    }
    return d;
}

// Single-threaded CPU reference decode, timed with the monotonic clock.
double cpuDecodeMs(const HostData& hd)
{
    std::vector<std::vector<uint16_t>> out(hd.ranges.size());
    for (size_t c = 0; c < hd.ranges.size(); ++c) {
        out[c].resize(hd.ranges[c].exponent.size());
    }
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (size_t c = 0; c < hd.ranges.size(); ++c) {
        FLTDECON_bfloat16_deconstruct_decode(
                out[c].data(),
                hd.ranges[c].exponent.data(),
                hd.ranges[c].signFrac.data(),
                hd.ranges[c].exponent.size());
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
}

// Copies each range's dst back and checks it against the scalar golden.
// Returns the number of mismatching elements (0 == correct).
size_t countMismatches(
        const HostData& hd,
        const DeviceBf16DeconElementRanges& dev)
{
    size_t bad = 0;
    for (uint32_t c = 0; c < dev.numRanges(); ++c) {
        const OwnedHostBf16DeconElementRange& range = hd.ranges[c];
        const size_t nb                             = range.exponent.size();
        const std::vector<uint16_t> out             = dev.download(c);
        std::vector<uint16_t> want(nb);
        FLTDECON_bfloat16_deconstruct_decode(
                want.data(), range.exponent.data(), range.signFrac.data(), nb);
        for (size_t i = 0; i < nb; ++i) {
            bad += (out[i] != want[i]);
        }
    }
    return bad;
}

// The decode kernel over an already-staged DeviceBf16DeconElementRanges. Builds
// the per-range run descriptors once in setup() and uploads them once for
// multi-range shapes so only the kernel launch is timed. verify() compares the
// device output against the scalar golden.
class Bf16DecodeCase : public KernelCase {
   public:
    Bf16DecodeCase(
            std::string name,
            size_t tileElts,
            const HostData& hd,
            const DeviceBf16DeconElementRanges& dev)
            : name_(std::move(name)), tileElts_(tileElts), hd_(hd), dev_(dev)
    {
    }

    std::string name() const override
    {
        return name_;
    }
    void setup() override
    {
        plan_ = std::make_unique<openzl::gpu::Bf16DecodePlan>(
                dev_.ranges().data(), dev_.numRanges(), tileElts_);
    }
    void launch(cudaStream_t stream) override
    {
        plan_->launch(stream);
    }
    Workload workload() const override
    {
        return { kBytesPerElt * hd_.totalElts, hd_.totalElts };
    }
    bool verify() override
    {
        return countMismatches(hd_, dev_) == 0;
    }
    int blockSize() const override
    {
        return plan_ != nullptr
                ? plan_->launchInfo().blockSize
                : openzl::gpu::bf16DeconDecodeLaunchInfo().blockSize;
    }
    int maxActiveBlocksPerSM() const override
    {
        return plan_ != nullptr
                ? plan_->launchInfo().maxActiveBlocksPerSM
                : openzl::gpu::bf16DeconDecodeLaunchInfo().maxActiveBlocksPerSM;
    }

   private:
    std::string name_;
    size_t tileElts_;
    const HostData& hd_;
    const DeviceBf16DeconElementRanges& dev_;
    std::unique_ptr<openzl::gpu::Bf16DecodePlan> plan_;
};

std::vector<size_t> jaggedShape(
        std::mt19937& rng,
        size_t bigElts,
        int nSmall,
        size_t minElts,
        size_t spread)
{
    std::vector<size_t> v{ bigElts };
    std::uniform_int_distribution<size_t> offsetDist(0, spread - 1);
    for (int i = 0; i < nSmall; ++i) {
        v.push_back(minElts + offsetDist(rng));
    }
    return v;
}

void runShape(
        const char* name,
        const std::vector<size_t>& sizes,
        std::mt19937& rng)
{
    const HostData hd = makeHostData(sizes, rng);
    const DeviceBf16DeconElementRanges aligned(toHostElementRanges(hd.ranges));
    const DeviceBf16DeconElementRanges misaligned(
            toHostElementRanges(hd.ranges), kMisaligned);

    // The plan is built in setup(), so only the kernel launch is timed (run
    // descriptor setup and upload are one-time and excluded).
    std::vector<std::unique_ptr<KernelCase>> cases;
    cases.push_back(
            std::make_unique<Bf16DecodeCase>(
                    "aligned",
                    openzl::gpu::kFloatDeconMaxTileElts,
                    hd,
                    aligned));
    cases.push_back(
            std::make_unique<Bf16DecodeCase>(
                    "misaligned",
                    openzl::gpu::kFloatDeconMaxTileElts,
                    hd,
                    misaligned));

    const std::vector<openzl::gpu::bench::BenchResult> results =
            runKernelBench(cases);

    const double cpuMs = cpuDecodeMs(hd);
    printf("[%-10s] ranges=%-6u totalElts=%-9zu  CPU %8.2f ms\n",
           name,
           aligned.numRanges(),
           hd.totalElts,
           cpuMs);
    printResults(name, results);
}

} // namespace

int main()
{
    int dev = 0;
    ZL_CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    ZL_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("GPU: %s | SMs: %d | peak HBM ~ %.0f GB/s\n\n",
           prop.name,
           prop.multiProcessorCount,
           openzl::gpu::bench::peakBandwidthGBs(dev));

    std::mt19937 rng(kRngSeed);

    // Sanity check: a plain device-to-device copy should run near peak HBM, so
    // its %peak validates the bandwidth model before we trust the decode rows.
    {
        std::vector<std::unique_ptr<KernelCase>> sanity;
        sanity.push_back(std::make_unique<PeakBandwidthCase>(kSanityCopyBytes));
        printResults("sanity", runKernelBench(sanity));
        printf("\n");
    }

    // One big 64Mi-element range.
    runShape("oneLarge", { 64ull * 1024 * 1024 }, rng);

    // Batched range-size sweep: same total elements, varying per-range size, to
    // show how finely the work can be partitioned before throughput drops. bf16
    // input is 1 byte/elt, so an N-KiB range is N * 1024 elements.
    constexpr size_t kBatchedRangeKiB[] = { 1, 4, 32, 128, 512 };
    for (const size_t rangeKiB : kBatchedRangeKiB) {
        const size_t rangeElts = rangeKiB * 1024;
        const std::string name = "batched-" + std::to_string(rangeKiB) + "KiB";
        std::vector<size_t> v(kBatchedSweepElts / rangeElts, rangeElts);
        runShape(name.c_str(), v, rng);
    }

    // One big range plus 200 mid-size ranges of 16 Ki to 256 Ki elements.
    runShape(
            "jagged",
            jaggedShape(
                    rng,
                    32ull * 1024 * 1024,
                    200,
                    kMinMidRangeElts,
                    256 * 1024),
            rng);

    // One big range plus 4000 ranges of 1 to 8 elements. It stresses the
    // many-range path.
    runShape(
            "jaggedTiny",
            jaggedShape(rng, 32ull * 1024 * 1024, 4000, 1, 8),
            rng);

    return 0;
}
