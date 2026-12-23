// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <vector>

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include "contrib/gpu/src/bench/gpu_bench.cuh"
#include "contrib/gpu/src/codecs/split_n/decode_split_n_cuda.hpp"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "openzl/common/wire_format.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_version.h"

namespace openzl::gpu::bench {
namespace {

constexpr size_t kShardRuns = 64;
constexpr uint8_t kGuard    = 0xb7;
constexpr PublicTransformInfo kTransform{ trt_standard,
                                          ZL_StandardTransformID_splitn };

struct Pattern {
    size_t runs;
    std::vector<size_t> segments;
};

std::vector<Pattern> patterns(std::string_view name)
{
    if (name == "tiny") {
        return { { 2048, { 16, 32, 80, 128 } } };
    }
    if (name == "tiny-1mib") {
        return { { 4096, { 16, 32, 80, 128 } } };
    }
    if (name == "tiny-2mib") {
        return { { 8192, { 16, 32, 80, 128 } } };
    }
    if (name == "tiny-4mib") {
        return { { 16384, { 16, 32, 80, 128 } } };
    }
    if (name == "tiny-16mib") {
        return { { 65536, { 16, 32, 80, 128 } } };
    }
    if (name == "tiny-bulk") {
        return { { 65536, std::vector<size_t>(16, 128) } };
    }
    if (name == "short-256-bulk") {
        return { { 32768, std::vector<size_t>(16, 256) } };
    }
    if (name == "small") {
        return { { 2048, { 64, 192 } } };
    }
    if (name == "small-bulk") {
        return { { 16384, std::vector<size_t>(16, 512) } };
    }
    if (name == "small-dram") {
        return { { 65536, std::vector<size_t>(16, 512) } };
    }
    if (name == "large") {
        return { { 1024, { 65536, 65536 } } };
    }
    if (name == "large-dram") {
        return { { 4096, { 65536, 65536 } } };
    }
    if (name == "2mib") {
        return { { 1, { 2 * 1024 * 1024 - 64, 64 } } };
    }
    if (name == "4mib") {
        return { { 1, { 4 * 1024 * 1024 - 64, 64 } } };
    }
    if (name == "mixed4") {
        return { { 512, { 64, 192 } }, { 4, { 131008, 64 } } };
    }
    if (name == "mixed33") {
        return { { 512, { 64, 192 } }, { 33, { 131008, 64 } } };
    }
    if (name == "mixed-dram") {
        const auto mix = patterns("mixed33");
        std::vector<Pattern> repeated;
        repeated.reserve(64 * mix.size());
        for (size_t i = 0; i < 64; ++i) {
            repeated.insert(repeated.end(), mix.begin(), mix.end());
        }
        return repeated;
    }
    if (name == "mixed1024") {
        return { { 1024, { 64, 192 } }, { 4, { 131008, 64 } } };
    }
    if (name == "jagged") {
        return { { 512, { 64, 192 } }, { 4, { 5, 131072, 0, 59, 128 } } };
    }
    if (name == "boundary") {
        return { { 512, { 64, 192 } },
                 { 32, { 2047, 2048, 2049, 16383, 16384, 16385 } } };
    }
    throw std::invalid_argument("unknown SplitN workload");
}

struct Placement {
    size_t srcShift;
    size_t dstShift;
};

Placement placement(std::string_view name)
{
    if (name == "aligned") {
        return { 0, 0 };
    }
    if (name == "input") {
        return { 1, 0 };
    }
    if (name == "output") {
        return { 0, 3 };
    }
    if (name == "both") {
        return { 1, 3 };
    }
    if (name == "same4") {
        return { 4, 4 };
    }
    if (name == "word4") {
        return { 4, 0 };
    }
    if (name == "word8") {
        return { 12, 4 };
    }
    if (name == "word12") {
        return { 0, 4 };
    }
    throw std::invalid_argument("unknown SplitN placement");
}

void check(ZL_Report report)
{
    if (ZL_isError(report)) {
        throw std::runtime_error(ZL_ErrorCode_toString(ZL_errorCode(report)));
    }
}

size_t alignUp(size_t bytes)
{
    return (bytes + 31) & ~size_t{ 31 };
}

struct RunOffsets {
    size_t first;
    size_t count;
    size_t dst;
    size_t bytes;
};

class Batch {
   public:
    Batch(const std::vector<Pattern>& workload,
          size_t srcShift,
          size_t dstShift)
    {
        size_t srcBytes = 0;
        size_t dstBytes = 0;
        std::vector<size_t> srcOffsets;
        std::vector<RunOffsets> ranges;
        for (const auto& pattern : workload) {
            for (size_t i = 0; i < pattern.runs; ++i) {
                RunOffsets run{ inputs_.size(),
                                pattern.segments.size(),
                                alignUp(dstBytes) + dstShift,
                                0 };
                for (const size_t bytes : pattern.segments) {
                    const size_t offset = alignUp(srcBytes) + srcShift;
                    srcOffsets.push_back(offset);
                    inputs_.push_back(
                            { { ZL_Type_serial, bytes, 1 },
                              { bytes, 0 },
                              {},
                              {} });
                    srcBytes = offset + bytes;
                    run.bytes += bytes;
                }
                dstBytes = run.dst + run.bytes + 16;
                ranges.push_back(run);
                payloadBytes += run.bytes;
            }
        }
        segments      = inputs_.size();
        src_d         = deviceAlloc<uint8_t>(srcBytes);
        dst_d         = deviceAlloc<uint8_t>(dstBytes);
        copyControl_d = deviceAlloc<uint8_t>(payloadBytes);
        std::vector<uint8_t> data_h(srcBytes);
        uint32_t seed = 3;
        for (auto& byte : data_h) {
            seed = seed * 1664525u + 1013904223u;
            byte = static_cast<uint8_t>((seed >> 24) % 251);
        }
        ZL_CUDA_CHECK(cudaMemcpy(
                src_d.get(), data_h.data(), srcBytes, cudaMemcpyHostToDevice));
        ZL_CUDA_CHECK(cudaMemset(dst_d.get(), kGuard, dstBytes));
        expected_h_.assign(dstBytes, kGuard);
        sources_.reserve(segments);
        destinations_.reserve(ranges.size());
        outputs_.reserve(ranges.size());
        for (const auto& range : ranges) {
            size_t offset = range.dst;
            for (size_t i = range.first; i < range.first + range.count; ++i) {
                const size_t bytes = inputs_[i].shape.numElts;
                sources_.push_back({ src_d.get() + srcOffsets[i] });
                std::copy_n(
                        data_h.data() + srcOffsets[i],
                        bytes,
                        expected_h_.data() + offset);
                offset += bytes;
            }
            destinations_.push_back({ dst_d.get() + range.dst });
            outputs_.push_back(
                    { { ZL_Type_serial, range.bytes, 1 }, { range.bytes, 0 } });
        }
        for (size_t i = 0; i < ranges.size(); ++i) {
            const auto& range = ranges[i];
            infos_.push_back(
                    { kTransform,
                      ZL_MAX_FORMAT_VERSION,
                      {},
                      poly::span<const InputStreamInfo>{ inputs_ }.subspan(
                              range.first, range.count),
                      { &outputs_[i], 1 },
                      static_cast<uint32_t>(i) });
        }
        for (size_t i = 0; i < ranges.size(); ++i) {
            const auto& range = ranges[i];
            runs_.push_back(
                    { infos_[i],
                      poly::span<const BoundInputStream>{ sources_ }.subspan(
                              range.first, range.count),
                      { &destinations_[i], 1 } });
        }
        prepare();
    }

    void launch(cudaStream_t stream)
    {
        check(kernel.launch(
                choices_,
                descriptors_h_,
                scratch_d_.get(),
                scratchBytes_,
                { word_d_.get(), statuses_d_.get(), reports_d_.get() },
                stream));
    }

    void copyControl(cudaStream_t stream)
    {
        ZL_CUDA_CHECK(cudaMemcpyAsync(
                copyControl_d.get(),
                src_d.get(),
                payloadBytes,
                cudaMemcpyDeviceToDevice,
                stream));
    }

    void verify()
    {
        std::vector<uint8_t> actual_h(expected_h_.size());
        ZL_CUDA_CHECK(cudaMemcpy(
                actual_h.data(),
                dst_d.get(),
                actual_h.size(),
                cudaMemcpyDeviceToHost));
        if (actual_h != expected_h_) {
            throw std::runtime_error("SplitN output or guards differ");
        }
    }

    size_t frames() const
    {
        return infos_.size();
    }
    size_t descriptorBytes() const
    {
        return descriptors_h_.size();
    }

    size_t payloadBytes = 0;
    size_t segments     = 0;
    size_t descriptors  = 0;

   private:
    void prepare()
    {
        const poly::span<const CodecRunInfo> infos{ infos_ };
        const poly::span<const BoundCodecRun> runs{ runs_ };
        std::vector<ShardMeasure> shards;
        for (size_t i = 0; i < infos.size(); i += kShardRuns) {
            ShardMeasure shard;
            check(kernel.measure(
                    infos.subspan(i, std::min(kShardRuns, infos.size() - i)),
                    shard));
            descriptors += shard.scratch.numDescriptors;
            scratchBytes_ += shard.scratch.extraBytes;
            shards.push_back(shard);
        }
        check(kernel.choose(shards, choices_));
        descriptors_h_.resize(descriptors * choices_.descriptorSize);
        scratchBytes_ += extraScratchOffset(choices_, descriptors_h_.size());
        size_t at = 0;
        for (size_t i = 0; i < shards.size(); ++i) {
            const size_t bytes =
                    shards[i].scratch.numDescriptors * choices_.descriptorSize;
            const size_t begin = i * kShardRuns;
            check(kernel.describe(
                    choices_,
                    runs.subspan(
                            begin, std::min(kShardRuns, runs.size() - begin)),
                    { descriptors_h_.data() + at, bytes }));
            at += bytes;
        }
        scratch_d_  = deviceAlloc<std::byte>(scratchBytes_);
        word_d_     = deviceAlloc<uint64_t>(1);
        statuses_d_ = deviceAlloc<uint32_t>(infos.size());
        reports_d_  = deviceAlloc<uint64_t>(reportsWordsOf(infos.size()));
        ZL_CUDA_CHECK(cudaMemset(word_d_.get(), 0, sizeof(uint64_t)));
        ZL_CUDA_CHECK(cudaMemset(
                statuses_d_.get(), 0, infos.size() * sizeof(uint32_t)));
        ZL_CUDA_CHECK(cudaMemset(
                reports_d_.get(),
                0xff,
                reportsWordsOf(infos.size()) * sizeof(uint64_t)));
    }

    const DecodeKernel& kernel = splitNCudaKernels().front();
    std::vector<InputStreamInfo> inputs_;
    std::vector<OutputStreamInfo> outputs_;
    std::vector<BoundInputStream> sources_;
    std::vector<BoundOutputStream> destinations_;
    std::vector<CodecRunInfo> infos_;
    std::vector<BoundCodecRun> runs_;
    std::vector<uint8_t> expected_h_;
    DevicePtr<uint8_t> src_d, dst_d, copyControl_d;
    BatchChoices choices_{};
    std::vector<std::byte> descriptors_h_;
    size_t scratchBytes_ = 0;
    DevicePtr<std::byte> scratch_d_;
    DevicePtr<uint64_t> word_d_, reports_d_;
    DevicePtr<uint32_t> statuses_d_;
};

double median(std::vector<double>& values)
{
    const auto mid = values.begin() + values.size() / 2;
    std::nth_element(values.begin(), mid, values.end());
    return *mid;
}

void run(
        std::string_view name,
        std::string_view alignment,
        int samples,
        bool profile)
{
    const auto [srcShift, dstShift] = placement(alignment);
    Batch batch(patterns(name), srcShift, dstShift);
    const CudaStream stream;
    batch.launch(stream.get());
    ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    batch.verify();
    const size_t evictBytes = l2FlushBytes({});
    const auto evict_d      = deviceAlloc<uint8_t>(evictBytes);
    CudaEvent start, finish;
    std::vector<double> decodeUs, submitUs, copyUs;
    const auto sample = [&](bool decode, bool record) {
        ZL_CUDA_CHECK(
                cudaMemsetAsync(evict_d.get(), 0, evictBytes, stream.get()));
        ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        start.record(stream.get());
        const auto begin = std::chrono::steady_clock::now();
        if (decode) {
            batch.launch(stream.get());
        } else {
            batch.copyControl(stream.get());
        }
        const auto submitted = std::chrono::steady_clock::now();
        finish.record(stream.get());
        ZL_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        if (record) {
            (decode ? decodeUs : copyUs)
                    .push_back(1000 * finish.elapsedMsSince(start));
            if (decode) {
                submitUs.push_back(
                        std::chrono::duration<double, std::micro>(
                                submitted - begin)
                                .count());
            }
        }
    };
    for (int i = -3; i < samples; ++i) {
        if (profile && i == 0) {
            ZL_CUDA_CHECK(cudaProfilerStart());
        }
        const bool decodeFirst = i % 2 == 0;
        sample(decodeFirst, i >= 0);
        sample(!decodeFirst, i >= 0);
    }
    if (profile) {
        ZL_CUDA_CHECK(cudaProfilerStop());
    }
    std::printf(
            "case\tplacement\tframes\tsegments\tbytes\tdescriptors\tdescriptor_bytes\tstream_us\tsubmit_us\td2d_us\n");
    std::printf(
            "%.*s\t%.*s\t%zu\t%zu\t%zu\t%zu\t%zu\t%.3f\t%.3f\t%.3f\n",
            static_cast<int>(name.size()),
            name.data(),
            static_cast<int>(alignment.size()),
            alignment.data(),
            batch.frames(),
            batch.segments,
            batch.payloadBytes,
            batch.descriptors,
            batch.descriptorBytes(),
            median(decodeUs),
            median(submitUs),
            median(copyUs));
}

} // namespace
} // namespace openzl::gpu::bench

int main(int argc, char** argv)
{
    try {
        if (argc < 3 || argc > 5) {
            throw std::invalid_argument(
                    "usage: bench_decode_split_n CASE aligned|input|output|both|same4|word4|word8|word12 [samples] [--profile]");
        }
        const std::string_view alignment = argv[2];
        int samples                      = 31;
        if (argc >= 4) {
            const std::string_view text = argv[3];
            const auto end              = text.data() + text.size();
            const auto result = std::from_chars(text.data(), end, samples);
            if (result.ec != std::errc{} || result.ptr != end || samples <= 0) {
                throw std::invalid_argument("expected a positive sample count");
            }
        }
        if (argc == 5 && std::string_view(argv[4]) != "--profile") {
            throw std::invalid_argument("unknown option");
        }
        openzl::gpu::bench::run(argv[1], alignment, samples, argc == 5);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
