// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/checksum/checksum_batch.hpp"

#include <algorithm>

#include "openzl/common/errors_internal.h"

namespace openzl::gpu {

ZL_Report planChecksumBatch(
        const DecodeKernel& kernel,
        poly::span<const ChecksumDescriptor> checks,
        size_t numShards,
        ChecksumBatch& batch)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    batch               = {};
    const size_t num    = checks.size();
    const size_t shards = std::max<size_t>(1, std::min(numShards, num));
    // The spans of the runs point into these arrays, which do not grow.
    std::vector<InputStreamInfo> inputs(2 * num);
    std::vector<CodecRunInfo> runs(num);
    std::vector<BoundInputStream> boundInputs(2 * num);
    std::vector<BoundCodecRun> boundRuns(num);
    for (size_t i = 0; i < num; ++i) {
        const ChecksumDescriptor& check              = checks[i];
        inputs[2 * i].availableStorage.dataBytes     = check.size;
        inputs[2 * i + 1].availableStorage.dataBytes = 4;
        runs[i].inputs =
                poly::span<const InputStreamInfo>{ inputs }.subspan(2 * i, 2);
        runs[i].frameIndex     = check.frameIndex;
        runs[i].reportRank     = check.reportRank;
        boundInputs[2 * i]     = { .data_d = check.data_d };
        boundInputs[2 * i + 1] = { .data_d = check.expected_d };
        boundRuns[i]           = {
                      .info   = runs[i],
                      .inputs = poly::span<const BoundInputStream>{ boundInputs }.subspan(
                    2 * i, 2),
        };
    }
    const auto firstOf = [&](size_t s) { return s * num / shards; };
    std::vector<ShardMeasure> measures(shards);
    size_t extraBytes = 0;
    for (size_t s = 0; s < shards; ++s) {
        ZL_ERR_IF_ERR(kernel.measure(
                poly::span<const CodecRunInfo>{ runs }.subspan(
                        firstOf(s), firstOf(s + 1) - firstOf(s)),
                measures[s]));
        extraBytes += measures[s].scratch.extraBytes;
    }
    ZL_ERR_IF_ERR(kernel.choose(measures, batch.choices));
    const size_t size = batch.choices.descriptorSize;
    batch.descriptors_h.assign(num * size, std::byte{ 0 });
    for (size_t s = 0; s < shards; ++s) {
        const size_t first = firstOf(s);
        const size_t count = firstOf(s + 1) - first;
        if (count == 0) {
            continue;
        }
        ZL_ERR_IF_ERR(kernel.describe(
                batch.choices,
                poly::span<const BoundCodecRun>{ boundRuns }.subspan(
                        first, count),
                poly::span<std::byte>{ batch.descriptors_h }.subspan(
                        first * size, count * size)));
    }
    const size_t descriptorBytes = batch.descriptors_h.size();
    batch.scratchBytes           = extraBytes == 0
                      ? descriptorBytes
                      : extraScratchOffset(batch.choices, descriptorBytes) + extraBytes;
    return ZL_returnSuccess();
}

} // namespace openzl::gpu
