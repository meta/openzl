// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/testkit/launch_runs.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include "openzl/common/errors_internal.h"

namespace openzl::gpu::testkit {

ZL_Report launchRuns(
        const Stream& stream,
        const DecodeKernel& kernel,
        poly::span<const BoundCodecRun> runs)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    std::vector<CodecRunInfo> info;
    info.reserve(runs.size());
    for (const BoundCodecRun& run : runs) {
        info.push_back(run.info);
    }
    BatchMeasure measure;
    ZL_ERR_IF_ERR(kernel.measure(info, measure));
    BatchChoices choices;
    ZL_ERR_IF_ERR(kernel.choose({ &measure, 1 }, choices));
    PartScratch part = measure.scratch;
    if (kernel.count != nullptr) {
        ZL_ERR_IF_ERR(kernel.count(choices, info, part));
    }

    // The executor starts the descriptors of a merged batch at a multiple of
    // choices.alignment, and a kernel can rely on that.
    const size_t descriptorBytes = part.numDescriptors * choices.descriptorSize;
    std::vector<std::byte> storage_h(descriptorBytes + choices.alignment);
    const size_t padding = (0 - reinterpret_cast<uintptr_t>(storage_h.data()))
            & (choices.alignment - 1);
    const poly::span<std::byte> descriptors_h{ storage_h.data() + padding,
                                               descriptorBytes };
    ZL_ERR_IF_ERR(kernel.describe(choices, runs, descriptors_h));

    const size_t scratchBytes =
            extraScratchOffset(choices, descriptorBytes) + part.extraBytes;
    void* scratch_d = nullptr;
    ZL_ERR_IF_ERR(stream.allocate(scratchBytes, choices.alignment, scratch_d));
    ZL_Report const result = stream.launchBatch(
            kernel, choices, descriptors_h, scratch_d, scratchBytes);
    stream.deallocate(scratch_d);
    return result;
}

} // namespace openzl::gpu::testkit
