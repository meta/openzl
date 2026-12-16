// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/testkit/launch_runs.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "openzl/common/errors_internal.h"
#include "openzl/shared/overflow.h"
#include "openzl/shared/utils.h"

namespace openzl::gpu::testkit {
namespace {

/// Frees a device allocation on @p stream at scope exit, even on exceptions.
class DeallocateOnExit {
   public:
    DeallocateOnExit(const Stream& stream, void* ptr_d) noexcept
            : stream_{ stream }, ptr_d_{ ptr_d }
    {
    }
    DeallocateOnExit(const DeallocateOnExit&)            = delete;
    DeallocateOnExit& operator=(const DeallocateOnExit&) = delete;
    ~DeallocateOnExit()
    {
        stream_.deallocate(ptr_d_);
    }

   private:
    const Stream& stream_;
    void* ptr_d_;
};

} // namespace

ZL_Report launchRuns(
        const Stream& stream,
        const DecodeKernel& kernel,
        poly::span<const BoundCodecRun> runs,
        FailureOutputs failure)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF(!hasValidStatusOutputs(failure), parameter_invalid);
    std::vector<CodecRunInfo> info;
    info.reserve(runs.size());
    for (const BoundCodecRun& run : runs) {
        info.push_back(run.info);
    }
    ShardMeasure measure;
    ZL_ERR_IF_ERR(kernel.measure(info, measure));
    BatchChoices choices;
    ZL_ERR_IF_ERR(kernel.choose({ &measure, 1 }, choices));
    ZL_ERR_IF(
            choices.descriptorSize == 0 || choices.alignment == 0
                    || !ZL_isPow2(choices.alignment),
            logicError,
            "%s chose a descriptor size of 0 or an alignment that is not a "
            "power of two",
            kernel.name);
    const ShardScratch& shard = measure.scratch;
    if (shard.numDescriptors == 0) {
        return ZL_returnSuccess();
    }

    // Align descriptors_h to choices.alignment to match the executor contract.
    size_t descriptorBytes = 0;
    size_t hostSpace       = 0;
    ZL_ERR_IF(
            ZL_overflowMulST(
                    shard.numDescriptors,
                    choices.descriptorSize,
                    &descriptorBytes)
                    || ZL_overflowAddST(
                            descriptorBytes, choices.alignment, &hostSpace),
            allocation);
    std::vector<std::byte> storage_h(hostSpace);
    const size_t padding = (0 - reinterpret_cast<uintptr_t>(storage_h.data()))
            & (choices.alignment - 1);
    const poly::span<std::byte> descriptors_h{ storage_h.data() + padding,
                                               descriptorBytes };
    ZL_ERR_IF_ERR(kernel.describe(choices, runs, descriptors_h));

    size_t scratchBytes = descriptorBytes;
    if (shard.extraBytes != 0) {
        const size_t extraOffset = extraScratchOffset(choices, descriptorBytes);
        ZL_ERR_IF(
                extraOffset < descriptorBytes
                        || ZL_overflowAddST(
                                extraOffset, shard.extraBytes, &scratchBytes),
                allocation);
    }
    void* scratch_d = nullptr;
    ZL_ERR_IF_ERR(stream.allocate(scratchBytes, choices.alignment, scratch_d));
    const DeallocateOnExit freeScratch{ stream, scratch_d };
    if (failure.reports_d != nullptr) {
        return stream.launchBatch(
                kernel,
                choices,
                descriptors_h,
                scratch_d,
                scratchBytes,
                failure);
    }

    // Without report state, the runs get their own, which the end of the
    // batch copies to the word and the statuses, as the end of a call does.
    // The copy reads a host array that outlives the work.
    static const std::array<uint64_t, kMaxFramesWithoutReports + 2> kCleared =
            [] {
                std::array<uint64_t, kMaxFramesWithoutReports + 2> cleared{};
                cleared.fill(~uint64_t{ 0 });
                return cleared;
            }();
    uint32_t numFrames = 0;
    for (const BoundCodecRun& run : runs) {
        numFrames = std::max(numFrames, run.info.frameIndex + 1);
    }
    ZL_ERR_IF_GT(numFrames, kMaxFramesWithoutReports, parameter_invalid);
    const size_t reportsBytes = reportsWordsOf(numFrames) * sizeof(uint64_t);
    void* reports_d           = nullptr;
    ZL_ERR_IF_ERR(stream.allocate(reportsBytes, alignof(uint64_t), reports_d));
    const DeallocateOnExit freeReports{ stream, reports_d };
    const HostToDeviceCopy clear{
        .dst_d = static_cast<std::byte*>(reports_d),
        .src_h = { reinterpret_cast<const std::byte*>(kCleared.data()),
                   reportsBytes },
    };
    ZL_ERR_IF_ERR(stream.copyHostToDevice({ &clear, 1 }));
    failure.reports_d = static_cast<uint64_t*>(reports_d);
    ZL_ERR_IF_ERR(stream.launchBatch(
            kernel, choices, descriptors_h, scratch_d, scratchBytes, failure));
    return stream.finishDecodeStatuses(failure, numFrames);
}

} // namespace openzl::gpu::testkit
