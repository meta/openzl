// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/testkit/launch_runs.h"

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
    ZL_ERR_IF(!hasValidFailureOutputs(failure), parameter_invalid);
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
    return stream.launchBatch(
            kernel, choices, descriptors_h, scratch_d, scratchBytes, failure);
}

} // namespace openzl::gpu::testkit
