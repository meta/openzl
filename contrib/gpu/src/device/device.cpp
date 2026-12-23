// Copyright (c) Meta Platforms, Inc. and affiliates.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#include "contrib/gpu/src/device/device.hpp"

#include <cstdint>
#include <utility>
#include <vector>

#include "contrib/gpu/src/device/decode_dispatch.hpp"
#include "openzl/common/errors_internal.h"

namespace openzl::gpu {

ZL_Report Stream::copyToHostAndSynchronize(
        poly::span<const DeviceToHostCopy> copies) const
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    for (const DeviceToHostCopy& copy : copies) {
        if (copy.dst_h.empty()) {
            continue;
        }
        ZL_ERR_IF_NULL(copy.dst_h.data(), parameter_invalid);
        ZL_ERR_IF_NULL(copy.src_d, parameter_invalid);
    }
    return device().doCopyToHostAndSynchronize(copies, native_);
}

ZL_Report Stream::launchBatch(
        const DecodeKernel& kernel,
        const BatchChoices& choices,
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        size_t scratchBytes,
        FailureOutputs failure) const
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF(
            !hasValidFailureOutputs(failure),
            parameter_invalid,
            "Invalid failure outputs for a decode launch");
    if (descriptors_h.empty()) {
        return ZL_returnSuccess();
    }
    return device().doLaunchBatch(
            kernel,
            choices,
            descriptors_h,
            scratch_d,
            scratchBytes,
            failure,
            native_);
}

ZL_Report Stream::allocate(size_t size, size_t alignment, void*& ptr_d) const
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF(
            alignment == 0 || (alignment & (alignment - 1)) != 0,
            parameter_invalid,
            "The alignment %zu is not a power of two",
            alignment);
    return device().doAllocate(size, alignment, native_, ptr_d);
}

void Stream::deallocate(void* ptr_d) const noexcept
{
    device().doDeallocate(ptr_d, native_);
}

ZL_Report Stream::copyDeviceToDevice(
        poly::span<const DeviceToDeviceCopy> copies) const
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    for (const DeviceToDeviceCopy& copy : copies) {
        if (copy.size == 0) {
            continue;
        }
        ZL_ERR_IF_NULL(copy.dst_d, parameter_invalid);
        ZL_ERR_IF_NULL(copy.src_d, parameter_invalid);
    }
    return device().doCopyDeviceToDevice(copies, native_);
}

ZL_Report Stream::copyHostToDevice(
        poly::span<const HostToDeviceCopy> copies) const
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    for (const HostToDeviceCopy& copy : copies) {
        if (copy.src_h.empty()) {
            continue;
        }
        ZL_ERR_IF_NULL(copy.dst_d, parameter_invalid);
        ZL_ERR_IF_NULL(copy.src_h.data(), parameter_invalid);
    }
    return device().doCopyHostToDevice(copies, native_);
}

ZL_Report Stream::canGatherJumpTables() const
{
    return device().doCanGatherJumpTables();
}

ZL_Report Stream::gatherJumpTables(
        jump_table::GatherMode mode,
        poly::span<const jump_table::GatherFrame> frames,
        poly::span<const jump_table::GatherRange> ranges,
        uint64_t dataSize,
        GatheredJumpTables& gathered) const
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_GT(frames.size(), UINT32_MAX, parameter_invalid);
    ZL_ERR_IF(
            mode != jump_table::GatherMode::Heads
                    && mode != jump_table::GatherMode::Ranges,
            parameter_invalid,
            "Unknown gather mode %u",
            static_cast<unsigned>(mode));
    const bool rangesMode = mode == jump_table::GatherMode::Ranges;
    ZL_ERR_IF(
            !rangesMode && !ranges.empty(),
            parameter_invalid,
            "A gather of heads takes no ranges");
    for (const jump_table::GatherFrame& frame : frames) {
        ZL_ERR_IF(
                frame.src_d == nullptr && frame.srcSize > 0,
                parameter_invalid,
                "A frame of the gather has no address");
        ZL_ERR_IF(
                frame.base > dataSize || frame.capacity > dataSize - frame.base,
                parameter_invalid,
                "A frame's capacity lies outside the gathered data");
        if (!rangesMode) {
            continue;
        }
        ZL_ERR_IF(
                frame.firstRange > ranges.size()
                        || frame.numRanges > ranges.size() - frame.firstRange,
                parameter_invalid,
                "A frame's ranges lie outside the range list");
        uint64_t size = 0;
        for (const jump_table::GatherRange& range : ranges.subspan(
                     static_cast<size_t>(frame.firstRange),
                     static_cast<size_t>(frame.numRanges))) {
            ZL_ERR_IF(
                    !jump_table::rangeFits(range, frame.srcSize)
                            || range.size > frame.capacity - size,
                    parameter_invalid,
                    "A range lies outside its frame or its capacity");
            size += range.size;
        }
    }
    return device().doGatherJumpTables(
            mode, frames, ranges, dataSize, gathered, native_);
}

ZL_Report Stream::initializeDecodeStatuses(
        const FailureOutputs& failure,
        poly::span<const uint32_t> frameStatuses_h,
        size_t numFrames,
        uint64_t planningFailure) const
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (numFrames == 0) {
        return ZL_returnSuccess();
    }
    ZL_ERR_IF_GT(numFrames, UINT32_MAX, parameter_invalid);
    if (!frameStatuses_h.empty()) {
        ZL_ERR_IF_NULL(frameStatuses_h.data(), parameter_invalid);
        ZL_ERR_IF_NE(frameStatuses_h.size(), numFrames, parameter_invalid);
    }
    ZL_ERR_IF(
            !hasValidStatusOutputs(failure),
            parameter_invalid,
            "Invalid failure outputs for status initialization");
    return device().doInitializeDecodeStatuses(
            failure, frameStatuses_h, planningFailure, native_, numFrames);
}

ZL_Report Stream::finishDecodeStatuses(
        const FailureOutputs& failure,
        size_t numFrames) const
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (numFrames == 0 || failure.reports_d == nullptr) {
        return ZL_returnSuccess();
    }
    ZL_ERR_IF_GT(numFrames, UINT32_MAX, parameter_invalid);
    ZL_ERR_IF(
            !hasValidStatusOutputs(failure),
            parameter_invalid,
            "Invalid failure outputs for status completion");
    return device().doFinishDecodeStatuses(failure, native_, numFrames);
}

ZL_Report Stream::fork(size_t count, std::vector<Stream>& branches) const
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    // Nothing after doFork may throw: the caller cannot join branches that it
    // never received, so their streams would leak.
    std::vector<Stream> forked;
    ZL_ERR_IF_GT(count, forked.max_size(), parameter_invalid);
    forked.reserve(count);
    std::vector<void*> natives;
    ZL_ERR_IF_ERR(device().doFork(native_, count, natives));
    ZL_ASSERT_EQ(natives.size(), count);
    for (void* const native : natives) {
        forked.push_back(Stream{ device(), native, kernelTable() });
    }
    branches = std::move(forked);
    return ZL_returnSuccess();
}

ZL_Report Stream::join(poly::span<const Stream> branches) const noexcept
{
    return device().doJoin(native_, branches);
}

Device::Device(DeviceKernelTable kernels) noexcept
        : kernels_{ std::move(kernels) }
{
}

ZL_Report Device::wrapStream(void* native, std::optional<Stream>& stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const DeviceKernelTable* kernels = &kernelTable();
    ZL_ERR_IF_ERR(doBindStream(native, kernels));
    stream = Stream{ *this, native, *kernels };
    return ZL_returnSuccess();
}

ZL_Report Device::chooseDecodeShards(
        poly::span<const CodecRunInfo> runs,
        std::vector<DecodeShard>& shards) const
{
    return openzl::gpu::chooseDecodeShards(kernelTable(), runs, shards);
}

const DecodeKernel* Device::utilityKernel(UtilityKernel kind) const
{
    return kernelTable().utilityKernel(kind);
}

ZL_Report Device::doCanGatherJumpTables() const
{
    return ZL_returnValue(0);
}

ZL_Report Device::doGatherJumpTables(
        jump_table::GatherMode,
        poly::span<const jump_table::GatherFrame>,
        poly::span<const jump_table::GatherRange>,
        uint64_t,
        GatheredJumpTables&,
        void*)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR(temporaryLibraryLimitation,
           "This runtime cannot gather jump tables");
}

ZL_Report Device::doCheckStream(void*)
{
    return ZL_returnSuccess();
}

ZL_Report Device::doBindStream(void* native, const DeviceKernelTable*&)
{
    return native == nullptr ? ZL_returnSuccess() : doCheckStream(native);
}

ZL_Report
Device::doFork(void* native, size_t count, std::vector<void*>& branches)
{
    branches.assign(count, native);
    return ZL_returnSuccess();
}

ZL_Report Device::doJoin(void*, poly::span<const Stream>) noexcept
{
    return ZL_returnSuccess();
}

ZL_Report Device::doLaunchBatch(
        const DecodeKernel& kernel,
        const BatchChoices& choices,
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        size_t scratchBytes,
        FailureOutputs failure,
        void* native)
{
    return launchBatchWith(
            kernel,
            choices,
            descriptors_h,
            scratch_d,
            scratchBytes,
            failure,
            native);
}

} // namespace openzl::gpu
