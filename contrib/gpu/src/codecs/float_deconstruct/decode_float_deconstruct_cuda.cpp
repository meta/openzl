// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/float_deconstruct/decode_float_deconstruct_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <new>
#include <optional>

#include "contrib/gpu/src/codecs/float_deconstruct/decode_float_deconstruct_bf16.cuh"
#include "contrib/gpu/src/codecs/float_deconstruct/decode_float_deconstruct_binding.hpp"
#include "openzl/common/errors_internal.h"

namespace openzl::gpu {
namespace {

constexpr const char* kName = "float_deconstruct.bf16.cuda";

bool acceptsRun(const CodecRunInfo& run)
{
    return isBf16CodecRun(run);
}

/// Counts one descriptor per slice at the default slice size.
ZL_Report measureRuns(
        poly::span<const CodecRunInfo> runs,
        ShardMeasure& measure)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t totalSlices = 0;
    for (const CodecRunInfo& run : runs) {
        const size_t slices = sliceCount(
                run.inputs[1].shape.numElts, kBf16DefaultMaxSliceElts);
        ZL_ERR_IF(
                slices > std::numeric_limits<uint32_t>::max() - totalSlices,
                allocation);
        totalSlices += slices;
    }
    measure.scratch.numDescriptors = totalSlices;
    return ZL_returnSuccess();
}

ZL_Report chooseLaunch(
        poly::span<const ShardMeasure> shards,
        BatchChoices& choices)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t totalSlices = 0;
    for (const ShardMeasure& shard : shards) {
        ZL_ERR_IF(
                shard.scratch.numDescriptors
                        > std::numeric_limits<uint32_t>::max() - totalSlices,
                allocation);
        totalSlices += shard.scratch.numDescriptors;
    }
    choices = { .descriptorSize = sizeof(Bf16DeconElementRange),
                .alignment      = alignof(Bf16DeconElementRange) };
    return ZL_returnSuccess();
}

/**
 * Peels @p runs into fixed-size @c Bf16DeconElementRange descriptors in
 * @p descriptors_h.
 *
 * The kernel writes bf16 outputs with 2-byte stores, so an odd destination
 * address violates the layout alignment guarantee.
 */
ZL_Report describeRuns(
        const BatchChoices&,
        poly::span<const BoundCodecRun> runs,
        poly::span<std::byte> descriptors_h)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t offset = 0;
    for (const BoundCodecRun& run : runs) {
        const std::optional<Bf16DeconElementRange> range = asBf16CodecRun(run);
        ZL_ERR_IF(
                !range.has_value()
                        || reinterpret_cast<uintptr_t>(range->dst)
                                        % alignof(uint16_t)
                                != 0,
                parameter_invalid,
                "%s: a run has a null or odd address",
                kName);
        for (Bf16DeconElementRange rest = *range; rest.nbElts > 0;) {
            ZL_ERR_IF_LT(
                    descriptors_h.size() - offset,
                    sizeof(rest),
                    logicError,
                    "%s: the runs have more slices than measured",
                    kName);
            const Bf16DeconElementRange slice =
                    rest.peel(kBf16DefaultMaxSliceElts);
            std::copy_n(
                    reinterpret_cast<const std::byte*>(&slice),
                    sizeof(slice),
                    descriptors_h.data() + offset);
            offset += sizeof(slice);
        }
    }
    ZL_ERR_IF_NE(
            offset,
            descriptors_h.size(),
            logicError,
            "%s: the runs have fewer slices than measured",
            kName);
    return ZL_returnSuccess();
}

/// Runs @p launch and converts any thrown CUDA or allocation exception into a
/// @c ZL_Report.
template <typename Launch>
ZL_Report reportLaunch(Launch&& launch)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    try {
        launch();
    } catch (const std::bad_alloc&) {
        ZL_ERR(allocation, "%s: allocation failed", kName);
    } catch (const std::exception& e) {
        ZL_ERR(transform_executionFailure, "%s: %s", kName, e.what());
    }
    return ZL_returnSuccess();
}

/**
 * Launches @c bf16DeconDecode over the pre-sliced descriptors in
 * @p descriptors_h. Because each descriptor is already bounded by
 * @c kBf16DefaultMaxSliceElts, @c bf16DeconDecode keeps each descriptor as one
 * slice. Every input decodes to some output, so the kernel finds no
 * bad data and never sets the failure word.
 */
ZL_Report launchSlices(
        const BatchChoices&,
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        size_t scratchBytes,
        uint64_t* /* failure_d */,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const size_t numSlices =
            descriptors_h.size() / sizeof(Bf16DeconElementRange);
    ZL_ERR_IF_GT(numSlices, std::numeric_limits<uint32_t>::max(), allocation);
    return reportLaunch([&] {
        bf16DeconDecode(
                reinterpret_cast<const Bf16DeconElementRange*>(
                        descriptors_h.data()),
                static_cast<uint32_t>(numSlices),
                kBf16DefaultMaxSliceElts,
                scratch_d,
                scratchBytes,
                static_cast<cudaStream_t>(stream));
    });
}

} // namespace

poly::span<const DecodeKernel> floatDeconstructCudaKernels()
{
    static constexpr DecodeKernel kKernels[] = {
        { .name     = kName,
          .accepts  = acceptsRun,
          .measure  = measureRuns,
          .choose   = chooseLaunch,
          .describe = describeRuns,
          .launch   = launchSlices },
    };
    return kKernels;
}

} // namespace openzl::gpu
