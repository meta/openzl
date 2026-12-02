// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/float_deconstruct/decode_float_deconstruct_cuda.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <optional>
#include <vector>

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

/// One descriptor for each slice of @p runs, at the default slice size.
ZL_Report measureRuns(
        poly::span<const CodecRunInfo> runs,
        BatchMeasure& measure)
{
    for (const CodecRunInfo& run : runs) {
        measure.scratch.numDescriptors += sliceCount(
                run.inputs[1].shape.numElts, kBf16DefaultMaxSliceElts);
    }
    return ZL_returnSuccess();
}

ZL_Report chooseLaunch(poly::span<const BatchMeasure>, BatchChoices& choices)
{
    choices = { .descriptorSize = sizeof(Bf16DeconElementRange),
                .alignment      = alignof(Bf16DeconElementRange) };
    return ZL_returnSuccess();
}

/**
 * Writes the slices of @p runs to @p descriptors_h.
 *
 * The kernel stores bf16 values with 2-byte stores. The layout aligns every
 * destination for them, so an odd destination is a caller's bug.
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
            std::memcpy(descriptors_h.data() + offset, &slice, sizeof(slice));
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

/**
 * Runs @p launch, which throws on a CUDA error as the kernel wrapper does, and
 * reports what it throws.
 */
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
 * Decodes the slices in @p descriptors_h. @c bf16DeconDecode splits its ranges
 * into slices of at most @c kBf16DefaultMaxSliceElts elements, so each slice
 * stays one slice.
 */
ZL_Report launchSlices(
        const BatchChoices&,
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        size_t scratchBytes,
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
