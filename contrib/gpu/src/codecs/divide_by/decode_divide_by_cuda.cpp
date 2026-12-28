// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/divide_by/decode_divide_by_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

#include "contrib/gpu/src/codecs/divide_by/decode_divide_by_binding.hpp"
#include "contrib/gpu/src/codecs/divide_by/decode_divide_by_kernel.cuh"
#include "contrib/gpu/src/codecs/divide_by/divide_by.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "contrib/gpu/src/common/cuda_target.hpp"
#include "openzl/common/errors_internal.h"
#include "openzl/shared/overflow.h"
#include "openzl/zl_errors.h"

namespace openzl::gpu {
namespace {

constexpr const char* kName = "divide_by.cuda";

ZL_Report measureRuns(
        poly::span<const CodecRunInfo> runs,
        ShardMeasure& measure)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t nonEmptyRuns  = 0;
    uint64_t maxRunBytes = 0;
    uint64_t totalBytes  = 0;
    for (const CodecRunInfo& run : runs) {
        ZL_ERR_IF_NE(
                run.inputs.size(),
                1,
                logicError,
                "%s: divide_by run requires one input",
                kName);
        const StreamShape& shape = run.inputs[0].shape;
        if (shape.numElts == 0) {
            continue;
        }
        size_t runBytes = 0;
        ZL_ERR_IF(
                ZL_overflowMulST(shape.numElts, shape.eltWidth, &runBytes),
                allocation);
        ZL_ERR_IF_EQ(
                nonEmptyRuns, std::numeric_limits<uint32_t>::max(), allocation);
        ++nonEmptyRuns;
        const uint64_t runBytes64 = static_cast<uint64_t>(runBytes);
        maxRunBytes               = std::max(maxRunBytes, runBytes64);
        if (runBytes64 > std::numeric_limits<uint64_t>::max() - totalBytes) {
            totalBytes = std::numeric_limits<uint64_t>::max();
        } else {
            totalBytes += runBytes64;
        }
    }
    size_t extraBytes = 0;
    ZL_ERR_IF(
            ZL_overflowMulST(nonEmptyRuns, sizeof(uint32_t), &extraBytes),
            allocation);
    measure                        = {};
    measure.values[0]              = maxRunBytes;
    measure.values[1]              = totalBytes;
    measure.scratch.numDescriptors = nonEmptyRuns;
    measure.scratch.extraBytes     = extraBytes;
    return ZL_returnSuccess();
}

ZL_Report chooseLaunch(
        poly::span<const ShardMeasure> shards,
        BatchChoices& choices)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t totalRuns     = 0;
    uint64_t maxRunBytes = 0;
    uint64_t totalBytes  = 0;
    for (const ShardMeasure& shard : shards) {
        ZL_ERR_IF(
                shard.scratch.numDescriptors
                        > std::numeric_limits<uint32_t>::max() - totalRuns,
                allocation);
        totalRuns += shard.scratch.numDescriptors;
        maxRunBytes = std::max(maxRunBytes, shard.values[0]);
        if (shard.values[1]
            > std::numeric_limits<uint64_t>::max() - totalBytes) {
            totalBytes = std::numeric_limits<uint64_t>::max();
        } else {
            totalBytes += shard.values[1];
        }
    }
    choices = {
        .values         = { maxRunBytes, totalBytes, 0, 0 },
        .descriptorSize = sizeof(DivideByElementRange),
        .alignment      = alignof(DivideByElementRange),
    };
    return ZL_returnSuccess();
}

ZL_Report describeRuns(
        const BatchChoices&,
        poly::span<const BoundCodecRun> runs,
        poly::span<std::byte> descriptors_h)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t offset = 0;
    for (const BoundCodecRun& run : runs) {
        const std::optional<DivideByElementRange> range =
                asDivideByCodecRun(run);
        ZL_ERR_IF(
                !range.has_value(),
                parameter_invalid,
                "%s: invalid divide_by run or null buffer address",
                kName);
        if (range->nbElts == 0) {
            continue;
        }
        ZL_ERR_IF_LT(
                descriptors_h.size() - offset,
                sizeof(*range),
                logicError,
                "%s: the runs have more descriptors than measured",
                kName);
        std::copy_n(
                reinterpret_cast<const std::byte*>(&(*range)),
                sizeof(*range),
                descriptors_h.data() + offset);
        offset += sizeof(*range);
    }
    ZL_ERR_IF_NE(
            offset,
            descriptors_h.size(),
            logicError,
            "%s: the runs have fewer descriptors than measured",
            kName);
    return ZL_returnSuccess();
}

ZL_Report launchRuns(
        const BatchChoices& choices,
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        size_t scratchBytes,
        FailureOutputs failure,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (descriptors_h.empty()) {
        return ZL_returnSuccess();
    }
    ZL_ERR_IF_NE(
            descriptors_h.size() % sizeof(DivideByElementRange),
            0,
            logicError,
            "%s: descriptors are not whole divide_by runs",
            kName);
    const size_t numRuns = descriptors_h.size() / sizeof(DivideByElementRange);
    ZL_ERR_IF_GT(numRuns, std::numeric_limits<uint32_t>::max(), allocation);
    ZL_ERR_IF(
            scratch_d == nullptr || scratchBytes < descriptors_h.size()
                    || reinterpret_cast<uintptr_t>(scratch_d)
                                    % alignof(DivideByElementRange)
                            != 0,
            logicError,
            "%s: scratch is null, undersized, or misaligned",
            kName);
    ZL_ERR_IF(
            !hasValidFailureOutputs(failure),
            parameter_invalid,
            "%s: invalid failure outputs",
            kName);
    const size_t extraOffset =
            extraScratchOffset(choices, descriptors_h.size());
    const cudaError_t err = divideByDecodeRuns(
            reinterpret_cast<const DivideByElementRange*>(descriptors_h.data()),
            static_cast<uint32_t>(numRuns),
            choices.values[0],
            choices.values[1],
            scratch_d,
            scratchBytes,
            extraOffset,
            failure,
            static_cast<cudaStream_t>(stream));
    ZL_ERR_IF_NE(
            err,
            cudaSuccess,
            transform_executionFailure,
            "%s: %s",
            kName,
            cudaGetErrorString(err));
    return ZL_returnSuccess();
}

} // namespace

poly::span<const DecodeKernel> divideByCudaKernels(const CudaTarget& target)
{
    (void)target;
    static constexpr DecodeKernel kKernels[] = {
        { .name     = kName,
          .accepts  = isDivideByCodecRun,
          .measure  = measureRuns,
          .choose   = chooseLaunch,
          .describe = describeRuns,
          .launch   = launchRuns },
    };
    return { kKernels, 1 };
}

} // namespace openzl::gpu
