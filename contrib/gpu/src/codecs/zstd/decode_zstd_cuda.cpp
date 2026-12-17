// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/zstd/decode_zstd_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>

#include "contrib/gpu/src/codecs/zstd/decode_zstd_binding.hpp"
#include "contrib/gpu/src/codecs/zstd/zstd_decode_cuda.hpp"
#include "openzl/common/errors_internal.h"

namespace openzl::gpu {
namespace {

bool acceptsCuda(const CodecRunInfo& run)
{
    return zstdFrameInfoOf(run).has_value();
}

/**
 * Bytes of the decoder's scratch for @p numFrames frames whose budgets add up
 * to @p budget, then one status per frame. Each region of the decoder's
 * scratch grows linearly with its count, so the parts of a merged batch hold
 * at least what all of their frames take together.
 */
size_t extraBytesOf(size_t numFrames, const ZstdScratchBudget& budget)
{
    return zstdDecodeDeviceScratchBytes(numFrames, budget)
            + numFrames * sizeof(ZstdFrameStatus);
}

/**
 * Sets @c values[0] to the content size of the largest frame of @p runs, and
 * @c values[1] and @c values[2] to the sums of the block and sequence budgets
 * of the frames. Each frame takes the budget of its own size, so the scratch
 * of @p runs does not depend on the other parts.
 */
ZL_Report measureCudaRuns(
        poly::span<const CodecRunInfo> runs,
        ShardMeasure& measure)
{
    measure = {};
    ZstdScratchBudget budget;
    for (const CodecRunInfo& run : runs) {
        const size_t dstSize = zstdFrameInfoOf(run)->dstSize;
        measure.values[0]    = std::max<uint64_t>(measure.values[0], dstSize);
        budget += zstdFrameScratchBudget(dstSize);
    }
    measure.values[1] = budget.blocks;
    measure.values[2] = budget.seqs;
    measure.scratch   = { .numDescriptors = runs.size(),
                          .extraBytes     = extraBytesOf(runs.size(), budget) };
    return ZL_returnSuccess();
}

/**
 * Sets @c values[0] to the content size of the largest frame of every part,
 * which chooses the decode path, and @c values[1] and @c values[2] to the
 * sums of the budgets of every part.
 */
ZL_Report chooseCudaLaunch(
        poly::span<const ShardMeasure> parts,
        BatchChoices& choices)
{
    choices = { .descriptorSize = sizeof(ZstdFrame),
                .alignment      = kZstdScratchAlignment };
    for (const ShardMeasure& part : parts) {
        choices.values[0] = std::max(choices.values[0], part.values[0]);
        choices.values[1] += part.values[1];
        choices.values[2] += part.values[2];
    }
    return ZL_returnSuccess();
}

ZstdScratchBudget budgetOf(const BatchChoices& choices)
{
    return { .blocks = choices.values[1], .seqs = choices.values[2] };
}

ZL_Report describeCudaRuns(
        const BatchChoices&,
        poly::span<const BoundCodecRun> runs,
        poly::span<std::byte> descriptors_h)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_NE(
            descriptors_h.size(),
            runs.size() * sizeof(ZstdFrame),
            logicError,
            "zstd.cuda: the runs do not match their descriptors");
    for (size_t i = 0; i < runs.size(); ++i) {
        const std::optional<ZstdFrame> frame = asZstdFrame(runs[i]);
        ZL_ERR_IF(
                !frame.has_value(),
                parameter_invalid,
                "zstd.cuda: a run has a null address");
        static_assert(std::is_trivially_copyable_v<ZstdFrame>);
        const poly::span<std::byte> slot =
                descriptors_h.subspan(i * sizeof(ZstdFrame), sizeof(ZstdFrame));
        const auto* const frameBytes =
                reinterpret_cast<const std::byte*>(&*frame);
        std::copy_n(frameBytes, slot.size(), slot.data());
    }
    return ZL_returnSuccess();
}

/**
 * Copies the frames to the start of @p scratch_d and decodes them with the
 * CUDA decoder in one call, because its pipeline needs many frames and blocks
 * to fill the GPU. The decoder's scratch and the statuses follow the frames.
 * The decoder reports each failed frame to @p failure, and nothing reads the
 * statuses on the host.
 */
ZL_Report launchCudaFrames(
        const BatchChoices& choices,
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        size_t scratchBytes,
        FailureOutputs failure,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const size_t numFrames         = descriptors_h.size() / sizeof(ZstdFrame);
    const ZstdScratchBudget budget = budgetOf(choices);
    const size_t extraAt = extraScratchOffset(choices, descriptors_h.size());
    const size_t needed  = extraAt + extraBytesOf(numFrames, budget);
    ZL_ERR_IF(
            scratch_d == nullptr || scratchBytes < needed,
            logicError,
            "zstd.cuda: scratch has %zu bytes, needs %zu",
            scratchBytes,
            needed);
    auto* const scratchBase_d = static_cast<std::byte*>(scratch_d);
    const auto cudaStream     = static_cast<cudaStream_t>(stream);
    const cudaError_t err     = cudaMemcpyAsync(
            scratchBase_d,
            descriptors_h.data(),
            descriptors_h.size(),
            cudaMemcpyHostToDevice,
            cudaStream);
    ZL_ERR_IF_NE(
            err,
            cudaSuccess,
            transform_executionFailure,
            "zstd.cuda: %s",
            cudaGetErrorString(err));
    const size_t decoderBytes = zstdDecodeDeviceScratchBytes(numFrames, budget);
    return decodeZstdFramesDeviceCuda(
            reinterpret_cast<const ZstdFrame*>(scratchBase_d),
            numFrames,
            choices.values[0],
            budget,
            reinterpret_cast<ZstdFrameStatus*>(
                    scratchBase_d + extraAt + decoderBytes),
            failure,
            scratchBase_d + extraAt,
            decoderBytes,
            cudaStream);
}

} // namespace

poly::span<const DecodeKernel> zstdCudaKernels()
{
    static constexpr DecodeKernel kKernels[] = {
        { .name     = "zstd.cuda",
          .accepts  = acceptsCuda,
          .measure  = measureCudaRuns,
          .choose   = chooseCudaLaunch,
          .describe = describeCudaRuns,
          .launch   = launchCudaFrames },
    };
    return kKernels;
}

} // namespace openzl::gpu
