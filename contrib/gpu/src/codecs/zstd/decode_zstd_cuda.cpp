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
#include "contrib/gpu/src/codecs/zstd/zstd_frame.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/cuda_target.hpp"
#include "openzl/common/errors_internal.h"
#include "openzl/zl_errors.h"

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
 * @c values[1], @c values[2], and @c values[3] to the sums of the block,
 * sequence, and pointer-jump budgets of the frames. Each frame takes the
 * budget of its own size, so the scratch of @p runs does not depend on the
 * other parts. Only the frames that pointer-jump take positions, so serial
 * execution reserves no pointer-jump state.
 *
 * A merged batch with jumping frames takes the repeat offsets of all its
 * blocks and a base for each of its frames. So with pointer jumping, a part
 * whose frames all execute serially reserves the scratch of 4 positions,
 * which holds those for its own frames.
 */
template <ZstdMatchResolution kResolution>
ZL_Report measureCudaRuns(
        poly::span<const CodecRunInfo> runs,
        ShardMeasure& measure)
{
    measure = {};
    ZstdScratchBudget budget;
    for (const CodecRunInfo& run : runs) {
        const size_t dstSize = zstdFrameInfoOf(run)->dstSize;
        measure.values[0]    = std::max<uint64_t>(measure.values[0], dstSize);
        budget +=
                zstdFrameScratchBudget(dstSize, zstdJumpMinBytes(kResolution));
    }
    ZstdScratchBudget reserved = budget;
    if (kResolution == ZstdMatchResolution::pointerJump
        && reserved.jumpPositions == 0) {
        reserved.jumpPositions = 4;
    }
    measure.values[1] = budget.blocks;
    measure.values[2] = budget.seqs;
    measure.values[3] = budget.jumpPositions;
    measure.scratch   = { .numDescriptors = runs.size(),
                          .extraBytes     = extraBytesOf(runs.size(), reserved) };
    return ZL_returnSuccess();
}

/**
 * Sets @c values[0] to the content size of the largest frame of every part,
 * which chooses the decode path, and @c values[1] to @c values[3] to the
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
        choices.values[3] += part.values[3];
    }
    return ZL_returnSuccess();
}

ZstdScratchBudget budgetOf(const BatchChoices& choices)
{
    return { .blocks        = choices.values[1],
             .seqs          = choices.values[2],
             .jumpPositions = choices.values[3] };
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
 * The budget of @p choices has pointer-jump positions only if the shards
 * measured them, with the jump minimum of @p kResolution. The decoder reports
 * each failed frame to @p failure, and nothing reads the statuses on the host.
 */
template <ZstdMatchResolution kResolution>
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
            cudaStream,
            zstdJumpMinBytes(kResolution));
}

/// The zstd kernel for @p kResolution.
template <ZstdMatchResolution kResolution>
constexpr DecodeKernel kKernels[] = {
    { .name     = "zstd.cuda",
      .accepts  = acceptsCuda,
      .measure  = measureCudaRuns<kResolution>,
      .choose   = chooseCudaLaunch,
      .describe = describeCudaRuns,
      .launch   = launchCudaFrames<kResolution> },
};

} // namespace

poly::span<const DecodeKernel> zstdCudaKernels(ZstdMatchResolution resolution)
{
    switch (resolution) {
        case ZstdMatchResolution::pointerJump:
            return kKernels<ZstdMatchResolution::pointerJump>;
        case ZstdMatchResolution::serial:
        default:
            return kKernels<ZstdMatchResolution::serial>;
    }
}

poly::span<const DecodeKernel> zstdCudaKernels(const CudaTarget& target)
{
    (void)target;
    return zstdCudaKernels(ZstdMatchResolution::pointerJump);
}

} // namespace openzl::gpu
