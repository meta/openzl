// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/zstd/decode_zstd_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>

#include "contrib/gpu/src/codecs/zstd/decode_zstd_binding.hpp"
#include "contrib/gpu/src/codecs/zstd/zstd_decode_cuda.hpp"
#include "openzl/common/errors_internal.h"

namespace openzl::gpu {
namespace {

bool acceptsCuda(const CodecRunInfo& run)
{
    return zstdFrameInfoOf(run).has_value();
}

/// Sets @c values[0] to the content size of the largest frame of @p runs.
ZL_Report measureCudaRuns(
        poly::span<const CodecRunInfo> runs,
        BatchMeasure& measure)
{
    measure = {};
    for (const CodecRunInfo& run : runs) {
        measure.values[0] = std::max<uint64_t>(
                measure.values[0], zstdFrameInfoOf(run)->dstSize);
    }
    return ZL_returnSuccess();
}

/**
 * Sets @c values[0] to the content size of the largest frame of every part.
 * The decoder gives every frame a slot of that size, so one launch decodes the
 * frames of every part.
 */
ZL_Report chooseCudaLaunch(
        poly::span<const BatchMeasure> parts,
        BatchChoices& choices)
{
    choices = { .descriptorSize = sizeof(ZstdFrame),
                .alignment      = kZstdScratchAlignment };
    for (const BatchMeasure& part : parts) {
        choices.values[0] = std::max(choices.values[0], part.values[0]);
    }
    return ZL_returnSuccess();
}

/**
 * Bytes of the decoder's scratch for @p numFrames frames with the largest
 * frame of @p choices, then one status per frame. The decoder's scratch is a
 * sum of regions for each frame and one region of counters, so the parts of a
 * merged batch hold at least what all of their frames take together.
 */
size_t extraBytesOf(const BatchChoices& choices, size_t numFrames)
{
    return zstdDecodeDeviceScratchBytes(numFrames, choices.values[0])
            + numFrames * sizeof(ZstdFrameStatus);
}

ZL_Report countCudaRuns(
        const BatchChoices& choices,
        poly::span<const CodecRunInfo> runs,
        PartScratch& scratch)
{
    scratch = { .numDescriptors = runs.size(),
                .extraBytes     = extraBytesOf(choices, runs.size()) };
    return ZL_returnSuccess();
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
        std::memcpy(
                descriptors_h.data() + i * sizeof(ZstdFrame),
                &*frame,
                sizeof(ZstdFrame));
    }
    return ZL_returnSuccess();
}

/**
 * Copies the frames to the start of @p scratch_d and decodes them with the
 * CUDA decoder in one call, because its pipeline needs many frames and blocks
 * to fill the GPU. The decoder's scratch and the statuses follow the frames.
 *
 * Nothing reads the statuses yet.
 */
ZL_Report launchCudaFrames(
        const BatchChoices& choices,
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        size_t scratchBytes,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const size_t numFrames = descriptors_h.size() / sizeof(ZstdFrame);
    const size_t extraAt   = extraScratchOffset(choices, descriptors_h.size());
    const size_t needed    = extraAt + extraBytesOf(choices, numFrames);
    ZL_ERR_IF(
            scratch_d == nullptr || scratchBytes < needed,
            logicError,
            "zstd.cuda: scratch has %zu bytes, needs %zu",
            scratchBytes,
            needed);
    auto* const scratch   = static_cast<std::byte*>(scratch_d);
    const auto cudaStream = static_cast<cudaStream_t>(stream);
    const cudaError_t err = cudaMemcpyAsync(
            scratch,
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
    const size_t decoderBytes =
            zstdDecodeDeviceScratchBytes(numFrames, choices.values[0]);
    return decodeZstdFramesDeviceCuda(
            reinterpret_cast<const ZstdFrame*>(scratch),
            numFrames,
            choices.values[0],
            reinterpret_cast<ZstdFrameStatus*>(
                    scratch + extraAt + decoderBytes),
            scratch + extraAt,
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
          .count    = countCudaRuns,
          .describe = describeCudaRuns,
          .launch   = launchCudaFrames },
    };
    return kKernels;
}

} // namespace openzl::gpu
