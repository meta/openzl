// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/bitpack/decode_bitpack_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

#include "contrib/gpu/src/codecs/bitpack/bitpack.hpp"
#include "contrib/gpu/src/codecs/bitpack/decode_bitpack_binding.hpp"
#include "contrib/gpu/src/codecs/bitpack/decode_bitpack_kernel.cuh"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/common/errors_internal.h"
#include "openzl/zl_errors.h"

namespace openzl::gpu {
namespace {

constexpr size_t kMinSliceElts = 2048;
constexpr size_t kMaxSliceElts = kBitpackDefaultMaxSliceElts;
constexpr size_t kTargetSlices = 512;

struct BitpackIntKernelSpec {
    static constexpr const char* kName = "bitpack_int.cuda";

    static bool accepts(const CodecRunInfo& run) noexcept
    {
        return isBitpackIntCodecRun(run);
    }

    static std::optional<BitpackRange> asRange(
            const BoundCodecRun& run) noexcept
    {
        return asBitpackIntCodecRun(run);
    }
};

struct BitpackSerialKernelSpec {
    static constexpr const char* kName = "bitpack_serial.cuda";

    static bool accepts(const CodecRunInfo& run) noexcept
    {
        return isBitpackSerialCodecRun(run);
    }

    static std::optional<BitpackRange> asRange(
            const BoundCodecRun& run) noexcept
    {
        return asBitpackSerialCodecRun(run);
    }
};

constexpr size_t ceilDivSize(size_t num, size_t denom) noexcept
{
    return num / denom + (num % denom != 0 ? 1u : 0u);
}

constexpr size_t saturatingAddSize(size_t a, size_t b) noexcept
{
    return b > std::numeric_limits<size_t>::max() - a
            ? std::numeric_limits<size_t>::max()
            : a + b;
}

size_t sliceEltsForShard(size_t totalElts) noexcept
{
    const size_t target = ceilDivSize(totalElts, kTargetSlices);
    return std::clamp(target, kMinSliceElts, kMaxSliceElts);
}

ZL_Report measureBitpackRuns(
        poly::span<const CodecRunInfo> runs,
        ShardMeasure& measure)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t totalElts = 0;
    for (const CodecRunInfo& run : runs) {
        ZL_ERR_IF_NE(run.outputs.size(), 1, logicError);
        totalElts = saturatingAddSize(totalElts, run.outputs[0].shape.numElts);
    }
    const size_t sliceElts = sliceEltsForShard(totalElts);
    size_t numSlices       = 0;
    for (const CodecRunInfo& run : runs) {
        ZL_ERR_IF_NE(run.outputs.size(), 1, logicError);
        const size_t nbElts = run.outputs[0].shape.numElts;
        if (nbElts == 0) {
            continue;
        }
        const size_t slices = ceilDivSize(nbElts, sliceElts);
        ZL_ERR_IF(
                slices > std::numeric_limits<uint32_t>::max() - numSlices,
                temporaryLibraryLimitation);
        numSlices += slices;
    }
    measure                        = {};
    measure.scratch.numDescriptors = numSlices;
    measure.scratch.extraBytes     = 0;
    return ZL_returnSuccess();
}

ZL_Report chooseBitpackLaunch(
        poly::span<const ShardMeasure> shards,
        BatchChoices& choices)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t totalSlices = 0;
    for (const ShardMeasure& shard : shards) {
        ZL_ERR_IF(
                shard.scratch.numDescriptors
                        > std::numeric_limits<uint32_t>::max() - totalSlices,
                temporaryLibraryLimitation);
        totalSlices += shard.scratch.numDescriptors;
    }
    choices = {
        .values         = { 0, 0, 0, 0 },
        .descriptorSize = sizeof(BitpackRange),
        .alignment      = alignof(BitpackRange),
    };
    return ZL_returnSuccess();
}

template <typename Spec>
ZL_Report describeBitpackRuns(
        const BatchChoices&,
        poly::span<const BoundCodecRun> runs,
        poly::span<std::byte> descriptors_h)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t totalElts = 0;
    for (const BoundCodecRun& run : runs) {
        ZL_ERR_IF_NE(run.info.outputs.size(), 1, logicError);
        totalElts =
                saturatingAddSize(totalElts, run.info.outputs[0].shape.numElts);
    }
    const size_t sliceElts = sliceEltsForShard(totalElts);
    size_t offset          = 0;
    for (const BoundCodecRun& run : runs) {
        const std::optional<BitpackRange> range = Spec::asRange(run);
        ZL_ERR_IF(
                !range.has_value(),
                parameter_invalid,
                "%s: bound run is invalid or has a null address",
                Spec::kName);
        for (BitpackRange rest = *range; rest.nbElts > 0;) {
            ZL_ERR_IF_LT(
                    descriptors_h.size() - offset,
                    sizeof(BitpackRange),
                    logicError,
                    "%s: the runs have more slices than measured",
                    Spec::kName);
            const BitpackRange slice = rest.peel(sliceElts);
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
            Spec::kName);
    return ZL_returnSuccess();
}

template <typename Spec>
ZL_Report launchBitpackSlices(
        const BatchChoices&,
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        size_t scratchBytes,
        FailureOutputs /* failure */,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_NE(
            descriptors_h.size() % sizeof(BitpackRange),
            0,
            logicError,
            "%s: descriptor buffer size is not a multiple of descriptor size",
            Spec::kName);
    if (descriptors_h.empty()) {
        return ZL_returnSuccess();
    }
    const size_t numSlices = descriptors_h.size() / sizeof(BitpackRange);
    ZL_ERR_IF_GT(numSlices, std::numeric_limits<uint32_t>::max(), allocation);
    ZL_ERR_IF(
            scratch_d == nullptr || scratchBytes < descriptors_h.size()
                    || reinterpret_cast<uintptr_t>(scratch_d)
                                    % alignof(BitpackRange)
                            != 0u,
            logicError,
            "%s: scratch is null, undersized, or misaligned",
            Spec::kName);
    const cudaError_t err = bitpackDecodeSlices(
            reinterpret_cast<const BitpackRange*>(descriptors_h.data()),
            static_cast<uint32_t>(numSlices),
            scratch_d,
            scratchBytes,
            static_cast<cudaStream_t>(stream));
    ZL_ERR_IF_NE(
            err,
            cudaSuccess,
            transform_executionFailure,
            "%s: %s",
            Spec::kName,
            cudaGetErrorString(err));
    return ZL_returnSuccess();
}

template <typename Spec>
constexpr DecodeKernel makeBitpackKernel()
{
    return {
        .name     = Spec::kName,
        .accepts  = Spec::accepts,
        .measure  = measureBitpackRuns,
        .choose   = chooseBitpackLaunch,
        .describe = describeBitpackRuns<Spec>,
        .launch   = launchBitpackSlices<Spec>,
    };
}

} // namespace

poly::span<const DecodeKernel> bitpackIntCudaKernels()
{
    static constexpr DecodeKernel kKernels[] = {
        makeBitpackKernel<BitpackIntKernelSpec>(),
    };
    return { kKernels, 1 };
}

poly::span<const DecodeKernel> bitpackSerialCudaKernels()
{
    static constexpr DecodeKernel kKernels[] = {
        makeBitpackKernel<BitpackSerialKernelSpec>(),
    };
    return { kKernels, 1 };
}

} // namespace openzl::gpu
