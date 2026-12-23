// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#include "contrib/gpu/src/codecs/split_n/decode_split_n_cuda.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/split_n/decode_split_n_binding.hpp"
#include "contrib/gpu/src/codecs/split_n/split_n_copy.cuh"
#include "contrib/gpu/src/common/cuda_launch.cuh"
#include "openzl/common/errors_internal.h"
#include "openzl/shared/overflow.h"

namespace openzl::gpu {
namespace {

using split_n::CopyGroup;
using split_n::CopySlice;
using split_n::kTinyLanes;
using split_n::kWarpSize;
using split_n::kWarpsPerBlock;

constexpr char kName[]           = "split_n.cuda";
constexpr size_t kTinyCopyBytes  = 256;
constexpr size_t kWarpCopyBytes  = 2 * 1024;
constexpr size_t kBlockTileBytes = 16 * 1024;
// Packing multiple groups per block helps when there is enough work to fill
// the GPU. Keep the full-warp layout for smaller waves.
constexpr size_t kMinTinyGroups = 8 * 1024;
// Keep enough independent work in flight for waves of small copies, while
// bounding the launch size for large waves.
constexpr size_t kMaxGridBlocks = 16 * 1024;

static_assert(alignof(CopyGroup) == alignof(CopySlice));
static_assert(kMinTinyGroups > split_n::kInlineCapacity);
static_assert(
        kTinyCopyBytes <= kWarpCopyBytes && kWarpCopyBytes <= kBlockTileBytes
        && kBlockTileBytes <= UINT16_MAX);

constexpr size_t ceilDiv(size_t n, size_t d)
{
    return n / d + (n % d != 0);
}

ZL_Report measureRuns(
        poly::span<const CodecRunInfo> runs,
        ShardMeasure& measure)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t shortCopies    = 0;
    size_t largeTiles     = 0;
    bool hasNonTinyCopies = false;
    for (const auto& run : runs) {
        for (const auto& input : run.inputs) {
            size_t bytes;
            ZL_ERR_IF(
                    ZL_overflowMulST(
                            input.shape.numElts, input.shape.eltWidth, &bytes),
                    temporaryLibraryLimitation);
            hasNonTinyCopies = hasNonTinyCopies || bytes > kTinyCopyBytes;
            if (bytes > kWarpCopyBytes) {
                ZL_ERR_IF(
                        ZL_overflowAddST(
                                largeTiles,
                                ceilDiv(bytes, kBlockTileBytes),
                                &largeTiles),
                        temporaryLibraryLimitation);
            } else if (bytes != 0) {
                ZL_ERR_IF(
                        ZL_overflowAddST(shortCopies, 1, &shortCopies),
                        temporaryLibraryLimitation);
            }
        }
    }
    // Each shard packs its own warp work. A mixed wave can combine its shards
    // directly, including their partially filled warp groups.
    size_t groups;
    ZL_ERR_IF(
            ZL_overflowAddST(
                    largeTiles, ceilDiv(shortCopies, kWarpsPerBlock), &groups),
            temporaryLibraryLimitation);
    ZL_ERR_IF_GT(
            groups, SIZE_MAX / sizeof(CopyGroup), temporaryLibraryLimitation);
    measure = {};
    // One short copy takes one descriptor in either layout. Keep the compact
    // tile layout when there is no shard that can pack multiple copies.
    measure.values[0]              = shortCopies > 1;
    measure.values[1]              = hasNonTinyCopies;
    measure.scratch.numDescriptors = groups;
    return ZL_returnSuccess();
}

ZL_Report chooseLaunch(
        poly::span<const ShardMeasure> shards,
        BatchChoices& choices)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t count          = 0;
    bool needsWarpGroup   = false;
    bool hasNonTinyCopies = false;
    for (const auto& shard : shards) {
        ZL_ERR_IF(
                ZL_overflowAddST(count, shard.scratch.numDescriptors, &count),
                integerOverflow);
        needsWarpGroup   = needsWarpGroup || shard.values[0] != 0;
        hasNonTinyCopies = hasNonTinyCopies || shard.values[1] != 0;
    }
    const size_t stride =
            needsWarpGroup ? sizeof(CopyGroup) : sizeof(CopySlice);
    ZL_ERR_IF_GT(count, SIZE_MAX / stride, integerOverflow);
    choices = {
        .descriptorSize = stride,
        .alignment      = alignof(CopySlice),
    };
    // An eight-lane subgroup cannot handle a block tile. Use the tiny route
    // only when every descriptor in the wave represents short copies.
    choices.values[0] =
            needsWarpGroup && !hasNonTinyCopies && count >= kMinTinyGroups;
    return ZL_returnSuccess();
}

template <typename Descriptor>
ZL_Report writeDescriptor(
        poly::span<std::byte> descriptors_h,
        size_t& written,
        const Descriptor& descriptor)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_LT(
            descriptors_h.size() - written, sizeof(Descriptor), logicError);
    std::memcpy(
            descriptors_h.data() + written, &descriptor, sizeof(Descriptor));
    written += sizeof(Descriptor);
    return ZL_returnSuccess();
}

ZL_Report describeRuns(
        const BatchChoices& choices,
        poly::span<const BoundCodecRun> runs,
        poly::span<std::byte> descriptors_h)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const bool packed = choices.descriptorSize == sizeof(CopyGroup);
    ZL_ERR_IF(
            !packed && choices.descriptorSize != sizeof(CopySlice), logicError);
    size_t written = 0;
    CopyGroup group{};
    for (const auto& run : runs) {
        ZL_ERR_IF_NOT(isBoundSplitNRun(run), parameter_invalid);
        auto* dst_d = static_cast<uint8_t*>(run.outputs.front().data_d);
        for (size_t i = 0; i < run.inputs.size(); ++i) {
            const auto& shape  = run.info.inputs[i].shape;
            const size_t bytes = shape.numElts * shape.eltWidth;
            if (bytes == 0) {
                continue;
            }
            const auto* src_d =
                    static_cast<const uint8_t*>(run.inputs[i].data_d);
            if (packed && bytes <= kWarpCopyBytes) {
                group.set(
                        group.warpCopies++,
                        { src_d, dst_d, static_cast<uint32_t>(bytes) });
                if (group.warpCopies == kWarpsPerBlock) {
                    ZL_ERR_IF_ERR(
                            writeDescriptor(descriptors_h, written, group));
                    group = {};
                }
            } else {
                // Tile each large segment independently, even in a shard
                // dominated by short segments.
                for (size_t offset = 0; offset < bytes;) {
                    const size_t tileBytes =
                            std::min(bytes - offset, kBlockTileBytes);
                    const CopySlice tile{ src_d + offset,
                                          dst_d + offset,
                                          static_cast<uint32_t>(tileBytes) };
                    if (packed) {
                        CopyGroup tileGroup{};
                        tileGroup.set(0, tile);
                        ZL_ERR_IF_ERR(writeDescriptor(
                                descriptors_h, written, tileGroup));
                    } else {
                        ZL_ERR_IF_ERR(
                                writeDescriptor(descriptors_h, written, tile));
                    }
                    offset += tileBytes;
                }
            }
            dst_d += bytes;
        }
    }
    if (group.warpCopies != 0) {
        ZL_ERR_IF_ERR(writeDescriptor(descriptors_h, written, group));
    }
    ZL_ERR_IF_NE(written, descriptors_h.size(), logicError);
    return ZL_returnSuccess();
}

template <typename Work, unsigned Lanes = kWarpSize>
cudaError_t launchCopies(
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        cudaStream_t stream)
{
    const size_t count = descriptors_h.size() / sizeof(Work);
    if constexpr (Lanes == kWarpSize) {
        if (count <= split_n::kInlineCapacity) {
            split_n::InlineBatch<Work> inlineWork{};
            std::memcpy(
                    inlineWork.work,
                    descriptors_h.data(),
                    descriptors_h.size());
            return launchKernel(
                    split_n::splitNDecodeInline<Work>,
                    static_cast<unsigned>(count),
                    split_n::kThreads,
                    0,
                    stream,
                    inlineWork);
        }
    }
    const cudaError_t status = cudaMemcpyAsync(
            scratch_d,
            descriptors_h.data(),
            descriptors_h.size(),
            cudaMemcpyHostToDevice,
            stream);
    if (status != cudaSuccess) {
        return status;
    }
    const size_t blocks = ceilDiv(count, kWarpSize / Lanes);
    return launchKernel(
            split_n::splitNDecodeUploaded<Work, Lanes>,
            static_cast<unsigned>(std::min(blocks, kMaxGridBlocks)),
            split_n::kThreads,
            0,
            stream,
            static_cast<const Work*>(scratch_d),
            count);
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
    const bool packed = choices.descriptorSize == sizeof(CopyGroup);
    ZL_ERR_IF(
            !packed && choices.descriptorSize != sizeof(CopySlice), logicError);
    ZL_ERR_IF_NE(choices.alignment, alignof(CopySlice), logicError);
    ZL_ERR_IF_NE(descriptors_h.size() % choices.descriptorSize, 0, logicError);
    ZL_ERR_IF_NE(
            reinterpret_cast<uintptr_t>(descriptors_h.data())
                    % choices.alignment,
            0,
            logicError);
    ZL_ERR_IF_NOT(hasValidFailureOutputs(failure), parameter_invalid);
    ZL_ERR_IF(
            scratch_d == nullptr || scratchBytes < descriptors_h.size()
                    || reinterpret_cast<uintptr_t>(scratch_d)
                                    % choices.alignment
                            != 0,
            parameter_invalid);
    const auto cudaStream    = static_cast<cudaStream_t>(stream);
    const cudaError_t status = packed && choices.values[0] != 0
            ? launchCopies<CopyGroup, kTinyLanes>(
                      descriptors_h, scratch_d, cudaStream)
            : packed
            ? launchCopies<CopyGroup>(descriptors_h, scratch_d, cudaStream)
            : launchCopies<CopySlice>(descriptors_h, scratch_d, cudaStream);
    ZL_ERR_IF_NE(
            status,
            cudaSuccess,
            transform_executionFailure,
            "%s: %s",
            kName,
            cudaGetErrorString(status));
    return ZL_returnSuccess();
}

} // namespace

poly::span<const DecodeKernel> splitNCudaKernels()
{
    static constexpr DecodeKernel kernels[] = {
        {
                .name     = kName,
                .accepts  = isSplitNRun,
                .measure  = measureRuns,
                .choose   = chooseLaunch,
                .describe = describeRuns,
                .launch   = launchRuns,
        },
    };
    return kernels;
}

} // namespace openzl::gpu
