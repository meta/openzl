// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/execution/decode_executor.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <utility>
#include <vector>

#include "contrib/gpu/src/allocation/decode_resources.hpp"
#include "contrib/gpu/src/allocation/monotonic_layout.hpp"
#include "contrib/gpu/src/execution/decode_binding.hpp"
#include "contrib/gpu/src/scheduling/work_schedule.hpp"
#include "openzl/common/errors_internal.h"
#include "openzl/shared/overflow.h"
#include "openzl/shared/utils.h"

namespace openzl::gpu {
namespace {

Result<PlannedDecode> planExecution(
        const Device& device,
        poly::span<const PreparedGpuChunkView> chunks)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    PlannedDecode decode;
    Result<DecodePlan> plan = planDecode(chunks);
    ZL_ERR_IF_ERR(plan.report());
    decode.plan = std::move(plan).value();

    Result<WorkSchedule> schedule = buildDecodeWorkSchedule(decode.plan);
    ZL_ERR_IF_ERR(schedule.report());

    Result<DecodeInfo> info = buildDecodeInfo(decode.plan, chunks);
    ZL_ERR_IF_ERR(info.report());
    decode.info = std::move(info).value();
    Result<std::vector<PlannedShard>> shards =
            planDecodeShards(device, schedule.value(), decode.info);
    ZL_ERR_IF_ERR(shards.report());
    decode.shards = std::move(shards).value();
    for (size_t begin = 0; begin < decode.shards.size();) {
        const size_t wave = decode.shards.at(begin).wave;
        size_t end        = begin + 1;
        while (end < decode.shards.size()
               && decode.shards.at(end).wave == wave) {
            ++end;
        }
        decode.waves.push_back({ .begin = begin, .count = end - begin });
        begin = end;
    }

    Result<ExecutionRequirements> requirements =
            buildDecodeStorageRequirements(decode.plan);
    ZL_ERR_IF_ERR(requirements.report());
    decode.requirements = std::move(requirements).value();
    addScratchRequirements(decode.shards, decode.requirements);

    Result<AllocationLayout> layout =
            buildMonotonicAllocationLayout(decode.requirements);
    ZL_ERR_IF_ERR(layout.report());
    decode.layout = std::move(layout).value();
    decode.outputSizes =
            outputSizesOf(decode.layout, decode.plan.numFinalOutputs());
    return decode;
}

/**
 * Allocates @p size.bytes of uninitialized host memory aligned to
 * @p size.alignment in @p storage and points @p descriptors_h at it.
 */
ZL_Report alignedHostBytes(
        const ScratchSize& size,
        std::unique_ptr<std::byte[]>& storage,
        poly::span<std::byte>& descriptors_h)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (size.bytes == 0) {
        descriptors_h = {};
        return ZL_returnSuccess();
    }
    size_t space = 0;
    ZL_ERR_IF(ZL_overflowAddST(size.bytes, size.alignment, &space), allocation);
    storage.reset(new (std::nothrow) std::byte[space]);
    ZL_ERR_IF_NULL(storage.get(), allocation);
    void* start   = storage.get();
    void* aligned = std::align(size.alignment, size.bytes, start, space);
    ZL_ERR_IF_NULL(aligned, allocation);
    descriptors_h = { static_cast<std::byte*>(aligned), size.bytes };
    return ZL_returnSuccess();
}

/**
 * Writes host descriptors for @p shard and launches it as a single-shard batch
 * on @p stream. Skips shards with zero descriptors.
 */
ZL_Report launchBatch(
        const Stream& stream,
        const PlannedShard& planned,
        const BoundShard& shard)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    // NULLSAFECLANG does not see the check in ZL_ERR_IF_NULL, because that
    // macro compares copies of its operands.
    if (shard.kernel == nullptr) {
        ZL_ERR(logicError, "A planned shard has no kernel");
    }
    const DecodeKernel& kernel  = *shard.kernel;
    const BatchChoices& choices = planned.choices;
    // Planning checked that this product fits in size_t.
    const ScratchSize descriptors{
        .bytes =
                planned.measure.scratch.numDescriptors * choices.descriptorSize,
        .alignment = choices.alignment,
    };
    if (descriptors.bytes == 0) {
        return ZL_returnSuccess();
    }
    std::unique_ptr<std::byte[]> storage_h;
    poly::span<std::byte> descriptors_h;
    ZL_ERR_IF_ERR(alignedHostBytes(descriptors, storage_h, descriptors_h));
    ZL_ERR_IF_ERR(kernel.describe(choices, shard.runs, descriptors_h));
    return stream.launchBatch(
            kernel,
            choices,
            descriptors_h,
            shard.scratch_d,
            shard.scratchBytes);
}

/**
 * Calls @p launchOne for batches @p first to @p end - 1, which belong to
 * one wave, each with its own branch of @p stream, and joins the branches. It
 * joins even after a batch fails or throws, so no branch work outlives the
 * frees that follow on @p stream.
 */
template <typename LaunchOne>
ZL_Report launchWave(
        const Stream& stream,
        size_t first,
        size_t end,
        const LaunchOne& launchOne)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    std::vector<Stream> branches;
    ZL_ERR_IF_ERR(stream.fork(end - first, branches));
    ZL_Report result = ZL_returnSuccess();
    try {
        for (size_t b = first; b < end && !ZL_isError(result); ++b) {
            result = launchOne(branches.at(b - first), b);
        }
    } catch (...) {
        (void)stream.join(branches);
        throw;
    }
    ZL_Report const joined = stream.join(branches);
    ZL_ERR_IF_ERR(result);
    ZL_ERR_IF_ERR(joined);
    return ZL_returnSuccess();
}

/**
 * Calls @p launchOne for each batch of @p waves, wave by wave, with branches
 * as @c launchDecode describes.
 */
template <typename LaunchOne>
ZL_Report launchWaves(
        const Stream& stream,
        poly::span<const IndexRange> waves,
        const LaunchOne& launchOne)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    for (const IndexRange wave : waves) {
        if (wave.count == 1) {
            ZL_ERR_IF_ERR(launchOne(stream, wave.begin));
        } else {
            ZL_ERR_IF_ERR(launchWave(
                    stream, wave.begin, wave.begin + wave.count, launchOne));
        }
    }
    return ZL_returnSuccess();
}

ZL_Report launch(
        const Stream& stream,
        const PlannedDecode& decode,
        poly::span<const void* const> chunks_d,
        const DecodeBuffers& buffers)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_NE(
            chunks_d.size(),
            decode.plan.chunks.size(),
            parameter_invalid,
            "launchDecode needs one address for each planned chunk");
    ZL_ERR_IF_NE(
            buffers.outputs.size(),
            decode.plan.numFinalOutputs(),
            parameter_invalid,
            "The decode needs one buffer per final output");
    Result<DecodeResources> created =
            DecodeResources::create(decode.layout, buffers);
    ZL_ERR_IF_ERR(created.report());
    const DecodeResources resources = std::move(created).value();

    Result<BoundDecode> boundResult = bindDecode(
            decode.plan,
            decode.info,
            decode.requirements,
            resources.addresses(),
            chunks_d,
            decode.shards);
    ZL_ERR_IF_ERR(boundResult.report());
    const BoundDecode bound = std::move(boundResult).value();

    const auto launchOne = [&](const Stream& on, size_t b) {
        return launchBatch(on, decode.shards.at(b), bound.shards.at(b));
    };
    ZL_ERR_IF_ERR(launchWaves(stream, decode.waves, launchOne));
    ZL_ERR_IF_ERR(stream.copyDeviceToDevice(bound.terminalCopies));
    return ZL_returnValue(decode.decompressedSize());
}

/// Bytes from @p offset to the next multiple of @p alignment, a power of two.
size_t paddingTo(size_t offset, size_t alignment)
{
    return (-offset) & (alignment - 1);
}

/**
 * Groups shards from @p decodes into one @c MergedBatch per (wave, kernel)
 * and records each shard's batch index in @c MergedBatches::shardPlacements.
 */
ZL_Report mergeByWaveAndKernel(
        poly::span<const PlannedDecode* const> decodes,
        MergedBatches& merged)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    merged.shardPlacements.resize(decodes.size());
    size_t numWaves = 0;
    for (size_t d = 0; d < decodes.size(); ++d) {
        ZL_ERR_IF_NULL(
                decodes[d],
                parameter_invalid,
                "mergeDecodeShards requires non-null PlannedDecode entries");
        merged.shardPlacements[d].resize(decodes[d]->shards.size());
        numWaves = std::max(numWaves, decodes[d]->waves.size());
    }
    for (size_t w = 0; w < numWaves; ++w) {
        const size_t first = merged.batches.size();
        for (size_t d = 0; d < decodes.size(); ++d) {
            const PlannedDecode& decode = *decodes[d];
            if (w >= decode.waves.size()) {
                continue;
            }
            const IndexRange wave = decode.waves[w];
            for (size_t s = wave.begin; s < wave.begin + wave.count; ++s) {
                const DecodeKernel* const kernel = decode.shards.at(s).kernel;
                auto mergedBatch                 = std::find_if(
                        merged.batches.begin() + first,
                        merged.batches.end(),
                        [&](const MergedBatch& m) {
                            return m.kernel == kernel;
                        });
                if (mergedBatch == merged.batches.end()) {
                    merged.batches.push_back({ .kernel = kernel });
                    mergedBatch = merged.batches.end() - 1;
                }
                mergedBatch->shards.push_back(
                        { .decodeIndex = d, .shardIndex = s });
                merged.shardPlacements.at(d).at(s).batchIndex =
                        static_cast<size_t>(
                                mergedBatch - merged.batches.begin());
            }
        }
        merged.waves.push_back(
                { .begin = first, .count = merged.batches.size() - first });
    }
    return ZL_returnSuccess();
}

/// Calls @c DecodeKernel::choose for each merged batch from its shards'
/// measures.
ZL_Report chooseBatches(
        poly::span<const PlannedDecode* const> decodes,
        MergedBatches& merged)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    std::vector<ShardMeasure> measures;
    for (MergedBatch& batch : merged.batches) {
        const DecodeKernel& kernel = *batch.kernel;
        measures.clear();
        for (const ShardRef shard : batch.shards) {
            measures.push_back(
                    decodes[shard.decodeIndex]
                            ->shards.at(shard.shardIndex)
                            .measure);
        }
        ZL_ERR_IF_ERR(kernel.choose(measures, batch.choices));
        ZL_ERR_IF(
                batch.choices.descriptorSize == 0
                        || batch.choices.alignment == 0
                        || !ZL_isPow2(batch.choices.alignment),
                logicError,
                "%s chose a descriptor size of 0 or an alignment that is not a "
                "power of two",
                kernel.name);
    }
    return ZL_returnSuccess();
}

/// Populates @p shards[decodeIndex][shardIndex] with each shard's scratch
/// requirements.
void sizeShards(
        poly::span<const PlannedDecode* const> decodes,
        std::vector<std::vector<ShardScratch>>& shards)
{
    shards.resize(decodes.size());
    for (size_t d = 0; d < decodes.size(); ++d) {
        const PlannedDecode& decode = *decodes[d];
        shards.at(d).resize(decode.shards.size());
        for (size_t s = 0; s < decode.shards.size(); ++s) {
            shards.at(d).at(s) = decode.shards[s].measure.scratch;
        }
    }
}

/**
 * Assigns host descriptor byte ranges for every shard and computes each
 * batch's device scratch size (descriptors followed by aligned extra scratch,
 * per @c BatchChoices).
 */
ZL_Report placeShards(
        const std::vector<std::vector<ShardScratch>>& shards,
        MergedBatches& merged)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t nextDescriptor = 0;
    for (MergedBatch& batch : merged.batches) {
        const BatchChoices& choices = batch.choices;
        size_t descriptorBytes      = 0;
        size_t extraBytes           = 0;
        for (const ShardRef shard : batch.shards) {
            const ShardScratch& scratch =
                    shards.at(shard.decodeIndex).at(shard.shardIndex);
            size_t bytes = 0;
            ZL_ERR_IF(
                    ZL_overflowMulST(
                            scratch.numDescriptors,
                            choices.descriptorSize,
                            &bytes)
                            || ZL_overflowAddST(
                                    descriptorBytes, bytes, &descriptorBytes)
                            || ZL_overflowAddST(
                                    extraBytes,
                                    scratch.extraBytes,
                                    &extraBytes),
                    allocation,
                    "Batch scratch size overflows size_t");
        }
        size_t begin = nextDescriptor;
        if (descriptorBytes != 0) {
            ZL_ERR_IF(
                    ZL_overflowAddST(
                            nextDescriptor,
                            paddingTo(nextDescriptor, choices.alignment),
                            &begin),
                    allocation,
                    "Host descriptor buffer size overflows size_t");
            merged.descriptorBuffer.alignment = std::max(
                    merged.descriptorBuffer.alignment, choices.alignment);
        }
        size_t end = begin;
        for (const ShardRef shard : batch.shards) {
            const ShardScratch& scratch =
                    shards.at(shard.decodeIndex).at(shard.shardIndex);
            const size_t bytes =
                    scratch.numDescriptors * choices.descriptorSize;
            merged.shardPlacements.at(shard.decodeIndex)
                    .at(shard.shardIndex)
                    .descriptors = { .offset = end, .size = bytes };
            ZL_ERR_IF(
                    ZL_overflowAddST(end, bytes, &end),
                    allocation,
                    "Host descriptor buffer size overflows size_t");
        }
        batch.descriptors = { .offset = begin, .size = descriptorBytes };
        batch.scratch     = { .bytes     = descriptorBytes,
                              .alignment = choices.alignment };
        if (extraBytes != 0) {
            const size_t extraOffset =
                    extraScratchOffset(choices, descriptorBytes);
            ZL_ERR_IF(
                    extraOffset < descriptorBytes
                            || ZL_overflowAddST(
                                    extraOffset,
                                    extraBytes,
                                    &batch.scratch.bytes),
                    allocation,
                    "Batch scratch size overflows size_t");
        }
        nextDescriptor = end;
    }
    merged.descriptorBuffer.bytes = nextDescriptor;
    return ZL_returnSuccess();
}

/// Assigns aligned byte offsets for each batch inside the combined device
/// scratch buffer.
ZL_Report placeScratch(MergedBatches& merged)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t end = 0;
    for (MergedBatch& batch : merged.batches) {
        if (batch.scratch.bytes == 0) {
            continue;
        }
        ZL_ERR_IF(
                ZL_overflowAddST(
                        end,
                        paddingTo(end, batch.scratch.alignment),
                        &batch.scratchOffset)
                        || ZL_overflowAddST(
                                batch.scratchOffset, batch.scratch.bytes, &end),
                allocation,
                "Combined device scratch size overflows size_t");
        merged.scratch.alignment =
                std::max(merged.scratch.alignment, batch.scratch.alignment);
    }
    merged.scratch.bytes = end;
    return ZL_returnSuccess();
}

Result<MergedBatches> mergeShards(
        poly::span<const PlannedDecode* const> decodes)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    MergedBatches merged;
    ZL_ERR_IF_ERR(mergeByWaveAndKernel(decodes, merged));
    ZL_ERR_IF_ERR(chooseBatches(decodes, merged));
    std::vector<std::vector<ShardScratch>> shards;
    sizeShards(decodes, shards);
    ZL_ERR_IF_ERR(placeShards(shards, merged));
    ZL_ERR_IF_ERR(placeScratch(merged));
    return merged;
}

/**
 * Binds decode @p decodeIndex to its device buffers and writes host
 * descriptors for all of its shards into @p descriptors_h.
 */
ZL_Report bindDecodeShards(
        const MergedBatches& merged,
        size_t decodeIndex,
        const DecodeLaunch& launch,
        poly::span<std::byte> descriptors_h,
        BoundDecode& bound)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    try {
        ZL_ERR_IF_NULL(
                launch.decode,
                parameter_invalid,
                "launchDecodes requires non-null decode entries");
        const PlannedDecode& decode = *launch.decode;
        const std::vector<ShardPlacement>& placements =
                merged.shardPlacements.at(decodeIndex);
        ZL_ERR_IF_NE(
                decode.shards.size(),
                placements.size(),
                parameter_invalid,
                "launchDecodes received a decode whose shard count differs "
                "from merged");
        ZL_ERR_IF_NE(
                launch.chunks_d.size(),
                decode.plan.chunks.size(),
                parameter_invalid,
                "launchDecodes needs one address for each planned chunk");
        ZL_ERR_IF_NE(
                launch.outputs.size(),
                decode.plan.numFinalOutputs(),
                parameter_invalid,
                "A decode needs one buffer per final output");
        Result<DecodeResources> resources = DecodeResources::create(
                decode.layout,
                { .outputs     = launch.outputs,
                  .workspace_d = launch.workspace_d });
        ZL_ERR_IF_ERR(resources.report());
        Result<BoundDecode> boundResult = bindDecode(
                decode.plan,
                decode.info,
                decode.requirements,
                resources.value().addresses(),
                launch.chunks_d,
                decode.shards);
        ZL_ERR_IF_ERR(boundResult.report());
        bound = std::move(boundResult).value();

        for (size_t s = 0; s < bound.shards.size(); ++s) {
            const ShardPlacement& placement = placements.at(s);
            if (placement.descriptors.size == 0) {
                continue;
            }
            const MergedBatch& batch = merged.batches.at(placement.batchIndex);
            ZL_ERR_IF_ERR(batch.kernel->describe(
                    batch.choices,
                    bound.shards[s].runs,
                    descriptors_h.subspan(
                            placement.descriptors.offset,
                            placement.descriptors.size)));
        }
        return ZL_returnSuccess();
    } catch (const std::bad_alloc&) {
        ZL_ERR(allocation);
    }
}

ZL_Report launchMerged(
        const Stream& stream,
        const MergedBatches& merged,
        poly::span<const DecodeLaunch> launches,
        poly::span<std::byte> scratch_d,
        const Executor& executor)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF(
            scratch_d.size() < merged.scratch.bytes
                    || (!scratch_d.empty() && scratch_d.data() == nullptr)
                    || (reinterpret_cast<uintptr_t>(scratch_d.data())
                        & (merged.scratch.alignment - 1))
                            != 0,
            parameter_invalid,
            "Scratch buffer is misaligned or smaller than merged.scratch");
    ZL_ERR_IF_NE(
            launches.size(),
            merged.shardPlacements.size(),
            parameter_invalid,
            "launchDecodes needs one launch for each planned decode");
    std::vector<BoundDecode> bound(launches.size());
    std::unique_ptr<std::byte[]> descriptorStorage_h;
    poly::span<std::byte> descriptors_h;
    ZL_ERR_IF_ERR(alignedHostBytes(
            merged.descriptorBuffer, descriptorStorage_h, descriptors_h));
    std::vector<ZL_Report> reports(launches.size(), ZL_returnSuccess());
    auto bind = [&](size_t d) {
        reports[d] = bindDecodeShards(
                merged, d, launches[d], descriptors_h, bound[d]);
    };
    executor.parallelFor(launches.size(), bind);
    size_t decompressedSize = 0;
    std::vector<DeviceToDeviceCopy> copies;
    for (size_t d = 0; d < launches.size(); ++d) {
        ZL_ERR_IF_ERR(reports[d]);
        ZL_ERR_IF(
                ZL_overflowAddST(
                        decompressedSize,
                        launches[d].decode->decompressedSize(),
                        &decompressedSize),
                integerOverflow);
        copies.insert(
                copies.end(),
                bound[d].terminalCopies.begin(),
                bound[d].terminalCopies.end());
    }

    const poly::span<const std::byte> allDescriptors_h{ descriptors_h.data(),
                                                        descriptors_h.size() };
    const auto launchMergedBatch = [&](const Stream& on, size_t b) {
        const MergedBatch& batch = merged.batches[b];
        return on.launchBatch(
                *batch.kernel,
                batch.choices,
                allDescriptors_h.subspan(
                        batch.descriptors.offset, batch.descriptors.size),
                batch.scratch.bytes == 0
                        ? nullptr
                        : scratch_d.data() + batch.scratchOffset,
                batch.scratch.bytes);
    };
    ZL_ERR_IF_ERR(launchWaves(stream, merged.waves, launchMergedBatch));
    ZL_ERR_IF_ERR(stream.copyDeviceToDevice(copies));
    return ZL_returnValue(decompressedSize);
}

} // namespace

Result<PlannedDecode> planDecodeExecution(
        const Device& device,
        poly::span<const PreparedGpuChunkView> chunks)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    try {
        return planExecution(device, chunks);
    } catch (const std::bad_alloc&) {
        ZL_ERR(allocation);
    }
}

ZL_Report launchDecode(
        const Stream& stream,
        const PlannedDecode& decode,
        poly::span<const void* const> chunks_d,
        poly::span<const poly::span<std::byte>> outputs,
        poly::span<std::byte> workspace_d)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    try {
        return launch(
                stream,
                decode,
                chunks_d,
                { .outputs = outputs, .workspace_d = workspace_d });
    } catch (const std::bad_alloc&) {
        ZL_ERR(allocation);
    }
}

Result<MergedBatches> mergeDecodeShards(
        poly::span<const PlannedDecode* const> decodes)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    try {
        return mergeShards(decodes);
    } catch (const std::bad_alloc&) {
        ZL_ERR(allocation);
    }
}

ZL_Report launchDecodes(
        const Stream& stream,
        const MergedBatches& merged,
        poly::span<const DecodeLaunch> launches,
        poly::span<std::byte> scratch_d,
        const Executor& executor)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    try {
        return launchMerged(stream, merged, launches, scratch_d, executor);
    } catch (const std::bad_alloc&) {
        ZL_ERR(allocation);
    }
}

} // namespace openzl::gpu
