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
    Result<std::vector<PlannedDecodeBatch>> batches =
            planDecodeBatches(device, schedule.value(), decode.info);
    ZL_ERR_IF_ERR(batches.report());
    decode.batches = std::move(batches).value();
    for (size_t begin = 0; begin < decode.batches.size();) {
        const size_t wave = decode.batches.at(begin).wave;
        size_t end        = begin + 1;
        while (end < decode.batches.size()
               && decode.batches.at(end).wave == wave) {
            ++end;
        }
        decode.waves.push_back({ .begin = begin, .count = end - begin });
        begin = end;
    }

    Result<ExecutionRequirements> requirements =
            buildDecodeStorageRequirements(decode.plan);
    ZL_ERR_IF_ERR(requirements.report());
    decode.requirements = std::move(requirements).value();

    Result<AllocationLayout> layout =
            buildMonotonicAllocationLayout(decode.requirements);
    ZL_ERR_IF_ERR(layout.report());
    decode.layout = std::move(layout).value();
    decode.outputSizes =
            outputSizesOf(decode.layout, decode.plan.numFinalOutputs());
    return decode;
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
        // The caller frees the buffers while this exception unwinds.
        (void)stream.join(branches);
        throw;
    }
    ZL_Report const joined = stream.join(branches);
    ZL_ERR_IF_ERR(result);
    ZL_ERR_IF_ERR(joined);
    return ZL_returnSuccess();
}

/**
 * Calls @p launchOne for each batch of @p waves, wave by wave. The batches
 * of one wave are independent, so each one gets its own branch of @p stream
 * when the wave has several.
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

/// Bytes from @p offset to the next multiple of @p alignment, a power of two.
size_t paddingTo(size_t offset, size_t alignment)
{
    return (-offset) & (alignment - 1);
}

/**
 * Merges the batches of @p decodes by wave and kernel, and records the merged
 * batch of each batch in @c MergedBatches::places.
 */
void mergeByWaveAndKernel(
        poly::span<const PlannedDecode* const> decodes,
        MergedBatches& merged)
{
    merged.places.resize(decodes.size());
    size_t numWaves = 0;
    for (size_t d = 0; d < decodes.size(); ++d) {
        merged.places[d].resize(decodes[d]->batches.size());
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
            for (size_t b = wave.begin; b < wave.begin + wave.count; ++b) {
                const DecodeKernel* const kernel = decode.batches.at(b).kernel;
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
                mergedBatch->parts.push_back({ .decode = d, .batch = b });
                merged.places[d][b].merged = static_cast<size_t>(
                        mergedBatch - merged.batches.begin());
            }
        }
        merged.waves.push_back(
                { .begin = first, .count = merged.batches.size() - first });
    }
}

/// Sets the choices of each merged batch from the measures of its parts.
ZL_Report chooseLaunches(
        poly::span<const PlannedDecode* const> decodes,
        MergedBatches& merged)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    std::vector<BatchMeasure> measures;
    for (MergedBatch& batch : merged.batches) {
        const DecodeKernel& kernel = *batch.kernel;
        measures.clear();
        for (const BatchRef part : batch.parts) {
            measures.push_back(
                    decodes[part.decode]->batches.at(part.batch).measure);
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

/**
 * Sets @p parts[d][b] to what batch b of decode d takes. Without
 * @c DecodeKernel::count, a part takes its measure's scratch. If a kernel has
 * @c count, every decode counts its parts in one round of @p executor, in its
 * own task.
 */
ZL_Report sizeParts(
        poly::span<const PlannedDecode* const> decodes,
        const MergedBatches& merged,
        const Executor& executor,
        std::vector<std::vector<PartScratch>>& parts)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const bool anyCount = std::any_of(
            merged.batches.begin(),
            merged.batches.end(),
            [](const MergedBatch& batch) {
                return batch.kernel->count != nullptr;
            });
    parts.resize(decodes.size());
    std::vector<ZL_Report> reports(decodes.size(), ZL_returnSuccess());
    auto size = [&](size_t d) {
        const PlannedDecode& decode = *decodes[d];
        parts[d].resize(decode.batches.size());
        std::vector<CodecRunInfo> runs;
        for (size_t b = 0; b < decode.batches.size() && !ZL_isError(reports[d]);
             ++b) {
            const MergedBatch& batch =
                    merged.batches.at(merged.places[d][b].merged);
            const DecodeKernel& kernel = *batch.kernel;
            if (kernel.count == nullptr) {
                parts[d][b] = decode.batches[b].measure.scratch;
                continue;
            }
            runs.clear();
            for (const PlannedCodecRunIndex run : decode.batches[b].codecRuns) {
                runs.push_back(decode.info.codecRuns.at(run));
            }
            reports[d] = kernel.count(batch.choices, runs, parts[d][b]);
        }
    };
    if (anyCount) {
        executor.parallelFor(decodes.size(), size);
    } else {
        for (size_t d = 0; d < decodes.size(); ++d) {
            size(d);
        }
    }
    for (const ZL_Report report : reports) {
        ZL_ERR_IF_ERR(report);
    }
    return ZL_returnSuccess();
}

/**
 * Places the descriptors of every part of each merged batch back to back in
 * the host descriptors, and sizes the scratch of each merged batch: its
 * descriptors, then the other scratch of every part, as @c BatchChoices lays
 * it out.
 */
ZL_Report placeParts(
        const std::vector<std::vector<PartScratch>>& parts,
        MergedBatches& merged)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t nextDescriptor = 0;
    for (MergedBatch& batch : merged.batches) {
        const BatchChoices& choices = batch.choices;
        size_t begin                = 0;
        ZL_ERR_IF(
                ZL_overflowAddST(
                        nextDescriptor,
                        paddingTo(nextDescriptor, choices.alignment),
                        &begin),
                allocation,
                "The descriptors of the merged batches do not fit in size_t");
        size_t end        = begin;
        size_t extraBytes = 0;
        for (const BatchRef part : batch.parts) {
            const PartScratch& scratch = parts[part.decode][part.batch];
            size_t bytes               = 0;
            ZL_ERR_IF(
                    ZL_overflowMulST(
                            scratch.numDescriptors,
                            choices.descriptorSize,
                            &bytes)
                            || ZL_overflowAddST(
                                    extraBytes,
                                    scratch.extraBytes,
                                    &extraBytes),
                    allocation,
                    "The scratch of a merged batch does not fit in size_t");
            merged.places[part.decode][part.batch].descriptors = {
                .offset = end, .size = bytes
            };
            ZL_ERR_IF(
                    ZL_overflowAddST(end, bytes, &end),
                    allocation,
                    "The descriptors of the merged batches do not fit in "
                    "size_t");
        }
        batch.descriptors = { .offset = begin, .size = end - begin };
        batch.scratch     = { .bytes     = end - begin,
                              .alignment = choices.alignment };
        if (extraBytes != 0) {
            const size_t extraOffset = extraScratchOffset(choices, end - begin);
            ZL_ERR_IF(
                    extraOffset < end - begin
                            || ZL_overflowAddST(
                                    extraOffset,
                                    extraBytes,
                                    &batch.scratch.bytes),
                    allocation,
                    "The scratch of a merged batch does not fit in size_t");
        }
        merged.descriptors.alignment =
                std::max(merged.descriptors.alignment, choices.alignment);
        nextDescriptor = end;
    }
    merged.descriptors.bytes = nextDescriptor;
    return ZL_returnSuccess();
}

/// Places the scratch of every merged batch back to back.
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
                "The scratch of the merged batches does not fit in size_t");
        merged.scratch.alignment =
                std::max(merged.scratch.alignment, batch.scratch.alignment);
    }
    merged.scratch.bytes = end;
    return ZL_returnSuccess();
}

Result<MergedBatches> mergeBatches(
        poly::span<const PlannedDecode* const> decodes,
        const Executor& executor)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    MergedBatches merged;
    mergeByWaveAndKernel(decodes, merged);
    ZL_ERR_IF_ERR(chooseLaunches(decodes, merged));
    std::vector<std::vector<PartScratch>> parts;
    ZL_ERR_IF_ERR(sizeParts(decodes, merged, executor, parts));
    ZL_ERR_IF_ERR(placeParts(parts, merged));
    ZL_ERR_IF_ERR(placeScratch(merged));
    return merged;
}

/**
 * Host memory of @p size.bytes bytes at @p size.alignment, in @p storage. The
 * decodes write every byte that a launch reads, so the memory starts without
 * values.
 */
poly::span<std::byte> alignedHostBytes(
        const ScratchSize& size,
        std::unique_ptr<std::byte[]>& storage)
{
    size_t space = size.bytes + size.alignment;
    storage.reset(new std::byte[space]);
    void* start = storage.get();
    return { static_cast<std::byte*>(
                     std::align(size.alignment, size.bytes, start, space)),
             size.bytes };
}

/**
 * Binding, part 2, for decode @p d: binds the decode of @p launch to its
 * buffers, then writes the descriptors of each of its parts to their places in
 * @p descriptors_h. It writes only its own places, so the decodes can bind at
 * the same time.
 *
 * @param bound Receives the bound decode.
 */
ZL_Report bindDecodeParts(
        const MergedBatches& merged,
        size_t d,
        const DecodeLaunch& launch,
        poly::span<std::byte> descriptors_h,
        BoundDecode& bound)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const PlannedDecode& decode = *launch.decode;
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
            { .outputs = launch.outputs, .workspace_d = launch.workspace_d });
    ZL_ERR_IF_ERR(resources.report());
    Result<BoundDecode> boundResult = bindDecode(
            decode.plan,
            decode.info,
            decode.requirements,
            resources.value().addresses(),
            launch.chunks_d,
            decode.batches);
    ZL_ERR_IF_ERR(boundResult.report());
    bound = std::move(boundResult).value();

    const std::vector<PartPlace>& places = merged.places.at(d);
    for (size_t b = 0; b < bound.batchRuns.size(); ++b) {
        const PartPlace& place = places.at(b);
        if (place.descriptors.size == 0) {
            continue;
        }
        const MergedBatch& batch = merged.batches.at(place.merged);
        ZL_ERR_IF_ERR(batch.kernel->describe(
                batch.choices,
                bound.batchRuns[b],
                descriptors_h.subspan(
                        place.descriptors.offset, place.descriptors.size)));
    }
    return ZL_returnSuccess();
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
                    || (reinterpret_cast<uintptr_t>(scratch_d.data())
                        & (merged.scratch.alignment - 1))
                            != 0,
            parameter_invalid,
            "The scratch buffer does not hold the scratch of the batches");
    ZL_ERR_IF_NE(
            launches.size(),
            merged.places.size(),
            parameter_invalid,
            "launchDecodes needs one launch for each merged decode");
    // The terminal copies of each decode stay in its bound decode until the
    // last wave is launched.
    std::vector<BoundDecode> bound(launches.size());
    std::unique_ptr<std::byte[]> descriptorStorage_h;
    const poly::span<std::byte> descriptors_h =
            alignedHostBytes(merged.descriptors, descriptorStorage_h);
    std::vector<ZL_Report> reports(launches.size(), ZL_returnSuccess());
    auto bind = [&](size_t d) {
        reports[d] = bindDecodeParts(
                merged, d, launches[d], descriptors_h, bound[d]);
    };
    executor.parallelFor(launches.size(), bind);
    size_t decompressedSize = 0;
    for (size_t d = 0; d < launches.size(); ++d) {
        ZL_ERR_IF_ERR(reports[d]);
        decompressedSize += launches[d].decode->decompressedSize();
    }

    const poly::span<const std::byte> allDescriptors_h{ descriptors_h.data(),
                                                        descriptors_h.size() };
    const auto launchMergedBatch = [&](const Stream& on, size_t m) {
        const MergedBatch& batch = merged.batches[m];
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
    std::vector<DeviceToDeviceCopy> copies;
    for (const BoundDecode& decode : bound) {
        copies.insert(
                copies.end(),
                decode.terminalCopies.begin(),
                decode.terminalCopies.end());
    }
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

Result<MergedBatches> mergeDecodeBatches(
        poly::span<const PlannedDecode* const> decodes,
        const Executor& executor)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    try {
        return mergeBatches(decodes, executor);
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
