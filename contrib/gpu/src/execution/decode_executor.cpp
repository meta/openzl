// Copyright (c) Meta Platforms, Inc. and affiliates.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#include "contrib/gpu/src/execution/decode_executor.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <optional>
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

/**
 * Appends a check of @p size bytes of chunk @p chunk, or of its final output
 * @p output, with the checksum at @p expectedOffset of the chunk, to
 * @p decode, and returns its run index. A mismatch reports at @p reportRank.
 */
PlannedCodecRunIndex addCheck(
        poly::span<const PreparedGpuChunkView> chunks,
        size_t chunk,
        std::optional<PlannedStreamIndex> output,
        size_t size,
        size_t expectedOffset,
        uint64_t reportRank,
        PlannedDecode& decode)
{
    ZL_ASSERT_LT(chunk, chunks.size());
    const size_t firstInput = decode.checkInputs.size();
    decode.checkInputs.push_back({ .availableStorage = { .dataBytes = size } });
    decode.checkInputs.push_back({ .availableStorage = { .dataBytes = 4 } });
    CodecRunInfo run;
    run.inputs =
            poly::span<const InputStreamInfo>{ decode.checkInputs }.subspan(
                    firstInput, 2);
    // A call has at most UINT32_MAX frames.
    run.frameIndex = static_cast<uint32_t>(chunks[chunk].frameIndex);
    run.reportRank = reportRank;
    decode.checkRuns.push_back(run);
    decode.checks.push_back(
            { .chunk          = chunk,
              .output         = output,
              .expectedOffset = expectedOffset });
    return decode.plan.codecRuns.size() + decode.checks.size() - 1;
}

/**
 * The number of waves of @p decode after which the bytes of each stream of
 * its plan are ready: 0 for bytes that the frame stores. A view is ready with
 * the stream that it views. A run that no kernel executes, such as a run that
 * only makes views, is done when its inputs are ready.
 */
std::vector<size_t> readyAfterOf(const PlannedDecode& decode)
{
    const DecodePlan& plan  = decode.plan;
    constexpr size_t kNoRun = ~size_t{ 0 };
    std::vector<size_t> waveOfRun(plan.codecRuns.size(), kNoRun);
    for (const PlannedShard& shard : decode.shards) {
        for (const PlannedCodecRunIndex r : shard.codecRuns) {
            waveOfRun.at(r) = shard.wave;
        }
    }
    std::vector<size_t> writer(plan.streams.size(), kNoRun);
    for (size_t r = 0; r < plan.codecRuns.size(); ++r) {
        for (const PlannedStreamIndex s : plan.outputsOf(plan.codecRuns[r])) {
            writer.at(s) = r;
        }
    }
    // A run's inputs and a view's backing stream have lower indexes than its
    // outputs, so one pass in stream order sees each stream after the
    // streams that it depends on.
    std::vector<size_t> ready(plan.streams.size(), 0);
    for (PlannedStreamIndex s = 0; s < plan.streams.size(); ++s) {
        const PlannedStream& stream = plan.streams[s];
        if (stream.storageClass == StorageClass::StreamRef) {
            ZL_ASSERT(stream.aliasStream.has_value());
            ZL_ASSERT_LT(*stream.aliasStream, s);
            ready[s] = ready[*stream.aliasStream];
            continue;
        }
        const size_t r = writer[s];
        if (stream.storageClass == StorageClass::Stored || r == kNoRun) {
            continue;
        }
        if (waveOfRun[r] != kNoRun) {
            ready[s] = waveOfRun[r] + 1;
            continue;
        }
        for (const PlannedStreamIndex in :
             plan.inputsOf(plan.codecRuns.at(r))) {
            ZL_ASSERT_LT(in, s);
            ready[s] = std::max(ready[s], ready[in]);
        }
    }
    return ready;
}

/**
 * Adds one check for each checksum of @p checksums to @p decode, in shards of
 * the device's utility kernels, as @c planDecodeExecution describes. Core
 * checks a chunk's compressed checksum before it runs the chunk's decoders,
 * and its content checksum after them, so each check reports at that stage of
 * its chunk (see @c reportRankOf). A frame then keeps the report that core
 * makes first, whatever the codec kernels find and whatever their timing.
 * Wave 0 still launches its compressed checks before its other batches
 * (@c PlannedShard::launchFirst), which no report needs.
 */
ZL_Report addCheckShards(
        const DeviceKernelTable& kernels,
        poly::span<const PreparedGpuChunkView> chunks,
        poly::span<const ChunkChecksums> checksums,
        PlannedDecode& decode,
        size_t* failedChunk)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const DecodePlan& plan = decode.plan;
    ZL_ERR_IF_NE(
            checksums.size(),
            plan.chunks.size(),
            logicError,
            "A decode needs the checksums of each planned chunk");
    ZL_ERR_IF_NE(chunks.size(), plan.chunks.size(), logicError);
    size_t numChecks = 0;
    bool hasContent  = false;
    for (const ChunkChecksums& chunk : checksums) {
        numChecks += size_t{ chunk.compressed } + size_t{ chunk.content };
        hasContent = hasContent || chunk.content;
    }
    if (numChecks == 0) {
        return ZL_returnSuccess();
    }
    // The spans of checkRuns point into checkInputs, which must not grow
    // after this reservation.
    decode.checks.reserve(numChecks);
    decode.checkRuns.reserve(numChecks);
    decode.checkInputs.reserve(2 * numChecks);
    /// A check and the shard that runs it.
    struct Placed {
        size_t wave;
        UtilityKernel kind;
        PlannedCodecRunIndex run;
    };
    std::vector<Placed> placed;
    placed.reserve(numChecks);
    const std::vector<size_t> readyAfter =
            hasContent ? readyAfterOf(decode) : std::vector<size_t>{};
    const std::vector<size_t> positions = chunkPositionsInFrames(chunks);
    for (size_t c = 0; c < checksums.size(); ++c) {
        const ChunkChecksums& chunk = checksums[c];
        const bool tooShort         = (chunk.compressed && chunk.chunkSize < 4)
                || (chunk.content
                    && (chunk.afterContent > chunk.chunkSize
                        || chunk.chunkSize - chunk.afterContent < 4));
        if (tooShort && failedChunk != nullptr) {
            *failedChunk = c;
        }
        ZL_ERR_IF(
                tooShort,
                srcSize_tooSmall,
                "A chunk is shorter than its checksums");
        if (chunk.compressed) {
            placed.push_back(
                    { .wave = 0,
                      .kind = UtilityKernel::compressedChecksum,
                      .run  = addCheck(
                              chunks,
                              c,
                              std::nullopt,
                              chunk.chunkSize - 4,
                              chunk.chunkSize - 4,
                              reportRankOf(
                                      positions.at(c),
                                      kCompressedChecksumStage),
                              decode) });
        }
        if (chunk.content) {
            // Core hashes every output of a chunk. A check here hashes one
            // stream, so it covers only a chunk with one output.
            if (plan.chunks.at(c).numOutputs != 1 && failedChunk != nullptr) {
                *failedChunk = c;
            }
            ZL_ERR_IF_NE(
                    plan.chunks.at(c).numOutputs,
                    1,
                    temporaryLibraryLimitation,
                    "A content check covers only a chunk with one output");
            const PlannedStreamIndex s = plan.finalOutputOf(c, 0);
            if (plan.streams.at(s).shape.type == ZL_Type_string
                && failedChunk != nullptr) {
                *failedChunk = c;
            }
            ZL_ERR_IF_EQ(
                    plan.streams.at(s).shape.type,
                    ZL_Type_string,
                    temporaryLibraryLimitation,
                    "A content check hashes one buffer, not a string stream's "
                    "lengths");
            placed.push_back(
                    { .wave = std::max<size_t>(1, readyAfter.at(s)),
                      .kind = UtilityKernel::contentChecksum,
                      .run  = addCheck(
                              chunks,
                              c,
                              s,
                              plan.streams.at(s).storageSize.dataBytes,
                              chunk.chunkSize - chunk.afterContent - 4,
                              reportRankOf(
                                      positions.at(c), kContentChecksumStage),
                              decode) });
        }
    }
    const auto byShard = [](const Placed& a, const Placed& b) {
        return std::pair{ a.wave, a.kind } < std::pair{ b.wave, b.kind };
    };
    std::stable_sort(placed.begin(), placed.end(), byShard);
    std::vector<PlannedShard> checkShards;
    std::vector<CodecRunInfo> shardInfo;
    for (size_t begin = 0; begin < placed.size();) {
        const Placed& first = placed.at(begin);
        size_t end          = begin + 1;
        while (end < placed.size() && !byShard(first, placed.at(end))) {
            ++end;
        }
        const DecodeKernel* const kernel = kernels.utilityKernel(first.kind);
        ZL_ERR_IF_NULL(
                kernel,
                temporaryLibraryLimitation,
                "The device has no kernel for a checksum");
        PlannedShard shard{
            .wave        = first.wave,
            .kernel      = kernel,
            .launchFirst = first.kind == UtilityKernel::compressedChecksum,
        };
        shard.codecRuns.reserve(end - begin);
        shardInfo.clear();
        shardInfo.reserve(end - begin);
        for (size_t i = begin; i < end; ++i) {
            const PlannedCodecRunIndex run = placed.at(i).run;
            shard.codecRuns.push_back(run);
            shardInfo.push_back(
                    decode.checkRuns.at(run - plan.codecRuns.size()));
        }
        ZL_ERR_IF_ERR(kernel->measure(shardInfo, shard.measure));
        checkShards.push_back(std::move(shard));
        begin = end;
    }
    // Each wave's checks go before its codec shards.
    std::vector<PlannedShard> shards;
    shards.reserve(decode.shards.size() + checkShards.size());
    size_t next = 0;
    for (PlannedShard& checkShard : checkShards) {
        while (next < decode.shards.size()
               && decode.shards[next].wave < checkShard.wave) {
            shards.push_back(std::move(decode.shards[next++]));
        }
        shards.push_back(std::move(checkShard));
    }
    while (next < decode.shards.size()) {
        shards.push_back(std::move(decode.shards[next++]));
    }
    decode.shards = std::move(shards);
    return ZL_returnSuccess();
}

Result<PlannedDecode> scheduleExecution(
        const DeviceKernelTable& kernels,
        DecodePlan plan,
        DecodeInfo info,
        poly::span<const PreparedGpuChunkView> chunks,
        poly::span<const ChunkChecksums> checksums,
        size_t* failedChunk)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (failedChunk != nullptr) {
        *failedChunk = chunks.size();
    }
    PlannedDecode decode;
    decode.plan = std::move(plan);
    decode.info = std::move(info);

    Result<WorkSchedule> schedule = buildDecodeWorkSchedule(decode.plan);
    ZL_ERR_IF_ERR(schedule.report());

    Result<std::vector<PlannedShard>> shards =
            planDecodeShards(kernels, schedule.value(), decode.info);
    ZL_ERR_IF_ERR(shards.report());
    decode.shards = std::move(shards).value();
    if (!checksums.empty()) {
        ZL_ERR_IF_ERR(addCheckShards(
                kernels, chunks, checksums, decode, failedChunk));
    }
    for (size_t begin = 0; begin < decode.shards.size();) {
        const size_t wave = decode.shards.at(begin).wave;
        size_t end        = begin + 1;
        while (end < decode.shards.size()
               && decode.shards.at(end).wave == wave) {
            ++end;
        }
        while (decode.waves.size() < wave) {
            decode.waves.push_back({ .begin = begin, .count = 0 });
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

Result<PlannedDecode> planExecution(
        const DeviceKernelTable& kernels,
        poly::span<const PreparedGpuChunkView> chunks,
        poly::span<const ChunkChecksums> checksums,
        size_t* failedChunk)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (failedChunk != nullptr) {
        *failedChunk = chunks.size();
    }
    Result<DecodePlan> plan = planDecode(chunks, failedChunk);
    ZL_ERR_IF_ERR(plan.report());
    Result<DecodeInfo> info = buildDecodeInfo(plan.value(), chunks);
    ZL_ERR_IF_ERR(info.report());
    return scheduleExecution(
            kernels,
            std::move(plan).value(),
            std::move(info).value(),
            chunks,
            checksums,
            failedChunk);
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
 * as @c launchDecodes describes.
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
 * Adds the shards of wave @p w of @p decodes whose @c PlannedShard::launchFirst
 * is @p launchFirst to the batches of the wave, which start at index @p first,
 * and records each shard's batch index in @c MergedBatches::shardPlacements.
 */
void mergeShardsOfWave(
        poly::span<const PlannedDecode* const> decodes,
        size_t w,
        bool launchFirst,
        size_t first,
        MergedBatches& merged)
{
    for (size_t d = 0; d < decodes.size(); ++d) {
        const PlannedDecode& decode = *decodes[d];
        if (w >= decode.waves.size()) {
            continue;
        }
        const IndexRange wave = decode.waves[w];
        for (size_t s = wave.begin; s < wave.begin + wave.count; ++s) {
            const PlannedShard& shard = decode.shards.at(s);
            if (shard.launchFirst != launchFirst) {
                continue;
            }
            auto mergedBatch = std::find_if(
                    merged.batches.begin() + first,
                    merged.batches.end(),
                    [&](const MergedBatch& m) {
                        return m.kernel == shard.kernel;
                    });
            if (mergedBatch == merged.batches.end()) {
                merged.batches.push_back({ .kernel = shard.kernel });
                mergedBatch = merged.batches.end() - 1;
            }
            mergedBatch->shards.push_back(
                    { .decodeIndex = d, .shardIndex = s });
            merged.shardPlacements.at(d).at(s).batchIndex =
                    static_cast<size_t>(mergedBatch - merged.batches.begin());
        }
    }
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
        mergeShardsOfWave(decodes, w, true, first, merged);
        mergeShardsOfWave(decodes, w, false, first, merged);
        if (merged.batches.size() > first) {
            merged.waves.push_back(
                    { .begin = first, .count = merged.batches.size() - first });
        }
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
                decode.shards,
                decode.checks,
                decode.checkRuns);
        ZL_ERR_IF_ERR(boundResult.report());
        bound = std::move(boundResult).value();

        for (size_t s = 0; s < bound.shardRuns.size(); ++s) {
            const ShardPlacement& placement = placements.at(s);
            if (placement.descriptors.size == 0) {
                continue;
            }
            const MergedBatch& batch = merged.batches.at(placement.batchIndex);
            ZL_ERR_IF_ERR(batch.kernel->describe(
                    batch.choices,
                    bound.shardRuns[s],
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
        FailureOutputs failure,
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
    // A decode without batches launches no kernel, so it needs no report
    // state.
    ZL_ERR_IF(
            merged.batches.empty() ? !hasValidStatusOutputs(failure)
                                   : !hasValidFailureOutputs(failure),
            parameter_invalid,
            "Invalid failure outputs for a decode launch");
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
                batch.scratch.bytes,
                failure);
    };
    ZL_ERR_IF_ERR(launchWaves(stream, merged.waves, launchMergedBatch));
    ZL_ERR_IF_ERR(stream.copyDeviceToDevice(copies));
    return ZL_returnValue(decompressedSize);
}

} // namespace

Result<PlannedDecode> planDecodeExecution(
        const DeviceKernelTable& kernels,
        poly::span<const PreparedGpuChunkView> chunks,
        poly::span<const ChunkChecksums> checksums,
        size_t* failedChunk)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    try {
        return planExecution(kernels, chunks, checksums, failedChunk);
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
        FailureOutputs failure,
        const Executor& executor)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    try {
        return launchMerged(
                stream, merged, launches, scratch_d, failure, executor);
    } catch (const std::bad_alloc&) {
        ZL_ERR(allocation);
    }
}

} // namespace openzl::gpu
