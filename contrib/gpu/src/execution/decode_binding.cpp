// Copyright (c) Meta Platforms, Inc. and affiliates.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#include "contrib/gpu/src/execution/decode_binding.hpp"

#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>
#include <utility>
#include <vector>

#include "contrib/gpu/src/device/decode_dispatch.hpp"
#include "openzl/common/errors_internal.h"
#include "openzl/decompress/dctx2.h"
#include "openzl/zl_data.h"

namespace openzl::gpu {
namespace {

/// The planning bytes of @p stream, if it is stored and a planner reads them.
StreamPlanningBytes planningBytesOf(
        const DecodePlan& plan,
        poly::span<const PreparedGpuChunkView> chunks,
        PlannedStreamIndex stream)
{
    if (plan.streams.at(stream).storageClass != StorageClass::Stored) {
        return {};
    }
    const size_t chunkIndex = plan.chunkOf(stream);
    ZL_ASSERT_LT(chunkIndex, chunks.size());
    const poly::span<const StreamPlanningBytes> planningBytes =
            chunks[chunkIndex].streamPlanningBytes_h;
    const size_t slot = plan.slotOf(chunkIndex, stream);
    return slot < planningBytes.size() ? planningBytes[slot]
                                       : StreamPlanningBytes{};
}

/**
 * Builds the @c DecodeInfo of a plan: one @c CodecRunInfo for each planned
 * codec run, with the shape and storage size of each of its streams, its codec
 * header, its frame's format version and index in the original call, and its
 * rank in core's decode order.
 *
 * It reads no device memory and needs no addresses. So planning can choose a
 * kernel for every run before anything is allocated (binding, part 1). It also
 * rejects string streams, so such a decode fails before any allocation.
 */
Result<DecodeInfo> buildInfo(
        const DecodePlan& plan,
        poly::span<const PreparedGpuChunkView> chunks)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    for (const PlannedStream& stream : plan.streams) {
        if (stream.shape.type == ZL_Type_string) {
            ZL_ERR(temporaryLibraryLimitation,
                   "GPU decoding does not support string streams yet");
        }
    }
    DecodeInfo info;
    size_t numInputs  = 0;
    size_t numOutputs = 0;
    for (const PlannedCodecRun& run : plan.codecRuns) {
        numInputs += run.inputs.count;
        numOutputs += run.outputs.count;
    }
    // The spans below point into these arrays, so they must not grow
    // after this reservation.
    info.inputs.reserve(numInputs);
    info.outputs.reserve(numOutputs);
    info.codecRuns.reserve(plan.codecRuns.size());

    // Each chunk's DCtx holds its frame header. A kernel can need the
    // format version to read a codec header, as zstd does.
    std::vector<uint32_t> formatVersions;
    formatVersions.reserve(chunks.size());
    const std::vector<size_t> positions = chunkPositionsInFrames(chunks);
    for (const PreparedGpuChunkView& chunk : chunks) {
        const DFH_Struct* const header = DCtx_getFrameHeader(chunk.dctx);
        if (header == nullptr) {
            ZL_ERR(logicError, "Prepared chunk has no frame header");
        }
        ZL_ERR_IF_GT(chunk.frameIndex, UINT32_MAX, parameter_invalid);
        formatVersions.push_back(header->formatVersion);
    }

    for (const PlannedCodecRun& run : plan.codecRuns) {
        const size_t firstInput = info.inputs.size();
        for (const PlannedStreamIndex s : plan.inputsOf(run)) {
            const PlannedStream& stream = plan.streams.at(s);
            const StreamPlanningBytes planningBytes =
                    planningBytesOf(plan, chunks, s);
            info.inputs.push_back(
                    {
                            .shape            = stream.shape,
                            .availableStorage = stream.storageSize,
                            .planningPrefix_h = planningBytes.prefix_h,
                            .planningSuffix_h = planningBytes.suffix_h,
                    });
        }
        const size_t firstOutput = info.outputs.size();
        for (const PlannedStreamIndex s : plan.outputsOf(run)) {
            const PlannedStream& stream = plan.streams.at(s);
            info.outputs.push_back(
                    {
                            .shape       = stream.shape,
                            .storageSize = stream.storageSize,
                    });
        }
        ZL_ASSERT_LT(run.chunkNode.chunkIndex, chunks.size());
        const PreparedGpuChunkView& chunk = chunks[run.chunkNode.chunkIndex];
        info.codecRuns.push_back(
                {
                        .transform = run.transform,
                        .frameFormatVersion =
                                formatVersions.at(run.chunkNode.chunkIndex),
                        .codecHeader_h = chunk.transformHeaders_h.subspan(
                                run.codecHeader.offset, run.codecHeader.size),
                        .inputs =
                                poly::span<const InputStreamInfo>{ info.inputs }
                                        .subspan(firstInput, run.inputs.count),
                        .outputs =
                                poly::span<const OutputStreamInfo>{
                                        info.outputs }
                                        .subspan(
                                                firstOutput, run.outputs.count),
                        .frameIndex = static_cast<uint32_t>(chunk.frameIndex),
                        .reportRank = reportRankOf(
                                positions.at(run.chunkNode.chunkIndex),
                                codecRunStage(run.chunkNode.nodeIndex)),
                });
    }
    return info;
}

/**
 * For each wave, describes its runs in plan order and turns the selected
 * shards into plan indexes.
 *
 * @c chooseDecodeShards returns positions in the list it received, so
 * @c waveRuns keeps the plan index of each position.
 */
Result<std::vector<PlannedShard>> planShards(
        const DeviceKernelTable& kernels,
        const WorkSchedule& schedule,
        const DecodeInfo& info)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    std::vector<PlannedShard> planned;
    std::vector<PlannedCodecRunIndex> waveRuns;
    std::vector<CodecRunInfo> waveInfo;
    std::vector<CodecRunInfo> shardInfo;
    for (size_t w = 0; w < schedule.waves.size(); ++w) {
        waveRuns.clear();
        waveInfo.clear();
        for (const PlannedCodecRunIndex index :
             schedule.waves.at(w).codecRunIndices) {
            waveRuns.push_back(index);
            waveInfo.push_back(info.codecRuns.at(index));
        }
        std::vector<DecodeShard> chosen;
        ZL_ERR_IF_ERR(chooseDecodeShards(kernels, waveInfo, chosen));
        for (const DecodeShard& shard : chosen) {
            // NULLSAFECLANG does not see the check in ZL_ERR_IF_NULL, because
            // that macro compares copies of its operands.
            if (shard.kernel == nullptr) {
                ZL_ERR(logicError, "The device chose a shard without a kernel");
            }
            const DecodeKernel& kernel = *shard.kernel;
            PlannedShard plannedShard{ .wave = w, .kernel = &kernel };
            shardInfo.clear();
            for (const size_t i : shard.runs) {
                plannedShard.codecRuns.push_back(waveRuns.at(i));
                shardInfo.push_back(waveInfo.at(i));
            }
            ZL_ERR_IF_ERR(kernel.measure(shardInfo, plannedShard.measure));
            planned.push_back(std::move(plannedShard));
        }
    }
    return planned;
}

/**
 * Binding, part 2, for one plan. First it finds the device address of every
 * stream. Then it builds one @c BoundCodecRun for each planned run, and the
 * copies of final outputs that no kernel writes.
 */
class Binder {
   public:
    Binder(const DecodePlan& plan,
           const DecodeInfo& info,
           const ExecutionRequirements& requirements,
           const ArenaAddresses& arenas,
           poly::span<const void* const> chunks_d,
           poly::span<const PlannedShard> shards,
           poly::span<const PlannedCheck> checks,
           poly::span<const CodecRunInfo> checkRuns)
            : plan_(plan),
              info_(info),
              requirements_(requirements),
              arenas_(arenas),
              chunks_d_(chunks_d),
              shards_(shards),
              checks_(checks),
              checkRuns_(checkRuns)
    {
    }

    BoundDecode bind()
    {
        resolveStreamData();
        bindShards();
        addTerminalCopies();
        return std::move(bound_);
    }

   private:
    /**
     * The address of the bytes that @p stream owns: a @c Stored stream's bytes
     * in its chunk, or else its data placement. A stream with zero data bytes
     * has no bytes, so its address is nullptr. A @c StreamRef stream owns no
     * bytes, so @c resolveStreamData never asks for its address.
     */
    std::byte* ownedData(PlannedStreamIndex stream) const
    {
        const PlannedStream& planned = plan_.streams.at(stream);
        if (planned.storageClass == StorageClass::Stored) {
            if (planned.storageSize.dataBytes == 0) {
                return nullptr;
            }
            const size_t chunkIndex = plan_.chunkOf(stream);
            ZL_ASSERT_LT(chunkIndex, chunks_d_.size());
            // Codecs never write frame bytes: the planner aliases an output
            // onto a stored stream only when no codec writes that output.
            return const_cast<std::byte*>(
                    static_cast<const std::byte*>(chunks_d_[chunkIndex])
                    + planned.storedOffset);
        }
        const std::optional<size_t> requirement =
                requirements_.streamRequirements.at(stream).data;
        return requirement.has_value() ? arenas_.addressOf(*requirement)
                                       : nullptr;
    }

    /**
     * Sets the device address of every stream. A @c StreamRef stream views
     * part of its backing stream, so its address is the backing stream's
     * address plus its offset.
     *
     * The planner points each alias at an input of the run that produces it,
     * and gives a run's inputs lower slots than its outputs. So the backing
     * stream has a lower index, and its address is already set.
     */
    void resolveStreamData()
    {
        streamData_d_.assign(plan_.streams.size(), nullptr);
        for (PlannedStreamIndex s = 0; s < plan_.streams.size(); ++s) {
            const PlannedStream& stream = plan_.streams.at(s);
            if (stream.storageClass != StorageClass::StreamRef) {
                streamData_d_.at(s) = ownedData(s);
                continue;
            }
            ZL_ASSERT(stream.aliasStream.has_value());
            ZL_ASSERT_LT(*stream.aliasStream, s);
            std::byte* const backing_d = streamData_d_.at(*stream.aliasStream);
            streamData_d_.at(s)        = backing_d == nullptr
                           ? nullptr
                           : backing_d + stream.aliasOffset;
        }
    }

    /**
     * Binds each shard's runs to their resolved stream device addresses,
     * preserving run order within each shard.
     */
    void bindShards()
    {
        size_t numRuns = 0;
        for (const PlannedShard& shard : shards_) {
            numRuns += shard.codecRuns.size();
        }
        // The spans below point into these arrays, so they must not grow
        // after this reservation. Each run is in at most one shard.
        bound_.inputs.reserve(info_.inputs.size() + 2 * checks_.size());
        bound_.outputs.reserve(info_.outputs.size());
        bound_.codecRuns.reserve(numRuns);
        bound_.shardRuns.reserve(shards_.size());
        for (const PlannedShard& shard : shards_) {
            const size_t firstRun = bound_.codecRuns.size();
            for (const PlannedCodecRunIndex r : shard.codecRuns) {
                bindCodecRun(r);
            }
            bound_.shardRuns.push_back(
                    poly::span<const BoundCodecRun>{ bound_.codecRuns }.subspan(
                            firstRun, shard.codecRuns.size()));
        }
    }

    /// Appends planned run @p r, with the addresses of its streams, to
    /// @c BoundDecode::codecRuns.
    void bindCodecRun(PlannedCodecRunIndex r)
    {
        if (r >= plan_.codecRuns.size()) {
            bindCheck(r - plan_.codecRuns.size());
            return;
        }
        const PlannedCodecRun& run = plan_.codecRuns.at(r);
        const size_t firstInput    = bound_.inputs.size();
        for (const PlannedStreamIndex s : plan_.inputsOf(run)) {
            bound_.inputs.push_back({ .data_d = streamData_d_.at(s) });
        }
        const size_t firstOutput = bound_.outputs.size();
        for (const PlannedStreamIndex s : plan_.outputsOf(run)) {
            bound_.outputs.push_back({ .data_d = streamData_d_.at(s) });
        }
        const poly::span<const BoundInputStream> inputs{ bound_.inputs };
        const poly::span<const BoundOutputStream> outputs{ bound_.outputs };
        bound_.codecRuns.push_back(
                {
                        .info   = info_.codecRuns.at(r),
                        .inputs = inputs.subspan(firstInput, run.inputs.count),
                        .outputs =
                                outputs.subspan(firstOutput, run.outputs.count),
                });
    }

    /**
     * Appends check @p k: input 0 is the bytes that it checks, and input 1
     * the checksum that its chunk stores.
     */
    void bindCheck(size_t k)
    {
        ZL_ASSERT_LT(k, checks_.size());
        ZL_ASSERT_EQ(checks_.size(), checkRuns_.size());
        const PlannedCheck& check = checks_[k];
        ZL_ASSERT_LT(check.chunk, chunks_d_.size());
        const auto* const chunk_d =
                static_cast<const std::byte*>(chunks_d_[check.chunk]);
        const size_t firstInput = bound_.inputs.size();
        // A final output that the frame stores, or that views another stream,
        // has its bytes here before its terminal copy.
        bound_.inputs.push_back(
                { .data_d = check.output.has_value()
                          ? streamData_d_.at(*check.output)
                          : chunk_d });
        bound_.inputs.push_back({ .data_d = chunk_d + check.expectedOffset });
        bound_.codecRuns.push_back(
                {
                        .info = checkRuns_[k],
                        .inputs =
                                poly::span<const BoundInputStream>{
                                        bound_.inputs }
                                        .subspan(firstInput, 2),
                        .outputs = {},
                });
    }

    /**
     * Adds a copy for each final output that the frame stores, or that views
     * another stream. No kernel writes such an output, so its bytes must move
     * to its place in the caller's buffer. A codec writes every other final
     * output into the caller's buffer directly.
     */
    void addTerminalCopies()
    {
        for (size_t c = 0; c < plan_.chunks.size(); ++c) {
            for (size_t o = 0; o < plan_.numFinalOutputsOf(c); ++o) {
                const PlannedStreamIndex s  = plan_.finalOutputOf(c, o);
                const PlannedStream& stream = plan_.streams.at(s);
                if (stream.storageClass != StorageClass::Stored
                    && stream.storageClass != StorageClass::StreamRef) {
                    continue;
                }
                const std::optional<size_t> destination =
                        requirements_.streamRequirements.at(s).data;
                if (!destination.has_value()) {
                    continue;
                }
                bound_.terminalCopies.push_back(
                        {
                                .dst_d = arenas_.addressOf(*destination),
                                .src_d = streamData_d_.at(s),
                                .size  = stream.storageSize.dataBytes,
                        });
            }
        }
    }

    const DecodePlan& plan_;
    const DecodeInfo& info_;
    const ExecutionRequirements& requirements_;
    const ArenaAddresses& arenas_;
    poly::span<const void* const> chunks_d_;
    poly::span<const PlannedShard> shards_;
    poly::span<const PlannedCheck> checks_;
    poly::span<const CodecRunInfo> checkRuns_;

    /// The device address of each stream, indexed by stream.
    std::vector<std::byte*> streamData_d_;
    BoundDecode bound_;
};

} // namespace

std::vector<size_t> chunkPositionsInFrames(
        poly::span<const PreparedGpuChunkView> chunks)
{
    std::vector<size_t> positions(chunks.size(), 0);
    for (size_t c = 1; c < chunks.size(); ++c) {
        if (chunks[c - 1].frameIndex == chunks[c].frameIndex) {
            positions[c] = positions[c - 1] + 1;
        }
    }
    return positions;
}

// The builders grow vectors, which can throw std::bad_alloc. Each entry point
// turns that into the allocation error, so no exception leaves binding.
Result<DecodeInfo> buildDecodeInfo(
        const DecodePlan& plan,
        poly::span<const PreparedGpuChunkView> chunks)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    try {
        return buildInfo(plan, chunks);
    } catch (const std::bad_alloc&) {
        ZL_ERR(allocation);
    }
}

Result<std::vector<PlannedShard>> planDecodeShards(
        const DeviceKernelTable& kernels,
        const WorkSchedule& schedule,
        const DecodeInfo& info)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    try {
        return planShards(kernels, schedule, info);
    } catch (const std::bad_alloc&) {
        ZL_ERR(allocation);
    }
}

Result<BoundDecode> bindDecode(
        const DecodePlan& plan,
        const DecodeInfo& info,
        const ExecutionRequirements& requirements,
        const ArenaAddresses& arenas,
        poly::span<const void* const> chunks_d,
        poly::span<const PlannedShard> shards,
        poly::span<const PlannedCheck> checks,
        poly::span<const CodecRunInfo> checkRuns)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    try {
        return Binder{ plan,     info,   requirements, arenas,
                       chunks_d, shards, checks,       checkRuns }
                .bind();
    } catch (const std::bad_alloc&) {
        ZL_ERR(allocation);
    }
}

} // namespace openzl::gpu
