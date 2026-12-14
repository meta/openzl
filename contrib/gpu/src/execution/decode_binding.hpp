// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <vector>

#include "contrib/gpu/src/allocation/arena_addresses.hpp"
#include "contrib/gpu/src/allocation/storage_requirements.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/result.hpp"
#include "contrib/gpu/src/device/device.hpp"
#include "contrib/gpu/src/planning/decode_plan.hpp"
#include "contrib/gpu/src/planning/decode_planner.hpp"
#include "contrib/gpu/src/scheduling/work_schedule.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

/**
 * The info of every codec run of a planned decode, without addresses.
 *
 * The spans in @c codecRuns point into @c inputs, @c outputs, and the chunks'
 * staged host data. A move keeps them valid. A copy would point
 * into the original, so copying is deleted.
 */
struct DecodeInfo {
    DecodeInfo()                             = default;
    DecodeInfo(DecodeInfo&&)                 = default;
    DecodeInfo& operator=(DecodeInfo&&)      = default;
    DecodeInfo(const DecodeInfo&)            = delete;
    DecodeInfo& operator=(const DecodeInfo&) = delete;
    ~DecodeInfo()                            = default;

    /// One entry per planned codec run, indexed by @c PlannedCodecRunIndex.
    std::vector<CodecRunInfo> codecRuns;
    /// Storage for the input spans of @c codecRuns.
    std::vector<InputStreamInfo> inputs;
    /// Storage for the output spans of @c codecRuns.
    std::vector<OutputStreamInfo> outputs;
};

/**
 * Describes every codec run of @p plan for its kernel.
 *
 * @param chunks The chunks that @c planDecode received. Their decode contexts
 * must be valid during the call, and their staged transform headers must
 * outlive the result.
 * @returns The info; @c temporaryLibraryLimitation if the plan has a string
 * stream; or @c allocation if an allocation fails.
 */
Result<DecodeInfo> buildDecodeInfo(
        const DecodePlan& plan,
        poly::span<const PreparedGpuChunkView> chunks);

/**
 * One planned decode's codec runs that share a kernel in a single wave, along
 * with their scratch requirements.
 */
struct PlannedShard {
    /// Wave index in @c WorkSchedule::waves.
    size_t wave = 0;
    /// Kernel from the device table; lives as long as the device.
    const DecodeKernel* kernel = nullptr;
    /// Codec runs in this shard, in wave order.
    std::vector<PlannedCodecRunIndex> codecRuns;
    /// Summary produced by @c DecodeKernel::measure.
    ShardMeasure measure;
    /// Launch parameters returned by @c DecodeKernel::choose for this shard.
    BatchChoices choices;
    /// Device scratch size and alignment for this shard, laid out per
    /// @c choices.
    ScratchSize scratch;
};

/**
 * Selects a kernel for every scheduled codec run, groups runs into shards by
 * (wave, kernel), measures each shard, chooses its launch parameters, and
 * sizes its scratch.
 *
 * Allocates no device memory, so unsupported runs fail before allocation.
 *
 * @param info Codec run metadata from @c buildDecodeInfo for the same plan as
 * @p schedule.
 * @returns Shards in wave order, @c temporaryLibraryLimitation if no kernel
 * accepts a run, a kernel @c measure or @c choose error, @c logicError if
 * @c choose returns a zero descriptor size or non-power-of-two alignment, or
 * @c allocation on host OOM or scratch size overflow.
 */
Result<std::vector<PlannedShard>> planDecodeShards(
        const Device& device,
        const WorkSchedule& schedule,
        const DecodeInfo& info);

/**
 * Appends one @c StorageContent::BatchScratch requirement in the workspace
 * arena for each shard that needs scratch, and records its requirement index
 * in @c ExecutionRequirements::batchScratch.
 *
 * Runs within a shard execute concurrently and have no ordering in the
 * dependency graph, so their scratch spans the entire decode lifetime.
 *
 * @throws std::bad_alloc on host allocation failure.
 */
void addScratchRequirements(
        poly::span<const PlannedShard> shards,
        ExecutionRequirements& requirements);

/** One shard with resolved device addresses: kernel, bound runs, and scratch.
 */
struct BoundShard {
    /// Kernel from the device table; lives as long as the device.
    const DecodeKernel* kernel = nullptr;
    /// Bound codec runs for this shard, in shard order.
    poly::span<const BoundCodecRun> runs;
    /// Device scratch buffer, or nullptr if the shard needs no scratch.
    std::byte* scratch_d = nullptr;
    /// Size of @c scratch_d in bytes.
    size_t scratchBytes = 0;
};

/**
 * Device addresses resolved for every shard of a planned decode.
 *
 * Spans in @c shards point into @c codecRuns; each run points into @c inputs,
 * @c outputs, and the @c DecodeInfo passed to @c bindDecode (which must
 * outlive this object). Non-copyable because copies would dangle into the
 * original vectors.
 */
struct BoundDecode {
    BoundDecode()                              = default;
    BoundDecode(BoundDecode&&)                 = default;
    BoundDecode& operator=(BoundDecode&&)      = default;
    BoundDecode(const BoundDecode&)            = delete;
    BoundDecode& operator=(const BoundDecode&) = delete;
    ~BoundDecode()                             = default;

    /// Bound shards in shard order.
    std::vector<BoundShard> shards;
    /// Backing storage for the run spans in @c shards. Runs not in any shard
    /// (such as aliasing runs) have no entry.
    std::vector<BoundCodecRun> codecRuns;
    /**
     * Device-to-device copies that move final @c Stored or @c StreamRef
     * outputs into caller buffers, in chunk then output order.
     */
    std::vector<DeviceToDeviceCopy> terminalCopies;
    /// Storage for the input spans of @c codecRuns.
    std::vector<BoundInputStream> inputs;
    /// Storage for the output spans of @c codecRuns.
    std::vector<BoundOutputStream> outputs;
};

/**
 * Resolves device addresses for every stream in @p plan and every run and
 * scratch buffer in @p shards.
 *
 * - @c Stored streams use their chunk address plus stored offset.
 * - @c Destination, @c StreamArena, and shard scratch use their arena base
 *   address plus layout offset.
 * - @c StreamRef streams use their backing stream's address plus alias offset.
 *
 * @param plan Decode graph from @c planDecode.
 * @param info Metadata from @c buildDecodeInfo; must outlive the result.
 * @param requirements Storage requirements for @p plan plus
 * @c addScratchRequirements for @p shards.
 * @param arenas Layout of @p requirements paired with base addresses.
 * @param chunks_d Device address of each chunk in plan order. Chunks may live
 * at different addresses than during planning as long as their bytes match.
 * @param shards Shards from @c planDecodeShards.
 * Trusts its inputs (validated earlier during planning and layout).
 * @returns The bound decode, or @c allocation on host OOM.
 */
Result<BoundDecode> bindDecode(
        const DecodePlan& plan,
        const DecodeInfo& info,
        const ExecutionRequirements& requirements,
        const ArenaAddresses& arenas,
        poly::span<const void* const> chunks_d,
        poly::span<const PlannedShard> shards);

} // namespace openzl::gpu
