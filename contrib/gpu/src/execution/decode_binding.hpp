// Copyright (c) Meta Platforms, Inc. and affiliates.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include "contrib/gpu/src/allocation/arena_addresses.hpp"
#include "contrib/gpu/src/allocation/storage_requirements.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/result.hpp"
#include "contrib/gpu/src/device/platform.hpp"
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
 * The position of each chunk of @p chunks in its frame. The chunks of a frame
 * are adjacent and in frame order, as @c planDecode takes them.
 */
std::vector<size_t> chunkPositionsInFrames(
        poly::span<const PreparedGpuChunkView> chunks);

/**
 * Describes every codec run of @p plan for its kernel.
 *
 * @param chunks The chunks that @c planDecode received. Their decode contexts
 * must be valid during the call, and their staged transform headers and stream
 * planning bytes must outlive the result.
 * @returns The info; @c temporaryLibraryLimitation if the plan has a string
 * stream; or @c allocation if an allocation fails.
 */
Result<DecodeInfo> buildDecodeInfo(
        const DecodePlan& plan,
        poly::span<const PreparedGpuChunkView> chunks);

/**
 * One planned decode's codec runs that share a kernel in a single wave.
 */
struct PlannedShard {
    /// Wave index in @c WorkSchedule::waves.
    size_t wave = 0;
    /// Kernel from the table used to plan the decode; that table must outlive
    /// this shard.
    const DecodeKernel* kernel = nullptr;
    /// Codec runs in this shard, in wave order.
    std::vector<PlannedCodecRunIndex> codecRuns;
    /// Summary produced by @c DecodeKernel::measure.
    ShardMeasure measure;
    /// Whether the batch of this shard launches before the batches of the
    /// other shards of its wave, whatever decode contributes them. All shards
    /// of one kernel in one wave agree.
    bool launchFirst = false;
};

/**
 * Selects a kernel for every scheduled codec run, groups runs into shards by
 * (wave, kernel), and measures each shard.
 *
 * Allocates no device memory, so unsupported runs fail before allocation.
 *
 * @param info Codec run metadata from @c buildDecodeInfo for the same plan as
 * @p schedule.
 * @returns Shards in wave order, @c temporaryLibraryLimitation if no kernel
 * accepts a run, a kernel @c measure error, or @c allocation on host OOM.
 */
Result<std::vector<PlannedShard>> planDecodeShards(
        const DeviceKernelTable& kernels,
        const WorkSchedule& schedule,
        const DecodeInfo& info);

/**
 * One checksum check that the engine runs as a run of a utility kernel (see
 * @c ChecksumDescriptor): it reads bytes of a chunk or a final output and the
 * checksum that the chunk stores, and writes nothing.
 */
struct PlannedCheck {
    /// The chunk, in plan order, that stores the checksum.
    size_t chunk = 0;
    /// The final output that a content check reads; none for a compressed
    /// check, which reads the chunk from its start.
    std::optional<PlannedStreamIndex> output;
    /// Offset of the stored checksum from the start of the chunk.
    size_t expectedOffset = 0;
};

/**
 * Device addresses resolved for every shard of a planned decode.
 *
 * Spans in @c shardRuns point into @c codecRuns; each run points into
 * @c inputs, @c outputs, and the @c DecodeInfo passed to @c bindDecode (which
 * must outlive this object). Non-copyable because copies would dangle into the
 * original vectors.
 */
struct BoundDecode {
    BoundDecode()                              = default;
    BoundDecode(BoundDecode&&)                 = default;
    BoundDecode& operator=(BoundDecode&&)      = default;
    BoundDecode(const BoundDecode&)            = delete;
    BoundDecode& operator=(const BoundDecode&) = delete;
    ~BoundDecode()                             = default;

    /// Bound codec runs for each shard, in shard order.
    std::vector<poly::span<const BoundCodecRun>> shardRuns;
    /// Backing storage for the run spans in @c shardRuns. Runs not in any
    /// shard (such as aliasing runs) have no entry.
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
 * Resolves device addresses for every stream in @p plan and every run in
 * @p shards.
 *
 * - @c Stored streams use their chunk address plus stored offset.
 * - @c Destination and @c StreamArena streams use their arena base address
 *   plus layout offset.
 * - @c StreamRef streams use their backing stream's address plus alias offset.
 *
 * @param plan Decode graph from @c planDecode.
 * @param info Metadata from @c buildDecodeInfo; must outlive the result.
 * @param requirements Stream storage requirements from
 * @c buildDecodeStorageRequirements for @p plan.
 * @param arenas Layout of @p requirements paired with base addresses.
 * @param chunks_d Device address of each chunk in plan order. Chunks may live
 * at different addresses than during planning as long as their bytes match.
 * @param shards Shards from @c planDecodeShards, and the shards of the checks.
 * A shard names check k as run @c plan.codecRuns.size() + k.
 * @param checks The checks of the plan, and @p checkRuns the info of each.
 * The result copies each info, but the copies point to the input infos of
 * @p checkRuns, which must outlive the result, as @p info must.
 * Trusts its inputs (validated earlier during planning and layout).
 * @returns The bound decode, or @c allocation on host OOM.
 */
Result<BoundDecode> bindDecode(
        const DecodePlan& plan,
        const DecodeInfo& info,
        const ExecutionRequirements& requirements,
        const ArenaAddresses& arenas,
        poly::span<const void* const> chunks_d,
        poly::span<const PlannedShard> shards,
        poly::span<const PlannedCheck> checks    = {},
        poly::span<const CodecRunInfo> checkRuns = {});

} // namespace openzl::gpu
