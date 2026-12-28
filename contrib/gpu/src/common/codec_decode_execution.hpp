// Copyright (c) Meta Platforms, Inc. and affiliates.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "openzl/common/assertion.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/zl_errors.h"

namespace openzl::gpu {

/** One decoder input, as a kernel sees it before it has an address. */
struct InputStreamInfo {
    /// Logical type and element layout of the input.
    StreamShape shape{};
    /// Bytes readable in the input's data and string-length regions.
    StreamStorageSize availableStorage{};
    /// The first bytes of the input, as in
    /// @c StreamPlanningInput::planningPrefix_h. A kernel's @c accepts,
    /// @c measure, and @c describe can read them.
    poly::span<const std::byte> planningPrefix_h;
    /// The last bytes of the input, as in
    /// @c StreamPlanningInput::planningSuffix_h, with the same use.
    poly::span<const std::byte> planningSuffix_h;
};

/** One decoder output, as a kernel sees it before it has an address. */
struct OutputStreamInfo {
    /// Logical type and element layout the decoder must produce.
    StreamShape shape{};
    /// Bytes writable in the output's data and string-length regions.
    StreamStorageSize storageSize{};
};

/**
 * One planned codec run, without addresses.
 *
 * Binding chooses each run's kernel and sizes its scratch from this info,
 * before any memory is allocated. Every span is non-owning host memory. Inputs
 * are in decoder argument order, and outputs are in regenerated-stream order,
 * as in @c PlannedCodecRun.
 */
struct CodecRunInfo {
    /// Exact transform namespace and ID decoded from the frame node.
    PublicTransformInfo transform{};
    /// Frame format version governing the transform and header semantics.
    uint32_t frameFormatVersion = 0;
    /// Host-readable codec-private transform header for this node.
    poly::span<const std::byte> codecHeader_h;
    poly::span<const InputStreamInfo> inputs;
    poly::span<const OutputStreamInfo> outputs;
    /// Index of this run's frame in the original decode call.
    uint32_t frameIndex = 0;
    /// The place of this run in core's decode order of its frame (see
    /// @c reportRankOf). A report of the run carries it.
    uint64_t reportRank = 0;
};

/**
 * The stages of one chunk in core's decode order: core's CPU decoder checks
 * the chunk's compressed checksum, then runs the decoder of each node in node
 * order, then checks the chunk's content checksum. A codec run of node n is at
 * stage @c codecRunStage(n).
 */
constexpr uint64_t kCompressedChecksumStage = 0;
constexpr uint64_t kContentChecksumStage    = (uint64_t{ 1 } << 16) - 1;

constexpr uint64_t codecRunStage(uint64_t nodeIndex)
{
    return nodeIndex < kContentChecksumStage - 1 ? 1 + nodeIndex
                                                 : kContentChecksumStage - 1;
}

/**
 * The rank of a report at @p stage of chunk @p chunkInFrame, the chunk's
 * position in its frame. Core's CPU decoder finds a report of a lower rank
 * first: it decodes the chunks of a frame in order, and each chunk in stage
 * order. Uses 32 bits for the chunk position and 16 bits for the stage (which
 * holds core's maximum node count plus both checksum stages).
 */
constexpr uint64_t reportRankOf(uint64_t chunkInFrame, uint64_t stage)
{
    constexpr uint64_t kMaxChunk = (uint64_t{ 1 } << 32) - 1;
    return ((chunkInFrame < kMaxChunk ? chunkInFrame : kMaxChunk) << 16)
            | (stage & kContentChecksumStage);
}

/**
 * The device addresses of one decoder input.
 *
 * The address space is the device's: a host device's addresses are host
 * addresses.
 */
struct BoundInputStream {
    /// Beginning of the primary data region.
    const void* data_d = nullptr;
    /// Beginning of the string-length table, or nullptr for non-string streams.
    const uint32_t* stringLengths_d = nullptr;
};

/** The device addresses of one decoder output. */
struct BoundOutputStream {
    /// Beginning of the primary data region.
    void* data_d = nullptr;
    /// Beginning of the string-length table, or nullptr for non-string streams.
    uint32_t* stringLengths_d = nullptr;
};

/**
 * One codec run with device addresses for all its streams.
 *
 * @c inputs[i] and @c outputs[i] hold the addresses of @c info.inputs[i] and
 * @c info.outputs[i]. A bound run holds all the info that binding chose its
 * kernel by.
 */
struct BoundCodecRun {
    CodecRunInfo info;
    poly::span<const BoundInputStream> inputs;
    poly::span<const BoundOutputStream> outputs;
};

/** Size and alignment of a host or device scratch buffer. */
struct ScratchSize {
    size_t bytes = 0;
    /// Required address alignment in bytes (must be a power of two).
    size_t alignment = 1;
};

/** Descriptor count and extra device scratch needed for one shard. */
struct ShardScratch {
    /// Number of fixed-size descriptors that @c DecodeKernel::describe writes.
    size_t numDescriptors = 0;
    /// Extra device scratch bytes needed beyond the descriptor array.
    size_t extraBytes = 0;
};

/**
 * Per-shard summary produced by @c DecodeKernel::measure during planning.
 *
 * @c DecodeKernel::choose reads these summaries to pick launch parameters for
 * the full batch without needing each shard's individual runs.
 */
struct ShardMeasure {
    /// Kernel-defined metrics for this shard (for example, total elements or
    /// largest run size). Only the kernel interprets these values.
    std::array<uint64_t, 4> values{};
    /// Descriptor count and extra scratch bytes for this shard.
    ShardScratch scratch;
};

/**
 * Kernel launch parameters chosen for one batch from its shards' measures.
 *
 * Device scratch layout for a batch:
 * 1. Descriptor array: all shard descriptors concatenated in shard order
 *    (size = totalDescriptors * descriptorSize).
 * 2. Extra scratch (present only when at least one shard has
 *    @c ShardScratch::extraBytes > 0): one contiguous region of the summed
 *    extra bytes, starting at @c extraScratchOffset(choices, descriptorBytes).
 */
struct BatchChoices {
    /// Kernel-defined launch parameters passed to @c describe and @c launch.
    std::array<uint64_t, 4> values{};
    /// Size of one descriptor in bytes. Must be non-zero and a multiple of the
    /// descriptor's alignment.
    size_t descriptorSize = 0;
    /// Required alignment in bytes (power of two) for both the descriptor
    /// array and the extra scratch region, on host and device.
    size_t alignment = 1;
};

/**
 * Byte offset where extra device scratch begins inside a batch's scratch
 * buffer. Rounds @p descriptorBytes up to the next multiple of
 * @c choices.alignment. Wraps if @p descriptorBytes is within
 * @c choices.alignment of @c SIZE_MAX.
 */
constexpr size_t extraScratchOffset(
        const BatchChoices& choices,
        size_t descriptorBytes)
{
    return descriptorBytes + ((0 - descriptorBytes) & (choices.alignment - 1));
}

/**
 * Where the kernels of a call report bad data. See @c ZL_GPU_DCtx_decompress
 * for the caller's contract.
 */
struct FailureOutputs {
    /// The failure word: one @c uint64_t in device memory, aligned to 8 bytes.
    uint64_t* word_d = nullptr;
    /// The frame status array: one entry per frame of the call in device
    /// memory, aligned to 4 bytes.
    uint32_t* frameStatuses_d = nullptr;
    /**
     * The call's own report state, in device memory, aligned to 8 bytes:
     * @c reportsWordsOf(numFrames) words that
     * @c Stream::initializeDecodeStatuses clears, the kernels' reports lower,
     * and @c Stream::finishDecodeStatuses turns into the statuses and the
     * word (see @c common/failure_report.hpp). Each frame keeps the report of
     * the lowest rank, and the failure word names the lowest frame that failed.
     * Every launch of a kernel gets it. A call that launches no kernel can
     * leave it null.
     */
    uint64_t* reports_d = nullptr;
};

/// The words of @c FailureOutputs::reports_d for a call of @p numFrames frames.
constexpr size_t reportsWordsOf(size_t numFrames)
{
    return numFrames + 1;
}

/// Checks that @p failure has the word and the status array, and that they,
/// and its report state if it has one, are aligned.
inline bool hasValidStatusOutputs(const FailureOutputs& failure) noexcept
{
    return failure.word_d != nullptr && failure.frameStatuses_d != nullptr
            && reinterpret_cast<uintptr_t>(failure.word_d) % 8 == 0
            && reinterpret_cast<uintptr_t>(failure.frameStatuses_d) % 4 == 0
            && reinterpret_cast<uintptr_t>(failure.reports_d) % 8 == 0;
}

/// Checks that @p failure meets @c hasValidStatusOutputs and has report
/// state, which every launch of a kernel needs.
inline bool hasValidFailureOutputs(const FailureOutputs& failure) noexcept
{
    return hasValidStatusOutputs(failure) && failure.reports_d != nullptr;
}

/**
 * One implementation of a codec on a device runtime.
 *
 * A device lists candidate kernels for each codec in preference order (for
 * example, type-specific variants or vendor libraries). Dispatch picks the
 * first kernel whose @c accepts returns true for a run.
 *
 * Execution model (shards -> batch):
 * - A **shard** holds one planning task's codec runs for this kernel in one
 *   wave. Planning tasks run @c measure on their own shards in parallel; at
 *   launch, @c launchDecodes binds each decode and runs @c describe on its
 *   shards in parallel.
 * - A **batch** merges all shards for this kernel in one wave across every
 *   planning task. The calling thread runs @c choose once per batch, then
 *   enqueues one @c launch for the merged batch.
 *
 * A **descriptor** is a fixed-size, kernel-defined host record describing one
 * unit of device work (for example, input/output addresses and element count
 * for one slice). @c describe writes descriptors into host memory; @c launch
 * receives them on the host and copies them to the start of @c scratch_d if
 * device code reads them.
 */
struct DecodeKernel {
    /// Stable name for errors, benchmarks, and test output.
    const char* name;
    /**
     * Returns true if this kernel can decode @p run based on its header,
     * stream shapes, and sizes. Called during planning before any device
     * memory is allocated.
     */
    bool (*accepts)(const CodecRunInfo& run);
    /**
     * Summarizes one shard's accepted @p runs into @p measure. Must not touch
     * or wait on device memory.
     *
     * @returns Success, or an error to abort before allocation. Return
     * @c temporaryLibraryLimitation if the kernel cannot size @p runs so the
     * caller can fall back to CPU decoding.
     */
    ZL_Report (*measure)(
            poly::span<const CodecRunInfo> runs,
            ShardMeasure& measure);
    /**
     * Picks @p choices for one batch from the @c ShardMeasure of each shard,
     * in shard order.
     */
    ZL_Report (*choose)(
            poly::span<const ShardMeasure> shards,
            BatchChoices& choices);
    /**
     * Writes host descriptors for one shard's bound @p runs into
     * @p descriptors_h.
     *
     * Callers skip shards with zero descriptors. @p descriptors_h is sized for
     * all descriptors of this shard and lies at a multiple of
     * @c BatchChoices::descriptorSize from a buffer aligned to
     * @c BatchChoices::alignment.
     */
    ZL_Report (*describe)(
            const BatchChoices& choices,
            poly::span<const BoundCodecRun> runs,
            poly::span<std::byte> descriptors_h);
    /**
     * Enqueues a decode for one batch on the runtime's current native
     * @p stream and returns without waiting for the device.
     *
     * @p descriptors_h holds all shard descriptors concatenated in shard
     * order, is non-empty, starts at a multiple of @c BatchChoices::alignment,
     * and may be reused after this function returns.
     * @p descriptors_h points to pageable host memory that @c describe filled.
     *
     * @p scratch_d points to @p scratchBytes bytes laid out per
     * @c BatchChoices and remains valid until the work completes. Its prefix
     * reserves space for the descriptors if the kernel copies them to device
     * memory.
     *
     * Must not allocate device memory; store temporary data in @p scratch_d.
     *
     * @p failure meets @c hasValidFailureOutputs. If a run finds bad data,
     * the decode reports it with the code, the run's
     * @c CodecRunInfo::frameIndex, and the run's @c CodecRunInfo::reportRank,
     * which @c describe copies into the run's descriptors. A CUDA kernel calls
     * @c reportDecodeFailure in @c common/failure_word.cuh to do this. Every
     * kernel, of any vendor, must pass the rank of the run that found the bad
     * data: the rank, not the time of a report, decides which report a frame
     * keeps, so that every run of a call reports the code that core's CPU
     * decoder reports. If one run can find several kinds of bad data, it
     * reports the one that core's decoder of the codec finds first, when the
     * kernel can tell. The decode does nothing else with the word or the
     * statuses: it does not read, clear, or wait for them, and a failure does
     * not stop other work.
     */
    ZL_Report (*launch)(
            const BatchChoices& choices,
            poly::span<const std::byte> descriptors_h,
            void* scratch_d,
            size_t scratchBytes,
            FailureOutputs failure,
            void* stream);
};

/**
 * One decode's codec runs that share a kernel in a single wave.
 *
 * A batch launch executes one or more shards together. Because the work
 * schedule places every run after its producers, runs within a wave are
 * independent. Each kernel handles one codec variant, so runs that select
 * different kernels go into separate shards.
 */
struct DecodeShard {
    const DecodeKernel* kernel = nullptr;
    /// Indices into the input run span passed to @c chooseDecodeShards,
    /// preserved in input order.
    std::vector<size_t> runs;
};

/**
 * One device's kernels for each standard codec, indexed by standard transform
 * ID. Each span is in the device's order of preference and borrows static or
 * otherwise long-lived @c DecodeKernel records that outlive the table. Each
 * distinct standard transform ID must point to distinct @c DecodeKernel records
 * so @c chooseDecodeShards keeps runs of different transforms in separate
 * shards. A device leaves out the kernels that cannot run in this process.
 */
using DecodeKernelTable =
        std::array<poly::span<const DecodeKernel>, ZL_StandardTransformID_end>;

/**
 * The kinds of a device's kernels that run no codec. The engine plans the runs
 * of such a kernel itself, so it never asks @c DecodeKernel::accepts.
 */
enum class UtilityKernel : size_t {
    /// Checks each chunk's compressed checksum and reports
    /// @c ZL_ErrorCode_compressedChecksumWrong. See @c ChecksumDescriptor in
    /// @c checksum/checksum_check.hpp.
    compressedChecksum,
    /// Checks each chunk's content checksum and reports
    /// @c ZL_ErrorCode_contentChecksumWrong.
    contentChecksum,
    count,
};

/**
 * One device's utility kernels, indexed by @c UtilityKernel. An empty entry
 * means that the device does not have that kernel.
 */
using UtilityKernelTable = std::array<
        std::optional<DecodeKernel>,
        static_cast<size_t>(UtilityKernel::count)>;

/// Every kernel of one device runtime.
struct DeviceKernelTable {
    DecodeKernelTable decode{};
    UtilityKernelTable utility{};

    /// The utility kernel of @p kind, or null if this table does not have it.
    const DecodeKernel* utilityKernel(UtilityKernel kind) const
    {
        const std::optional<DecodeKernel>& kernel =
                utility.at(static_cast<size_t>(kind));
        return kernel.has_value() ? &*kernel : nullptr;
    }

    /// The entry of @p kind in @c utility.
    std::optional<DecodeKernel>& operator[](UtilityKernel kind)
    {
        ZL_ASSERT_LT(static_cast<size_t>(kind), utility.size());
        return utility[static_cast<size_t>(kind)];
    }
};

} // namespace openzl::gpu
