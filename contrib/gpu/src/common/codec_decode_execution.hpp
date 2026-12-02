// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "contrib/gpu/src/common/codec_decode_planning.hpp"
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
    /// @c measure, and @c count can read them.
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
};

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

/** Bytes and alignment of device scratch. */
struct ScratchSize {
    size_t bytes = 0;
    /// Power of two that the scratch address must be a multiple of.
    size_t alignment = 1;
};

/**
 * What one part of a merged batch takes: the runs of one batch of one planning
 * task.
 */
struct PartScratch {
    /// Descriptors that @c DecodeKernel::describe writes for the runs.
    size_t numDescriptors = 0;
    /// Bytes of other scratch that @c DecodeKernel::launch uses for the runs.
    size_t extraBytes = 0;
};

/**
 * What a kernel measures in the runs of one part, while the part's planning
 * task plans. The kernel decides what @c values mean.
 */
struct BatchMeasure {
    std::array<uint64_t, 4> values{};
    /// What the part takes, for a kernel without @c DecodeKernel::count.
    PartScratch scratch;
};

/**
 * What a kernel chooses for one merged batch, from the measures of its parts.
 * The kernel decides what @c values mean.
 *
 * The scratch of a merged batch holds the descriptors of every part, back to
 * back in part order. The other scratch of every part follows, back to back in
 * part order, from the first multiple of @c alignment after the descriptors
 * (@c extraScratchOffset).
 */
struct BatchChoices {
    std::array<uint64_t, 4> values{};
    /// Bytes of one descriptor, a multiple of the descriptor's alignment.
    size_t descriptorSize = 0;
    /// Power of two that the descriptors and the other scratch start at a
    /// multiple of, on the host and on the device.
    size_t alignment = 1;
};

/**
 * The offset of the other scratch in the scratch of a merged batch whose
 * descriptors take @p descriptorBytes bytes. The result wraps around for a
 * @p descriptorBytes within @c choices.alignment of @c SIZE_MAX.
 */
constexpr size_t extraScratchOffset(
        const BatchChoices& choices,
        size_t descriptorBytes)
{
    return descriptorBytes + ((0 - descriptorBytes) & (choices.alignment - 1));
}

/**
 * One implementation of a codec on one device runtime.
 *
 * A device lists the kernels of each codec in its table, in order of
 * preference. A codec can have several: kernels for different variants, such
 * as element types, or alternatives for the same runs, such as a vendor
 * library. The first kernel that accepts a run decodes it.
 *
 * A kernel decodes merged batches. A merged batch holds the batches that use
 * one kernel in one wave, from every planning task of a call. Each of those
 * batches is a part of the merged batch. The planning tasks run the entries
 * that take the runs of one part, at the same time. The calling thread runs
 * the entries that take a whole merged batch. When a call has one planning
 * task, each merged batch has one part.
 */
struct DecodeKernel {
    /// Stable name for errors, benchmarks, and test output.
    const char* name;
    /**
     * Whether this kernel can decode @p run, from its header, shapes, sizes,
     * and staged bytes. Binding calls it before any memory exists.
     */
    bool (*accepts)(const CodecRunInfo& run);
    /**
     * Sets @p measure from @p runs, the accepted runs of one part. Must not
     * access device memory or wait for it.
     *
     * @returns Success, or an error that stops the decode before any memory
     * is allocated. A kernel that cannot size @p runs returns
     * @c temporaryLibraryLimitation, so the caller can decode on the CPU
     * instead.
     */
    ZL_Report (*measure)(
            poly::span<const CodecRunInfo> runs,
            BatchMeasure& measure);
    /**
     * Sets @p choices for one merged batch from the measures of its parts, in
     * part order.
     */
    ZL_Report (*choose)(
            poly::span<const BatchMeasure> parts,
            BatchChoices& choices);
    /**
     * Optional. Sets @p scratch to what @p runs, the runs of one part, take
     * with @p choices. The planning tasks run it in one round after every
     * choose, when a kernel of the call has it. Without it, a part takes
     * @c BatchMeasure::scratch.
     */
    ZL_Report (*count)(
            const BatchChoices& choices,
            poly::span<const CodecRunInfo> runs,
            PartScratch& scratch) = nullptr;
    /**
     * Writes the descriptors of @p runs, the runs of one part with addresses,
     * to @p descriptors_h. @p descriptors_h holds exactly the part's
     * descriptors, and starts at a multiple of @c BatchChoices::descriptorSize
     * from an address that is a multiple of @c BatchChoices::alignment.
     */
    ZL_Report (*describe)(
            const BatchChoices& choices,
            poly::span<const BoundCodecRun> runs,
            poly::span<std::byte> descriptors_h);
    /**
     * Enqueues the decode of the merged batch whose descriptors are
     * @p descriptors_h, the descriptors of every part, on the runtime's native
     * @p stream, which is current. Returns without waiting for the device.
     *
     * @p descriptors_h starts at a multiple of @c BatchChoices::alignment,
     * holds at least one descriptor, and may be reused when this returns.
     * @p scratch_d holds the scratch that @c BatchChoices describes, in
     * @p scratchBytes bytes, and stays valid until the work completes. Its
     * start has room for the descriptors, so a kernel that reads them on the
     * device copies them there.
     *
     * Must not allocate device memory, so a kernel keeps its temporary data
     * in @p scratch_d.
     */
    ZL_Report (*launch)(
            const BatchChoices& choices,
            poly::span<const std::byte> descriptors_h,
            void* scratch_d,
            size_t scratchBytes,
            void* stream);
};

/**
 * Runs of one wave that one kernel decodes in one call.
 *
 * The work schedule puts each run in a wave after its producers, so the runs of
 * one wave are independent. A kernel decodes one codec, so a batch never mixes
 * codecs. Runs of one codec that need different kernels, such as two element
 * types, go to different batches.
 */
struct DecodeBatch {
    const DecodeKernel* kernel = nullptr;
    /// Indexes of the batch's runs among the runs that were batched, in
    /// their order.
    std::vector<size_t> runs;
};

/**
 * One device's kernels for each standard codec, indexed by standard transform
 * ID. Each list is in the device's order of preference. A device leaves out
 * the kernels that cannot run in this process.
 */
using DecodeKernelTable =
        std::array<std::vector<DecodeKernel>, ZL_StandardTransformID_end>;

} // namespace openzl::gpu
