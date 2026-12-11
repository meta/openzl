// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/execution/decode_executor.hpp"

#include <cstddef>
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

} // namespace openzl::gpu
