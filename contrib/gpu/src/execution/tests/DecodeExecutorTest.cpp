// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "contrib/gpu/src/allocation/decode_resources.hpp"
#include "contrib/gpu/src/decompress/gpu_decompress.hpp"
#include "contrib/gpu/src/execution/decode_executor.hpp"
#include "contrib/gpu/testkit/frame_factory.h"
#include "contrib/gpu/testkit/host_memory_device.h"
#include "contrib/gpu/testkit/multichunk_frame.h"
#include "contrib/gpu/testkit/staged_host_frame.h"
#include "contrib/gpu/testkit/thread_pool_executor.h"
#include "openzl/common/assertion.h"
#include "openzl/common/wire_format.h"
#include "openzl/openzl.hpp"

namespace openzl::gpu {
namespace {

std::vector<std::string>& recordedEvents()
{
    static std::vector<std::string> events;
    return events;
}

/// What the recording kernels answer, and what their launches received.
struct RecordingAnswers {
    bool accepts = true;
    /// Bytes of other scratch that each shard measures.
    size_t extraBytes = 0;
    /// The alignment that each batch chooses.
    size_t alignment  = 16;
    bool failDescribe = false;
    /// Buffers of one decode whose describe should fail, to leave other decodes
    /// succeeding.
    std::array<poly::span<const std::byte>, 2> failDescribeBuffers{};
    /// Whether the "small" kernel fails.
    bool failSmall = false;
    /// Whether the "small" kernel throws std::bad_alloc.
    bool throwSmall = false;
    /// For each launch, in order, the runs of every shard that choose saw.
    std::vector<uint64_t> chosenRuns;
    /// For each launch, in order, its scratch address.
    std::vector<void*> scratch_d;
    /// For each launch, in order, its scratch bytes.
    std::vector<size_t> scratchBytes;
    /// For each launch, in order, the device address of the output in each
    /// descriptor.
    std::vector<std::vector<const void*>> outputs;
};

RecordingAnswers& recordingAnswers()
{
    static RecordingAnswers answers;
    return answers;
}

/// The native streams that the recording device gives its branches.
std::array<int, 8>& branchMarkers()
{
    static std::array<int, 8> markers{};
    return markers;
}

/// " on branch N" for a branch stream, or "" for the caller's stream.
std::string streamName(void* stream)
{
    for (size_t i = 0; i < branchMarkers().size(); ++i) {
        if (stream == &branchMarkers()[i]) {
            return " on branch " + std::to_string(i);
        }
    }
    return "";
}

/// A descriptor of the recording kernels: one run.
struct RecordedDescriptor {
    /// The first output of the run, or nullptr if it has none.
    const void* output_d;
    uint64_t trid;
};
static_assert(sizeof(RecordedDescriptor) == 16);

bool acceptsRecorded(const CodecRunInfo&)
{
    return recordingAnswers().accepts;
}

/// Accepts runs whose first output has fewer than 15000 elements.
bool acceptsSmall(const CodecRunInfo& run)
{
    return run.outputs.size() == 1 && run.outputs[0].shape.numElts < 15000;
}

/// One descriptor for each run, and the other scratch of the answers.
ZL_Report measureRecorded(
        poly::span<const CodecRunInfo> runs,
        ShardMeasure& measure)
{
    recordedEvents().push_back("measure " + std::to_string(runs.size()));
    measure.values[0] = runs.size();
    measure.scratch   = { .numDescriptors = runs.size(),
                          .extraBytes     = recordingAnswers().extraBytes };
    return ZL_returnSuccess();
}

/// Chooses the number of runs of every shard, and the answers' alignment.
ZL_Report chooseRecorded(
        poly::span<const ShardMeasure> shards,
        BatchChoices& choices)
{
    uint64_t runs = 0;
    for (const ShardMeasure& shard : shards) {
        runs += shard.values[0];
    }
    choices = { .values         = { runs },
                .descriptorSize = sizeof(RecordedDescriptor),
                .alignment      = recordingAnswers().alignment };
    return ZL_returnSuccess();
}

bool inSpan(const void* ptr, poly::span<const std::byte> range)
{
    const auto address = reinterpret_cast<uintptr_t>(ptr);
    const auto begin   = reinterpret_cast<uintptr_t>(range.data());
    return address >= begin && address - begin < range.size();
}

ZL_Report describeRecorded(
        const BatchChoices&,
        poly::span<const BoundCodecRun> runs,
        poly::span<std::byte> descriptors_h)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF(
            recordingAnswers().failDescribe,
            transform_executionFailure,
            "injected failure");
    for (const BoundCodecRun& run : runs) {
        if (!run.outputs.empty()) {
            for (const poly::span<const std::byte> buffer :
                 recordingAnswers().failDescribeBuffers) {
                ZL_ERR_IF(
                        inSpan(run.outputs[0].data_d, buffer),
                        transform_executionFailure,
                        "injected failure for target decode");
            }
        }
    }
    ZL_ERR_IF_NE(
            descriptors_h.size(),
            runs.size() * sizeof(RecordedDescriptor),
            parameter_invalid,
            "The shard's descriptors do not hold one descriptor for each run");
    for (size_t i = 0; i < runs.size(); ++i) {
        const RecordedDescriptor descriptor{
            .output_d = runs[i].outputs.empty() ? nullptr
                                                : runs[i].outputs[0].data_d,
            .trid     = runs[i].info.transform.trid,
        };
        std::memcpy(
                descriptors_h.data() + i * sizeof(descriptor),
                &descriptor,
                sizeof(descriptor));
    }
    return ZL_returnSuccess();
}

/**
 * Records an event with @p name, the codec of each descriptor, and the stream,
 * and adds what the launch received to the answers.
 */
ZL_Report record(
        const char* name,
        const BatchChoices& choices,
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        size_t scratchBytes,
        void* stream)
{
    std::string event = name;
    std::vector<const void*> outputs;
    for (size_t offset = 0; offset < descriptors_h.size();
         offset += sizeof(RecordedDescriptor)) {
        RecordedDescriptor descriptor{};
        std::memcpy(
                &descriptor, descriptors_h.data() + offset, sizeof(descriptor));
        event += " " + std::to_string(descriptor.trid);
        outputs.push_back(descriptor.output_d);
    }
    recordedEvents().push_back(event + streamName(stream));
    RecordingAnswers& answers = recordingAnswers();
    answers.chosenRuns.push_back(choices.values[0]);
    answers.scratch_d.push_back(scratch_d);
    answers.scratchBytes.push_back(scratchBytes);
    answers.outputs.push_back(std::move(outputs));
    return ZL_returnSuccess();
}

ZL_Report launchRecorded(
        const BatchChoices& choices,
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        size_t scratchBytes,
        void* stream)
{
    return record(
            "recorded",
            choices,
            descriptors_h,
            scratch_d,
            scratchBytes,
            stream);
}

ZL_Report launchSmall(
        const BatchChoices& choices,
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        size_t scratchBytes,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (recordingAnswers().throwSmall) {
        throw std::bad_alloc();
    }
    ZL_ERR_IF(
            recordingAnswers().failSmall,
            transform_executionFailure,
            "injected failure");
    return record(
            "small", choices, descriptors_h, scratch_d, scratchBytes, stream);
}

constexpr DecodeKernel kRecorded{
    .name     = "recorded",
    .accepts  = acceptsRecorded,
    .measure  = measureRecorded,
    .choose   = chooseRecorded,
    .describe = describeRecorded,
    .launch   = launchRecorded,
};
constexpr DecodeKernel kSmall{
    .name     = "small",
    .accepts  = acceptsSmall,
    .measure  = measureRecorded,
    .choose   = chooseRecorded,
    .describe = describeRecorded,
    .launch   = launchSmall,
};

/// @p kernel for every codec of the float frame below, except @p missing.
DecodeKernelTable tableOf(
        const DecodeKernel& kernel,
        std::optional<ZL_IDType> missing = std::nullopt)
{
    DecodeKernelTable table{};
    for (const ZL_IDType trid : { ZL_StandardTransformID_constant_serial,
                                  ZL_StandardTransformID_float_deconstruct }) {
        if (trid != missing) {
            table[trid] = { kernel };
        }
    }
    return table;
}

/**
 * The table of @c tableOf for @c kRecorded, with a second constant kernel that
 * takes small runs first, as a variant of a codec would.
 */
DecodeKernelTable variantTable()
{
    DecodeKernelTable table                       = tableOf(kRecorded);
    table[ZL_StandardTransformID_constant_serial] = { kSmall, kRecorded };
    return table;
}

/**
 * A device over host memory that records each call, and whose kernels record
 * each launch and decode nothing.
 *
 * Device-to-device copies run with memcpy, so a test can read what reached
 * the destination. Device-to-host copies are only recorded.
 */
class RecordingDevice final : public Device {
   public:
    explicit RecordingDevice(DecodeKernelTable table = tableOf(kRecorded))
            : Device(std::move(table)), events(recordedEvents())
    {
        events.clear();
        recordingAnswers() = {};
    }

    std::vector<std::string>& events;

   protected:
    ZL_Report doFork(void*, size_t count, std::vector<void*>& branches) override
    {
        events.push_back("fork " + std::to_string(count));
        branches.clear();
        for (size_t i = 0; i < count; ++i) {
            branches.push_back(&branchMarkers().at(i));
        }
        return ZL_returnSuccess();
    }

    ZL_Report doJoin(void*, poly::span<const Stream> branches) noexcept override
    {
        events.push_back("join " + std::to_string(branches.size()));
        return ZL_returnSuccess();
    }

    ZL_Report doCopyToHostAndSynchronize(
            poly::span<const DeviceToHostCopy>,
            void*) override
    {
        events.emplace_back("copyToHost");
        return ZL_returnSuccess();
    }

    ZL_Report doAllocate(size_t size, size_t alignment, void*, void*& ptr_d)
            override
    {
        events.emplace_back("allocate");
        size_t const rounded = (size + alignment - 1) / alignment * alignment;
        ptr_d                = std::aligned_alloc(alignment, rounded);
        return ZL_returnSuccess();
    }

    void doDeallocate(void* ptr_d, void*) noexcept override
    {
        events.emplace_back(
                ptr_d == nullptr ? "deallocate null" : "deallocate");
        std::free(ptr_d);
    }

    ZL_Report doCopyDeviceToDevice(
            poly::span<const DeviceToDeviceCopy> copies,
            void*) override
    {
        events.emplace_back("copy " + std::to_string(copies.size()));
        for (const DeviceToDeviceCopy& copy : copies) {
            std::memcpy(copy.dst_d, copy.src_d, copy.size);
        }
        return ZL_returnSuccess();
    }

    ZL_Report doCopyHostToDevice(poly::span<const HostToDeviceCopy>, void*)
            override
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        ZL_ERR(logicError, "The executor copies no host memory");
    }
};

template <typename T>
T valueOf(Result<T> result)
{
    if (result.isError()) {
        throw std::runtime_error(ZL_E_str(ZL_RES_error(result.report())));
    }
    return std::move(result).value();
}

using testkit::StagedHostFrame;

/// Host memory with an alignment, which a recording device decodes into.
class AlignedBuffer {
   public:
    AlignedBuffer(size_t size, size_t alignment)
            : size_(size),
              data_(static_cast<std::byte*>(std::aligned_alloc(
                            alignment,
                            (std::max<size_t>(size, 1) + alignment - 1)
                                    / alignment * alignment)),
                    std::free)
    {
    }

    poly::span<std::byte> span() const
    {
        return { data_.get(), size_ };
    }

   private:
    size_t size_;
    std::unique_ptr<std::byte, decltype(&std::free)> data_;
};

/**
 * Launches @p decode, whose one final output goes to @p dst_d, with a
 * workspace in host memory. A recording device runs each batch before it
 * returns, so the workspace can be freed when this returns.
 */
ZL_Report launchDecodeInto(
        const Stream& stream,
        const PlannedDecode& decode,
        poly::span<const void* const> chunks_d,
        void* dst_d,
        size_t dstCapacity)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const poly::span<std::byte> output{ static_cast<std::byte*>(dst_d),
                                        dstCapacity };
    ZL_TRY_LET_CONST(size_t, workspaceSize, workspaceSizeOf(decode.layout));
    const AlignedBuffer workspace{ workspaceSize,
                                   workspaceAlignmentOf(decode.layout) };
    return launchDecode(
            stream, decode, chunks_d, { &output, 1 }, workspace.span());
}

/**
 * A planned decode, with the buffers that @c launchDecodes takes for it. A
 * test can point @c chunks_d and @c output_d elsewhere.
 */
struct DecodeWithBuffers {
    DecodeWithBuffers(const StagedHostFrame& frame, PlannedDecode planned)
            : decode(std::move(planned)),
              chunks_d(frame.chunks_d().begin(), frame.chunks_d().end()),
              dst(decode.decompressedSize()),
              output_d{ dst.data(), dst.size() },
              workspace(
                      workspaceBytesOf(decode),
                      workspaceAlignmentOf(decode.layout))
    {
    }

    static size_t workspaceBytesOf(const PlannedDecode& decode)
    {
        const ZL_Report size = workspaceSizeOf(decode.layout);
        if (ZL_isError(size)) {
            throw std::runtime_error(ZL_ErrorCode_toString(ZL_errorCode(size)));
        }
        return ZL_validResult(size);
    }

    DecodeLaunch launch() const
    {
        return { .decode      = &decode,
                 .chunks_d    = chunks_d,
                 .outputs     = { &output_d, 1 },
                 .workspace_d = workspace.span() };
    }

    /// Whether the output or the workspace holds @p address_d.
    bool holds(const void* address_d) const
    {
        return inSpan(address_d, output_d)
                || inSpan(address_d, workspace.span());
    }

    PlannedDecode decode;
    std::vector<const void*> chunks_d;
    std::vector<std::byte> dst;
    poly::span<std::byte> output_d;
    AlignedBuffer workspace;
};

/**
 * Plans the batches of @p decodes and launches them on @p stream, with
 * scratch of the size that the plan gives. A recording device runs each launch
 * before it returns, so the scratch can be freed when this returns.
 */
ZL_Report mergeAndLaunch(
        const Stream& stream,
        std::initializer_list<const DecodeWithBuffers*> decodes,
        const Executor& executor = Executor{})
{
    std::vector<const PlannedDecode*> planned;
    std::vector<DecodeLaunch> launches;
    for (const DecodeWithBuffers* const decode : decodes) {
        planned.push_back(&decode->decode);
        launches.push_back(decode->launch());
    }
    Result<MergedBatches> const merged = mergeDecodeShards(planned);
    if (merged.isError()) {
        return merged.report();
    }
    const AlignedBuffer scratch{ merged.value().scratch.bytes,
                                 merged.value().scratch.alignment };
    return launchDecodes(
            stream, merged.value(), launches, scratch.span(), executor);
}

/// For each device address in @p addresses, the index of the decode in
/// @p decodes whose buffers hold it, or @p decodes.size() if none does.
std::vector<size_t> ownersOf(
        poly::span<const void* const> addresses,
        poly::span<const DecodeWithBuffers* const> decodes)
{
    std::vector<size_t> owners;
    for (const void* const address_d : addresses) {
        size_t owner = 0;
        while (owner < decodes.size() && !decodes[owner]->holds(address_d)) {
            ++owner;
        }
        owners.push_back(owner);
    }
    return owners;
}

/// A float frame in two chunks whose exponents go through the constant codec.
std::string makeConstantExponentFloatFrame(std::vector<float>& values)
{
    values.resize(30000);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = 1.0F + static_cast<float>(i % 1024) / 2048.0F;
    }
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID graph = compressor.buildStaticGraph(
            nodes::Float32Deconstruct::node,
            { graphs::Store{}(), graphs::Constant{}() });
    return testkit::makeMultiChunkFrame(
            compressor,
            {
                    testkit::ChunkSpec{ 10000, graph },
                    testkit::ChunkSpec{ 20000, graph },
            },
            Input::refNumeric<float>(values.data(), values.size()));
}

std::string makeStoredSerialFrame(const std::string& values)
{
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    return testkit::makeFrameWithGraph(
            compressor,
            graphs::Store{}(),
            Input::refSerial(values.data(), values.size()));
}

/// " t t ...", with @p trid @p count times.
std::string tridsOf(ZL_IDType trid, int count)
{
    std::string trids;
    for (int i = 0; i < count; ++i) {
        trids += " " + std::to_string(trid);
    }
    return trids;
}

TEST(DecodeExecutorTest, MeasuresEveryShardWhilePlanning)
{
    // Each chunk decodes its exponents with the constant codec, then
    // float_deconstruct, so each wave is one shard of two runs. This fails if
    // planning does not measure each shard with its kernel, or touches the
    // device's memory.
    std::vector<float> values;
    const StagedHostFrame frame{ makeConstantExponentFloatFrame(values) };
    RecordingDevice device;

    const PlannedDecode decode =
            valueOf(planDecodeExecution(device, frame.views()));

    ASSERT_EQ(decode.shards.size(), 2);
    EXPECT_EQ(decode.shards[0].codecRuns.size(), 2);
    EXPECT_EQ(decode.shards[1].codecRuns.size(), 2);
    const std::vector<std::string> expected{ "measure 2", "measure 2" };
    EXPECT_EQ(device.events, expected);
}

TEST(DecodeExecutorTest, LaunchesEachBatchInWaveOrder)
{
    // This fails if the batches change order, if the executor allocates device
    // memory, or if the copies run before the last wave.
    std::vector<float> values;
    const StagedHostFrame frame{ makeConstantExponentFloatFrame(values) };
    RecordingDevice device;
    const PlannedDecode decode =
            valueOf(planDecodeExecution(device, frame.views()));
    std::vector<std::byte> dst(values.size() * sizeof(float));
    device.events.clear();

    ZL_Report const result = launchDecodeInto(
            device.defaultStream(),
            decode,
            frame.chunks_d(),
            dst.data(),
            dst.size());

    ASSERT_FALSE(ZL_isError(result));
    EXPECT_EQ(ZL_validResult(result), dst.size());
    const std::vector<std::string> expected{
        "recorded" + tridsOf(ZL_StandardTransformID_constant_serial, 2),
        "recorded" + tridsOf(ZL_StandardTransformID_float_deconstruct, 2),
        "copy 0",
    };
    EXPECT_EQ(device.events, expected);
}

TEST(DecodeExecutorTest, GivesEachBatchItsScratch)
{
    // The scratch of each batch holds its two descriptors, then, from a
    // multiple of 512, its 1000 other bytes. This fails if the layout leaves
    // out a batch's scratch, or the batch's launch does not receive an address
    // for it.
    std::vector<float> values;
    const StagedHostFrame frame{ makeConstantExponentFloatFrame(values) };
    RecordingDevice device;
    recordingAnswers().extraBytes = 1000;
    recordingAnswers().alignment  = 512;
    const PlannedDecode decode =
            valueOf(planDecodeExecution(device, frame.views()));
    std::vector<std::byte> dst(values.size() * sizeof(float));
    device.events.clear();

    ZL_Report const result = launchDecodeInto(
            device.defaultStream(),
            decode,
            frame.chunks_d(),
            dst.data(),
            dst.size());

    ASSERT_FALSE(ZL_isError(result));
    const std::vector<size_t> scratchBytes{ 512 + 1000, 512 + 1000 };
    EXPECT_EQ(recordingAnswers().scratchBytes, scratchBytes);
    ASSERT_EQ(recordingAnswers().scratch_d.size(), 2);
    EXPECT_NE(recordingAnswers().scratch_d[0], nullptr);
    EXPECT_NE(recordingAnswers().scratch_d[1], nullptr);
}

TEST(DecodeExecutorTest, GivesEachVariantOfACodecItsOwnBatchAndScratch)
{
    // A codec's variants can need different kernels. The two constant runs
    // differ only in size, so a size rule stands in for a variant in the codec
    // header. This fails if the variants share a batch or a scratch region, if
    // the batches of the wave do not get branches of their own, or if the next
    // wave starts before the join.
    std::vector<float> values;
    const StagedHostFrame frame{ makeConstantExponentFloatFrame(values) };
    RecordingDevice device{ variantTable() };
    recordingAnswers().extraBytes = 1000;
    recordingAnswers().alignment  = 512;
    const PlannedDecode decode =
            valueOf(planDecodeExecution(device, frame.views()));
    std::vector<std::byte> dst(values.size() * sizeof(float));
    device.events.clear();

    ZL_Report const result = launchDecodeInto(
            device.defaultStream(),
            decode,
            frame.chunks_d(),
            dst.data(),
            dst.size());

    ASSERT_FALSE(ZL_isError(result));
    const std::vector<std::string> expected{
        "fork 2",
        "small" + tridsOf(ZL_StandardTransformID_constant_serial, 1)
                + " on branch 0",
        "recorded" + tridsOf(ZL_StandardTransformID_constant_serial, 1)
                + " on branch 1",
        "join 2",
        "recorded" + tridsOf(ZL_StandardTransformID_float_deconstruct, 2),
        "copy 0",
    };
    EXPECT_EQ(device.events, expected);
    ASSERT_EQ(recordingAnswers().scratch_d.size(), 3);
    EXPECT_NE(recordingAnswers().scratch_d[0], recordingAnswers().scratch_d[1]);
}

TEST(DecodeExecutorTest, JoinsTheBranchesWhenABatchThrows)
{
    // A kernel's decode can throw. This fails if the exception skips the
    // join, so branch work can still run after the caller frees the
    // workspace.
    std::vector<float> values;
    const StagedHostFrame frame{ makeConstantExponentFloatFrame(values) };
    RecordingDevice device{ variantTable() };
    const PlannedDecode decode =
            valueOf(planDecodeExecution(device, frame.views()));
    std::vector<std::byte> dst(values.size() * sizeof(float));
    recordingAnswers().throwSmall = true;
    device.events.clear();

    ZL_Report const result = launchDecodeInto(
            device.defaultStream(),
            decode,
            frame.chunks_d(),
            dst.data(),
            dst.size());

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_allocation);
    const std::vector<std::string> expected{
        "fork 2",
        "join 2",
    };
    EXPECT_EQ(device.events, expected);
}

TEST(DecodeExecutorTest, JoinsTheBranchesWhenABatchFails)
{
    // The first batch of a two-batch wave fails. This fails if the executor
    // returns before it joins the branches, or if it launches more work after
    // the failure.
    std::vector<float> values;
    const StagedHostFrame frame{ makeConstantExponentFloatFrame(values) };
    RecordingDevice device{ variantTable() };
    const PlannedDecode decode =
            valueOf(planDecodeExecution(device, frame.views()));
    std::vector<std::byte> dst(values.size() * sizeof(float));
    recordingAnswers().failSmall = true;
    device.events.clear();

    ZL_Report const result = launchDecodeInto(
            device.defaultStream(),
            decode,
            frame.chunks_d(),
            dst.data(),
            dst.size());

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_transform_executionFailure);
    const std::vector<std::string> expected{
        "fork 2",
        "join 2",
    };
    EXPECT_EQ(device.events, expected);
}

TEST(DecodeExecutorTest, MergesTheShardsOfOneWaveAcrossDecodes)
{
    // Two decodes of the frame use the same kernel in each wave. Each batch's
    // scratch holds four descriptors followed, at a 512-byte boundary, by
    // 1000 extra scratch bytes per shard. Fails if decodes launch separately
    // or receive the wrong scratch offset or size.
    std::vector<float> values;
    const StagedHostFrame frame{ makeConstantExponentFloatFrame(values) };
    RecordingDevice device;
    recordingAnswers().extraBytes = 1000;
    recordingAnswers().alignment  = 512;
    const DecodeWithBuffers first{
        frame, valueOf(planDecodeExecution(device, frame.views()))
    };
    const DecodeWithBuffers second{
        frame, valueOf(planDecodeExecution(device, frame.views()))
    };
    const PlannedDecode* const decodes[] = { &first.decode, &second.decode };
    const MergedBatches merged           = valueOf(mergeDecodeShards(decodes));
    const AlignedBuffer scratch{ merged.scratch.bytes,
                                 merged.scratch.alignment };
    const DecodeLaunch launches[] = { first.launch(), second.launch() };
    device.events.clear();

    ZL_Report const result = launchDecodes(
            device.defaultStream(), merged, launches, scratch.span());

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), first.dst.size() + second.dst.size());
    const std::vector<std::string> expected{
        "recorded" + tridsOf(ZL_StandardTransformID_constant_serial, 4),
        "recorded" + tridsOf(ZL_StandardTransformID_float_deconstruct, 4),
        "copy 0",
    };
    EXPECT_EQ(device.events, expected);
    const std::vector<uint64_t> chosenRuns{ 4, 4 };
    EXPECT_EQ(recordingAnswers().chosenRuns, chosenRuns);
    const size_t batchBytes = 512 + 2 * 1000;
    const std::vector<size_t> scratchBytes{ batchBytes, batchBytes };
    EXPECT_EQ(recordingAnswers().scratchBytes, scratchBytes);
    // The second batch starts at the first multiple of 512 after the
    // first one.
    const std::vector<void*> scratch_d{
        scratch.span().data(),
        scratch.span().data() + 2560,
    };
    EXPECT_EQ(recordingAnswers().scratch_d, scratch_d);
}

TEST(DecodeExecutorTest, BindsTheDecodesOnTheExecutor)
{
    // Three decodes bind and describe their shards at the same time on a thread
    // pool. This fails if launchDecodes skips the caller's executor, or if a
    // decode writes into another decode's descriptor slice.
    std::vector<float> values;
    const StagedHostFrame frame{ makeConstantExponentFloatFrame(values) };
    RecordingDevice device;
    const DecodeWithBuffers first{
        frame, valueOf(planDecodeExecution(device, frame.views()))
    };
    const DecodeWithBuffers second{
        frame, valueOf(planDecodeExecution(device, frame.views()))
    };
    const DecodeWithBuffers third{
        frame, valueOf(planDecodeExecution(device, frame.views()))
    };
    const DecodeWithBuffers* const decodes[] = { &first, &second, &third };
    testkit::ThreadPoolExecutor pool{ 3 };
    device.events.clear();

    ZL_Report const result = mergeAndLaunch(
            device.defaultStream(),
            { &first, &second, &third },
            Executor{ pool.executor() });

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    const std::vector<std::string> expected{
        "recorded" + tridsOf(ZL_StandardTransformID_constant_serial, 6),
        "recorded" + tridsOf(ZL_StandardTransformID_float_deconstruct, 6),
        "copy 0",
    };
    EXPECT_EQ(device.events, expected);
    // Each decode has two runs in each wave.
    const std::vector<size_t> ownerOfRun{ 0, 0, 1, 1, 2, 2 };
    ASSERT_EQ(recordingAnswers().outputs.size(), 2);
    EXPECT_EQ(ownersOf(recordingAnswers().outputs[0], decodes), ownerOfRun);
    EXPECT_EQ(ownersOf(recordingAnswers().outputs[1], decodes), ownerOfRun);
}

TEST(DecodeExecutorTest, LaunchesNothingWhenADecodeFailsToDescribe)
{
    // Decode 0 succeeds while decode 1 fails in describe. This fails if the
    // executor checks only the first decode's report, or launches wave 0 after
    // any decode fails to describe.
    std::vector<float> values;
    const StagedHostFrame frame{ makeConstantExponentFloatFrame(values) };
    RecordingDevice device;
    const DecodeWithBuffers first{
        frame, valueOf(planDecodeExecution(device, frame.views()))
    };
    const DecodeWithBuffers second{
        frame, valueOf(planDecodeExecution(device, frame.views()))
    };
    recordingAnswers().failDescribeBuffers = {
        second.output_d,
        second.workspace.span(),
    };
    device.events.clear();

    ZL_Report const result =
            mergeAndLaunch(device.defaultStream(), { &first, &second });

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_transform_executionFailure);
    EXPECT_TRUE(device.events.empty());
}

TEST(DecodeExecutorTest, RejectsAnAlignmentThatIsNotAPowerOfTwo)
{
    // The executor places descriptors and scratch with bit masks. This fails if
    // mergeDecodeShards accepts a non-power-of-two alignment from choose.
    std::vector<float> values;
    const StagedHostFrame frame{ makeConstantExponentFloatFrame(values) };
    RecordingDevice device;
    const PlannedDecode decode =
            valueOf(planDecodeExecution(device, frame.views()));
    const PlannedDecode* const decodes[] = { &decode };
    recordingAnswers().alignment         = 24;

#if ZL_ENABLE_ASSERT
    EXPECT_DEATH(
            (void)mergeDecodeShards(decodes),
            "an alignment that is not a power of two");
#else
    Result<MergedBatches> const merged = mergeDecodeShards(decodes);
    EXPECT_EQ(ZL_errorCode(merged.report()), ZL_ErrorCode_logicError);
#endif
}

TEST(DecodeExecutorTest, KeepsEachKernelOfAWaveInItsOwnMergedBatch)
{
    // A codec's variants can need different kernels. The constant runs of
    // each decode differ only in size, so a size rule stands in for a variant
    // in the codec header. This fails if runs of different kernels share
    // a batch, share scratch, or skip stream fork/join.
    std::vector<float> values;
    const StagedHostFrame frame{ makeConstantExponentFloatFrame(values) };
    RecordingDevice device{ variantTable() };
    const DecodeWithBuffers first{
        frame, valueOf(planDecodeExecution(device, frame.views()))
    };
    const DecodeWithBuffers second{
        frame, valueOf(planDecodeExecution(device, frame.views()))
    };
    device.events.clear();

    ZL_Report const result =
            mergeAndLaunch(device.defaultStream(), { &first, &second });

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    const std::vector<std::string> expected{
        "fork 2",
        "small" + tridsOf(ZL_StandardTransformID_constant_serial, 2)
                + " on branch 0",
        "recorded" + tridsOf(ZL_StandardTransformID_constant_serial, 2)
                + " on branch 1",
        "join 2",
        "recorded" + tridsOf(ZL_StandardTransformID_float_deconstruct, 4),
        "copy 0",
    };
    EXPECT_EQ(device.events, expected);
    ASSERT_EQ(recordingAnswers().scratch_d.size(), 3);
    EXPECT_NE(recordingAnswers().scratch_d[0], recordingAnswers().scratch_d[1]);
}

TEST(DecodeExecutorTest, RejectsAScratchBufferThatIsTooSmall)
{
    // This fails if launchDecodes accepts scratch smaller than merged.scratch
    // or a null non-empty scratch span, or enqueues work before checking it.
    std::vector<float> values;
    const StagedHostFrame frame{ makeConstantExponentFloatFrame(values) };
    RecordingDevice device;
    const DecodeWithBuffers only{
        frame, valueOf(planDecodeExecution(device, frame.views()))
    };
    const PlannedDecode* const decodes[] = { &only.decode };
    const MergedBatches merged           = valueOf(mergeDecodeShards(decodes));
    const AlignedBuffer scratch{ merged.scratch.bytes - 1,
                                 merged.scratch.alignment };
    const DecodeLaunch launches[]  = { only.launch() };
    std::byte* const nullScratch_d = nullptr;
    device.events.clear();

    EXPECT_EQ(
            ZL_errorCode(launchDecodes(
                    device.defaultStream(), merged, launches, scratch.span())),
            ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(
            ZL_errorCode(launchDecodes(
                    device.defaultStream(),
                    merged,
                    launches,
                    { nullScratch_d, merged.scratch.bytes })),
            ZL_ErrorCode_parameter_invalid);
    EXPECT_TRUE(device.events.empty());
}

TEST(DecodeExecutorTest, EmptyBatchSkipsDescriptorPaddingAndDeviceLaunch)
{
    // Wave 0 has 32 descriptor bytes; wave 1 measures 0 descriptors and chooses
    // alignment 2^63. This fails if placeShards pads host descriptors for the
    // empty batch, or if launchBatch invokes the kernel for empty descriptors.
    constexpr DecodeKernel kEmptyHugeAlign{
        .name    = "empty.huge_align",
        .accepts = acceptsRecorded,
        .measure =
                [](poly::span<const CodecRunInfo>, ShardMeasure& measure) {
                    measure = {};
                    return ZL_returnSuccess();
                },
        .choose =
                [](poly::span<const ShardMeasure>, BatchChoices& choices) {
                    choices = {
                        .descriptorSize = sizeof(RecordedDescriptor),
                        .alignment = size_t{ 1 } << (sizeof(size_t) * 8 - 1),
                    };
                    return ZL_returnSuccess();
                },
        .describe = describeRecorded,
        .launch   = launchRecorded,
    };
    DecodeKernelTable table{};
    table[ZL_StandardTransformID_constant_serial]   = { kRecorded };
    table[ZL_StandardTransformID_float_deconstruct] = { kEmptyHugeAlign };

    std::vector<float> values;
    const StagedHostFrame frame{ makeConstantExponentFloatFrame(values) };
    RecordingDevice device{ std::move(table) };
    const DecodeWithBuffers only{
        frame, valueOf(planDecodeExecution(device, frame.views()))
    };
    device.events.clear();

    ZL_Report const result = mergeAndLaunch(device.defaultStream(), { &only });

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    const std::vector<std::string> expected{
        "recorded" + tridsOf(ZL_StandardTransformID_constant_serial, 2),
        "copy 0",
    };
    EXPECT_EQ(device.events, expected);
}

TEST(DecodeExecutorTest, PlanningRejectsARunThatNoKernelAccepts)
{
    // A caller falls back to the CPU on this error, before it allocates. This
    // fails if planning succeeds, or measures a rejected run.
    std::vector<float> values;
    const StagedHostFrame frame{ makeConstantExponentFloatFrame(values) };
    RecordingDevice device;
    recordingAnswers().accepts = false;

    Result<PlannedDecode> const decode =
            planDecodeExecution(device, frame.views());

    EXPECT_EQ(
            ZL_errorCode(decode.report()),
            ZL_ErrorCode_temporaryLibraryLimitation);
    EXPECT_TRUE(device.events.empty());
}

TEST(DecodeExecutorTest, PlanningRejectsACodecThatTheDeviceLacks)
{
    // float_deconstruct runs in the second wave. This fails if planning checks
    // only the first wave, or leaves the check to launchDecodes.
    std::vector<float> values;
    const StagedHostFrame frame{ makeConstantExponentFloatFrame(values) };
    RecordingDevice device{ tableOf(
            kRecorded, ZL_StandardTransformID_float_deconstruct) };

    Result<PlannedDecode> const decode =
            planDecodeExecution(device, frame.views());

    EXPECT_EQ(
            ZL_errorCode(decode.report()),
            ZL_ErrorCode_temporaryLibraryLimitation);
}

TEST(DecodeExecutorTest, PlansAStoredFrameOnADeviceWithNoKernels)
{
    // A stored frame runs no codec. This fails if planning asks the device for
    // a kernel that the decode does not run.
    const std::string values(5000, 'x');
    const StagedHostFrame frame{ makeStoredSerialFrame(values) };
    const std::unique_ptr<Device> device = testkit::makeHostMemoryDevice();

    Result<PlannedDecode> const decode =
            planDecodeExecution(*device, frame.views());

    EXPECT_FALSE(decode.isError());
}

TEST(DecodeExecutorTest, CopiesAStoredOutputIntoTheDestination)
{
    // This fails if a stored final output does not reach the caller's buffer.
    std::string values(5000, '\0');
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<char>(i * 31);
    }
    const StagedHostFrame frame{ makeStoredSerialFrame(values) };
    RecordingDevice device;
    const PlannedDecode decode =
            valueOf(planDecodeExecution(device, frame.views()));
    std::string dst(values.size(), '\0');

    ZL_Report const result = launchDecodeInto(
            device.defaultStream(),
            decode,
            frame.chunks_d(),
            dst.data(),
            dst.size());

    ASSERT_FALSE(ZL_isError(result));
    EXPECT_EQ(ZL_validResult(result), values.size());
    EXPECT_EQ(dst, values);
}

TEST(DecodeExecutorTest, DecodesACopyOfTheChunksAtOtherAddresses)
{
    // The plan holds offsets, not addresses. This fails if launchDecode reads a
    // stored stream from the chunks that were planned instead of the chunks
    // it receives.
    std::string values(5000, '\0');
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<char>(i * 31);
    }
    const StagedHostFrame frame{ makeStoredSerialFrame(values) };
    RecordingDevice device;
    const PlannedDecode decode =
            valueOf(planDecodeExecution(device, frame.views()));

    std::vector<std::byte> copy(frame.frame().begin(), frame.frame().end());
    const auto* const valuesBegin =
            reinterpret_cast<const std::byte*>(values.data());
    const auto stored = std::search(
            copy.begin(), copy.end(), valuesBegin, valuesBegin + values.size());
    ASSERT_NE(stored, copy.end());
    std::string changed(values.rbegin(), values.rend());
    std::memcpy(&*stored, changed.data(), changed.size());
    std::vector<const void*> copyChunks_d;
    for (const void* chunk_d : frame.chunks_d()) {
        copyChunks_d.push_back(
                copy.data()
                + (static_cast<const std::byte*>(chunk_d)
                   - frame.frame().data()));
    }
    std::string dst(values.size(), '\0');

    ZL_Report const result = launchDecodeInto(
            device.defaultStream(),
            decode,
            copyChunks_d,
            dst.data(),
            dst.size());

    ASSERT_FALSE(ZL_isError(result));
    EXPECT_EQ(dst, changed);
}

TEST(DecodeExecutorTest, RejectsTheWrongNumberOfChunkAddresses)
{
    // This fails if launchDecode binds a chunk that has no address.
    const std::string values(5000, 'x');
    const StagedHostFrame frame{ makeStoredSerialFrame(values) };
    RecordingDevice device;
    const PlannedDecode decode =
            valueOf(planDecodeExecution(device, frame.views()));
    std::string dst(values.size(), '\0');

    ZL_Report const result = launchDecodeInto(
            device.defaultStream(), decode, {}, dst.data(), dst.size());

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
    EXPECT_TRUE(device.events.empty());
}

TEST(DecodeExecutorTest, RejectsADestinationThatIsTooSmall)
{
    // This fails if a decode starts that cannot fit in the caller's buffer.
    const std::string values(5000, 'x');
    const StagedHostFrame frame{ makeStoredSerialFrame(values) };
    RecordingDevice device;
    const PlannedDecode decode =
            valueOf(planDecodeExecution(device, frame.views()));
    std::string dst(values.size() - 1, '\0');

    ZL_Report const result = launchDecodeInto(
            device.defaultStream(),
            decode,
            frame.chunks_d(),
            dst.data(),
            dst.size());

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_dstCapacity_tooSmall);
    EXPECT_TRUE(device.events.empty());
}

TEST(DecodeExecutorTest, RejectsAMisalignedDestination)
{
    // Core requires a float output buffer to be 4-byte aligned. This fails if a
    // misaligned buffer reaches the device, or if the error names a missing
    // kernel instead of the caller's buffer.
    std::vector<float> values;
    const StagedHostFrame frame{ makeConstantExponentFloatFrame(values) };
    RecordingDevice device;
    const PlannedDecode decode =
            valueOf(planDecodeExecution(device, frame.views()));
    std::vector<std::byte> dst(values.size() * sizeof(float) + 1);
    device.events.clear();

    ZL_Report const result = launchDecodeInto(
            device.defaultStream(),
            decode,
            frame.chunks_d(),
            dst.data() + 1,
            dst.size() - 1);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
    EXPECT_TRUE(device.events.empty());
}

} // namespace
} // namespace openzl::gpu
