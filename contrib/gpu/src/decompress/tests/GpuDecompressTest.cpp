// Copyright (c) Meta Platforms, Inc. and affiliates.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "contrib/gpu/src/codecs/zstd/tests/zstd_test_frames.h"
#include "contrib/gpu/src/common/failure_report.hpp"
#include "contrib/gpu/src/decompress/gpu_decompress.h"
#include "contrib/gpu/src/decompress/gpu_decompress.hpp"
#include "contrib/gpu/src/device/backend.hpp"
#include "contrib/gpu/src/device/platform.hpp"
#include "contrib/gpu/testkit/frame_factory.h"
#include "contrib/gpu/testkit/frame_verifier.h"
#include "contrib/gpu/testkit/host_frame.h"
#include "contrib/gpu/testkit/host_memory_backend.h"
#include "contrib/gpu/testkit/jump_table_frame.h"
#include "contrib/gpu/testkit/multichunk_frame.h"
#include "contrib/gpu/testkit/thread_pool_executor.h"
#include "openzl/common/errors_internal.h"
#include "openzl/common/operation_context.h"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/decompress/dctx2.h"
#include "openzl/openzl.hpp"
#include "openzl/shared/mem.h"
#include "openzl/shared/xxhash.h"
#include "openzl/zl_decompress.h"
#include "openzl/zl_version.h"

namespace openzl {
namespace tests {
namespace {

constexpr size_t kEltsPerChunk = 20000;

/** A test device backed by host memory; these tests run without a GPU. */
gpu::Device& hostDevice()
{
    static const std::unique_ptr<gpu::Device> device =
            gpu::testkit::makeHostMemoryDevice();
    return *device;
}

gpu::Stream hostStream()
{
    return hostDevice().unboundStream();
}

/// A failure word in host memory, which a host memory device uses as device
/// memory, for decodes whose kernels never set it.
uint64_t* failureWord()
{
    static uint64_t word = 0;
    return &word;
}

/// A frame status array for the tests that do not read it. The test devices
/// use host memory as device memory.
uint32_t* frameStatuses()
{
    static uint32_t statuses[4096] = {};
    return statuses;
}

/// Status outputs for the tests that read neither buffer.
ZL_GPU_DecodeStatus statusOutputs()
{
    return { .failure_d = failureWord(), .frameStatuses_d = frameStatuses() };
}

/// The checksum kernel of a device whose uploads move no bytes: its device
/// copies are unset, so it checks nothing.
gpu::DecodeKernel skippedChecksumKernel()
{
    return {
        .name    = "checksum.skipped",
        .accepts = [](const gpu::CodecRunInfo&) { return false; },
        .measure =
                [](poly::span<const gpu::CodecRunInfo> runs,
                   gpu::ShardMeasure& measure) {
                    measure         = {};
                    measure.scratch = { .numDescriptors = runs.size() };
                    return ZL_returnSuccess();
                },
        .choose =
                [](poly::span<const gpu::ShardMeasure>,
                   gpu::BatchChoices& choices) {
                    choices                = {};
                    choices.descriptorSize = sizeof(gpu::ChecksumDescriptor);
                    choices.alignment      = alignof(gpu::ChecksumDescriptor);
                    return ZL_returnSuccess();
                },
        .describe = [](const gpu::BatchChoices&,
                       poly::span<const gpu::BoundCodecRun>,
                       poly::span<std::byte>) { return ZL_returnSuccess(); },
        .launch = [](const gpu::BatchChoices&,
                     poly::span<const std::byte>,
                     void*,
                     size_t,
                     gpu::FailureOutputs,
                     void*) { return ZL_returnSuccess(); },
    };
}

struct CountingState {
    size_t allocations                 = 0;
    size_t frees                       = 0;
    size_t uploads                     = 0;
    size_t gathers                     = 0;
    size_t statusInitializations       = 0;
    size_t lastAllocatedSize           = 0;
    bool gatherSupported               = true;
    mutable size_t failedGatherQueries = 0;
    mutable size_t gatherQueries       = 0;
    void* lastFreeStream               = nullptr;
    bool movesBytes                    = false;
};

class CountingPlatform : public gpu::Platform {
   public:
    explicit CountingPlatform(std::shared_ptr<CountingState> state) noexcept
            : state_(std::move(state))
    {
    }

    ZL_Report allocate(size_t size, size_t alignment, void*, void*& ptr_d)
            override
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        ++state_->allocations;
        state_->lastAllocatedSize = size;
        if (size == 0) {
            ptr_d = nullptr;
            return ZL_returnSuccess();
        }
        // glibc malloc aligns only to 16 bytes, and the callers check the
        // alignment that they ask for.
        const size_t padded = (size + alignment - 1) / alignment * alignment;
        ZL_ERR_IF_LT(padded, size, allocation);
        void* const allocated_d = std::aligned_alloc(alignment, padded);
        ZL_ERR_IF_NULL(allocated_d, allocation);
        // A content check can hash an output that a stub kernel does not
        // write. Zeroed memory makes that hash the same in every run.
        std::memset(allocated_d, 0, padded);
        ptr_d = allocated_d;
        return ZL_returnSuccess();
    }

    void deallocate(void* ptr_d, void* native) noexcept override
    {
        ++state_->frees;
        state_->lastFreeStream = native;
        std::free(ptr_d);
    }

    ZL_Report copyDeviceToDevice(
            poly::span<const gpu::DeviceToDeviceCopy> copies,
            void*) override
    {
        for (const gpu::DeviceToDeviceCopy& copy : copies) {
            if (state_->movesBytes && copy.size != 0) {
                std::memcpy(copy.dst_d, copy.src_d, copy.size);
            }
        }
        return ZL_returnSuccess();
    }

    ZL_Report copyHostToDevice(
            poly::span<const gpu::HostToDeviceCopy> copies,
            void*) override
    {
        state_->uploads += copies.size();
        for (const gpu::HostToDeviceCopy& copy : copies) {
            if (state_->movesBytes && !copy.src_h.empty()) {
                std::memcpy(copy.dst_d, copy.src_h.data(), copy.src_h.size());
            }
        }
        return ZL_returnSuccess();
    }

   private:
    std::shared_ptr<CountingState> state_;
};

class CountingBackend final : public gpu::Backend {
   public:
    CountingBackend(
            std::shared_ptr<CountingState> state,
            std::unique_ptr<gpu::Platform> platform) noexcept
            : gpu::Backend(std::move(platform)), state_(std::move(state))
    {
    }

   protected:
    ZL_Report doInitializeDecodeStatuses(
            const gpu::FailureOutputs& failure,
            poly::span<const uint32_t> frameStatuses_h,
            uint64_t planningFailure,
            void*,
            size_t numFrames) override
    {
        ++state_->statusInitializations;
        gpu::initializeStatusesOnHost(
                failure,
                frameStatuses_h.empty() ? nullptr : frameStatuses_h.data(),
                numFrames,
                planningFailure);
        return ZL_returnSuccess();
    }

    ZL_Report doFinishDecodeStatuses(
            const gpu::FailureOutputs& failure,
            void*,
            size_t numFrames) override
    {
        gpu::finishStatusesOnHost(failure, numFrames);
        return ZL_returnSuccess();
    }

    ZL_Report doCanGatherJumpTables() const override
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        ++state_->gatherQueries;
        if (state_->failedGatherQueries > 0) {
            --state_->failedGatherQueries;
            ZL_ERR(GENERIC, "The test device fails the gather query");
        }
        return ZL_returnValue(state_->gatherSupported ? 1 : 0);
    }

    ZL_Report doGatherJumpTables(
            gpu::jump_table::GatherMode,
            poly::span<const gpu::jump_table::GatherFrame>,
            poly::span<const gpu::jump_table::GatherRange>,
            uint64_t,
            gpu::GatheredJumpTables&,
            void*) override
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        ++state_->gathers;
        ZL_ERR(temporaryLibraryLimitation, "This test device gathers nothing");
    }

   private:
    std::shared_ptr<CountingState> state_;
};

/// A device over host memory that counts its allocations, frees, uploads, and
/// gathers, and keeps the native stream of its last free. Owns a concrete
/// @c gpu::Device by composition rather than inheritance because @c gpu::Device
/// is final and non-polymorphic.
class CountingDevice {
   public:
    explicit CountingDevice(
            gpu::DecodeKernelTable kernels = {},
            bool movesBytes                = false)
            : CountingDevice(
                      std::make_shared<CountingState>(),
                      std::move(kernels),
                      movesBytes)
    {
    }

    CountingDevice(const CountingDevice&)            = delete;
    CountingDevice& operator=(const CountingDevice&) = delete;
    CountingDevice(CountingDevice&&)                 = delete;
    CountingDevice& operator=(CountingDevice&&)      = delete;
    ~CountingDevice()                                = default;

    /// A device that moves bytes checks checksums in host memory.
    static gpu::DeviceKernelTable countingKernelTable(
            gpu::DecodeKernelTable decode,
            bool movesBytes)
    {
        gpu::DeviceKernelTable kernels{ .decode = std::move(decode) };
        for (const auto [kind, code] :
             { std::pair{ gpu::UtilityKernel::compressedChecksum,
                          ZL_ErrorCode_compressedChecksumWrong },
               std::pair{ gpu::UtilityKernel::contentChecksum,
                          ZL_ErrorCode_contentChecksumWrong } }) {
            kernels[kind] = movesBytes ? gpu::testkit::hostChecksumKernel(code)
                                       : skippedChecksumKernel();
        }
        return kernels;
    }

    operator gpu::Device&() noexcept
    {
        return *device_;
    }

    gpu::Stream unboundStream() const noexcept
    {
        return device_->unboundStream();
    }

    gpu::Result<gpu::Stream> bindStream(void* native) const
    {
        return device_->bindStream(native);
    }

    /// Transfers ownership of the concrete @c gpu::Device into a C handle while
    /// keeping @c state_ alive for counter inspection.
    std::unique_ptr<gpu::Device> takeDevice() noexcept
    {
        return std::move(device_);
    }

    size_t& allocations;
    size_t& frees;
    size_t& uploads;
    size_t& gathers;
    size_t& statusInitializations;
    size_t& lastAllocatedSize;
    bool& gatherSupported;
    size_t& failedGatherQueries;
    size_t& gatherQueries;
    void*& lastFreeStream;
    const bool movesBytes;

   protected:
    CountingDevice(
            std::shared_ptr<CountingState> state,
            std::unique_ptr<gpu::Platform> platform,
            gpu::DeviceId id,
            gpu::DecodeKernelTable kernels,
            bool movesBytes)
            : allocations(state->allocations),
              frees(state->frees),
              uploads(state->uploads),
              gathers(state->gathers),
              statusInitializations(state->statusInitializations),
              lastAllocatedSize(state->lastAllocatedSize),
              gatherSupported(state->gatherSupported),
              failedGatherQueries(state->failedGatherQueries),
              gatherQueries(state->gatherQueries),
              lastFreeStream(state->lastFreeStream),
              movesBytes(movesBytes),
              state_(std::move(state)),
              device_(std::make_unique<gpu::Device>(
                      std::make_unique<CountingBackend>(
                              state_,
                              std::move(platform)),
                      id,
                      countingKernelTable(std::move(kernels), movesBytes)))
    {
        state_->movesBytes = movesBytes;
    }

   private:
    CountingDevice(
            std::shared_ptr<CountingState> state,
            gpu::DecodeKernelTable kernels,
            bool movesBytes)
            : CountingDevice(
                      state,
                      std::make_unique<CountingPlatform>(state),
                      gpu::DeviceId{},
                      std::move(kernels),
                      movesBytes)
    {
    }

    std::shared_ptr<CountingState> state_;
    std::unique_ptr<gpu::Device> device_;
};

/// A per-call device memory provider, and the device addresses of the blocks
/// that a decode acquires from it and releases to it, in call order.
class RecordingProvider final : public gpu::DeviceMemoryProvider {
   public:
    std::vector<std::byte*> acquired;
    std::vector<std::byte*> released;

    ZL_Report acquire(
            const gpu::Stream& stream,
            size_t size,
            size_t alignment,
            std::byte*& block_d) override
    {
        const ZL_Report result =
                block_.acquire(stream, size, alignment, block_d);
        if (!ZL_isError(result)) {
            acquired.push_back(block_d);
        }
        return result;
    }

    void release(const gpu::Stream& stream, std::byte* block_d) noexcept
            override
    {
        released.push_back(block_d);
        block_.release(stream, block_d);
    }

   private:
    gpu::PerCallDeviceMemoryProvider block_;
};

/// A device memory provider that records the size of each request and gives
/// no memory, for a decode that must not call it.
class NoMemoryProvider final : public gpu::DeviceMemoryProvider {
   public:
    std::vector<size_t> requestedSizes;
    size_t releases = 0;

    ZL_Report acquire(const gpu::Stream&, size_t size, size_t, std::byte*&)
            override
    {
        requestedSizes.push_back(size);
        return ZL_returnError(ZL_ErrorCode_allocation);
    }

    void release(const gpu::Stream&, std::byte*) noexcept override
    {
        ++releases;
    }
};

/// A C memory provider over host memory, for a host memory device, that
/// counts its calls and keeps the arguments of its last calls.
struct CountingCProvider {
    size_t allocations   = 0;
    size_t releases      = 0;
    bool failAllocations = false;
    /// Bytes that each returned address lies past an aligned address.
    size_t misalignment                  = 0;
    ZL_GPU_MemoryKind lastAllocationKind = ZL_GPU_MemoryKind_device;
    ZL_GPU_MemoryKind lastReleaseKind    = ZL_GPU_MemoryKind_device;
    void* lastAllocationStream           = nullptr;
    void* lastReleaseStream              = nullptr;
    /// The device addresses that @c allocate returned and that @c release
    /// received, in call order.
    std::vector<void*> allocated;
    std::vector<void*> released;
    /// Calls of the free function of the opaque pointer.
    size_t opaqueFrees = 0;

    static void* allocate(
            void* opaque,
            ZL_GPU_MemoryKind kind,
            size_t size,
            size_t alignment,
            void* stream) noexcept
    {
        auto& self = *static_cast<CountingCProvider*>(opaque);
        ++self.allocations;
        self.lastAllocationKind   = kind;
        self.lastAllocationStream = stream;
        if (self.failAllocations) {
            return nullptr;
        }
        const size_t padded   = size + self.misalignment;
        void* const aligned_d = std::aligned_alloc(
                alignment, (padded + alignment - 1) / alignment * alignment);
        if (aligned_d == nullptr) {
            return nullptr;
        }
        void* const block_d =
                static_cast<std::byte*>(aligned_d) + self.misalignment;
        self.allocated.push_back(block_d);
        return block_d;
    }

    static void release(
            void* opaque,
            ZL_GPU_MemoryKind kind,
            void* ptr,
            void* stream) noexcept
    {
        auto& self = *static_cast<CountingCProvider*>(opaque);
        ++self.releases;
        self.lastReleaseKind   = kind;
        self.lastReleaseStream = stream;
        self.released.push_back(ptr);
        std::free(static_cast<std::byte*>(ptr) - self.misalignment);
    }

    static void freeOpaque(void* freeOpaquePtr, void* ptr) noexcept
    {
        auto& self = *static_cast<CountingCProvider*>(freeOpaquePtr);
        EXPECT_EQ(ptr, &self);
        ++self.opaqueFrees;
    }

    ZL_GPU_MemoryProviderDesc desc()
    {
        return { .opaque   = { .ptr           = this,
                               .freeOpaquePtr = this,
                               .freeFn        = &CountingCProvider::freeOpaque },
                 .allocate = &CountingCProvider::allocate,
                 .release  = &CountingCProvider::release };
    }
};

/// Owns a @c ZL_GPU_MemoryProvider.
using MemoryProviderPtr = std::unique_ptr<
        ZL_GPU_MemoryProvider,
        decltype(&ZL_GPU_MemoryProvider_free)>;

MemoryProviderPtr makeProvider(ZL_GPU_MemoryProvider* provider)
{
    return { provider, &ZL_GPU_MemoryProvider_free };
}

std::string makeTwoChunkFrameWithMultiCodecChunk()
{
    std::vector<int32_t> values(2 * kEltsPerChunk);
    for (size_t i = 0; i < kEltsPerChunk; ++i) {
        values[i]                 = static_cast<int32_t>(i % 8);
        values[kEltsPerChunk + i] = static_cast<int32_t>(i) * 3;
    }

    const Input input =
            Input::refNumeric<int32_t>(values.data(), values.size());
    Compressor compressor;
    const GraphID bitpack      = graphs::Bitpack{}();
    const GraphID deltaToStore = ZL_Compressor_registerStaticGraph_fromNode1o(
            compressor.get(), nodes::DeltaInt::node, graphs::Store{}());
    return gpu::testkit::makeMultiChunkFrame(
            compressor,
            {
                    gpu::testkit::ChunkSpec{ kEltsPerChunk, bitpack },
                    gpu::testkit::ChunkSpec{ kEltsPerChunk, deltaToStore },
            },
            input);
}

std::string makeLegacyFrame()
{
    const std::string input(1000, 'x');
    Compressor compressor;
    compressor.selectStartingGraph(graphs::Store{}());

    CCtx cctx;
    cctx.refCompressor(compressor);
    cctx.setParameter(CParam::FormatVersion, ZL_CHUNK_VERSION_MIN - 1);
    return cctx.compressOne(Input::refSerial(input));
}

poly::span<const std::byte> bytes(const std::string& frame)
{
    return {
        reinterpret_cast<const std::byte*>(frame.data()),
        frame.size(),
    };
}

/// What one call on the host device says about one host frame. Each status
/// starts as a value that the call never writes, so a test sees an entry that
/// the call leaves unwritten.
struct OneFrameOutcome {
    ZL_Report result     = ZL_returnSuccess();
    uint64_t failure     = 0;
    uint32_t frameStatus = UINT32_MAX;
    uint32_t cpuFallback = UINT32_MAX;
};

/// Decodes the host frame @p frame into @p dst_d with one call.
OneFrameOutcome decodeOneFrame(
        const std::string& frame,
        poly::span<std::byte> dst_d)
{
    const ZL_GPU_Frame source = gpu::testkit::hostFrame(bytes(frame));
    OneFrameOutcome outcome;
    gpu::DCtx dctx;
    EXPECT_FALSE(ZL_isError(dctx.refDevice(hostDevice())));
    outcome.result = dctx.decompress(
            { &dst_d, 1 },
            {},
            ZL_GPU_DecodeStatus{ .failure_d       = &outcome.failure,
                                 .frameStatuses_d = &outcome.frameStatus,
                                 .cpuFallback_h   = &outcome.cpuFallback },
            { &source, 1 },
            nullptr);
    return outcome;
}

/// Decodes the host frame @p frame into a buffer of @p capacity bytes.
OneFrameOutcome decodeOneFrame(const std::string& frame, size_t capacity)
{
    std::string output(capacity, 'z');
    return decodeOneFrame(
            frame,
            { reinterpret_cast<std::byte*>(output.data()), output.size() });
}

TEST(GPUDecompressTest, ViewOfGivesThePlannerEveryFieldOfTheChunk)
{
    // The planner rejects chunks of more than one frame by frameIndex. This
    // fails if a view leaves out the chunk's frame, or points at other data.
    gpu::PreparedGPUChunk chunk{
        .chunk              = { .frameIdx = 2 },
        .dctx               = openzl::DCtx{},
        .transformHeaders_h = std::vector<std::byte>(3),
    };
    chunk.streamPlanningBytes_h.resize(2);

    const gpu::PreparedGpuChunkView view = gpu::viewOf(chunk);

    EXPECT_EQ(view.dctx, chunk.dctx->get());
    EXPECT_EQ(view.transformHeaders_h.data(), chunk.transformHeaders_h.data());
    EXPECT_EQ(view.transformHeaders_h.size(), 3);
    EXPECT_EQ(view.frameIndex, 2);
    EXPECT_EQ(
            view.streamPlanningBytes_h.data(),
            chunk.streamPlanningBytes_h.data());
    EXPECT_EQ(view.streamPlanningBytes_h.size(), 2);
}

TEST(GPUDecompressTest, StagesNoPlanningBytesWithoutACodecThatReadsThem)
{
    // A stored stream needs no planning bytes when no codec planner reads it.
    // This fails if preparation copies bytes that no planner asked for.
    const std::string input(5000, 'x');
    Compressor compressor;
    compressor.selectStartingGraph(graphs::Store{}());
    CCtx cctx;
    cctx.refCompressor(compressor);
    cctx.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const std::string frame = cctx.compressOne(Input::refSerial(input));
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed)));

    gpu::DCtxPool pool;
    gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepared =
            gpu::prepareChunksForPlanning(parsed, pool);

    ASSERT_FALSE(prepared.isError());
    ASSERT_EQ(prepared.value().size(), 1);
    EXPECT_TRUE(prepared.value()[0].planningBytesStorage_h.empty());
    EXPECT_TRUE(prepared.value()[0].streamPlanningBytes_h.empty());
}

TEST(GPUDecompressTest, ParseFramesEnumeratesEveryChunk)
{
    // This test verifies that one frame produces an ordered descriptor for
    // every chunk; it fails if enumeration skips a chunk or miscomputes a
    // chunk offset, frame-header association, or chunk boundary. The second
    // chunk uses two codecs so its formal header exercises multiple decoder
    // nodes.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    const std::vector<std::vector<uint32_t>> codecsPerChunk =
            gpu::testkit::standardCodecsPerChunk(frame);
    ASSERT_EQ(codecsPerChunk.size(), 2);
    EXPECT_EQ(codecsPerChunk[0].size(), 1);
    EXPECT_EQ(codecsPerChunk[1].size(), 2);
    gpu::ParsedFrames parsed;

    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed)));
    ASSERT_EQ(parsed.chunks.size(), 2);
    ASSERT_EQ(parsed.frames.size(), 1);

    ZL_Report const headerResult = ZL_getHeaderSize(frame.data(), frame.size());
    ASSERT_FALSE(ZL_isError(headerResult));
    size_t const frameHeaderSize = ZL_validResult(headerResult);
    EXPECT_EQ(parsed.frames[0].frameHeaderSize, frameHeaderSize);
    EXPECT_EQ(parsed.frames[0].frameSize, frame.size());

    size_t chunkOffset = frameHeaderSize;
    for (const gpu::GPUChunk& chunk : parsed.chunks) {
        EXPECT_EQ(chunk.frameIdx, 0);
        EXPECT_EQ(chunk.chunkOffset, chunkOffset);
        EXPECT_GT(chunk.chunkHeaderSize, 0);
        EXPECT_LE(chunk.chunkHeaderSize, chunk.chunkSize);
        chunkOffset += chunk.chunkSize;
    }
    ASSERT_EQ(chunkOffset + 1, frame.size());
    EXPECT_EQ(frame[chunkOffset], '\0');
}

TEST(GPUDecompressTest, ParseFramesAppendsToExistingBatch)
{
    // This test verifies that frames can be parsed into one batch across
    // repeated calls; it fails if a later frame replaces earlier descriptors
    // or its chunks reference the wrong frame index.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    gpu::ParsedFrames parsed;

    ZL_Report const firstResult =
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed);
    ASSERT_FALSE(ZL_isError(firstResult));
    ZL_Report const secondResult =
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed);
    ASSERT_FALSE(ZL_isError(secondResult));

    ASSERT_EQ(parsed.frames.size(), 2);
    ASSERT_EQ(parsed.chunks.size(), 4);
    EXPECT_EQ(parsed.chunks[0].frameIdx, 0);
    EXPECT_EQ(parsed.chunks[1].frameIdx, 0);
    EXPECT_EQ(parsed.chunks[2].frameIdx, 1);
    EXPECT_EQ(parsed.chunks[3].frameIdx, 1);

    ZL_Report const headerResult = ZL_getHeaderSize(frame.data(), frame.size());
    ASSERT_FALSE(ZL_isError(headerResult));
    size_t const frameHeaderSize = ZL_validResult(headerResult);
    EXPECT_EQ(parsed.chunks[0].chunkOffset, frameHeaderSize);
    EXPECT_EQ(parsed.chunks[2].chunkOffset, frameHeaderSize);
}

TEST(GPUDecompressTest, ParseFramesRecordsTheCallersBytes)
{
    // A host frame needs no second copy. This fails if the frame's host range
    // is not all of the caller's bytes, or if the frame gets a device copy.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    gpu::ParsedFrames parsed;

    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed)));

    ASSERT_EQ(parsed.frames.size(), 1);
    const gpu::ParsedFrame& parsedFrame = parsed.frames[0];
    ASSERT_EQ(parsedFrame.ranges_h.size(), 1);
    EXPECT_EQ(parsedFrame.ranges_h[0].offset, 0);
    EXPECT_EQ(parsedFrame.ranges_h[0].bytes_h.data(), bytes(frame).data());
    EXPECT_EQ(parsedFrame.ranges_h[0].bytes_h.size(), frame.size());
    EXPECT_EQ(parsedFrame.src_d, nullptr);
    EXPECT_TRUE(parsed.owned_h.empty());
}

TEST(GPUDecompressTest, ParseFramesPlansADeviceFrameFromItsJumpTable)
{
    // Planning reads only the bytes that the fetch gathers, and the decode
    // reads the device copy. This fails if the frame keeps its trailer, loses
    // its device copy, or comes to the host whole, or if preparation for
    // planning needs a byte that the fetch did not gather.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    {
        size_t bytesToHost = 0;
        const std::unique_ptr<gpu::Device> device =
                gpu::testkit::makeHostMemoryDevice(nullptr, &bytesToHost);
        ASSERT_NE(device, nullptr);
        const std::string src = gpu::testkit::withJumpTable(frame);
        const ZL_GPU_Frame source{
            .src_d   = src.data(),
            .src_h   = nullptr,
            .srcSize = src.size(),
        };
        gpu::ParsedFrames parsed;

        ASSERT_FALSE(ZL_isError(
                gpu::parseFrames(
                        device->unboundStream(), { &source, 1 }, parsed)));

        ASSERT_EQ(parsed.frames.size(), 1);
        const gpu::ParsedFrame& parsedFrame = parsed.frames[0];
        EXPECT_EQ(parsedFrame.status, 0u);
        EXPECT_EQ(parsedFrame.src_d, bytes(src).data());
        EXPECT_EQ(parsedFrame.frameSize, frame.size());
        EXPECT_TRUE(parsedFrame.fromJumpTable);
        EXPECT_LT(bytesToHost, frame.size());
        gpu::DCtxPool pool;
        const gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepared =
                gpu::prepareChunksForPlanning(parsed, pool);
        EXPECT_FALSE(prepared.isError())
                << ZL_ErrorCode_toString(ZL_errorCode(prepared.report()));
    }
}

TEST(GPUDecompressTest,
     ParseFramesAsksWhetherTheDeviceCanGatherOnlyForDeviceFrames)
{
    // A device that cannot gather sends each frame with only a device copy to
    // the CPU. A device that cannot tell fails the call before any gather, so
    // a later query cannot turn the error into a success. A batch of host
    // frames does not ask. This fails if an unsupported device fails the
    // call, if a query error becomes a fallback or a retry, or if a batch of
    // host frames asks.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    const std::string src   = gpu::testkit::withJumpTable(frame);
    const ZL_GPU_Frame deviceFrame{
        .src_d   = src.data(),
        .src_h   = nullptr,
        .srcSize = src.size(),
    };
    const ZL_GPU_Frame hostFrame = gpu::testkit::hostFrame(bytes(frame));
    CountingDevice unsupported;
    unsupported.gatherSupported = false;
    CountingDevice failing;
    failing.failedGatherQueries = 1;
    CountingDevice hostOnly;
    gpu::ParsedFrames withoutGather;
    gpu::ParsedFrames withError;
    gpu::ParsedFrames withHostFrames;

    ZL_Report const fallback = gpu::parseFrames(
            unsupported.unboundStream(), { &deviceFrame, 1 }, withoutGather);
    ZL_Report const failed = gpu::parseFrames(
            failing.unboundStream(), { &deviceFrame, 1 }, withError);
    ZL_Report const parsed = gpu::parseFrames(
            hostOnly.unboundStream(), { &hostFrame, 1 }, withHostFrames);

    ASSERT_FALSE(ZL_isError(fallback));
    ASSERT_EQ(withoutGather.frames.size(), 1u);
    EXPECT_EQ(
            withoutGather.frames[0].status,
            ZL_ErrorCode_temporaryLibraryLimitation);
    EXPECT_EQ(unsupported.gathers, 0u);
    EXPECT_EQ(ZL_errorCode(failed), ZL_ErrorCode_GENERIC);
    EXPECT_EQ(failing.gatherQueries, 1u);
    EXPECT_EQ(failing.gathers, 0u);
    ASSERT_FALSE(ZL_isError(parsed));
    EXPECT_EQ(hostOnly.gatherQueries, 0u);
}

TEST(GPUDecompressTest, PlansZstdFromTheStagedFrameHeader)
{
    // The zstd output size is in the zstd frame header inside the stored
    // input.
    const std::string values = gpu::test::makeCompressibleBytes(50000, 5);
    const std::string frame  = gpu::test::makeZstdFrame(values);
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed)));
    gpu::DCtxPool pool;
    gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepared =
            gpu::prepareChunksForPlanning(parsed, pool);
    ASSERT_FALSE(prepared.isError());
    std::vector<gpu::PreparedGpuChunkView> views;
    for (gpu::PreparedGPUChunk& chunk : prepared.value()) {
        views.push_back(gpu::viewOf(chunk));
    }

    gpu::Result<gpu::DecodePlan> const plan = gpu::planDecode(views);

    ASSERT_FALSE(plan.isError());
    const gpu::DecodePlan& decodePlan = plan.value();
    EXPECT_EQ(
            decodePlan.streams.at(decodePlan.finalOutputOf(0, 0))
                    .storageSize.dataBytes,
            values.size());
}

TEST(GPUDecompressTest, DecompressChunksRejectsUnknownFrameHeader)
{
    // This test verifies that every chunk names a supplied frame; it fails if
    // an out-of-range index reaches staging.
    const std::byte sentinel{};
    gpu::ParsedFrames frames;
    frames.frames.push_back(
            { .frameHeaderSize = 1,
              .frameSize       = 1,
              .src_d           = nullptr,
              .ranges_h = { { .offset = 0, .bytes_h = { &sentinel, 1 } } } });
    frames.chunks.push_back(
            {
                    .frameIdx        = 1,
                    .chunkOffset     = 0,
                    .chunkSize       = 1,
                    .chunkHeaderSize = 1,
            });
    const std::vector<poly::span<std::byte>> outputs(1);
    std::vector<size_t> sizes(1);
    gpu::DCtxPool pool;
    gpu::PerCallDeviceMemoryProvider deviceMemory;

    ZL_GPU_DecodeStatus decodeStatus = statusOutputs();
    ZL_Report const result           = gpu::decompressChunks(
            hostStream(),
            outputs,
            sizes,
            decodeStatus,
            frames,
            pool,
            deviceMemory);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
}

TEST(GPUDecompressTest, DCtxRejectsAFrameThatRunsPastTheAddressSpace)
{
    // The decoder reads a jump table from the end of a frame, so a size that
    // wraps around must fail before any read.
    gpu::DCtx dctx;
    ASSERT_FALSE(ZL_isError(dctx.refDevice(hostDevice())));

    const std::byte sentinel{};
    const ZL_GPU_Frame source{
        .src_d   = &sentinel,
        .src_h   = nullptr,
        .srcSize = std::numeric_limits<size_t>::max(),
    };
    poly::span<std::byte> dst_d;
    ZL_GPU_DecodeStatus decodeStatus = statusOutputs();
    ZL_Report const result           = dctx.decompress(
            { &dst_d, 1 }, {}, decodeStatus, { &source, 1 }, nullptr);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
}

TEST(GPUDecompressTest, PreparesFromTheHostCopyOfEachFrame)
{
    // The device copy holds only zeros, so preparation succeeds only if it
    // reads the host copy. This fails if any header or planning read uses the
    // device frame, or if the contexts point into it.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    const poly::span<const std::byte> frame_h = bytes(frame);
    const std::vector<std::byte> zeros(frame.size());
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), frame_h, parsed)));
    parsed.frames[0].src_d = zeros.data();

    gpu::DCtxPool pool;
    const gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepared =
            gpu::prepareChunksForPlanning(parsed, pool);

    ASSERT_FALSE(prepared.isError());
    ASSERT_EQ(prepared.value().size(), parsed.chunks.size());
    for (size_t i = 0; i < parsed.chunks.size(); ++i) {
        EXPECT_EQ(
                prepared.value()[i].chunkStart,
                frame_h.data() + parsed.chunks[i].chunkOffset);
    }
}

TEST(GPUDecompressTest, PrepareChunksRejectsOverlappingHostRanges)
{
    // This fails if a frame's host ranges can overlap, so that two ranges give
    // different bytes for one offset.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    const poly::span<const std::byte> frame_h = bytes(frame);
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), frame_h, parsed)));
    parsed.frames[0].ranges_h.push_back(
            { .offset = 1, .bytes_h = frame_h.subspan(1, 1) });

    gpu::DCtxPool pool;
    const gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepared =
            gpu::prepareChunksForPlanning(parsed, pool);

    ASSERT_TRUE(prepared.isError());
    EXPECT_EQ(ZL_errorCode(prepared.report()), ZL_ErrorCode_parameter_invalid);
}

TEST(GPUDecompressTest, PrepareChunksReportsAReadThatNoHostRangeHolds)
{
    // The frame's only host range leaves out the first byte of the frame
    // header. The byte is inside the frame, so the batch is wrong and the CPU
    // can still decode the frame. This fails if planning reads outside the
    // frame's host ranges, or reports the frame as broken instead of failing
    // the call.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    const poly::span<const std::byte> frame_h = bytes(frame);
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), frame_h, parsed)));
    parsed.frames[0].ranges_h = {
        { .offset = 1, .bytes_h = frame_h.subspan(1) },
    };

    gpu::DCtxPool pool;
    const gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepared =
            gpu::prepareChunksForPlanning(parsed, pool);

    ASSERT_TRUE(prepared.isError());
    EXPECT_EQ(ZL_errorCode(prepared.report()), ZL_ErrorCode_parameter_invalid);
}

TEST(GPUDecompressTest, PlansFrameOnHostDevice)
{
    // Chunk 0 uses Bitpack, which has no GPU planner, so planning rejects the
    // frame after every chunk is prepared from the bytes of its jump table.
    // This test runs without a GPU, so it fails if any step before planning
    // calls the CUDA runtime instead of the device it receives.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    gpu::ParsedFrames walked;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), walked)));
    const std::string src = gpu::testkit::withJumpTable(frame);
    const ZL_GPU_Frame source{
        .src_d   = src.data(),
        .src_h   = nullptr,
        .srcSize = src.size(),
    };
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(
            ZL_isError(gpu::parseFrames(hostStream(), { &source, 1 }, parsed)));
    ASSERT_EQ(parsed.frames.at(0).status, 0u);
    ASSERT_EQ(parsed.chunks.size(), walked.chunks.size());
    const poly::span<std::byte> output;
    size_t size     = 1;
    uint32_t status = 0;
    gpu::DCtxPool pool;
    gpu::PerCallDeviceMemoryProvider deviceMemory;
    // The jump table holds what preparation reads, so only the planner can
    // reject the frame.
    ASSERT_FALSE(gpu::prepareChunksForPlanning(parsed, pool).isError());

    ZL_GPU_DecodeStatus decodeStatus{ .failure_d       = failureWord(),
                                      .frameStatuses_d = &status };
    ZL_Report const result = gpu::decompressChunks(
            hostStream(),
            { &output, 1 },
            { &size, 1 },
            decodeStatus,
            parsed,
            pool,
            deviceMemory);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(status, ZL_ErrorCode_temporaryLibraryLimitation);
    EXPECT_EQ(size, 0u);
}

TEST(GPUDecompressTest, DCtxCopiesAStoredFrameOnItsDevice)
{
    // No codec runs, so the host device decodes the whole frame. This fails if
    // the context does not decode on the device that the caller attached.
    std::string values(70000, '\0');
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<char>(i * 7);
    }
    Compressor compressor;
    const std::string src = gpu::testkit::withJumpTable(
            gpu::testkit::makeFrameWithGraph(
                    compressor,
                    graphs::Store{}(),
                    Input::refSerial(values.data(), values.size())));
    std::string decoded(values.size(), '\0');
    gpu::DCtx dctx;
    ASSERT_FALSE(ZL_isError(dctx.refDevice(hostDevice())));

    const ZL_GPU_Frame source{
        .src_d   = src.data(),
        .src_h   = nullptr,
        .srcSize = src.size(),
    };
    poly::span<std::byte> dst_d{ reinterpret_cast<std::byte*>(decoded.data()),
                                 decoded.size() };

    ZL_GPU_DecodeStatus decodeStatus = statusOutputs();
    ZL_Report const result           = dctx.decompress(
            { &dst_d, 1 }, {}, decodeStatus, { &source, 1 }, nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), 1u);
    EXPECT_EQ(decoded, values);
}

/// A frame that stores @p values without a codec, so the host device can
/// decode it. With @p checksums false, the frame stores no checksum.
std::string makeStoredFrame(const std::string& values, bool checksums = true)
{
    Compressor compressor;
    if (!checksums) {
        compressor.setParameter(
                CParam::CompressedChecksum, ZL_TernaryParam_disable);
        compressor.setParameter(
                CParam::ContentChecksum, ZL_TernaryParam_disable);
    }
    return gpu::testkit::makeFrameWithGraph(
            compressor,
            graphs::Store{}(),
            Input::refSerial(values.data(), values.size()));
}

std::string patternOf(size_t size, size_t multiplier)
{
    std::string values(size, '\0');
    for (size_t i = 0; i < size; ++i) {
        values[i] = static_cast<char>(i * multiplier);
    }
    return values;
}

TEST(GPUDecompressTest, DecompressChunksChecksTheRulesOfFrameStatuses)
{
    // A caller can build a ParsedFrames by hand. A frame of status 0 is
    // planned, so it needs a chunk. A rejected frame has no header, no host
    // ranges, no chunks, and the code of a frame error. This fails if a batch
    // that breaks one of these rules reaches planning, where it could read a
    // missing header, report a frame as planned that the call never decodes,
    // or report a call error as the status of a frame.
    const std::string frame = makeStoredFrame(patternOf(100, 3));
    const poly::span<const std::byte> bytes_h = bytes(frame);
    const auto parsedFrame                    = [&](uint32_t status,
                                 size_t frameHeaderSize,
                                 bool withRange) {
        return gpu::ParsedFrame{
                               .frameHeaderSize = frameHeaderSize,
                               .frameSize       = frame.size(),
                               .src_d           = nullptr,
                               .ranges_h        = withRange
                                              ? std::vector<gpu::HostRange>{ { .offset  = 0,
                                                                               .bytes_h = bytes_h } }
                                              : std::vector<gpu::HostRange>{},
                               .status          = status,
        };
    };
    const gpu::GPUChunk chunk{
        .frameIdx = 0, .chunkOffset = 1, .chunkSize = 2, .chunkHeaderSize = 1
    };
    std::vector<gpu::ParsedFrames> batches(6);
    batches[0].frames.push_back(parsedFrame(ZL_ErrorCode_corruption, 1, false));
    batches[1].frames.push_back(parsedFrame(ZL_ErrorCode_corruption, 0, true));
    batches[2].frames.push_back(parsedFrame(ZL_ErrorCode_corruption, 0, false));
    batches[2].chunks.push_back(chunk);
    batches[3].frames.push_back(parsedFrame(0, 1, true));
    batches[4].frames.push_back(
            parsedFrame(ZL_ErrorCode_parameter_invalid, 0, false));
    batches[5].frames.push_back(parsedFrame(ZL_ErrorCode_logicError, 0, false));

    for (size_t b = 0; b < batches.size(); ++b) {
        const poly::span<std::byte> output;
        gpu::DCtxPool pool;
        gpu::PerCallDeviceMemoryProvider deviceMemory;

        ZL_GPU_DecodeStatus decodeStatus = statusOutputs();
        ZL_Report const result           = gpu::decompressChunks(
                hostStream(),
                { &output, 1 },
                {},
                decodeStatus,
                batches[b],
                pool,
                deviceMemory);

        EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid)
                << "batch " << b;
        // The rules hold before planning takes a context from the pool.
        EXPECT_EQ(pool.size(), 0u) << "batch " << b;
    }
}

TEST(GPUDecompressTest, DecompressChunksKeepsAnyStatusOfARejectedFrame)
{
    // A hand-built batch can give a rejected frame any status that is not the
    // code of a call error, also a value outside the range of ZL_ErrorCode.
    // Such a status is not a broken code, so the frame needs the CPU. This
    // fails if the call rejects the batch for such a status, if it does not
    // give the caller the status unchanged, or if it sets the word.
    const std::string frame = makeStoredFrame(patternOf(100, 3));
    gpu::ParsedFrames batch;
    for (const uint32_t status : { 128u, UINT32_MAX }) {
        batch.frames.push_back(
                { .frameHeaderSize = 0,
                  .frameSize       = frame.size(),
                  .src_d           = nullptr,
                  .ranges_h        = {},
                  .status          = status });
    }
    const poly::span<std::byte> outputs[2];
    uint64_t failure = 0;
    std::vector<uint32_t> statuses(2, 7);
    std::vector<uint32_t> cpuFallback(2, 7);
    const ZL_GPU_DecodeStatus decodeStatus{ .failure_d       = &failure,
                                            .frameStatuses_d = statuses.data(),
                                            .cpuFallback_h =
                                                    cpuFallback.data() };
    gpu::DCtxPool pool;
    gpu::PerCallDeviceMemoryProvider deviceMemory;

    ZL_Report const result = gpu::decompressChunks(
            hostStream(), outputs, {}, decodeStatus, batch, pool, deviceMemory);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    const std::vector<uint32_t> expected{ 128u, UINT32_MAX };
    EXPECT_EQ(statuses, expected);
    EXPECT_EQ(cpuFallback, expected);
    EXPECT_EQ(failure, 0u);
}

TEST(GPUDecompressTest, DCtxDecodesAFrameThatHasOnlyAHostCopy)
{
    // This fails if a frame without a device copy is not copied to the device
    // that decodes it.
    const std::string values = patternOf(70000, 7);
    const std::string frame  = makeStoredFrame(values);
    std::string decoded(values.size(), '\0');
    poly::span<std::byte> dst_d{ reinterpret_cast<std::byte*>(decoded.data()),
                                 decoded.size() };
    const ZL_GPU_Frame source{
        .src_d   = nullptr,
        .src_h   = frame.data(),
        .srcSize = frame.size(),
    };
    gpu::DCtx dctx;
    ASSERT_FALSE(ZL_isError(dctx.refDevice(hostDevice())));
    size_t dstSize = 0;

    ZL_GPU_DecodeStatus decodeStatus = statusOutputs();
    ZL_Report const result           = dctx.decompress(
            { &dst_d, 1 },
            { &dstSize, 1 },
            decodeStatus,
            { &source, 1 },
            nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(dstSize, values.size());
    EXPECT_EQ(decoded, values);
}

TEST(GPUDecompressTest, DCtxPlansFromTheHostCopyAndDecodesTheDeviceCopy)
{
    // The device copy has a zeroed header and another payload. So planning
    // fails unless it reads the host copy, and the output shows which copy the
    // decode read.
    const std::string values  = patternOf(70000, 7);
    const std::string changed = patternOf(70000, 11);
    const std::string frame   = makeStoredFrame(values);
    const size_t payload      = frame.find(values);
    ASSERT_NE(payload, std::string::npos);
    std::string deviceCopy(frame.size(), '\0');
    deviceCopy.replace(payload, changed.size(), changed);
    std::string decoded(values.size(), '\0');
    poly::span<std::byte> dst_d{ reinterpret_cast<std::byte*>(decoded.data()),
                                 decoded.size() };
    const ZL_GPU_Frame source{
        .src_d   = deviceCopy.data(),
        .src_h   = frame.data(),
        .srcSize = frame.size(),
    };
    gpu::DCtx dctx;
    ASSERT_FALSE(ZL_isError(dctx.refDevice(hostDevice())));

    ZL_GPU_DecodeStatus decodeStatus = statusOutputs();
    ZL_Report const result           = dctx.decompress(
            { &dst_d, 1 }, {}, decodeStatus, { &source, 1 }, nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(decoded, changed);
}

TEST(GPUDecompressTest, DCtxSortsANullOrEmptyBufferByItsFrame)
{
    // An empty buffer holds no output, whatever its address. So a frame that
    // declares output is broken with it, as with any buffer that is too
    // small, and a zero-byte frame plans. A nonempty buffer with a null
    // address is a call error, also when it is too small for its frame.
    const std::string frame = makeStoredFrame(patternOf(3000, 3));
    const poly::span<std::byte> empty;
    const poly::span<std::byte> null{ static_cast<std::byte*>(nullptr), 100 };

    const OneFrameOutcome broken = decodeOneFrame(frame, empty);
    const OneFrameOutcome zeroBytes =
            decodeOneFrame(makeStoredFrame(""), empty);
    const OneFrameOutcome callError = decodeOneFrame(frame, null);

    ASSERT_FALSE(ZL_isError(broken.result));
    EXPECT_EQ(ZL_validResult(broken.result), 0u);
    EXPECT_EQ(broken.frameStatus, ZL_ErrorCode_dstCapacity_tooSmall);
    EXPECT_EQ(broken.cpuFallback, 0u);
    EXPECT_EQ(
            ZL_GPU_failureCode(broken.failure),
            ZL_ErrorCode_dstCapacity_tooSmall);
    ASSERT_FALSE(ZL_isError(zeroBytes.result));
    EXPECT_EQ(ZL_validResult(zeroBytes.result), 1u);
    EXPECT_EQ(zeroBytes.frameStatus, 0u);
    EXPECT_EQ(zeroBytes.cpuFallback, 0u);
    EXPECT_EQ(ZL_errorCode(callError.result), ZL_ErrorCode_parameter_invalid);
}

TEST(GPUDecompressTest, DCtxWritesStatusesWhenItRejectsEveryFrame)
{
    // Even an all-rejected batch publishes the statuses. The first frame is
    // broken, so it stays off the host array, and the legacy frame needs the
    // CPU. The device moves bytes, so a copy into an output or over the word
    // shows. This fails if the call skips the statuses when it has nothing to
    // decode, sends the broken frame to the CPU, or copies to an output or the
    // word.
    const std::string corrupt(64, '\0');
    const std::string legacy     = makeLegacyFrame();
    const ZL_GPU_Frame sources[] = {
        gpu::testkit::hostFrame(bytes(corrupt)),
        gpu::testkit::hostFrame(bytes(legacy)),
    };
    std::vector<std::byte> outputs(2000, std::byte{ 0x5a });
    const poly::span<std::byte> dsts_d[] = {
        { outputs.data(), 1000 },
        { outputs.data() + 1000, 1000 },
    };
    size_t sizes[]          = { 7, 7 };
    uint32_t statuses[]     = { 0, 0 };
    uint32_t hostStatuses[] = { 9, 9 };
    uint64_t failure        = 3;
    CountingDevice device{ {}, true };
    gpu::DCtx dctx;
    ASSERT_FALSE(ZL_isError(dctx.refDevice(device)));

    ZL_GPU_DecodeStatus decodeStatus{ .failure_d       = &failure,
                                      .frameStatuses_d = statuses,
                                      .cpuFallback_h   = hostStatuses };
    ZL_Report const result =
            dctx.decompress(dsts_d, sizes, decodeStatus, sources, nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), 0u);
    EXPECT_TRUE(
            statuses[0] == ZL_ErrorCode_header_unknown
            || statuses[0] == ZL_ErrorCode_srcSize_tooSmall)
            << statuses[0];
    EXPECT_EQ(statuses[1], ZL_ErrorCode_formatVersion_unsupported);
    EXPECT_EQ(hostStatuses[0], 0u);
    EXPECT_EQ(hostStatuses[1], ZL_ErrorCode_formatVersion_unsupported);
    EXPECT_EQ(device.statusInitializations, 1u);
    EXPECT_EQ(sizes[0], 0u);
    EXPECT_EQ(sizes[1], 0u);
    EXPECT_EQ(failure, 3u);
    EXPECT_EQ(outputs, std::vector<std::byte>(2000, std::byte{ 0x5a }));
    EXPECT_EQ(device.allocations, 0u);
    EXPECT_EQ(device.uploads, 0u);
}

TEST(GPUDecompressTest, DCtxRejectsAFrameAndDecodesTheOthers)
{
    // A rejected frame does not fail the call. The call must decode the other
    // frames, name the rejected frames in the device array, give them size 0,
    // and never touch their buffers. The legacy frame, with a format version
    // below 21, needs the CPU. The truncated frame, which loses the end of its
    // chunk list, and the frame whose buffer is 1 byte too small are broken:
    // the word reports the first of them, and the host array names neither.
    const std::string first  = patternOf(3000, 3);
    const std::string second = patternOf(2000, 5);
    std::string truncated    = makeStoredFrame(patternOf(500, 7));
    truncated.pop_back();
    const std::string legacy      = makeLegacyFrame();
    const std::string firstFrame  = makeStoredFrame(first);
    const std::string secondFrame = makeStoredFrame(second);
    const std::string tooLarge    = makeStoredFrame(patternOf(600, 9));
    const ZL_GPU_Frame sources[]  = {
        gpu::testkit::hostFrame(bytes(legacy)),
        gpu::testkit::hostFrame(bytes(firstFrame)),
        gpu::testkit::hostFrame(bytes(truncated)),
        gpu::testkit::hostFrame(bytes(secondFrame)),
        gpu::testkit::hostFrame(bytes(tooLarge)),
    };
    std::vector<std::string> decoded{
        std::string(1000, 'z'), std::string(first.size(), '\0'),
        std::string(500, 'z'),  std::string(second.size(), '\0'),
        std::string(599, 'z'),
    };
    std::vector<poly::span<std::byte>> dsts_d;
    dsts_d.reserve(decoded.size());
    for (std::string& output : decoded) {
        dsts_d.emplace_back(
                reinterpret_cast<std::byte*>(output.data()), output.size());
    }
    std::vector<size_t> sizes(5, 7);
    std::vector<uint32_t> statuses(5, 9);
    std::vector<uint32_t> cpuFallback(5, 9);
    uint64_t failure = 0;
    gpu::DCtx dctx;
    ASSERT_FALSE(ZL_isError(dctx.refDevice(hostDevice())));

    ZL_GPU_DecodeStatus decodeStatus{ .failure_d       = &failure,
                                      .frameStatuses_d = statuses.data(),
                                      .cpuFallback_h   = cpuFallback.data() };
    ZL_Report const result =
            dctx.decompress(dsts_d, sizes, decodeStatus, sources, nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), 2u);
    EXPECT_EQ(
            statuses,
            (std::vector<uint32_t>{ ZL_ErrorCode_formatVersion_unsupported,
                                    0,
                                    ZL_ErrorCode_srcSize_tooSmall,
                                    0,
                                    ZL_ErrorCode_dstCapacity_tooSmall }));
    EXPECT_EQ(
            cpuFallback,
            (std::vector<uint32_t>{
                    ZL_ErrorCode_formatVersion_unsupported, 0, 0, 0, 0 }));
    EXPECT_EQ(ZL_GPU_failureCode(failure), ZL_ErrorCode_srcSize_tooSmall);
    EXPECT_EQ(ZL_GPU_failureFrameIndex(failure), 2u);
    EXPECT_EQ(
            sizes,
            (std::vector<size_t>{ 0, first.size(), 0, second.size(), 0 }));
    EXPECT_EQ(
            decoded,
            (std::vector<std::string>{ std::string(1000, 'z'),
                                       first,
                                       std::string(500, 'z'),
                                       second,
                                       std::string(599, 'z') }));
}

TEST(GPUDecompressTest, DCtxUploadsAdjacentHostFramesInOneCopy)
{
    // The first two frames are back to back in host memory, and the third is
    // apart. This fails if the adjacent frames take one upload each.
    const std::string first      = makeStoredFrame(std::string(3000, 'a'));
    const std::string second     = makeStoredFrame(std::string(2000, 'b'));
    const std::string third      = makeStoredFrame(std::string(1000, 'c'));
    const std::string adjacent   = first + second;
    const ZL_GPU_Frame sources[] = {
        { .src_d = nullptr, .src_h = adjacent.data(), .srcSize = first.size() },
        { .src_d   = nullptr,
          .src_h   = adjacent.data() + first.size(),
          .srcSize = second.size() },
        { .src_d = nullptr, .src_h = third.data(), .srcSize = third.size() },
    };
    std::vector<std::byte> outputs(6000);
    const poly::span<std::byte> dsts_d[] = {
        { outputs.data(), 3000 },
        { outputs.data() + 3000, 2000 },
        { outputs.data() + 5000, 1000 },
    };
    CountingDevice device;
    gpu::DCtx dctx;
    ASSERT_FALSE(ZL_isError(dctx.refDevice(device)));

    ZL_GPU_DecodeStatus decodeStatus = statusOutputs();
    ZL_Report const result =
            dctx.decompress(dsts_d, {}, decodeStatus, sources, nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    // Every frame plans, so no rejected frame can hide a missing merge.
    EXPECT_EQ(ZL_validResult(result), 3u);
    EXPECT_EQ(device.uploads, 2u);
}

/**
 * Decodes @p srcs, host-only frames at their offsets in @p buffer, on @p
 * device, which moves bytes, and returns the decoded bytes of each frame.
 */
std::vector<std::string> decodeHostFrames(
        CountingDevice& device,
        const std::string& buffer,
        const std::vector<std::pair<size_t, size_t>>& srcs,
        const std::vector<size_t>& decodedSizes)
{
    std::vector<ZL_GPU_Frame> sources;
    std::vector<std::string> decoded;
    std::vector<poly::span<std::byte>> dsts_d;
    sources.reserve(srcs.size());
    decoded.reserve(srcs.size());
    dsts_d.reserve(srcs.size());
    for (size_t f = 0; f < srcs.size(); ++f) {
        sources.push_back(
                { .src_d   = nullptr,
                  .src_h   = buffer.data() + srcs[f].first,
                  .srcSize = srcs[f].second });
        decoded.emplace_back(decodedSizes[f], '\0');
    }
    for (std::string& output : decoded) {
        dsts_d.emplace_back(
                reinterpret_cast<std::byte*>(output.data()), output.size());
    }
    gpu::DCtx dctx;
    EXPECT_FALSE(ZL_isError(dctx.refDevice(device)));
    uint64_t failure = 0;
    std::vector<uint32_t> statuses(srcs.size(), UINT32_MAX);
    ZL_GPU_DecodeStatus decodeStatus{ .failure_d       = &failure,
                                      .frameStatuses_d = statuses.data() };
    ZL_Report const result =
            dctx.decompress(dsts_d, {}, decodeStatus, sources, nullptr);
    EXPECT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    if (!ZL_isError(result)) {
        EXPECT_EQ(ZL_validResult(result), srcs.size());
        // A copy that drops checksum bytes fails a check.
        EXPECT_EQ(failure, 0u);
        EXPECT_EQ(statuses, std::vector<uint32_t>(srcs.size(), 0));
    }
    return decoded;
}

TEST(GPUDecompressTest, DCtxUploadsAdjacentHostFramesWithTrailersInOneCopy)
{
    // Each frame uploads with its trailer, so frames that are back to back in
    // host memory stay back to back on the device. This fails if the decoder
    // compares the frames without their trailers, so that each frame takes its
    // own copy, or if a frame decodes from a wrong device address.
    const std::vector<std::string> values = { patternOf(3000, 3),
                                              patternOf(2000, 5),
                                              patternOf(1000, 7) };
    std::string buffer;
    std::vector<std::pair<size_t, size_t>> srcs;
    std::vector<size_t> decodedSizes;
    for (const std::string& v : values) {
        const std::string src = gpu::testkit::withJumpTable(makeStoredFrame(v));
        srcs.emplace_back(buffer.size(), src.size());
        decodedSizes.push_back(v.size());
        buffer += src;
    }
    CountingDevice device{ {}, true };

    const std::vector<std::string> decoded =
            decodeHostFrames(device, buffer, srcs, decodedSizes);

    EXPECT_EQ(decoded, values);
    EXPECT_EQ(device.uploads, 1u);
}

TEST(GPUDecompressTest, DCtxUploadsHostFramesWithTrailersApartInTwoCopies)
{
    // One byte separates the two frames in host memory. This fails if the
    // decoder merges the copies of frames that are not back to back.
    const std::vector<std::string> values = { patternOf(3000, 3),
                                              patternOf(2000, 5) };
    const std::string first =
            gpu::testkit::withJumpTable(makeStoredFrame(values[0]));
    const std::string second =
            gpu::testkit::withJumpTable(makeStoredFrame(values[1]));
    const std::string buffer = first + "x" + second;
    CountingDevice device{ {}, true };

    const std::vector<std::string> decoded = decodeHostFrames(
            device,
            buffer,
            { { 0, first.size() }, { first.size() + 1, second.size() } },
            { values[0].size(), values[1].size() });

    EXPECT_EQ(decoded, values);
    EXPECT_EQ(device.uploads, 2u);
}

TEST(GPUDecompressTest, DCtxDecodesHostFramesByTheTrailerRemovalRule)
{
    // A host frame plans and decodes from its bytes before the trailer,
    // whatever the trailer's version, reserved bytes, and checksum. A source
    // that ends with the trailer magic but fails the removal rule goes to the
    // CPU decoder, which decides whether the frame is broken. This fails if
    // the decoder keeps trailer bytes in a frame, checks a field that the
    // removal rule ignores, or calls the frame with the unremovable trailer
    // broken.
    const std::string values = patternOf(3000, 3);
    const std::string good =
            gpu::testkit::withJumpTable(makeStoredFrame(values));
    const size_t frameSize = makeStoredFrame(values).size();
    // The 20-byte tail holds the version at byte 8, the reserved bytes at
    // bytes 9 to 11, and the checksum at byte 12.
    const size_t tail        = good.size() - 20;
    std::string laterVersion = good;
    laterVersion[tail + 8]   = 2;
    std::string reserved     = good;
    reserved[tail + 10]      = 1;
    std::string badChecksum  = good;
    badChecksum[tail + 12] ^= 1;
    // The end-of-frame marker before the lead-in is not 0.
    std::string notRemovable     = good;
    notRemovable[frameSize - 1]  = 1;
    const ZL_GPU_Frame sources[] = {
        gpu::testkit::hostFrame(bytes(good)),
        gpu::testkit::hostFrame(bytes(laterVersion)),
        gpu::testkit::hostFrame(bytes(reserved)),
        gpu::testkit::hostFrame(bytes(badChecksum)),
        gpu::testkit::hostFrame(bytes(notRemovable)),
    };
    std::vector<std::string> decoded(5, std::string(values.size(), '\0'));
    std::vector<poly::span<std::byte>> dsts_d;
    dsts_d.reserve(decoded.size());
    for (std::string& output : decoded) {
        dsts_d.emplace_back(
                reinterpret_cast<std::byte*>(output.data()), output.size());
    }
    std::vector<uint32_t> statuses(5, 9);
    std::vector<uint32_t> cpuFallback(5, 9);
    uint64_t failure = 0;
    CountingDevice device{ {}, true };
    gpu::DCtx dctx;
    ASSERT_FALSE(ZL_isError(dctx.refDevice(device)));

    ZL_GPU_DecodeStatus decodeStatus{ .failure_d       = &failure,
                                      .frameStatuses_d = statuses.data(),
                                      .cpuFallback_h   = cpuFallback.data() };
    ZL_Report const result =
            dctx.decompress(dsts_d, {}, decodeStatus, sources, nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), 4u);
    for (size_t f = 0; f < 4; ++f) {
        EXPECT_EQ(decoded[f], values) << "frame " << f;
    }
    const std::vector<uint32_t> expected{
        0, 0, 0, 0, ZL_ErrorCode_temporaryLibraryLimitation
    };
    EXPECT_EQ(statuses, expected);
    EXPECT_EQ(cpuFallback, expected);
    EXPECT_EQ(failure, 0u);
}

TEST(GPUDecompressTest, DCtxRejectsAFrameWithoutACopy)
{
    // This fails if a frame with neither copy reaches staging.
    const ZL_GPU_Frame source{ .src_d   = nullptr,
                               .src_h   = nullptr,
                               .srcSize = 8 };
    poly::span<std::byte> dst_d{};
    gpu::DCtx dctx;
    ASSERT_FALSE(ZL_isError(dctx.refDevice(hostDevice())));

    ZL_GPU_DecodeStatus decodeStatus = statusOutputs();
    ZL_Report const result           = dctx.decompress(
            { &dst_d, 1 }, {}, decodeStatus, { &source, 1 }, nullptr);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
}

TEST(GPUDecompressTest, DCtxDecodesEachFrameIntoItsOwnOutput)
{
    // The two stored frames have different sizes. This fails if a frame decodes
    // into another frame's output, or if a size goes to the wrong frame.
    const std::vector<std::string> values{ std::string(70000, 'a'),
                                           std::string(30000, 'b') };
    const std::vector<std::string> frames{
        gpu::testkit::withJumpTable(makeStoredFrame(values[0])),
        gpu::testkit::withJumpTable(makeStoredFrame(values[1])),
    };
    std::vector<std::string> decoded{ std::string(values[0].size(), '\0'),
                                      std::string(values[1].size(), '\0') };
    const poly::span<std::byte> dsts_d[] = {
        { reinterpret_cast<std::byte*>(decoded[0].data()), decoded[0].size() },
        { reinterpret_cast<std::byte*>(decoded[1].data()), decoded[1].size() },
    };
    const ZL_GPU_Frame sources[] = {
        { .src_d   = frames[0].data(),
          .src_h   = nullptr,
          .srcSize = frames[0].size() },
        { .src_d   = frames[1].data(),
          .src_h   = nullptr,
          .srcSize = frames[1].size() },
    };
    std::vector<size_t> sizes(2);
    gpu::DCtx dctx;
    ASSERT_FALSE(ZL_isError(dctx.refDevice(hostDevice())));

    ZL_GPU_DecodeStatus decodeStatus = statusOutputs();
    ZL_Report const result =
            dctx.decompress(dsts_d, sizes, decodeStatus, sources, nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(
            sizes, (std::vector<size_t>{ values[0].size(), values[1].size() }));
    EXPECT_EQ(decoded, values);
}

TEST(GPUDecompressTest, DCtxPoolTakesBackEachContextOfABatch)
{
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed)));
    gpu::DCtxPool pool;
    gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepared =
            gpu::prepareChunksForPlanning(parsed, pool);
    ASSERT_FALSE(prepared.isError());
    std::set<const ZL_DCtx*> used;
    for (const gpu::PreparedGPUChunk& chunk : prepared.value()) {
        used.insert(chunk.dctx->get());
    }
    ASSERT_EQ(used.size(), 2);

    pool.giveBack(prepared.value());

    const openzl::DCtx first  = pool.take();
    const openzl::DCtx second = pool.take();
    EXPECT_EQ((std::set<const ZL_DCtx*>{ first.get(), second.get() }), used);
}

TEST(GPUDecompressTest, AFrameOfTwoOutputsCreatesNoContext)
{
    // The GPU call decodes frames of one output only, and each chunk's
    // context copies the frame info, which grows with the outputs. Planning
    // so rejects a frame of more outputs before any of its chunks copies the
    // frame info, and with an empty pool it creates no context for them. The
    // next frame still decodes. The batch also holds frames that parsing
    // rejected, which have no frame info. This fails if planning creates a
    // context for the frame, if a frame gets another status, or if the frame
    // of one output fails.
    const std::string first(300, 'a');
    const std::string second(400, 'b');
    const Input inputs[] = { Input::refSerial(first),
                             Input::refSerial(second) };
    Compressor compressor;
    compressor.selectStartingGraph(graphs::Store{}());
    CCtx cctx;
    cctx.refCompressor(compressor);
    cctx.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const std::string twoOutputs = cctx.compress(inputs);
    const std::string values     = patternOf(200, 3);
    const std::string oneOutput  = makeStoredFrame(values);
    const uint32_t limitation    = ZL_ErrorCode_temporaryLibraryLimitation;
    gpu::ParsedFrames parsed;
    parsed.frames.push_back({ .status = limitation });
    for (const std::string* frame : { &twoOutputs, &oneOutput }) {
        ASSERT_FALSE(ZL_isError(
                gpu::testkit::appendHostFrame(
                        hostStream(), bytes(*frame), parsed)));
    }
    parsed.frames.push_back({ .status = limitation });
    std::vector<std::string> decoded(4, std::string(values.size(), 'z'));
    std::vector<poly::span<std::byte>> dsts_d;
    dsts_d.reserve(decoded.size());
    for (std::string& output : decoded) {
        dsts_d.emplace_back(
                reinterpret_cast<std::byte*>(output.data()), output.size());
    }
    std::vector<uint32_t> statuses(4, 9);
    gpu::DCtxPool pool;
    gpu::PerCallDeviceMemoryProvider deviceMemory;

    const ZL_Report result = gpu::decompressChunks(
            hostStream(),
            dsts_d,
            {},
            { .failure_d = failureWord(), .frameStatuses_d = statuses.data() },
            parsed,
            pool,
            deviceMemory);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(
            statuses,
            (std::vector<uint32_t>{ limitation, limitation, 0, limitation }));
    EXPECT_EQ(decoded[2], values);
    EXPECT_EQ(
            pool.size(),
            static_cast<size_t>(std::count_if(
                    parsed.chunks.begin(),
                    parsed.chunks.end(),
                    [](const gpu::GPUChunk& c) { return c.frameIdx == 2; })));
}

TEST(GPUDecompressTest, DCtxPoolResetsErrorsAndParametersWhenReusingAContext)
{
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed)));
    gpu::DCtxPool pool;
    gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepared =
            gpu::prepareChunksForPlanning(parsed, pool);
    ASSERT_FALSE(prepared.isError());
    std::vector<gpu::PreparedGpuChunkView> views;
    views.reserve(prepared.value().size());
    for (gpu::PreparedGPUChunk& chunk : prepared.value()) {
        views.push_back(gpu::viewOf(chunk));
    }
    const gpu::Result<gpu::DecodePlan> planned = gpu::planDecode(views);
    ASSERT_TRUE(planned.isError());
    EXPECT_EQ(
            ZL_errorCode(planned.report()),
            ZL_ErrorCode_temporaryLibraryLimitation);
    size_t errorsBefore = 0;
    for (gpu::PreparedGPUChunk& chunk : prepared.value()) {
        errorsBefore +=
                ZL_OC_numErrors(ZL_GET_OPERATION_CONTEXT(chunk.dctx->get()));
        EXPECT_EQ(
                ZL_DCtx_getParameter(
                        chunk.dctx->get(), ZL_DParam_enableCodecFusion),
                ZL_TernaryParam_disable);
    }
    ASSERT_GT(errorsBefore, 0);

    pool.giveBack(prepared.value());

    for (size_t i = 0; i < views.size(); ++i) {
        openzl::DCtx reused = pool.take();
        EXPECT_EQ(ZL_OC_numErrors(ZL_GET_OPERATION_CONTEXT(reused.get())), 0);
        EXPECT_EQ(
                ZL_DCtx_getParameter(reused.get(), ZL_DParam_enableCodecFusion),
                0);
    }
}

TEST(GPUDecompressTest, DCtxPoolTakesBackTheContextsOfARejectedFrame)
{
    // Chunk 0 uses Bitpack, which has no GPU planner, so planning rejects the
    // frame. This fails if the contexts of its chunks do not go back to the
    // pool.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed)));
    gpu::DCtxPool pool;
    gpu::PerCallDeviceMemoryProvider deviceMemory;
    const poly::span<std::byte> output;
    size_t size     = 0;
    uint32_t status = 0;

    ZL_GPU_DecodeStatus decodeStatus{ .failure_d       = failureWord(),
                                      .frameStatuses_d = &status };
    ZL_Report const result = gpu::decompressChunks(
            hostStream(),
            { &output, 1 },
            { &size, 1 },
            decodeStatus,
            parsed,
            pool,
            deviceMemory);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(status, ZL_ErrorCode_temporaryLibraryLimitation);
    EXPECT_EQ(pool.size(), 2);
}

TEST(GPUDecompressTest, DCtxDecodesWithContextsThatAnEarlierCallUsed)
{
    // The second call plans with the core contexts that the first call used.
    // This fails if a reused context keeps state from its earlier chunk.
    const std::vector<std::string> values{ std::string(70000, 'a'),
                                           patternOf(30000, 5) };
    gpu::DCtx dctx;
    ASSERT_FALSE(ZL_isError(dctx.refDevice(hostDevice())));

    for (const std::string& value : values) {
        const std::string frame = makeStoredFrame(value);
        std::string decoded(value.size(), '\0');
        const poly::span<std::byte> dst_d{
            reinterpret_cast<std::byte*>(decoded.data()), decoded.size()
        };
        const ZL_GPU_Frame source{ .src_d   = frame.data(),
                                   .src_h   = frame.data(),
                                   .srcSize = frame.size() };

        ZL_GPU_DecodeStatus decodeStatus = statusOutputs();
        ZL_Report const result           = dctx.decompress(
                { &dst_d, 1 }, {}, decodeStatus, { &source, 1 }, nullptr);

        ASSERT_FALSE(ZL_isError(result))
                << ZL_ErrorCode_toString(ZL_errorCode(result));
        EXPECT_EQ(decoded, value);
    }
}

TEST(GPUDecompressTest, PerCallProviderFreesItsBlockOnRelease)
{
    static char handle;
    void* const native = &handle;
    CountingDevice device;
    const gpu::Result<gpu::Stream> bound = device.bindStream(native);
    ASSERT_FALSE(bound.isError());
    const gpu::Stream& stream = bound.value();
    gpu::PerCallDeviceMemoryProvider deviceMemory;
    std::byte* block_d = nullptr;

    ASSERT_FALSE(ZL_isError(deviceMemory.acquire(stream, 100, 1, block_d)));
    deviceMemory.release(stream, block_d);

    EXPECT_EQ(device.allocations, 1u);
    EXPECT_EQ(device.frees, 1u);
    EXPECT_EQ(device.lastFreeStream, native);
}

TEST(GPUDecompressTest, DCtxKeepsNoDeviceMemoryBetweenCalls)
{
    // Each call uploads the host frame. The context references no provider, so
    // it uses the built-in per-call provider.
    const std::string frame = makeStoredFrame(std::string(3000, 'a'));
    const ZL_GPU_Frame source{ .src_d   = nullptr,
                               .src_h   = frame.data(),
                               .srcSize = frame.size() };
    std::vector<std::byte> output(3000);
    const poly::span<std::byte> dst_d{ output.data(), output.size() };
    CountingDevice device;
    {
        gpu::DCtx dctx;
        ASSERT_FALSE(ZL_isError(dctx.refDevice(device)));

        for (size_t call = 1; call <= 2; ++call) {
            ZL_GPU_DecodeStatus decodeStatus = statusOutputs();
            ZL_Report const result           = dctx.decompress(
                    { &dst_d, 1 }, {}, decodeStatus, { &source, 1 }, nullptr);
            ASSERT_FALSE(ZL_isError(result))
                    << ZL_ErrorCode_toString(ZL_errorCode(result));
            EXPECT_EQ(device.allocations, call);
            EXPECT_EQ(device.frees, call);
        }
    }

    EXPECT_EQ(device.allocations, 2u);
    EXPECT_EQ(device.frees, 2u);
}

TEST(GPUDecompressTest, DCtxTakesDeviceMemoryFromTheProviderThatItReferences)
{
    // Each call uploads the host frame.
    const std::string frame   = makeStoredFrame(std::string(3000, 'a'));
    const ZL_GPU_Frame source = gpu::testkit::hostFrame(bytes(frame));
    std::vector<std::byte> output(3000);
    const poly::span<std::byte> dst_d{ output.data(), output.size() };
    RecordingProvider deviceMemory;
    gpu::DCtx dctx;
    ASSERT_FALSE(ZL_isError(dctx.refDevice(hostDevice())));
    dctx.refMemoryProvider(&deviceMemory);

    for (size_t call = 1; call <= 2; ++call) {
        ZL_GPU_DecodeStatus decodeStatus = statusOutputs();
        ZL_Report const result           = dctx.decompress(
                { &dst_d, 1 }, {}, decodeStatus, { &source, 1 }, nullptr);

        ASSERT_FALSE(ZL_isError(result))
                << ZL_ErrorCode_toString(ZL_errorCode(result));
    }
    EXPECT_EQ(deviceMemory.acquired.size(), 2u);
    EXPECT_EQ(deviceMemory.released, deviceMemory.acquired);
}

TEST(GPUDecompressTest, DCtxCallsNoProviderWhenACallNeedsNoDeviceMemory)
{
    // The frame has a device copy, the decode of a stored frame needs no
    // workspace, and the frame stores no checksum to check, so the call needs
    // 0 bytes of device memory.
    const std::string values = patternOf(3000, 7);
    const std::string frame  = makeStoredFrame(values, false);
    const ZL_GPU_Frame source{ .src_d   = frame.data(),
                               .src_h   = frame.data(),
                               .srcSize = frame.size() };
    std::string decoded(values.size(), '\0');
    const poly::span<std::byte> dst_d{
        reinterpret_cast<std::byte*>(decoded.data()), decoded.size()
    };
    NoMemoryProvider deviceMemory;
    gpu::DCtx dctx;
    ASSERT_FALSE(ZL_isError(dctx.refDevice(hostDevice())));
    dctx.refMemoryProvider(&deviceMemory);

    ZL_GPU_DecodeStatus decodeStatus = statusOutputs();
    ZL_Report const result           = dctx.decompress(
            { &dst_d, 1 }, {}, decodeStatus, { &source, 1 }, nullptr);

    EXPECT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(deviceMemory.requestedSizes, std::vector<size_t>{});
    EXPECT_EQ(deviceMemory.releases, 0u);
    EXPECT_EQ(decoded, values);
}

TEST(GPUDecompressTest, DCtxDecodesTwoHostFramesAndTwoDeviceFramesWithOnePlan)
{
    // The device frames and the host frames alternate, and each frame has its
    // own size and bytes. The jump tables of the device frames come to the
    // host in one gather. This fails if the device frames take more than one
    // round trip, if a frame reads another frame's part of that gather, or if
    // a frame decodes into another frame's output.
    const std::vector<std::string> values{
        patternOf(70000, 3),
        patternOf(30000, 5),
        patternOf(50000, 7),
        patternOf(10000, 11),
    };
    std::vector<std::string> frames;
    std::vector<std::string> decoded;
    std::vector<poly::span<std::byte>> dsts_d;
    for (const std::string& frameValues : values) {
        frames.push_back(
                gpu::testkit::withJumpTable(makeStoredFrame(frameValues)));
        decoded.emplace_back(frameValues.size(), '\0');
    }
    dsts_d.reserve(decoded.size());
    for (std::string& output : decoded) {
        dsts_d.emplace_back(
                reinterpret_cast<std::byte*>(output.data()), output.size());
    }
    const ZL_GPU_Frame sources[] = {
        { .src_d   = frames[0].data(),
          .src_h   = nullptr,
          .srcSize = frames[0].size() },
        gpu::testkit::hostFrame(bytes(frames[1])),
        { .src_d   = frames[2].data(),
          .src_h   = nullptr,
          .srcSize = frames[2].size() },
        gpu::testkit::hostFrame(bytes(frames[3])),
    };
    std::vector<size_t> sizes(values.size());
    size_t roundTrips = 0;
    const std::unique_ptr<gpu::Device> device =
            gpu::testkit::makeHostMemoryDevice(&roundTrips);
    ASSERT_NE(device, nullptr);
    gpu::DCtx dctx;
    ASSERT_FALSE(ZL_isError(dctx.refDevice(*device)));

    ZL_GPU_DecodeStatus decodeStatus = statusOutputs();
    ZL_Report const result =
            dctx.decompress(dsts_d, sizes, decodeStatus, sources, nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(roundTrips, 1u);
    EXPECT_EQ(
            sizes,
            (std::vector<size_t>{ values[0].size(),
                                  values[1].size(),
                                  values[2].size(),
                                  values[3].size() }));
    EXPECT_EQ(decoded, values);
}

TEST(GPUDecompressTest, CApiDecodesADeviceFrameAndAHostFrameWithOnePlan)
{
    // The C API plans a device-only frame from its jump table and a host
    // frame from its host copy in one plan. This fails if the C API rejects
    // the batch or accepts an empty one, mixes up the frames' copies, or
    // sends the device-only frame, which has a jump table, to the CPU
    // decoder.
    const std::string firstValues  = patternOf(100, 3);
    const std::string secondValues = patternOf(300, 5);
    const std::string first =
            gpu::testkit::withJumpTable(makeStoredFrame(firstValues));
    const std::string second     = makeStoredFrame(secondValues);
    const ZL_GPU_Frame sources[] = {
        { .src_d = first.data(), .src_h = nullptr, .srcSize = first.size() },
        { .src_d = nullptr, .src_h = second.data(), .srcSize = second.size() },
    };
    std::string firstDecoded(firstValues.size(), '\0');
    std::string secondDecoded(secondValues.size(), '\0');
    void* const dsts_d[] = { firstDecoded.data(), secondDecoded.data() };
    const size_t dstCapacities[] = { firstDecoded.size(),
                                     secondDecoded.size() };
    size_t dstSizes[2]           = {};
    ZL_GPU_DCtx* const dctx      = ZL_GPU_DCtx_create();
    ASSERT_NE(dctx, nullptr);
    ZL_GPU_Device_s backend{ gpu::testkit::makeHostMemoryDevice() };
    ASSERT_FALSE(ZL_isError(ZL_GPU_DCtx_refDevice(dctx, &backend)));

    ZL_GPU_DecodeStatus decodeStatus = statusOutputs();
    ZL_Report const result           = ZL_GPU_DCtx_decompress(
            dctx,
            dsts_d,
            dstCapacities,
            dstSizes,
            sources,
            2,
            &decodeStatus,
            nullptr);
    ZL_GPU_DecodeStatus emptyStatus = statusOutputs();
    ZL_Report const empty           = ZL_GPU_DCtx_decompress(
            dctx,
            dsts_d,
            dstCapacities,
            nullptr,
            sources,
            0,
            &emptyStatus,
            nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), 2u);
    EXPECT_EQ(dstSizes[0], firstValues.size());
    EXPECT_EQ(dstSizes[1], secondValues.size());
    EXPECT_EQ(firstDecoded, firstValues);
    EXPECT_EQ(secondDecoded, secondValues);
    EXPECT_EQ(ZL_errorCode(empty), ZL_ErrorCode_parameter_invalid);
    ZL_GPU_DCtx_free(dctx);
}

/// The stream handle that @c decodeHostFrameWithCApi passes. The host memory
/// device accepts any handle.
void* cApiStream()
{
    static char handle;
    return &handle;
}

/// Owns a @c ZL_GPU_DCtx.
using GpuDCtxPtr = std::unique_ptr<ZL_GPU_DCtx, decltype(&ZL_GPU_DCtx_free)>;

/// A new C context that decodes on the host memory device of @c hostDevice,
/// which outlives every context, and references @p memory.
GpuDCtxPtr makeHostCDCtx(ZL_GPU_MemoryProvider* memory)
{
    GpuDCtxPtr dctx{ ZL_GPU_DCtx_create(), &ZL_GPU_DCtx_free };
    if (dctx != nullptr) {
        EXPECT_FALSE(ZL_isError(dctx->dctx.refDevice(hostDevice())));
        ZL_GPU_DCtx_refMemoryProvider(dctx.get(), memory);
    }
    return dctx;
}

/// Decodes a stored frame of 3000 bytes that has only a host copy, so the
/// call uploads it, with the C API and @p dctx.
ZL_Report decodeHostFrameWithCApi(ZL_GPU_DCtx* dctx)
{
    const std::string frame = makeStoredFrame(std::string(3000, 'a'));
    const ZL_GPU_Frame source{ .src_d   = nullptr,
                               .src_h   = frame.data(),
                               .srcSize = frame.size() };
    std::string decoded(3000, '\0');
    void* const dst_d                = decoded.data();
    const size_t dstCapacity         = decoded.size();
    ZL_GPU_DecodeStatus decodeStatus = statusOutputs();
    return ZL_GPU_DCtx_decompress(
            dctx,
            &dst_d,
            &dstCapacity,
            nullptr,
            &source,
            1,
            &decodeStatus,
            cApiStream());
}

TEST(GPUDecompressTest, RejectsMissingOrMismatchedArraysBeforeAnyWork)
{
    // A device-only frame would be gathered if validation ran after parsing.
    // This fails if a null status object, or a buffer array of another length,
    // gets past the argument checks.
    const std::string frame = makeStoredFrame(patternOf(3000, 5));
    const ZL_GPU_Frame source{ .src_d   = frame.data(),
                               .src_h   = nullptr,
                               .srcSize = frame.size() };
    std::vector<std::byte> output(3000);
    void* const dst_d                         = output.data();
    const size_t dstCapacity                  = output.size();
    const poly::span<std::byte> dstSpans_d[2] = {
        { output.data(), output.size() },
        { output.data(), output.size() },
    };
    CountingDevice backend;
    ZL_GPU_Device_s cBackend{ backend.takeDevice() };
    const GpuDCtxPtr dctx{ ZL_GPU_DCtx_create(), &ZL_GPU_DCtx_free };
    ASSERT_NE(dctx, nullptr);
    ASSERT_FALSE(ZL_isError(ZL_GPU_DCtx_refDevice(dctx.get(), &cBackend)));

    ZL_Report const nullStatus = ZL_GPU_DCtx_decompress(
            dctx.get(),
            &dst_d,
            &dstCapacity,
            nullptr,
            &source,
            1,
            nullptr,
            nullptr);
    ZL_GPU_DecodeStatus decodeStatus = statusOutputs();
    ZL_Report const wrongBuffers     = dctx->dctx.decompress(
            dstSpans_d, {}, decodeStatus, { &source, 1 }, nullptr);

    EXPECT_EQ(ZL_errorCode(nullStatus), ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(ZL_errorCode(wrongBuffers), ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(backend.gathers, 0u);
    EXPECT_EQ(backend.allocations, 0u);
}

TEST(GPUDecompressTest, CApiCallsTheCallersProviderOncePerCall)
{
    // Each call needs one block for the upload.
    CountingCProvider counting;
    const ZL_GPU_MemoryProviderDesc desc = counting.desc();
    const MemoryProviderPtr memory =
            makeProvider(ZL_GPU_MemoryProvider_create(&desc));
    ASSERT_NE(memory, nullptr);
    const GpuDCtxPtr dctx = makeHostCDCtx(memory.get());
    ASSERT_NE(dctx, nullptr);

    for (size_t call = 1; call <= 2; ++call) {
        ZL_Report const result = decodeHostFrameWithCApi(dctx.get());

        ASSERT_FALSE(ZL_isError(result))
                << ZL_ErrorCode_toString(ZL_errorCode(result));
        EXPECT_EQ(counting.allocations, call);
        EXPECT_EQ(counting.releases, call);
    }
    EXPECT_EQ(counting.released, counting.allocated);
    EXPECT_EQ(counting.lastAllocationKind, ZL_GPU_MemoryKind_device);
    EXPECT_EQ(counting.lastReleaseKind, ZL_GPU_MemoryKind_device);
    EXPECT_EQ(counting.lastAllocationStream, cApiStream());
    EXPECT_EQ(counting.lastReleaseStream, cApiStream());
}

TEST(GPUDecompressTest, CApiNullProviderReturnsToTheBuiltInProvider)
{
    CountingCProvider counting;
    const ZL_GPU_MemoryProviderDesc desc = counting.desc();
    const MemoryProviderPtr memory =
            makeProvider(ZL_GPU_MemoryProvider_create(&desc));
    ASSERT_NE(memory, nullptr);
    CountingDevice backend;
    ZL_GPU_Device_s cBackend{ backend.takeDevice() };
    const GpuDCtxPtr dctx{ ZL_GPU_DCtx_create(), &ZL_GPU_DCtx_free };
    ASSERT_NE(dctx, nullptr);
    ASSERT_FALSE(ZL_isError(ZL_GPU_DCtx_refDevice(dctx.get(), &cBackend)));
    ZL_GPU_DCtx_refMemoryProvider(dctx.get(), memory.get());
    ASSERT_FALSE(ZL_isError(decodeHostFrameWithCApi(dctx.get())));

    ZL_GPU_DCtx_refMemoryProvider(dctx.get(), nullptr);
    ZL_Report const result = decodeHostFrameWithCApi(dctx.get());

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(counting.allocations, 1u);
    EXPECT_EQ(counting.releases, 1u);
    EXPECT_EQ(backend.allocations, 1u);
    EXPECT_EQ(backend.frees, 1u);
}

TEST(GPUDecompressTest, CApiReturnsAllocationWhenTheCallersProviderReturnsNull)
{
    CountingCProvider counting;
    counting.failAllocations             = true;
    const ZL_GPU_MemoryProviderDesc desc = counting.desc();
    const MemoryProviderPtr memory =
            makeProvider(ZL_GPU_MemoryProvider_create(&desc));
    ASSERT_NE(memory, nullptr);
    const GpuDCtxPtr dctx = makeHostCDCtx(memory.get());
    ASSERT_NE(dctx, nullptr);

    ZL_Report const result = decodeHostFrameWithCApi(dctx.get());

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_allocation);
    EXPECT_EQ(counting.allocations, 1u);
    EXPECT_EQ(counting.releases, 0u);
}

TEST(GPUDecompressTest, CApiProviderRejectsABlockThatIsNotAligned)
{
    // The provider returns an address 1 byte past a 256-byte boundary.
    CountingCProvider counting;
    counting.misalignment                = 1;
    const ZL_GPU_MemoryProviderDesc desc = counting.desc();
    const MemoryProviderPtr memory =
            makeProvider(ZL_GPU_MemoryProvider_create(&desc));
    ASSERT_NE(memory, nullptr);
    std::byte* block_d = nullptr;

    ZL_Report const result =
            memory->provider->acquire(hostStream(), 100, 256, block_d);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_allocation);
    EXPECT_EQ(block_d, nullptr);
    EXPECT_EQ(counting.allocations, 1u);
    EXPECT_EQ(counting.released, counting.allocated);
}

TEST(GPUDecompressTest, CApiCreatesNoProviderWithoutBothFunctions)
{
    CountingCProvider counting;
    ZL_GPU_MemoryProviderDesc noAllocate = counting.desc();
    noAllocate.allocate                  = nullptr;
    ZL_GPU_MemoryProviderDesc noRelease  = counting.desc();
    noRelease.release                    = nullptr;

    EXPECT_EQ(ZL_GPU_MemoryProvider_create(nullptr), nullptr);
    EXPECT_EQ(ZL_GPU_MemoryProvider_create(&noAllocate), nullptr);
    EXPECT_EQ(ZL_GPU_MemoryProvider_create(&noRelease), nullptr);
}

TEST(GPUDecompressTest, CApiProviderFreesTheCallersStateOnceWhenItIsFreed)
{
    // The caller frees the context before the provider.
    CountingCProvider counting;
    const ZL_GPU_MemoryProviderDesc desc = counting.desc();
    MemoryProviderPtr memory =
            makeProvider(ZL_GPU_MemoryProvider_create(&desc));
    ASSERT_NE(memory, nullptr);
    GpuDCtxPtr dctx = makeHostCDCtx(memory.get());
    ASSERT_NE(dctx, nullptr);
    ASSERT_FALSE(ZL_isError(decodeHostFrameWithCApi(dctx.get())));

    dctx.reset();
    EXPECT_EQ(counting.opaqueFrees, 0u);
    memory.reset();

    EXPECT_EQ(counting.opaqueFrees, 1u);
}

TEST(GPUDecompressTest, CApiFreesTheCallersStateWhenCreateFails)
{
    CountingCProvider counting;
    ZL_GPU_MemoryProviderDesc noRelease = counting.desc();
    noRelease.release                   = nullptr;

    EXPECT_EQ(ZL_GPU_MemoryProvider_create(&noRelease), nullptr);

    EXPECT_EQ(counting.opaqueFrees, 1u);
}

TEST(GPUDecompressTest, DCtxDecodesOnTheCallersExecutor)
{
    // The executor parses the 100 frames, then plans, binds, and frees their
    // two planning tasks at the same time, twice. This fails if a task reads
    // another frame's bytes, writes to another frame's output, or skips the
    // caller's executor.
    constexpr size_t kNumFrames = 100;
    std::vector<std::string> values;
    std::vector<std::string> frames;
    values.reserve(kNumFrames);
    frames.reserve(kNumFrames);
    for (size_t i = 0; i < kNumFrames; ++i) {
        values.push_back(patternOf(100 * (i + 1), 3 + 2 * i));
        frames.push_back(makeStoredFrame(values.back()));
    }
    std::vector<ZL_GPU_Frame> sources;
    sources.reserve(frames.size());
    for (const std::string& frame : frames) {
        sources.push_back(
                { .src_d   = nullptr,
                  .src_h   = frame.data(),
                  .srcSize = frame.size() });
    }
    gpu::testkit::ThreadPoolExecutor pool{ 4 };
    struct CountingExecutor {
        const ZL_GPU_Executor* inner;
        std::atomic<size_t> calls{ 0 };
        static void parallelFor(
                void* opaque,
                ZL_GPU_Task task,
                void* taskState,
                size_t numTasks)
        {
            auto& self = *static_cast<CountingExecutor*>(opaque);
            self.calls.fetch_add(1, std::memory_order_relaxed);
            self.inner->parallelFor(
                    self.inner->opaque, task, taskState, numTasks);
        }
    };
    CountingExecutor counting{ .inner = pool.executor() };
    const ZL_GPU_Executor countingExec{
        .opaque      = &counting,
        .parallelFor = &CountingExecutor::parallelFor,
    };
    ZL_GPU_Device_s backend{ gpu::testkit::makeHostMemoryDevice() };
    const GpuDCtxPtr dctx{ ZL_GPU_DCtx_create(), &ZL_GPU_DCtx_free };
    ASSERT_NE(dctx, nullptr);
    ASSERT_FALSE(ZL_isError(ZL_GPU_DCtx_refDevice(dctx.get(), &backend)));
    ZL_GPU_DCtx_refExecutor(dctx.get(), &countingExec);

    for (int call = 0; call < 2; ++call) {
        std::vector<std::string> decoded;
        std::vector<void*> dsts_d;
        std::vector<size_t> dstCapacities;
        decoded.reserve(values.size());
        dsts_d.reserve(values.size());
        dstCapacities.reserve(values.size());
        for (const std::string& value : values) {
            decoded.emplace_back(value.size(), '\0');
        }
        for (std::string& output : decoded) {
            dsts_d.push_back(output.data());
            dstCapacities.push_back(output.size());
        }

        ZL_GPU_DecodeStatus decodeStatus = statusOutputs();
        ZL_Report const result           = ZL_GPU_DCtx_decompress(
                dctx.get(),
                dsts_d.data(),
                dstCapacities.data(),
                nullptr,
                sources.data(),
                sources.size(),
                &decodeStatus,
                nullptr);

        ASSERT_FALSE(ZL_isError(result))
                << ZL_ErrorCode_toString(ZL_errorCode(result));
        EXPECT_EQ(decoded, values);
    }
    // Two decode calls, each invoking the executor for parsing and planning.
    EXPECT_GE(counting.calls.load(std::memory_order_relaxed), 4u);
}

TEST(GPUDecompressTest, PlanningTasksTakeWholeFramesUpToTheChunkLimit)
{
    const std::vector<size_t> chunksPerFrame{ 20, 20, 24, 1, 100, 0, 3 };
    gpu::ParsedFrames frames;
    for (size_t f = 0; f < chunksPerFrame.size(); ++f) {
        frames.frames.emplace_back();
        for (size_t c = 0; c < chunksPerFrame[f]; ++c) {
            frames.chunks.push_back({ .frameIdx = f });
        }
    }
    const std::vector<gpu::PlanningTask> expected{
        { .firstFrame = 0, .numFrames = 3, .firstChunk = 0, .numChunks = 64 },
        { .firstFrame = 3, .numFrames = 1, .firstChunk = 64, .numChunks = 1 },
        { .firstFrame = 4, .numFrames = 2, .firstChunk = 65, .numChunks = 100 },
        { .firstFrame = 6, .numFrames = 1, .firstChunk = 165, .numChunks = 3 },
    };

    gpu::Result<std::vector<gpu::PlanningTask>> const tasks =
            gpu::planningTasksOf(frames);

    ASSERT_FALSE(tasks.isError());
    EXPECT_EQ(tasks.value(), expected);
}

TEST(GPUDecompressTest, PlanningTasksRejectChunksOutOfFrameOrder)
{
    gpu::ParsedFrames frames;
    frames.frames.resize(2);
    frames.chunks = { { .frameIdx = 0 }, { .frameIdx = 1 }, { .frameIdx = 0 } };

    gpu::Result<std::vector<gpu::PlanningTask>> const tasks =
            gpu::planningTasksOf(frames);

    EXPECT_EQ(ZL_errorCode(tasks.report()), ZL_ErrorCode_parameter_invalid);
}

/// 128 host frames, which make three planning tasks. Frame 10, in the first
/// task, has a chunk that the device cannot plan. The other frames store 100
/// bytes each.
std::vector<std::string> framesWithOneUnplannable()
{
    std::vector<std::string> frames;
    frames.reserve(128);
    for (size_t f = 0; f < 128; ++f) {
        frames.push_back(
                f == 10 ? makeTwoChunkFrameWithMultiCodecChunk()
                        : makeStoredFrame(patternOf(100, 3)));
    }
    return frames;
}

std::vector<ZL_GPU_Frame> hostFramesOf(const std::vector<std::string>& frames)
{
    std::vector<ZL_GPU_Frame> sources;
    sources.reserve(frames.size());
    for (const std::string& frame : frames) {
        sources.push_back(gpu::testkit::hostFrame(bytes(frame)));
    }
    return sources;
}

TEST(GPUDecompressTest, DecompressChunksRejectsOnlyTheFrameThatFailsToPlan)
{
    // The task of frame 10 fails, so each of its frames plans alone, and only
    // frame 10 is rejected, with either executor. The frames that plan alone
    // take the contexts that their failed task gave back. This fails if the
    // failure fails the call, rejects another frame, or leaves a frame of the
    // task undecoded, or if a frame that plans alone creates contexts.
    const std::vector<std::string> frames = framesWithOneUnplannable();
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::parseFrames(hostStream(), hostFramesOf(frames), parsed)));
    const gpu::Result<std::vector<gpu::PlanningTask>> tasks =
            gpu::planningTasksOf(parsed);
    ASSERT_FALSE(tasks.isError());
    ASSERT_GT(tasks.value().size(), 1u);
    ASSERT_GT(tasks.value().front().numFrames, 11u);
    gpu::testkit::ThreadPoolExecutor threads{ 4 };

    for (const gpu::Executor& executor :
         { gpu::Executor{}, gpu::Executor{ threads.executor() } }) {
        std::vector<std::string> decoded(frames.size(), std::string(100, 'z'));
        std::vector<poly::span<std::byte>> dsts_d;
        dsts_d.reserve(decoded.size());
        for (std::string& output : decoded) {
            dsts_d.emplace_back(
                    reinterpret_cast<std::byte*>(output.data()), output.size());
        }
        std::vector<uint32_t> statuses(frames.size(), 9);
        gpu::DCtxPool pool;
        gpu::PerCallDeviceMemoryProvider deviceMemory;

        ZL_GPU_DecodeStatus decodeStatus{ .failure_d       = failureWord(),
                                          .frameStatuses_d = statuses.data() };
        ZL_Report const result = gpu::decompressChunks(
                hostStream(),
                dsts_d,
                {},
                decodeStatus,
                parsed,
                pool,
                deviceMemory,
                executor);

        ASSERT_FALSE(ZL_isError(result))
                << ZL_ErrorCode_toString(ZL_errorCode(result));
        for (size_t f = 0; f < frames.size(); ++f) {
            const bool rejected = f == 10;
            EXPECT_EQ(
                    statuses[f],
                    rejected ? ZL_ErrorCode_temporaryLibraryLimitation : 0u)
                    << "frame " << f;
            EXPECT_EQ(
                    decoded[f],
                    rejected ? std::string(100, 'z') : patternOf(100, 3))
                    << "frame " << f;
        }
        EXPECT_EQ(pool.size(), parsed.chunks.size());
    }
}

TEST(GPUDecompressTest, DecompressChunksFailsOnACallErrorInAnyTask)
{
    // The first task fails with an error of a frame, so its frames would plan
    // alone. No host range holds all of the chunk of frame 100, in the second
    // task, which is an error of the call, and the call returns it before any
    // frame plans alone. This fails if a frame error hides the error of the
    // call, with either executor.
    const std::vector<std::string> frames = framesWithOneUnplannable();
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::parseFrames(hostStream(), hostFramesOf(frames), parsed)));
    const auto chunk = std::find_if(
            parsed.chunks.begin(),
            parsed.chunks.end(),
            [](const gpu::GPUChunk& c) { return c.frameIdx == 100; });
    ASSERT_NE(chunk, parsed.chunks.end());
    const size_t split = chunk->chunkOffset + chunk->chunkSize - 1;
    const poly::span<const std::byte> frame_h =
            parsed.frames[100].ranges_h.at(0).bytes_h;
    parsed.frames[100].ranges_h = {
        { .offset = 0, .bytes_h = frame_h.subspan(0, split) },
        { .offset = split, .bytes_h = frame_h.subspan(split) },
    };
    // Each frame gets a non-null buffer: a null buffer for a nonempty output is
    // also a call error, which would hide the error of the split chunk.
    std::vector<std::byte> outputs(frames.size() * 100);
    std::vector<poly::span<std::byte>> dsts_d;
    dsts_d.reserve(frames.size());
    for (size_t f = 0; f < frames.size(); ++f) {
        dsts_d.push_back(
                poly::span<std::byte>{ outputs }.subspan(f * 100, 100));
    }
    gpu::testkit::ThreadPoolExecutor threads{ 4 };

    for (const gpu::Executor& executor :
         { gpu::Executor{}, gpu::Executor{ threads.executor() } }) {
        gpu::DCtxPool pool;
        gpu::PerCallDeviceMemoryProvider deviceMemory;

        ZL_GPU_DecodeStatus decodeStatus = statusOutputs();
        ZL_Report const result           = gpu::decompressChunks(
                hostStream(),
                dsts_d,
                {},
                decodeStatus,
                parsed,
                pool,
                deviceMemory,
                executor);

        EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
        // The error comes from a pooled core context, which the pool can
        // reuse or free after the call.
        EXPECT_EQ(ZL_E_dy(ZL_RES_error(result)), nullptr);
    }
}

TEST(GPUDecompressTest, DCtxDecodesEachPlanningTaskIntoTheOutputsOfItsFrames)
{
    // 200 one-chunk frames of different sizes make four planning tasks.
    constexpr size_t kNumFrames = 200;
    std::vector<std::string> values;
    std::vector<std::string> frames;
    values.reserve(kNumFrames);
    frames.reserve(kNumFrames);
    for (size_t f = 0; f < kNumFrames; ++f) {
        values.push_back(patternOf(100 + f, 3 + 2 * f));
        frames.push_back(makeStoredFrame(values.back()));
    }
    std::vector<ZL_GPU_Frame> sources;
    sources.reserve(frames.size());
    for (const std::string& frame : frames) {
        sources.push_back(
                { .src_d   = nullptr,
                  .src_h   = frame.data(),
                  .srcSize = frame.size() });
    }
    std::vector<std::string> decoded;
    std::vector<size_t> expectedSizes;
    decoded.reserve(values.size());
    expectedSizes.reserve(values.size());
    for (const std::string& value : values) {
        decoded.emplace_back(value.size(), '\0');
        expectedSizes.push_back(value.size());
    }
    std::vector<poly::span<std::byte>> dsts_d;
    dsts_d.reserve(decoded.size());
    for (std::string& output : decoded) {
        dsts_d.emplace_back(
                reinterpret_cast<std::byte*>(output.data()), output.size());
    }
    std::vector<size_t> sizes(values.size());
    gpu::DCtx dctx;
    ASSERT_FALSE(ZL_isError(dctx.refDevice(hostDevice())));

    ZL_GPU_DecodeStatus decodeStatus = statusOutputs();
    ZL_Report const result =
            dctx.decompress(dsts_d, sizes, decodeStatus, sources, nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), kNumFrames);
    EXPECT_EQ(decoded, values);
    EXPECT_EQ(sizes, expectedSizes);
}

/// A frame of @p values, an even number of bytes, with one float_deconstruct
/// run of bf16 elements.
std::string makeBf16DeconstructFrame(const std::string& values)
{
    Compressor compressor;
    const GraphID bf16 = compressor.buildStaticGraph(
            nodes::BFloat16Deconstruct::node,
            { graphs::Store{}(), graphs::Store{}() });
    const GraphID graph = nodes::ConvertSerialToNumLE16{}(compressor, bf16);
    return gpu::testkit::makeFrameWithGraph(
            compressor, graph, Input::refSerial(values.data(), values.size()));
}

/// The descriptor of a run of the kernels of @c floatDeconstructTestKernels.
struct TestDescriptor {
    uint32_t frameIndex;
    uint32_t unused;
    uint64_t reportRank;
};

/**
 * A kernel table with one float_deconstruct kernel, which takes one
 * @c TestDescriptor for each run and 32 bytes of other scratch for each part,
 * decodes nothing, and launches with @p Launch.
 */
template <decltype(gpu::DecodeKernel::launch) Launch>
gpu::DecodeKernelTable floatDeconstructTestKernels()
{
    static constexpr gpu::DecodeKernel kKernels[] = {
        {
                .name    = "float_deconstruct.test",
                .accepts = [](const gpu::CodecRunInfo&) { return true; },
                .measure =
                        [](poly::span<const gpu::CodecRunInfo> runs,
                           gpu::ShardMeasure& measure) {
                            measure               = {
                                              .scratch = { .numDescriptors = runs.size(),
                                                           .extraBytes     = 32 },
                            };
                            return ZL_returnSuccess();
                        },
                .choose =
                        [](poly::span<const gpu::ShardMeasure>,
                           gpu::BatchChoices& choices) {
                            choices               = { .descriptorSize =
                                                              sizeof(TestDescriptor),
                                                      .alignment = 16 };
                            return ZL_returnSuccess();
                        },
                .describe =
                        [](const gpu::BatchChoices&,
                           poly::span<const gpu::BoundCodecRun> runs,
                           poly::span<std::byte> descriptors_h) {
                            for (size_t r = 0; r < runs.size(); ++r) {
                                const TestDescriptor descriptor{
                                    .frameIndex = runs[r].info.frameIndex,
                                    .unused     = 0,
                                    .reportRank = runs[r].info.reportRank,
                                };
                                std::memcpy(
                                        descriptors_h
                                                .subspan(
                                                        r * sizeof(descriptor),
                                                        sizeof(descriptor))
                                                .data(),
                                        &descriptor,
                                        sizeof(descriptor));
                            }
                            return ZL_returnSuccess();
                        },
                .launch                           = Launch,
        },
    };
    gpu::DecodeKernelTable kernels{};
    kernels[ZL_StandardTransformID_float_deconstruct] = kKernels;
    return kernels;
}

ZL_Report launchNothing(
        const gpu::BatchChoices&,
        poly::span<const std::byte>,
        void*,
        size_t,
        gpu::FailureOutputs,
        void*)
{
    return ZL_returnSuccess();
}

class ContextTaggedPlatform final : public CountingPlatform {
   public:
    ContextTaggedPlatform(
            std::shared_ptr<CountingState> state,
            void* secondContextStream) noexcept
            : CountingPlatform(std::move(state)),
              secondContextStream_(secondContextStream)
    {
    }

    ZL_Report bindStream(
            gpu::DeviceId,
            void* native,
            std::optional<gpu::ExecutionContextId>& context) override
    {
        context = gpu::ExecutionContextId{
            .primary   = native == secondContextStream_ ? 2u : 1u,
            .secondary = 0u,
        };
        return ZL_returnSuccess();
    }

   private:
    void* secondContextStream_;
};

class ContextTaggedDevice final : public CountingDevice {
   public:
    explicit ContextTaggedDevice(gpu::DecodeKernelTable kernels)
            : ContextTaggedDevice(
                      std::make_shared<CountingState>(),
                      std::move(kernels))
    {
    }

    void* otherContextStream()
    {
        return &otherContextStream_;
    }

   private:
    ContextTaggedDevice(
            std::shared_ptr<CountingState> state,
            gpu::DecodeKernelTable kernels)
            : CountingDevice(
                      state,
                      std::make_unique<ContextTaggedPlatform>(
                              state,
                              &otherContextStream_),
                      gpu::DeviceId{ 1 },
                      std::move(kernels),
                      false)
    {
    }

    int otherContextStream_ = 0;
};

TEST(GPUDecompressTest, RefDeviceRejectsChangingDeviceWhileFramesArePrepared)
{
    // A prepared plan belongs to one immutable Device. Switching to another
    // device (or detaching to null) while a plan is pending must fail with
    // parameter_invalid without dropping the plan; re-attaching the same
    // device is allowed and finishing on it succeeds.
    constexpr size_t kOutputBytes = 200;
    const auto frame = makeBf16DeconstructFrame(patternOf(kOutputBytes, 5));
    const ZL_GPU_Frame source = gpu::testkit::hostFrame(bytes(frame));
    alignas(16) std::byte output_d[kOutputBytes]{};
    const poly::span<std::byte> dsts_d[]{ output_d };
    CountingDevice first{ floatDeconstructTestKernels<launchNothing>() };
    CountingDevice second{ floatDeconstructTestKernels<launchNothing>() };
    gpu::DCtx dctx;
    ASSERT_FALSE(ZL_isError(dctx.refDevice(first)));
    ASSERT_FALSE(
            ZL_isError(dctx.prepareFrames({}, {}, { &source, 1 }, nullptr)));

    EXPECT_EQ(
            ZL_errorCode(dctx.refDevice(second)),
            ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(
            ZL_errorCode(dctx.refDevice(nullptr)),
            ZL_ErrorCode_parameter_invalid);
    EXPECT_FALSE(ZL_isError(dctx.refDevice(first)));

    uint64_t failure     = 0;
    uint32_t frameStatus = 0;
    uint32_t cpuFallback = 0;
    const ZL_GPU_DecodeStatus status{ .failure_d       = &failure,
                                      .frameStatuses_d = &frameStatus,
                                      .cpuFallback_h   = &cpuFallback };
    size_t decodedSize     = 0;
    const ZL_Report result = dctx.decompressPrepared(
            dsts_d, { &decodedSize, 1 }, status, nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), 1u);
    EXPECT_EQ(decodedSize, kOutputBytes);
    EXPECT_EQ(frameStatus, ZL_ErrorCode_no_error);

    // Once the prepared plan has been consumed, switching devices succeeds.
    EXPECT_FALSE(ZL_isError(dctx.refDevice(second)));
    EXPECT_FALSE(ZL_isError(dctx.refDevice(nullptr)));
}

TEST(GPUDecompressTest,
     DecompressPreparedRejectsDifferentExecutionContextAndKeepsPlanForRetry)
{
    // Finishing a prepared plan under a different execution context on the same
    // device must fail with parameter_invalid before any allocation or launch,
    // leaving the prepared plan intact for retry on the originating context.
    constexpr size_t kOutputBytes = 200;
    const auto frame = makeBf16DeconstructFrame(patternOf(kOutputBytes, 5));
    const ZL_GPU_Frame source = gpu::testkit::hostFrame(bytes(frame));
    alignas(16) std::byte output_d[kOutputBytes]{};
    const poly::span<std::byte> dsts_d[]{ output_d };
    ContextTaggedDevice device{ floatDeconstructTestKernels<launchNothing>() };
    const gpu::Result<gpu::Stream> boundPrimary = device.bindStream(nullptr);
    ASSERT_FALSE(boundPrimary.isError());
    EXPECT_EQ(
            boundPrimary.value().executionContext(),
            (gpu::ExecutionContextId{ 1u, 0u }));
    std::vector<gpu::Stream> forked;
    ASSERT_FALSE(ZL_isError(boundPrimary.value().fork(2, forked)));
    ASSERT_EQ(forked.size(), 2u);
    EXPECT_EQ(
            forked[0].executionContext(),
            boundPrimary.value().executionContext());
    EXPECT_EQ(
            forked[1].executionContext(),
            boundPrimary.value().executionContext());
    EXPECT_FALSE(ZL_isError(boundPrimary.value().join(forked)));

    gpu::DCtx dctx;
    ASSERT_FALSE(ZL_isError(dctx.refDevice(device)));
    ASSERT_FALSE(
            ZL_isError(dctx.prepareFrames({}, {}, { &source, 1 }, nullptr)));

    uint64_t failure     = 0;
    uint32_t frameStatus = 0;
    uint32_t cpuFallback = 0;
    const ZL_GPU_DecodeStatus status{ .failure_d       = &failure,
                                      .frameStatuses_d = &frameStatus,
                                      .cpuFallback_h   = &cpuFallback };
    size_t decodedSize           = 0;
    const size_t allocsBefore    = device.allocations;
    const ZL_Report wrongContext = dctx.decompressPrepared(
            dsts_d, { &decodedSize, 1 }, status, device.otherContextStream());

    EXPECT_EQ(ZL_errorCode(wrongContext), ZL_ErrorCode_parameter_invalid);
    EXPECT_EQ(device.allocations, allocsBefore);

    // Retrying on another native stream that shares the original execution
    // context consumes the retained plan and succeeds.
    int sameContextStream   = 0;
    const ZL_Report retried = dctx.decompressPrepared(
            dsts_d, { &decodedSize, 1 }, status, &sameContextStream);
    ASSERT_FALSE(ZL_isError(retried))
            << ZL_ErrorCode_toString(ZL_errorCode(retried));
    EXPECT_EQ(ZL_validResult(retried), 1u);
    EXPECT_EQ(decodedSize, kOutputBytes);
    EXPECT_EQ(frameStatus, ZL_ErrorCode_no_error);
}

TEST(GPUDecompressTest,
     RefDeviceRejectsReentrantSwitchDuringAllocationAndRetainsPlanForRetry)
{
    constexpr size_t kOutputBytes = 200;
    const std::string expected    = patternOf(kOutputBytes, 5);
    const auto frame              = makeStoredFrame(expected);
    const ZL_GPU_Frame source     = gpu::testkit::hostFrame(bytes(frame));
    std::string output(kOutputBytes, '\0');
    const poly::span<std::byte> dsts_d[]{
        { reinterpret_cast<std::byte*>(output.data()), output.size() }
    };

    CountingDevice first{ floatDeconstructTestKernels<launchNothing>(),
                          /*movesBytes=*/true };
    CountingDevice second{ floatDeconstructTestKernels<launchNothing>(),
                           /*movesBytes=*/true };
    gpu::DCtx dctx;
    ASSERT_FALSE(ZL_isError(dctx.refDevice(first)));
    ASSERT_FALSE(
            ZL_isError(dctx.prepareFrames({}, {}, { &source, 1 }, nullptr)));

    uint64_t failure     = 0;
    uint32_t frameStatus = ~0u;
    const ZL_GPU_DecodeStatus status{ .failure_d       = &failure,
                                      .frameStatuses_d = &frameStatus };

    class ReentrantProvider final : public gpu::DeviceMemoryProvider {
       public:
        ReentrantProvider(
                gpu::DCtx& dctx,
                gpu::Device& first,
                gpu::Device& second,
                const ZL_GPU_Frame& source,
                poly::span<const poly::span<std::byte>> dsts_d,
                const ZL_GPU_DecodeStatus& status) noexcept
                : dctx_{ dctx },
                  first_{ first },
                  second_{ second },
                  source_{ source },
                  dsts_d_{ dsts_d },
                  status_{ status }
        {
        }

        ZL_Report acquire(
                const gpu::Stream& stream,
                size_t size,
                size_t alignment,
                std::byte*& block_d) override
        {
            checkReentrant();
            if (failNext_) {
                failNext_ = false;
                return ZL_returnError(ZL_ErrorCode_allocation);
            }
            return inner_.acquire(stream, size, alignment, block_d);
        }

        void release(const gpu::Stream& stream, std::byte* block_d) noexcept
                override
        {
            checkReentrant();
            inner_.release(stream, block_d);
        }

        size_t checks = 0;

       private:
        void checkReentrant() noexcept
        {
            ++checks;
            EXPECT_FALSE(ZL_isError(dctx_.refDevice(first_)));
            EXPECT_EQ(
                    ZL_errorCode(dctx_.refDevice(second_)),
                    ZL_ErrorCode_parameter_invalid);
            EXPECT_EQ(
                    ZL_errorCode(dctx_.refDevice(nullptr)),
                    ZL_ErrorCode_parameter_invalid);
            EXPECT_EQ(
                    ZL_errorCode(dctx_.prepareFrames(
                            {}, {}, { &source_, 1 }, nullptr)),
                    ZL_ErrorCode_parameter_invalid);
            EXPECT_EQ(
                    ZL_errorCode(dctx_.decompressPrepared(
                            dsts_d_, {}, status_, nullptr)),
                    ZL_ErrorCode_parameter_invalid);
        }

        gpu::DCtx& dctx_;
        gpu::Device& first_;
        gpu::Device& second_;
        const ZL_GPU_Frame& source_;
        poly::span<const poly::span<std::byte>> dsts_d_;
        const ZL_GPU_DecodeStatus& status_;
        bool failNext_ = true;
        gpu::PerCallDeviceMemoryProvider inner_;
    } provider{ dctx, first, second, source, dsts_d, status };
    dctx.refMemoryProvider(&provider);

    size_t decodedSize = 0;
    EXPECT_EQ(
            ZL_errorCode(dctx.decompressPrepared(
                    dsts_d, { &decodedSize, 1 }, status, nullptr)),
            ZL_ErrorCode_allocation);
    EXPECT_EQ(provider.checks, 1u);

    const ZL_Report retried = dctx.decompressPrepared(
            dsts_d, { &decodedSize, 1 }, status, nullptr);
    ASSERT_FALSE(ZL_isError(retried))
            << ZL_ErrorCode_toString(ZL_errorCode(retried));
    EXPECT_EQ(provider.checks, 3u);
    EXPECT_EQ(ZL_validResult(retried), 1u);
    EXPECT_EQ(decodedSize, kOutputBytes);
    EXPECT_EQ(frameStatus, ZL_ErrorCode_no_error);
    EXPECT_EQ(output, expected);

    dctx.refMemoryProvider(nullptr);
    EXPECT_FALSE(ZL_isError(dctx.refDevice(second)));
    EXPECT_FALSE(ZL_isError(dctx.refDevice(nullptr)));
}

TEST(GPUDecompressTest, SharesOneImmutableDeviceAcrossTwoContexts)
{
    // Multiple DCtx instances can borrow and decode on one immutable Device.
    constexpr size_t kOutputBytes = 200;
    const auto frame = makeBf16DeconstructFrame(patternOf(kOutputBytes, 5));
    const ZL_GPU_Frame source = gpu::testkit::hostFrame(bytes(frame));
    alignas(16) std::byte firstOut_d[kOutputBytes]{};
    alignas(16) std::byte secondOut_d[kOutputBytes]{};
    const poly::span<std::byte> firstDsts[]{ firstOut_d };
    const poly::span<std::byte> secondDsts[]{ secondOut_d };
    CountingDevice shared{ floatDeconstructTestKernels<launchNothing>() };
    gpu::DCtx firstDctx;
    gpu::DCtx secondDctx;
    ASSERT_FALSE(ZL_isError(firstDctx.refDevice(shared)));
    ASSERT_FALSE(ZL_isError(secondDctx.refDevice(shared)));

    uint64_t failure     = 0;
    uint32_t frameStatus = 0;
    const ZL_GPU_DecodeStatus status{ .failure_d       = &failure,
                                      .frameStatuses_d = &frameStatus };
    size_t firstSize  = 0;
    size_t secondSize = 0;
    ASSERT_FALSE(ZL_isError(firstDctx.decompress(
            firstDsts, { &firstSize, 1 }, status, { &source, 1 }, nullptr)));
    ASSERT_FALSE(ZL_isError(secondDctx.decompress(
            secondDsts, { &secondSize, 1 }, status, { &source, 1 }, nullptr)));
    EXPECT_EQ(firstSize, kOutputBytes);
    EXPECT_EQ(secondSize, kOutputBytes);
}

TEST(GPUDecompressTest, PlanningCallsAFrameBrokenOnlyIfTheCpuRejectsItToo)
{
    // A frame that planning calls broken never goes to the CPU, so the CPU
    // must reject it too, with the same buffer. Each fixture is a stored or a
    // bf16 frame, whole, cut at many lengths, with bytes after its end, with
    // one byte changed at many places, or with a buffer 1 byte too small. The
    // CPU decoder skips the checksums, so a changed payload byte decodes
    // there, and only its parser and its buffer checks can reject a frame.
    // A frame whose header core's parser rejects is broken, because the CPU
    // decoder runs the same parser. A format version below 21 that core
    // supports is a limit of the GPU decoder, so formatVersion_unsupported
    // still sends a frame to the CPU. This fails if planning calls a frame
    // broken that core's CPU decoder decodes, sends a frame to the CPU whose
    // header core rejects, or if the changed frames stop reaching a broken
    // code. The CPU context registers no custom
    // transform, so this test cannot see a frame that only a CPU decoder with a
    // custom transform decodes.
    const std::string stored = makeStoredFrame(patternOf(300, 3));
    const std::string bf16   = makeBf16DeconstructFrame(patternOf(200, 5));
    std::vector<std::pair<std::string, size_t>> fixtures;
    for (const std::string& frame : { stored, bf16 }) {
        const size_t capacity = frame == stored ? 300 : 200;
        fixtures.emplace_back(frame, capacity);
        fixtures.emplace_back(frame, capacity - 1);
        for (size_t size = 0; size < frame.size(); size += 3) {
            fixtures.emplace_back(frame.substr(0, size), capacity);
        }
        fixtures.emplace_back(frame + '\0', capacity);
        fixtures.emplace_back(frame + '\x7f', capacity);
        fixtures.emplace_back(frame + frame, capacity);
        // Every byte of the headers, which planning parses, changes in four
        // ways, and every second byte after them in two.
        for (size_t at = 0; at < frame.size(); ++at) {
            const bool header = at < 96;
            if (!header && at % 2 != 0) {
                continue;
            }
            for (const unsigned char mask : { 0x01, 0x80, 0xff, 0x00 }) {
                if (!header && (mask == 0xff || mask == 0x00)) {
                    continue;
                }
                std::string changed = frame;
                changed[at]         = mask == 0x00
                                ? '\0'
                                : static_cast<char>(changed[at] ^ mask);
                fixtures.emplace_back(std::move(changed), capacity);
            }
        }
    }
    CountingDevice device{ floatDeconstructTestKernels<launchNothing>() };
    gpu::DCtx dctx;
    ASSERT_FALSE(ZL_isError(dctx.refDevice(device)));
    const std::unique_ptr<ZL_DCtx, decltype(&ZL_DCtx_free)> cpu{
        ZL_DCtx_create(), ZL_DCtx_free
    };
    ASSERT_NE(cpu, nullptr);
    // Core resets the parameters after each decompression unless they are
    // sticky.
    ASSERT_FALSE(ZL_isError(
            ZL_DCtx_setParameter(cpu.get(), ZL_DParam_stickyParameters, 1)));
    ASSERT_FALSE(ZL_isError(ZL_DCtx_setParameter(
            cpu.get(),
            ZL_DParam_checkCompressedChecksum,
            ZL_TernaryParam_disable)));
    ASSERT_FALSE(ZL_isError(ZL_DCtx_setParameter(
            cpu.get(),
            ZL_DParam_checkContentChecksum,
            ZL_TernaryParam_disable)));
    std::set<uint32_t> brokenCodes;

    for (size_t i = 0; i < fixtures.size(); ++i) {
        const auto& [frame, capacity] = fixtures[i];
        const ZL_GPU_Frame source     = gpu::testkit::hostFrame(bytes(frame));
        std::string output(capacity, 'z');
        const poly::span<std::byte> dst_d{
            reinterpret_cast<std::byte*>(output.data()), output.size()
        };
        uint64_t failure     = 0;
        uint32_t frameStatus = 0;
        uint32_t cpuFallback = 0;
        ZL_GPU_DecodeStatus status{ .failure_d       = &failure,
                                    .frameStatuses_d = &frameStatus,
                                    .cpuFallback_h   = &cpuFallback };

        ZL_Report const result = dctx.decompress(
                { &dst_d, 1 }, {}, status, { &source, 1 }, nullptr);

        ASSERT_FALSE(ZL_isError(result))
                << "fixture " << i << ": "
                << ZL_ErrorCode_toString(ZL_errorCode(result));
        const ZL_Report header = ZL_getHeaderSize(frame.data(), frame.size());
        EXPECT_FALSE(ZL_isError(header) && cpuFallback != 0)
                << "fixture " << i << " goes to the CPU, but core's header "
                << "parser rejects it with "
                << ZL_ErrorCode_toString(ZL_errorCode(header));
        if (ZL_validResult(result) == 1 || cpuFallback != 0) {
            continue;
        }
        brokenCodes.insert(frameStatus);
        EXPECT_NE(frameStatus, 0u) << "fixture " << i;
        EXPECT_EQ(ZL_GPU_failureCode(failure), frameStatus) << "fixture " << i;
        std::string cpuOutput(capacity, '\0');
        EXPECT_TRUE(ZL_isError(ZL_DCtx_decompress(
                cpu.get(),
                cpuOutput.data(),
                cpuOutput.size(),
                frame.data(),
                frame.size())))
                << "fixture " << i << " is broken with "
                << ZL_ErrorCode_toString(static_cast<ZL_ErrorCode>(frameStatus))
                << ", but the CPU decodes it";
    }
    for (const uint32_t code : { ZL_ErrorCode_srcSize_tooSmall,
                                 ZL_ErrorCode_srcSize_tooLarge,
                                 ZL_ErrorCode_header_unknown,
                                 ZL_ErrorCode_corruption,
                                 ZL_ErrorCode_nodeRegen_countIncorrect,
                                 ZL_ErrorCode_internalBuffer_tooSmall,
                                 ZL_ErrorCode_dstCapacity_tooSmall }) {
        EXPECT_EQ(brokenCodes.count(code), 1u)
                << "no changed frame gets "
                << ZL_ErrorCode_toString(static_cast<ZL_ErrorCode>(code));
    }
}

/// A custom codec that copies its input, for a frame that only a decoder
/// with the custom transform decodes.
ZL_Report copyEncoder(ZL_Encoder* eictx, const ZL_Input* in) noexcept
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(eictx);
    const size_t n       = ZL_Input_numElts(in);
    ZL_Output* const out = ZL_Encoder_createTypedStream(eictx, 0, n, 1);
    ZL_ERR_IF_NULL(out, allocation);
    std::memcpy(ZL_Output_ptr(out), ZL_Input_ptr(in), n);
    ZL_ERR_IF_ERR(ZL_Output_commit(out, n));
    return ZL_returnSuccess();
}

ZL_Report copyDecoder(ZL_Decoder* dictx, const ZL_Input* src[]) noexcept
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(dictx);
    const size_t n       = ZL_Input_numElts(src[0]);
    ZL_Output* const out = ZL_Decoder_create1OutStream(dictx, n, 1);
    ZL_ERR_IF_NULL(out, allocation);
    std::memcpy(ZL_Output_ptr(out), ZL_Input_ptr(src[0]), n);
    ZL_ERR_IF_ERR(ZL_Output_commit(out, n));
    return ZL_returnSuccess();
}

/// @p input compressed to a stored frame, without the frame's one chunk, and
/// with a header comment, because core needs at least 9 bytes of frame.
std::string frameWithoutChunksOf(const std::string& input)
{
    Compressor compressor;
    compressor.selectStartingGraph(graphs::Store{}());
    CCtx cctx;
    cctx.refCompressor(compressor);
    cctx.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    cctx.setParameter(CParam::CompressedChecksum, ZL_TernaryParam_disable);
    cctx.setParameter(CParam::ContentChecksum, ZL_TernaryParam_disable);
    EXPECT_FALSE(ZL_isError(ZL_CCtx_addHeaderComment(cctx.get(), "pad", 3)));
    const std::vector<std::string> wholes = { cctx.compressOne(
            Input::refSerial(input.data(), input.size())) };
    gpu::ParsedFrames parsed;
    EXPECT_FALSE(ZL_isError(
            gpu::parseFrames(hostStream(), hostFramesOf(wholes), parsed)));
    EXPECT_EQ(parsed.chunks.size(), 1u);
    const gpu::GPUChunk& chunk = parsed.chunks.at(0);
    return wholes[0].substr(0, chunk.chunkOffset)
            + wholes[0].substr(chunk.chunkOffset + chunk.chunkSize);
}

TEST(GPUDecompressTest, PlanningSortsAFrameWithoutChunksByItsDeclaredOutputs)
{
    // The compressor never writes a frame without chunks. Core decodes such a
    // frame into a typed buffer if each declared output is empty, and else
    // rejects it as corrupt. The GPU decoder plans no such frame: the empty
    // frame needs the CPU, and the other frame is broken.
    const std::unique_ptr<ZL_DCtx, decltype(&ZL_DCtx_free)> cpu{
        ZL_DCtx_create(), ZL_DCtx_free
    };
    for (const std::string& input : { std::string(), patternOf(300, 3) }) {
        const std::string frame = frameWithoutChunksOf(input);
        const std::unique_ptr<ZL_TypedBuffer, decltype(&ZL_TypedBuffer_free)>
                typed{ ZL_TypedBuffer_create(), ZL_TypedBuffer_free };
        const ZL_Report onCpu = ZL_DCtx_decompressTBuffer(
                cpu.get(), typed.get(), frame.data(), frame.size());

        const OneFrameOutcome outcome =
                decodeOneFrame(frame, input.size() + 16);

        ASSERT_FALSE(ZL_isError(outcome.result));
        EXPECT_EQ(ZL_validResult(outcome.result), 0u);
        if (input.empty()) {
            ASSERT_FALSE(ZL_isError(onCpu));
            EXPECT_EQ(
                    outcome.frameStatus,
                    ZL_ErrorCode_temporaryLibraryLimitation);
            EXPECT_EQ(
                    outcome.cpuFallback,
                    ZL_ErrorCode_temporaryLibraryLimitation);
            EXPECT_EQ(outcome.failure, 0u);
        } else {
            ASSERT_EQ(ZL_errorCode(onCpu), ZL_ErrorCode_corruption);
            EXPECT_EQ(outcome.frameStatus, ZL_ErrorCode_corruption);
            EXPECT_EQ(outcome.cpuFallback, 0u);
            EXPECT_EQ(
                    ZL_GPU_failureCode(outcome.failure),
                    ZL_ErrorCode_corruption);
        }
    }
}

TEST(GPUDecompressTest, PlanningCallsAnInvalidStandardGraphBroken)
{
    // Byte 12 of this bf16 frame belongs to its decode graph. With its top
    // bit flipped, a node reads more streams than the chunk has, and core's
    // parser rejects the graph with graph_invalid. The graph names no custom
    // transform, so no CPU decoder decodes the frame: it is broken.
    std::string frame = makeBf16DeconstructFrame(patternOf(200, 5));
    frame[12] ^= '\x80';
    std::string cpuOutput(200, '\0');
    ASSERT_EQ(
            ZL_errorCode(ZL_decompress(
                    cpuOutput.data(),
                    cpuOutput.size(),
                    frame.data(),
                    frame.size())),
            ZL_ErrorCode_graph_invalid);

    const OneFrameOutcome outcome = decodeOneFrame(frame, 200);

    ASSERT_FALSE(ZL_isError(outcome.result));
    EXPECT_EQ(outcome.frameStatus, ZL_ErrorCode_corruption);
    EXPECT_EQ(outcome.cpuFallback, 0u);
    EXPECT_EQ(ZL_GPU_failureCode(outcome.failure), ZL_ErrorCode_corruption);
}

TEST(GPUDecompressTest, PlanningCallsAFrameBrokenIfCoresHeaderParserRejectsIt)
{
    // Core's frame-header parser rejects an output of unknown size with
    // temporaryLibraryLimitation, more outputs than the format version allows
    // with outputs_tooNumerous, and a magic number of no version that core
    // supports with formatVersion_unsupported. No decoder setting changes
    // these limits, and the CPU decoder runs the same parser, so each frame is
    // broken, with a code of the broken list. This fails if planning sends
    // such a frame to the CPU, or keeps a code that also means "needs the
    // CPU".
    const std::string input = patternOf(300, 3);
    const std::string frame = makeStoredFrame(input);
    struct Case {
        ZL_ErrorCode coreCode;
        ZL_ErrorCode status;
    };
    for (const Case c :
         { Case{ ZL_ErrorCode_temporaryLibraryLimitation,
                 ZL_ErrorCode_corruption },
           Case{ ZL_ErrorCode_outputs_tooNumerous, ZL_ErrorCode_corruption },
           Case{ ZL_ErrorCode_formatVersion_unsupported,
                 ZL_ErrorCode_header_unknown } }) {
        // A copy of the frame with one header byte changed so that core's
        // parser rejects it with the code of the case.
        std::string changed;
        for (size_t at = 0; at < 16 && changed.empty(); ++at) {
            for (int mask = 1; mask < 256 && changed.empty(); ++mask) {
                std::string copy = frame;
                copy[at]         = static_cast<char>(copy[at] ^ mask);
                const ZL_Report header =
                        ZL_getHeaderSize(copy.data(), copy.size());
                if (ZL_isError(header) && ZL_errorCode(header) == c.coreCode) {
                    changed = std::move(copy);
                }
            }
        }
        ASSERT_FALSE(changed.empty()) << ZL_ErrorCode_toString(c.coreCode);
        std::string cpuOutput(input.size(), '\0');
        ASSERT_TRUE(ZL_isError(ZL_decompress(
                cpuOutput.data(),
                cpuOutput.size(),
                changed.data(),
                changed.size())));

        const OneFrameOutcome outcome = decodeOneFrame(changed, input.size());

        ASSERT_FALSE(ZL_isError(outcome.result));
        EXPECT_EQ(outcome.frameStatus, (uint32_t)c.status)
                << ZL_ErrorCode_toString(c.coreCode);
        EXPECT_EQ(outcome.cpuFallback, 0u) << ZL_ErrorCode_toString(c.coreCode);
        EXPECT_EQ(ZL_GPU_failureCode(outcome.failure), (uint32_t)c.status)
                << ZL_ErrorCode_toString(c.coreCode);
    }
}

TEST(GPUDecompressTest, PlanningCallsAFrameBrokenIfCoresChunkParserRejectsIt)
{
    // Core's chunk parser rejects a second chunk that declares more nodes
    // than the format version allows with temporaryLibraryLimitation, and a
    // chunk-header byte that names a transform or a count that the format
    // version does not allow with formatVersion_unsupported. These limits
    // depend only on the format version, and the CPU decoder parses every
    // chunk header with the same parser, so both frames are broken, with
    // corruption. This fails if planning sends either frame to the CPU, or
    // keeps a code that also means "needs the CPU".
    const std::string input = patternOf(200, 5);
    Compressor compressor;
    compressor.selectStartingGraph(graphs::Store{}());
    CCtx cctx;
    cctx.refCompressor(compressor);
    cctx.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    cctx.setParameter(CParam::CompressedChecksum, ZL_TernaryParam_disable);
    cctx.setParameter(CParam::ContentChecksum, ZL_TernaryParam_disable);
    const std::vector<std::string> wholes = { cctx.compressOne(
            Input::refSerial(input.data(), input.size())) };
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::parseFrames(hostStream(), hostFramesOf(wholes), parsed)));
    ASSERT_EQ(parsed.chunks.size(), 1u);
    const size_t chunkEnd =
            parsed.chunks[0].chunkOffset + parsed.chunks[0].chunkSize;
    // The node count is a varint of 32767, more nodes than core takes.
    const std::string tooManyNodes = wholes[0].substr(0, chunkEnd)
            + "\xFF\xFF\x01" + wholes[0].substr(chunkEnd);
    const auto cpuCode = [&](const std::string& frame) {
        std::string cpuOutput(input.size(), '\0');
        return ZL_errorCode(ZL_decompress(
                cpuOutput.data(),
                cpuOutput.size(),
                frame.data(),
                frame.size()));
    };
    // The chunk header of the bf16 frame names its transforms.
    const std::string bf16 = makeBf16DeconstructFrame(input);
    gpu::ParsedFrames parsedBf16;
    ASSERT_FALSE(ZL_isError(
            gpu::parseFrames(
                    hostStream(), hostFramesOf({ bf16 }), parsedBf16)));
    const gpu::GPUChunk& chunk = parsedBf16.chunks.at(0);
    std::string unsupported;
    for (size_t at = chunk.chunkOffset;
         at < chunk.chunkOffset + chunk.chunkHeaderSize && unsupported.empty();
         ++at) {
        for (int mask = 1; mask < 256 && unsupported.empty(); ++mask) {
            std::string copy = bf16;
            copy[at]         = static_cast<char>(copy[at] ^ mask);
            if (cpuCode(copy) == ZL_ErrorCode_formatVersion_unsupported) {
                unsupported = std::move(copy);
            }
        }
    }
    ASSERT_EQ(cpuCode(tooManyNodes), ZL_ErrorCode_temporaryLibraryLimitation);
    ASSERT_FALSE(unsupported.empty());

    const std::string* const frames[] = { &tooManyNodes, &unsupported };
    for (const std::string* frame : frames) {
        const OneFrameOutcome outcome = decodeOneFrame(*frame, input.size());

        ASSERT_FALSE(ZL_isError(outcome.result))
                << ZL_ErrorCode_toString(ZL_errorCode(outcome.result));
        EXPECT_EQ(ZL_validResult(outcome.result), 0u);
        EXPECT_EQ(outcome.frameStatus, (uint32_t)ZL_ErrorCode_corruption);
        EXPECT_EQ(outcome.cpuFallback, 0u);
        EXPECT_EQ(
                ZL_GPU_failureCode(outcome.failure),
                (uint32_t)ZL_ErrorCode_corruption);
    }
}

TEST(GPUDecompressTest, PlanningSendsACustomTransformFrameToTheCpu)
{
    // The GPU decoder's core contexts register no custom transform, so core
    // cannot resolve the graph of this frame, but a CPU decoder that
    // registers the transform decodes it. So the frame needs the CPU: it gets
    // a CPU fallback entry, and the word stays clear.
    static const ZL_Type outTypes[] = { ZL_Type_serial };
    const ZL_TypedGraphDesc graphDesc{ .CTid           = 0x4242,
                                       .inStreamType   = ZL_Type_serial,
                                       .outStreamTypes = outTypes,
                                       .nbOutStreams   = 1 };
    Compressor compressor;
    ZL_TypedEncoderDesc encoder{};
    encoder.gd          = graphDesc;
    encoder.transform_f = copyEncoder;
    encoder.name        = "test_copy";
    const ZL_NodeID node =
            ZL_Compressor_registerTypedEncoder(compressor.get(), &encoder);
    ASSERT_NE(node.nid, ZL_NODE_ILLEGAL.nid);
    const ZL_GraphID graph = ZL_Compressor_registerStaticGraph_fromNode1o(
            compressor.get(), node, ZL_GRAPH_STORE);
    const std::string values = patternOf(3000, 3);
    const std::string frame  = gpu::testkit::makeFrameWithGraph(
            compressor, graph, Input::refSerial(values.data(), values.size()));
    const std::unique_ptr<ZL_DCtx, decltype(&ZL_DCtx_free)> cpu{
        ZL_DCtx_create(), ZL_DCtx_free
    };
    ZL_TypedDecoderDesc decoder{};
    decoder.gd          = graphDesc;
    decoder.transform_f = copyDecoder;
    decoder.name        = "test_copy";
    ASSERT_FALSE(ZL_isError(ZL_DCtx_registerTypedDecoder(cpu.get(), &decoder)));
    std::string cpuOutput(values.size(), '\0');
    ASSERT_FALSE(ZL_isError(ZL_DCtx_decompress(
            cpu.get(),
            cpuOutput.data(),
            cpuOutput.size(),
            frame.data(),
            frame.size())));
    ASSERT_EQ(cpuOutput, values);

    const OneFrameOutcome outcome = decodeOneFrame(frame, values.size());

    ASSERT_FALSE(ZL_isError(outcome.result));
    EXPECT_EQ(ZL_validResult(outcome.result), 0u);
    EXPECT_EQ(outcome.failure, 0u);
    EXPECT_EQ(outcome.cpuFallback, ZL_ErrorCode_temporaryLibraryLimitation);
    EXPECT_EQ(outcome.frameStatus, ZL_ErrorCode_temporaryLibraryLimitation);
}

/// Fails as a launch fails after the call takes its block.
ZL_Report launchFails(
        const gpu::BatchChoices&,
        poly::span<const std::byte>,
        void*,
        size_t,
        gpu::FailureOutputs,
        void*)
{
    return ZL_returnError(ZL_ErrorCode_transform_executionFailure);
}

TEST(GPUDecompressTest, CApiReleasesTheCallersBlockAlsoAfterAnError)
{
    // The launch fails after the call gets the block for the upload. This
    // fails if the error skips the release of the caller's block.
    const std::string values  = patternOf(100, 3);
    const std::string frame   = makeBf16DeconstructFrame(values);
    const ZL_GPU_Frame source = gpu::testkit::hostFrame(bytes(frame));
    std::string decoded(values.size(), '\0');
    void* const dst_d        = decoded.data();
    const size_t dstCapacity = decoded.size();
    CountingCProvider counting;
    const ZL_GPU_MemoryProviderDesc desc = counting.desc();
    const MemoryProviderPtr memory =
            makeProvider(ZL_GPU_MemoryProvider_create(&desc));
    ASSERT_NE(memory, nullptr);
    CountingDevice countingDevice{ floatDeconstructTestKernels<launchFails>() };
    ZL_GPU_Device_s backend{ countingDevice.takeDevice() };
    const GpuDCtxPtr dctx{ ZL_GPU_DCtx_create(), &ZL_GPU_DCtx_free };
    ASSERT_NE(dctx, nullptr);
    ASSERT_FALSE(ZL_isError(ZL_GPU_DCtx_refDevice(dctx.get(), &backend)));
    ZL_GPU_DCtx_refMemoryProvider(dctx.get(), memory.get());

    ZL_GPU_DecodeStatus decodeStatus = statusOutputs();
    ZL_Report const result           = ZL_GPU_DCtx_decompress(
            dctx.get(),
            &dst_d,
            &dstCapacity,
            nullptr,
            &source,
            1,
            &decodeStatus,
            cApiStream());

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_transform_executionFailure);
    EXPECT_EQ(counting.allocations, 1u);
    EXPECT_EQ(counting.releases, 1u);
    EXPECT_EQ(counting.released, counting.allocated);
}

TEST(GPUDecompressTest, DCtxTakesOneBlockAndOneUploadForAllPlanningTasks)
{
    // 200 adjacent host frames make four planning tasks; each task needs a
    // non-zero workspace (2-byte aligned bf16 output) and merged batch scratch.
    // This fails if each planning task acquires its own block or uploads its
    // frames separately.
    constexpr size_t kNumFrames = 200;
    constexpr size_t kFrameSize = 100;
    const std::string frame =
            makeBf16DeconstructFrame(patternOf(kFrameSize, 3));
    std::string frames_h;
    frames_h.reserve(kNumFrames * frame.size());
    for (size_t f = 0; f < kNumFrames; ++f) {
        frames_h += frame;
    }
    std::vector<ZL_GPU_Frame> sources;
    std::vector<std::byte> output(kNumFrames * kFrameSize);
    std::vector<poly::span<std::byte>> dsts_d;
    sources.reserve(kNumFrames);
    dsts_d.reserve(kNumFrames);
    for (size_t f = 0; f < kNumFrames; ++f) {
        sources.push_back(
                { .src_d   = nullptr,
                  .src_h   = frames_h.data() + f * frame.size(),
                  .srcSize = frame.size() });
        dsts_d.push_back(
                poly::span<std::byte>{ output }.subspan(
                        kFrameSize * f, kFrameSize));
    }
    CountingDevice device{ floatDeconstructTestKernels<launchNothing>() };
    gpu::DCtx dctx;
    ASSERT_FALSE(ZL_isError(dctx.refDevice(device)));

    ZL_GPU_DecodeStatus decodeStatus = statusOutputs();
    ZL_Report const result =
            dctx.decompress(dsts_d, {}, decodeStatus, sources, nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(device.allocations, 1u);
    EXPECT_EQ(device.uploads, 1u);
    EXPECT_GT(device.lastAllocatedSize, frames_h.size());
}

TEST(GPUDecompressTest, DCtxRejectsBadFailureOutputsBeforeAnyWork)
{
    // Kernels set the failure word with a 64-bit atomic and the frame status
    // array with 32-bit atomics. So a call with a null or unaligned word, or a
    // null or unaligned array, must fail before it copies, allocates,
    // initializes the statuses, or launches, and no enqueued work can use
    // them. The first frame has only a device copy, so parsing it would gather
    // its jump table.
    const std::string values     = patternOf(3000, 5);
    const std::string frame      = makeStoredFrame(values);
    const ZL_GPU_Frame sources[] = {
        { .src_d = frame.data(), .src_h = nullptr, .srcSize = frame.size() },
        { .src_d = nullptr, .src_h = frame.data(), .srcSize = frame.size() },
    };
    std::vector<std::byte> outputs(2 * values.size());
    const poly::span<std::byte> dsts_d[] = {
        { outputs.data(), values.size() },
        { outputs.data() + values.size(), values.size() },
    };
    uint64_t words[2]         = {};
    uint64_t* const unaligned = reinterpret_cast<uint64_t*>(
            reinterpret_cast<std::byte*>(words) + 4);
    uint32_t entries[3]               = {};
    uint32_t* const unalignedStatuses = reinterpret_cast<uint32_t*>(
            reinterpret_cast<std::byte*>(entries) + 2);
    const ZL_GPU_DecodeStatus badOutputs[] = {
        { .failure_d = nullptr, .frameStatuses_d = entries },
        { .failure_d = unaligned, .frameStatuses_d = entries },
        { .failure_d = words, .frameStatuses_d = nullptr },
        { .failure_d = words, .frameStatuses_d = unalignedStatuses },
    };
    CountingDevice device;
    gpu::DCtx dctx;
    ASSERT_FALSE(ZL_isError(dctx.refDevice(device)));

    for (const ZL_GPU_DecodeStatus& decodeStatus : badOutputs) {
        ZL_Report const result =
                dctx.decompress(dsts_d, {}, decodeStatus, sources, nullptr);

        EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
    }
    EXPECT_EQ(device.gathers, 0u);
    EXPECT_EQ(device.allocations, 0u);
    EXPECT_EQ(device.uploads, 0u);
    EXPECT_EQ(device.statusInitializations, 0u);
}

/// The failure word that @c launchAndReportFrame7 sets: corruption in frame 7.
constexpr uint64_t kFrame7Corrupt =
        (uint64_t{ ZL_ErrorCode_corruption } << 32) | 7;

/// Sets the failure word to @c kFrame7Corrupt, as a kernel that finds bad data
/// in frame 7 does.
ZL_Report launchAndReportFrame7(
        const gpu::BatchChoices&,
        poly::span<const std::byte>,
        void*,
        size_t,
        gpu::FailureOutputs failure,
        void*)
{
    *failure.word_d = kFrame7Corrupt;
    return ZL_returnSuccess();
}

TEST(GPUDecompressTest, CApiGivesTheKernelsTheCallersFailureWord)
{
    // The kernel writes to the failure word of its launch. This fails if a
    // layer between the C API and the kernel passes another word.
    const std::string values = patternOf(100, 3);
    const std::string frame  = makeBf16DeconstructFrame(values);
    const ZL_GPU_Frame source{ .src_d   = nullptr,
                               .src_h   = frame.data(),
                               .srcSize = frame.size() };
    std::string decoded(values.size(), '\0');
    void* const dst_d        = decoded.data();
    const size_t dstCapacity = decoded.size();
    CountingCProvider counting;
    const ZL_GPU_MemoryProviderDesc desc = counting.desc();
    const MemoryProviderPtr memory =
            makeProvider(ZL_GPU_MemoryProvider_create(&desc));
    ASSERT_NE(memory, nullptr);
    CountingDevice countingDevice{
        floatDeconstructTestKernels<launchAndReportFrame7>()
    };
    ZL_GPU_Device_s backend{ countingDevice.takeDevice() };
    const GpuDCtxPtr dctx{ ZL_GPU_DCtx_create(), &ZL_GPU_DCtx_free };
    ASSERT_NE(dctx, nullptr);
    ASSERT_FALSE(ZL_isError(ZL_GPU_DCtx_refDevice(dctx.get(), &backend)));
    ZL_GPU_DCtx_refMemoryProvider(dctx.get(), memory.get());
    uint64_t failure = 0;

    ZL_GPU_DecodeStatus decodeStatus{ .failure_d       = &failure,
                                      .frameStatuses_d = frameStatuses() };
    ZL_Report const result = ZL_GPU_DCtx_decompress(
            dctx.get(),
            &dst_d,
            &dstCapacity,
            nullptr,
            &source,
            1,
            &decodeStatus,
            cApiStream());

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(failure, kFrame7Corrupt);
}

/// Reports a short source in frame 4, then corruption and a short source in
/// frame 2, as kernels that find bad data in both frames do. The frame indices
/// and ranks come from the descriptors, which @c floatDeconstructTestKernels
/// writes from the bound runs.
ZL_Report launchAndReportFrames2And4(
        const gpu::BatchChoices&,
        poly::span<const std::byte> descriptors_h,
        void*,
        size_t,
        gpu::FailureOutputs failure,
        void*)
{
    std::vector<TestDescriptor> runs(
            descriptors_h.size() / sizeof(TestDescriptor));
    std::memcpy(runs.data(), descriptors_h.data(), descriptors_h.size());
    for (const uint32_t frame : { 4u, 2u }) {
        for (const TestDescriptor& run : runs) {
            if (run.frameIndex != frame) {
                continue;
            }
            if (frame == 2) {
                gpu::reportDecodeFailureOnHost(
                        failure, ZL_ErrorCode_corruption, 2, run.reportRank);
            }
            gpu::reportDecodeFailureOnHost(
                    failure,
                    ZL_ErrorCode_srcSize_tooSmall,
                    frame,
                    run.reportRank);
        }
    }
    return ZL_returnSuccess();
}

/// Reports corruption for each run of the first chunk of its frame, as a
/// codec kernel that finds bad data there does.
ZL_Report launchAndReportTheFirstChunk(
        const gpu::BatchChoices&,
        poly::span<const std::byte> descriptors_h,
        void*,
        size_t,
        gpu::FailureOutputs failure,
        void*)
{
    std::vector<TestDescriptor> runs(
            descriptors_h.size() / sizeof(TestDescriptor));
    std::memcpy(runs.data(), descriptors_h.data(), descriptors_h.size());
    for (const TestDescriptor& run : runs) {
        if (run.reportRank < gpu::reportRankOf(1, 0)) {
            gpu::reportDecodeFailureOnHost(
                    failure,
                    ZL_ErrorCode_corruption,
                    run.frameIndex,
                    run.reportRank);
        }
    }
    return ZL_returnSuccess();
}

/// A bf16 frame of @p values in two chunks of the same size.
std::string makeTwoChunkBf16Frame(const std::string& values)
{
    Compressor compressor;
    const GraphID bf16 = compressor.buildStaticGraph(
            nodes::BFloat16Deconstruct::node,
            { graphs::Store{}(), graphs::Store{}() });
    const GraphID graph = nodes::ConvertSerialToNumLE16{}(compressor, bf16);
    return gpu::testkit::makeMultiChunkFrame(
            compressor,
            { gpu::testkit::ChunkSpec{ values.size() / 2, graph },
              gpu::testkit::ChunkSpec{ values.size() / 2, graph } },
            Input::refSerial(values.data(), values.size()));
}

/// @p frame with a changed first byte of the compressed checksum of chunk
/// @p chunk.
std::string withWrongCompressedChecksum(std::string frame, size_t chunk)
{
    const ZL_GPU_Frame source = gpu::testkit::hostFrame(bytes(frame));
    gpu::ParsedFrames parsed;
    EXPECT_FALSE(
            ZL_isError(gpu::parseFrames(hostStream(), { &source, 1 }, parsed)));
    const gpu::GPUChunk& at = parsed.chunks.at(chunk);
    frame[at.chunkOffset + at.chunkSize - 4] ^= 0x01;
    return frame;
}

/**
 * The status that @p frame gets from a call with @p device, which decodes
 * into a buffer of @p capacity bytes, and the call's failure word. The call
 * checks compressed checksums as @p compressedCheck selects.
 */
std::pair<uint32_t, uint64_t> statusOfCall(
        gpu::Device& device,
        const std::string& frame,
        size_t capacity,
        ZL_TernaryParam compressedCheck = ZL_TernaryParam_auto)
{
    gpu::DCtx dctx;
    EXPECT_FALSE(ZL_isError(dctx.refDevice(device)));
    EXPECT_FALSE(ZL_isError(dctx.setParameter(
            DParam::CheckCompressedChecksum, compressedCheck)));
    const ZL_GPU_Frame source = gpu::testkit::hostFrame(bytes(frame));
    std::string output(capacity, 'z');
    const poly::span<std::byte> dst_d{
        reinterpret_cast<std::byte*>(output.data()), output.size()
    };
    uint64_t failure     = 0;
    uint32_t frameStatus = 0;
    ZL_GPU_DecodeStatus status{ .failure_d       = &failure,
                                .frameStatuses_d = &frameStatus };
    const ZL_Report result =
            dctx.decompress({ &dst_d, 1 }, {}, status, { &source, 1 }, nullptr);
    EXPECT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    return { frameStatus, failure };
}

/// Whether the parser of the GPU call rejects @p frame, before any planning.
bool parsingRejects(const std::string& frame)
{
    const ZL_GPU_Frame source = gpu::testkit::hostFrame(bytes(frame));
    gpu::ParsedFrames parsed;
    EXPECT_FALSE(
            ZL_isError(gpu::parseFrames(hostStream(), { &source, 1 }, parsed)));
    return parsed.frames.size() != 1 || parsed.frames[0].status != 0;
}

/// The code of the CPU decoder @p cpu for @p frame and a buffer of
/// @p capacity bytes, or @c no_error.
ZL_ErrorCode cpuCodeOf(ZL_DCtx* cpu, const std::string& frame, size_t capacity)
{
    std::string output(capacity, '\0');
    const ZL_Report result = ZL_DCtx_decompress(
            cpu, output.data(), output.size(), frame.data(), frame.size());
    return ZL_isError(result) ? ZL_errorCode(result) : ZL_ErrorCode_no_error;
}

TEST(GPUDecompressTest, AWrongCompressedChecksumWinsOverACodecFailureOfItsChunk)
{
    // Core checks a chunk's compressed checksum before it runs the chunk's
    // decoders, so a chunk whose checksum is wrong reports
    // compressedChecksumWrong, also if a codec kernel finds bad data in it.
    // This fails if the codec report replaces the checksum report.
    const std::string frame = withWrongCompressedChecksum(
            makeBf16DeconstructFrame(patternOf(200, 5)), 0);
    CountingDevice device{
        floatDeconstructTestKernels<launchAndReportTheFirstChunk>(), true
    };

    const auto [status, failure] = statusOfCall(device, frame, 200);

    EXPECT_EQ(status, ZL_ErrorCode_compressedChecksumWrong);
    EXPECT_EQ(
            failure,
            gpu::failureWordValue(ZL_ErrorCode_compressedChecksumWrong, 0));
}

TEST(GPUDecompressTest, ACodecFailureWinsOverAWrongChecksumOfALaterChunk)
{
    // Core decodes chunk 0 before it checks the compressed checksum of chunk
    // 1, so a codec failure in chunk 0 is the report of the frame. The
    // checksum checks run before the codec kernels, so the first report is
    // the checksum of chunk 1. This fails if the first report stays, or if a
    // check carries the rank of another chunk.
    const std::string frame = withWrongCompressedChecksum(
            makeTwoChunkBf16Frame(patternOf(400, 5)), 1);
    CountingDevice device{
        floatDeconstructTestKernels<launchAndReportTheFirstChunk>(), true
    };

    const auto [status, failure] = statusOfCall(device, frame, 400);

    EXPECT_EQ(status, ZL_ErrorCode_corruption);
    EXPECT_EQ(failure, gpu::failureWordValue(ZL_ErrorCode_corruption, 0));
}

TEST(GPUDecompressTest, PlanningReportsAWrongCompressedChecksumAsCoreDoes)
{
    // A frame whose bytes changed can fail in the GPU planners, which repeat
    // checks of core's decoders. Core checks the compressed checksum before
    // its decoders run, so it reports compressedChecksumWrong for such a
    // frame. Each fixture changes one byte of a frame with checksums, and
    // the CPU decoder and the GPU call check compressed checksums or do not.
    // This fails if parsing or planning reports the code of a parser or a
    // planner where core reports a wrong checksum, if it reports a wrong
    // checksum where core does not, also with the check off, if the failure
    // word does not name the frame's code, or if no fixture reaches the
    // parser or no fixture reaches a planner with a wrong checksum.
    const std::string frame = makeBf16DeconstructFrame(patternOf(200, 5));
    CountingDevice device{ floatDeconstructTestKernels<launchNothing>() };
    const std::unique_ptr<ZL_DCtx, decltype(&ZL_DCtx_free)> cpu{
        ZL_DCtx_create(), ZL_DCtx_free
    };
    ASSERT_NE(cpu, nullptr);
    ASSERT_FALSE(ZL_isError(
            ZL_DCtx_setParameter(cpu.get(), ZL_DParam_stickyParameters, 1)));
    size_t parsingWithWrongChecksum  = 0;
    size_t planningWithWrongChecksum = 0;

    for (const ZL_TernaryParam check :
         { ZL_TernaryParam_enable, ZL_TernaryParam_disable }) {
        ASSERT_FALSE(ZL_isError(ZL_DCtx_setParameter(
                cpu.get(), ZL_DParam_checkCompressedChecksum, check)));
        for (size_t at = 0; at < frame.size(); ++at) {
            for (const unsigned char mask : { 0x01, 0x80 }) {
                std::string changed = frame;
                changed[at]         = static_cast<char>(changed[at] ^ mask);
                const ZL_ErrorCode cpuCode = cpuCodeOf(cpu.get(), changed, 200);

                const auto [status, failure] =
                        statusOfCall(device, changed, 200, check);

                if (status == 0 || !gpu::isBrokenFrameCode(status)) {
                    continue;
                }
                EXPECT_EQ(
                        status == ZL_ErrorCode_compressedChecksumWrong,
                        cpuCode == ZL_ErrorCode_compressedChecksumWrong)
                        << "byte " << at << " mask " << int{ mask } << ": GPU "
                        << ZL_ErrorCode_toString(
                                   static_cast<ZL_ErrorCode>(status))
                        << ", CPU " << ZL_ErrorCode_toString(cpuCode);
                EXPECT_EQ(failure, uint64_t{ status } << 32)
                        << "byte " << at << " mask " << int{ mask };
                if (status == ZL_ErrorCode_compressedChecksumWrong) {
                    ++(parsingRejects(changed) ? parsingWithWrongChecksum
                                               : planningWithWrongChecksum);
                }
            }
        }
    }
    EXPECT_GT(parsingWithWrongChecksum, 0u);
    EXPECT_GT(planningWithWrongChecksum, 0u);
}

TEST(GPUDecompressTest, AShortBufferKeepsItsCodeOverAWrongCompressedChecksum)
{
    // Core checks each output buffer at the start of a frame, before the
    // compressed checksum of any chunk. Each fixture changes one byte of a
    // frame with checksums that the parser and the planners accept, so only
    // its compressed checksum is wrong, and decodes it into a buffer one byte
    // short. This fails if planning reports compressedChecksumWrong where
    // core reports dstCapacity_tooSmall, or if no fixture has both failures.
    const std::string frame = makeBf16DeconstructFrame(patternOf(200, 5));
    // The device skips its checks, so a frame that plans reports nothing.
    CountingDevice device{ floatDeconstructTestKernels<launchNothing>() };
    const std::unique_ptr<ZL_DCtx, decltype(&ZL_DCtx_free)> cpu{
        ZL_DCtx_create(), ZL_DCtx_free
    };
    ASSERT_NE(cpu, nullptr);
    size_t shortWithWrongChecksum = 0;

    for (size_t at = 0; at < frame.size(); ++at) {
        std::string changed = frame;
        changed[at]         = static_cast<char>(changed[at] ^ 0x01);
        if (cpuCodeOf(cpu.get(), changed, 200)
                    != ZL_ErrorCode_compressedChecksumWrong
            || statusOfCall(device, changed, 200).first != 0) {
            continue;
        }

        const ZL_ErrorCode cpuCode   = cpuCodeOf(cpu.get(), changed, 199);
        const auto [status, failure] = statusOfCall(device, changed, 199);

        EXPECT_EQ(cpuCode, ZL_ErrorCode_dstCapacity_tooSmall) << "byte " << at;
        EXPECT_EQ(status, uint32_t{ cpuCode }) << "byte " << at;
        EXPECT_EQ(failure, uint64_t{ cpuCode } << 32) << "byte " << at;
        ++shortWithWrongChecksum;
    }
    EXPECT_GT(shortWithWrongChecksum, 0u);
}

TEST(GPUDecompressTest,
     PrepareRejectsHandBuiltChunkWhoseSizeDisagreesWithStreamsAndChecksums)
{
    // Direct decompressChunks callers supply chunk boundaries without running
    // parseFrames. Protects prepareChunk's exact size check (headers + stored
    // streams + checksum bytes). Fails if a short chunkSize overlaps stored
    // stream bytes with checksum bytes or a long chunkSize includes trailing
    // bytes.
    const std::string base = makeStoredFrame(patternOf(200, 11));
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), bytes(base), parsed)));
    ASSERT_EQ(parsed.chunks.size(), 1u);
    ASSERT_TRUE(parsed.frames[0].hasCompressedChecksum);

    {
        gpu::ParsedFrames tooShort;
        tooShort.frames.push_back(parsed.frames[0]);
        tooShort.chunks.push_back(parsed.chunks[0]);
        tooShort.chunks[0].chunkSize -= 1;
        gpu::DCtxPool pool;
        const gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepared =
                gpu::prepareChunksForPlanning(tooShort, pool);
        EXPECT_EQ(
                ZL_errorCode(prepared.report()), ZL_ErrorCode_srcSize_tooSmall);
    }

    {
        const std::string extended = base + '\x00';
        gpu::ParsedFrames tooLong;
        gpu::ParsedFrame frame = parsed.frames[0];
        frame.frameSize        = extended.size();
        frame.ranges_h = { { .offset = 0, .bytes_h = bytes(extended) } };
        tooLong.frames.push_back(std::move(frame));
        tooLong.chunks.push_back(parsed.chunks[0]);
        tooLong.chunks[0].chunkSize += 1;
        gpu::DCtxPool pool;
        const gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepared =
                gpu::prepareChunksForPlanning(tooLong, pool);
        EXPECT_EQ(ZL_errorCode(prepared.report()), ZL_ErrorCode_corruption);
    }
}

TEST(GPUDecompressTest, AnErrorOutlivesTheContextThatFoundIt)
{
    // Planning gives its core contexts back to the pool, and the next call
    // resets and reuses them. An error that reaches the caller keeps its code
    // and its message after that reuse, because it holds no dynamic info,
    // which lives in a pooled context. This fails if the first call's error
    // points into a context that the second call resets.
    const std::string base = makeStoredFrame(patternOf(200, 11));
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), bytes(base), parsed)));
    gpu::ParsedFrames tooShort;
    tooShort.frames.push_back(parsed.frames.at(0));
    tooShort.chunks.push_back(parsed.chunks.at(0));
    tooShort.chunks[0].chunkSize -= 1;
    gpu::DCtxPool pool;

    const gpu::Result<std::vector<gpu::PreparedGPUChunk>> failed =
            gpu::prepareChunksForPlanning(tooShort, pool);
    ASSERT_TRUE(failed.isError());
    const ZL_Error error      = ZL_RES_error(failed.report());
    const std::string message = ZL_E_str(error);
    const ZL_ErrorCode code   = ZL_errorCode(failed.report());
    const gpu::Result<std::vector<gpu::PreparedGPUChunk>> next =
            gpu::prepareChunksForPlanning(parsed, pool);

    ASSERT_FALSE(next.isError());
    EXPECT_EQ(ZL_E_dy(error), nullptr);
    EXPECT_EQ(ZL_errorCode(failed.report()), code);
    EXPECT_EQ(std::string(ZL_E_str(error)), message);
}

TEST(GPUDecompressTest, AFrameWhoseTableHeadersWrapASizeGoesToTheCpu)
{
    // The header bytes of a frame from its jump table must fit in its host
    // ranges, and their sum must not wrap. This fails if the sum wraps, so
    // that planning fails the call with allocation, instead of rejecting the
    // frame for the CPU decoder.
    const std::vector<std::byte> head(16, std::byte{ 0 });
    const size_t half = size_t{ 1 } << 63;
    gpu::ParsedFrames frames;
    frames.frames.push_back(
            { .frameHeaderSize = half,
              .frameSize       = SIZE_MAX,
              .src_d           = head.data(),
              .ranges_h        = { { .offset = 0, .bytes_h = head } },
              .fromJumpTable   = true });
    frames.chunks.push_back(
            { .frameIdx        = 0,
              .chunkOffset     = 0,
              .chunkSize       = half,
              .chunkHeaderSize = half });
    gpu::DCtxPool pool;

    const gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepared =
            gpu::prepareChunksForPlanning(frames, pool);

    EXPECT_EQ(
            ZL_errorCode(prepared.report()),
            ZL_ErrorCode_temporaryLibraryLimitation);
}

TEST(GPUDecompressTest, PrepareReturnsTheCoreErrorOfAHandBuiltChunkHeader)
{
    // A direct caller can give a chunk header size that cuts the header, and
    // core's header parser then rejects the bytes with a code that planning
    // passes on. This fails if planning reads a header size from that error,
    // which aborts where asserts are on, or returns another code.
    const std::string base = makeStoredFrame(patternOf(200, 11));
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), bytes(base), parsed)));
    ASSERT_EQ(parsed.chunks.size(), 1u);
    ASSERT_GT(parsed.chunks[0].chunkHeaderSize, 1u);
    gpu::ParsedFrames cutHeader;
    cutHeader.frames.push_back(parsed.frames[0]);
    cutHeader.chunks.push_back(parsed.chunks[0]);
    cutHeader.chunks[0].chunkHeaderSize = 1;
    gpu::DCtxPool pool;

    const gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepared =
            gpu::prepareChunksForPlanning(cutHeader, pool);

    EXPECT_EQ(ZL_errorCode(prepared.report()), ZL_ErrorCode_srcSize_tooSmall);
}

TEST(GPUDecompressTest, PrepareRejectsHandBuiltLegacyFormatVersion)
{
    // Format versions below ZL_CHUNK_VERSION_MIN put checksum flags in the
    // chunk header and hash from frame offset 0. Protects prepareTask's version
    // guard for direct decompressChunks callers; fails if a legacy frame slips
    // past prepareTask or returns parameter_invalid instead of
    // formatVersion_unsupported.
    const std::string legacy   = makeLegacyFrame();
    const ZL_Report headerSize = ZL_getHeaderSize(legacy.data(), legacy.size());
    ASSERT_FALSE(ZL_isError(headerSize));
    const size_t fhSize = ZL_validResult(headerSize);
    for (const bool hasCompressed : { false, true }) {
        gpu::ParsedFrames handBuilt;
        handBuilt.frames.push_back(
                { .frameHeaderSize = fhSize,
                  .frameSize       = legacy.size(),
                  .src_d           = nullptr,
                  .ranges_h = { { .offset = 0, .bytes_h = bytes(legacy) } },
                  .hasCompressedChecksum = hasCompressed });
        handBuilt.chunks.push_back(
                { .frameIdx        = 0,
                  .chunkOffset     = fhSize,
                  .chunkSize       = legacy.size() - fhSize,
                  .chunkHeaderSize = 1 });
        gpu::DCtxPool pool;

        const gpu::Result<std::vector<gpu::PreparedGPUChunk>> prepared =
                gpu::prepareChunksForPlanning(handBuilt, pool);

        EXPECT_EQ(
                ZL_errorCode(prepared.report()),
                ZL_ErrorCode_formatVersion_unsupported)
                << "hasCompressed=" << hasCompressed;
    }
}

TEST(GPUDecompressTest, PlanningRejectionDoesNotHashChunksAfterTheFailingChunk)
{
    // Core decodes chunks in order and rejects chunk 0's decoder error before
    // checking chunk 1's compressed checksum. Protects failedChunk scoping in
    // decodePlanningRejectionOf: fails if a planner failure in intact chunk 0
    // is masked as compressedChecksumWrong by a corrupt later chunk, or if a
    // wrong checksum in chunk 0 itself fails to report compressedChecksumWrong.
    const std::string values = patternOf(200, 7);
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID bf16 = compressor.buildStaticGraph(
            nodes::BFloat16Deconstruct::node,
            { graphs::Store{}(), graphs::Store{}() });
    const GraphID graph     = nodes::ConvertSerialToNumLE16{}(compressor, bf16);
    const std::string frame = gpu::testkit::makeMultiChunkFrame(
            compressor,
            { gpu::testkit::ChunkSpec{ 100, graph },
              gpu::testkit::ChunkSpec{ 100, graph } },
            Input::refSerial(values.data(), values.size()));

    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed)));
    ASSERT_EQ(parsed.chunks.size(), 2u);
    const gpu::GPUChunk chunk0 = parsed.chunks[0];
    const gpu::GPUChunk chunk1 = parsed.chunks[1];

    CountingDevice device{ floatDeconstructTestKernels<launchNothing>() };
    const std::unique_ptr<ZL_DCtx, decltype(&ZL_DCtx_free)> cpu{
        ZL_DCtx_create(), ZL_DCtx_free
    };
    ASSERT_NE(cpu, nullptr);

    size_t tested = 0;
    for (size_t offset = 0; offset + 4 < chunk0.chunkSize; ++offset) {
        std::string changed = frame;
        changed[chunk0.chunkOffset + offset] ^= 0x01;
        // Recompute chunk 0's compressed checksum so chunk 0 has a valid
        // compressed checksum, then corrupt chunk 1's compressed checksum.
        const uint32_t newHash = static_cast<uint32_t>(XXH3_64bits(
                changed.data() + chunk0.chunkOffset, chunk0.chunkSize - 4));
        ZL_writeLE32(
                changed.data() + chunk0.chunkOffset + chunk0.chunkSize - 4,
                newHash);
        changed[chunk1.chunkOffset + chunk1.chunkSize - 1] ^= 0x01;

        if (parsingRejects(changed)) {
            continue;
        }
        const ZL_ErrorCode cpuCode   = cpuCodeOf(cpu.get(), changed, 200);
        const auto [status, failure] = statusOfCall(device, changed, 200);
        if (status == 0 || !gpu::isBrokenFrameCode(status)) {
            continue;
        }
        ASSERT_NE(cpuCode, ZL_ErrorCode_no_error);
        EXPECT_NE(cpuCode, ZL_ErrorCode_compressedChecksumWrong)
                << "offset " << offset;
        EXPECT_NE(status, ZL_ErrorCode_compressedChecksumWrong)
                << "offset " << offset;
        EXPECT_EQ(failure, uint64_t{ status } << 32) << "offset " << offset;

        // Flipping chunk 0's own compressed checksum must report
        // compressedChecksumWrong on both CPU and GPU.
        changed[chunk0.chunkOffset + chunk0.chunkSize - 1] ^= 0x01;
        EXPECT_EQ(
                cpuCodeOf(cpu.get(), changed, 200),
                ZL_ErrorCode_compressedChecksumWrong)
                << "offset " << offset;
        EXPECT_EQ(
                statusOfCall(device, changed, 200).first,
                ZL_ErrorCode_compressedChecksumWrong)
                << "offset " << offset;
        ++tested;
    }
    EXPECT_GT(tested, 0u);
}

/// The outcome of one frame of a call: its status, the failure word, and its
/// entry of the CPU fallback array.
struct FrameOutcome {
    uint32_t status;
    uint64_t failure;
    uint32_t cpuFallback;
};

/**
 * The outcome of @p frame, a frame of one chunk, from decompressChunks with
 * @p device, as a frame from its jump table whose host ranges miss the
 * chunk's compressed checksum: no host range holds the chunk, as for a frame
 * that the gather fetched. The call checks compressed checksums. Returns no
 * outcome if the frame walk rejects @p frame.
 */
std::optional<FrameOutcome> outcomeAsTableFrame(
        gpu::Device& device,
        const std::string& frame)
{
    gpu::ParsedFrames parsed;
    if (ZL_isError(
                gpu::testkit::appendHostFrame(
                        hostStream(), bytes(frame), parsed))
        || parsed.chunks.size() != 1) {
        return std::nullopt;
    }
    const gpu::GPUChunk& chunk  = parsed.chunks[0];
    gpu::ParsedFrame& table     = parsed.frames[0];
    const size_t checksumOffset = chunk.chunkOffset + chunk.chunkSize - 4;
    table.fromJumpTable         = true;
    table.src_d                 = bytes(frame).data();
    table.ranges_h              = {
        { .offset = 0, .bytes_h = bytes(frame).first(checksumOffset) },
        { .offset = frame.size() - 1, .bytes_h = bytes(frame).last(1) },
    };
    std::string output(200, 'z');
    const poly::span<std::byte> dst_d{
        reinterpret_cast<std::byte*>(output.data()), output.size()
    };
    FrameOutcome outcome{ .status = 9, .failure = 0, .cpuFallback = 9 };
    gpu::DCtxPool pool;
    gpu::PerCallDeviceMemoryProvider deviceMemory;
    const ZL_Report result = gpu::decompressChunks(
            device.unboundStream(),
            { &dst_d, 1 },
            {},
            { .failure_d       = &outcome.failure,
              .frameStatuses_d = &outcome.status,
              .cpuFallback_h   = &outcome.cpuFallback },
            parsed,
            pool,
            deviceMemory,
            gpu::Executor{},
            { .compressed = true, .content = false });
    EXPECT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    return outcome;
}

TEST(GPUDecompressTest, AFrameWhoseChecksumTheHostDoesNotHoldStaysBroken)
{
    // A planner that rejects a chunk proves the frame broken, whatever its
    // checksum. Core checks a chunk's compressed checksum before its decoders,
    // so where the checksum is also wrong, core reports
    // compressedChecksumWrong. The host cannot hash a chunk that it does not
    // hold, so such a frame from its jump table keeps the planner's code, in
    // its status and in the failure word, and does not go to the CPU. This
    // fails if such a frame goes to the CPU, or gets a code other than the
    // planner's.
    const std::string frame = makeBf16DeconstructFrame(patternOf(200, 5));
    CountingDevice device{ floatDeconstructTestKernels<launchNothing>() };
    size_t tested = 0;

    for (size_t at = 0; at < frame.size(); ++at) {
        std::string changed = frame;
        changed[at] ^= 0x01;
        const uint32_t checked =
                statusOfCall(device, changed, 200, ZL_TernaryParam_enable)
                        .first;
        const uint32_t planner =
                statusOfCall(device, changed, 200, ZL_TernaryParam_disable)
                        .first;
        if (parsingRejects(changed)
            || checked != ZL_ErrorCode_compressedChecksumWrong || planner == 0
            || !gpu::isBrokenFrameCode(planner)) {
            continue;
        }

        const std::optional<FrameOutcome> outcome =
                outcomeAsTableFrame(device, changed);

        ASSERT_TRUE(outcome.has_value()) << "byte " << at;
        EXPECT_EQ(outcome->status, planner) << "byte " << at;
        EXPECT_EQ(outcome->failure, uint64_t{ planner } << 32) << "byte " << at;
        EXPECT_EQ(outcome->cpuFallback, 0u) << "byte " << at;
        ++tested;
    }
    EXPECT_GT(tested, 0u);
}

TEST(GPUDecompressTest, DCtxReportsPlanningAndKernelErrorsInOneArray)
{
    // Planning rejects frame 0, and the kernel reports frame 4 and then frame
    // 2. All three errors must appear by input index in the device array, and
    // the word names the lower frame that failed, whatever the order of the
    // reports. Frame 2 keeps the lower code of its two reports, which share
    // the rank of their run. The rejected frame comes first, so
    // the input index of each planned frame differs from its position among
    // the planned frames. This fails if the call drops a planning rejection or
    // a kernel report from the array, if a run carries its position among the
    // planned frames, if the result counts the rejected frame, or if a failed
    // frame changes the outputs of the other frames.
    const std::string bf16Frame = makeBf16DeconstructFrame(patternOf(100, 3));
    const std::vector<std::string> values       = { patternOf(300, 1),
                                                    patternOf(200, 2),
                                                    patternOf(400, 4) };
    const std::vector<std::string> storedFrames = {
        makeStoredFrame(values[0]),
        makeStoredFrame(values[1]),
        makeStoredFrame(values[2]),
    };
    const std::string legacy     = makeLegacyFrame();
    const ZL_GPU_Frame sources[] = {
        gpu::testkit::hostFrame(bytes(legacy)),
        gpu::testkit::hostFrame(bytes(storedFrames[0])),
        gpu::testkit::hostFrame(bytes(bf16Frame)),
        gpu::testkit::hostFrame(bytes(storedFrames[1])),
        gpu::testkit::hostFrame(bytes(bf16Frame)),
        gpu::testkit::hostFrame(bytes(storedFrames[2])),
    };
    const std::vector<size_t> capacities = { 50, 300, 100, 200, 100, 400 };
    CountingDevice device{
        floatDeconstructTestKernels<launchAndReportFrames2And4>(), true
    };
    gpu::DCtx dctx;
    ASSERT_FALSE(ZL_isError(dctx.refDevice(device)));
    std::vector<std::string> decoded;
    std::vector<poly::span<std::byte>> dsts_d;
    decoded.reserve(capacities.size());
    dsts_d.reserve(capacities.size());
    for (const size_t capacity : capacities) {
        decoded.emplace_back(capacity, 'z');
    }
    for (std::string& output : decoded) {
        dsts_d.emplace_back(
                reinterpret_cast<std::byte*>(output.data()), output.size());
    }
    uint64_t failure               = 0;
    std::vector<uint32_t> statuses = { 99, 98, 0, 0, 0, 0 };
    ZL_GPU_DecodeStatus decodeStatus{ .failure_d       = &failure,
                                      .frameStatuses_d = statuses.data() };

    ZL_Report const result =
            dctx.decompress(dsts_d, {}, decodeStatus, sources, nullptr);

    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    EXPECT_EQ(ZL_validResult(result), 5u);
    EXPECT_EQ(ZL_GPU_failureCode(failure), ZL_ErrorCode_srcSize_tooSmall);
    EXPECT_EQ(ZL_GPU_failureFrameIndex(failure), 2u);
    EXPECT_EQ(
            statuses,
            (std::vector<uint32_t>{ ZL_ErrorCode_formatVersion_unsupported,
                                    0,
                                    ZL_ErrorCode_srcSize_tooSmall,
                                    0,
                                    ZL_ErrorCode_srcSize_tooSmall,
                                    0 }));
    for (const size_t f : { 1, 3, 5 }) {
        EXPECT_EQ(decoded[f], values[f / 2]) << "frame " << f;
    }
    EXPECT_EQ(decoded[0], std::string(50, 'z'));
}

TEST(GPUDecompressTest, DCtxWithoutADeviceFailsTheCall)
{
    // This fails if a context decodes before the caller attaches a device.
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    ZL_GPU_DCtx* const dctx = ZL_GPU_DCtx_create();
    ASSERT_NE(dctx, nullptr);

    const ZL_GPU_Frame source{
        .src_d   = frame.data(),
        .src_h   = nullptr,
        .srcSize = frame.size(),
    };
    void* const dst_d        = nullptr;
    const size_t dstCapacity = 0;

    ZL_GPU_DecodeStatus decodeStatus = statusOutputs();
    ZL_Report const result           = ZL_GPU_DCtx_decompress(
            dctx,
            &dst_d,
            &dstCapacity,
            nullptr,
            &source,
            1,
            &decodeStatus,
            nullptr);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
    ZL_GPU_DCtx_free(dctx);
}

TEST(GPUDecompressTest, ParseFramesNumbersFramesInOrder)
{
    // The chunks of each frame name that frame's header, in frame order, and
    // each frame's host copy holds that frame's bytes.
    const std::string first     = makeTwoChunkFrameWithMultiCodecChunk();
    const std::string second    = makeTwoChunkFrameWithMultiCodecChunk();
    const ZL_GPU_Frame frames[] = {
        gpu::testkit::hostFrame(bytes(first)),
        gpu::testkit::hostFrame(bytes(second)),
    };
    gpu::ParsedFrames parsed;

    ASSERT_FALSE(ZL_isError(gpu::parseFrames(hostStream(), frames, parsed)));
    ASSERT_EQ(parsed.frames.size(), 2);
    const auto textOf = [](const gpu::ParsedFrame& frame) {
        const poly::span<const std::byte> bytes = frame.ranges_h.at(0).bytes_h;
        return std::string(
                reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    EXPECT_EQ(textOf(parsed.frames[0]), first);
    EXPECT_EQ(textOf(parsed.frames[1]), second);
    ASSERT_EQ(parsed.chunks.size(), 4);
    const std::vector<size_t> frameOf{
        parsed.chunks[0].frameIdx,
        parsed.chunks[1].frameIdx,
        parsed.chunks[2].frameIdx,
        parsed.chunks[3].frameIdx,
    };
    EXPECT_EQ(frameOf, (std::vector<size_t>{ 0, 0, 1, 1 }));
}

TEST(GPUDecompressTest, DecompressChunksNeedsOneOutputPerFrame)
{
    const std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed)));
    const poly::span<std::byte> outputs[2] = {};
    size_t sizes[2]                        = {};
    gpu::DCtxPool pool;
    gpu::PerCallDeviceMemoryProvider deviceMemory;

    ZL_GPU_DecodeStatus decodeStatus = statusOutputs();
    const ZL_Report result           = gpu::decompressChunks(
            hostStream(),
            outputs,
            sizes,
            decodeStatus,
            parsed,
            pool,
            deviceMemory);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_parameter_invalid);
}

TEST(GPUDecompressTest, ParseFramesRejectsLegacyFormat)
{
    // This test verifies the documented v21 format floor; it fails if a legacy
    // frame reaches chunk enumeration even though it has no separate chunks.
    const std::string frame = makeLegacyFrame();
    gpu::ParsedFrames parsed;

    ZL_Report const result =
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_formatVersion_unsupported);
}

TEST(GPUDecompressTest, ParseFramesRejectsFrameWithoutChunks)
{
    // This test verifies that a frame with no chunks is rejected; it fails if
    // a frame whose header declares output becomes an empty batch that
    // decodes nothing and reports success.
    const std::string fullFrame = makeTwoChunkFrameWithMultiCodecChunk();
    ZL_Report const headerResult =
            ZL_getHeaderSize(fullFrame.data(), fullFrame.size());
    ASSERT_FALSE(ZL_isError(headerResult));
    std::string frame = fullFrame.substr(0, ZL_validResult(headerResult));
    frame.push_back('\0');
    gpu::ParsedFrames parsed;

    ZL_Report const result =
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_corruption);
}

TEST(GPUDecompressTest, ParseFramesRejectsTrailingBytes)
{
    // This test verifies that a frame's bytes hold exactly one frame; it fails
    // if trailing bytes are accepted.
    std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    frame.push_back('\x7f');
    gpu::ParsedFrames parsed;

    ZL_Report const result =
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_srcSize_tooLarge);
}

TEST(GPUDecompressTest, ParseFramesRejectsMissingEndMarker)
{
    // This test verifies that a frame must include its terminating marker; it
    // fails if a truncated frame is reported as successfully enumerated.
    std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    ASSERT_EQ(frame.back(), '\0');
    frame.pop_back();
    gpu::ParsedFrames parsed;

    ZL_Report const result =
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_srcSize_tooSmall);
}

TEST(GPUDecompressTest, ParseFramesSkipsTheCompressedChecksum)
{
    // The GPU decoder leaves the compressed checksum to a check on the
    // device bytes, so parsing accepts a wrong checksum.
    std::string frame = makeTwoChunkFrameWithMultiCodecChunk();
    gpu::ParsedFrames parsed;
    ASSERT_FALSE(ZL_isError(
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), parsed)));
    // The compressed checksum is the last 4 bytes of a chunk.
    const size_t checksumByte =
            parsed.chunks[0].chunkOffset + parsed.chunks[0].chunkSize - 1;
    frame[checksumByte] = static_cast<char>(frame[checksumByte] ^ 1);
    std::vector<int32_t> decoded(2 * kEltsPerChunk);
    ZL_OutputInfo info{};
    DCtx cpuDctx;
    const ZL_Report cpuResult = ZL_DCtx_decompressTyped(
            cpuDctx.get(),
            &info,
            decoded.data(),
            decoded.size() * sizeof(int32_t),
            frame.data(),
            frame.size());
    ASSERT_TRUE(ZL_isError(cpuResult));
    ASSERT_EQ(ZL_errorCode(cpuResult), ZL_ErrorCode_compressedChecksumWrong);
    gpu::ParsedFrames reparsed;

    ZL_Report const result =
            gpu::testkit::appendHostFrame(hostStream(), bytes(frame), reparsed);

    ASSERT_FALSE(ZL_isError(result));
    EXPECT_EQ(reparsed.chunks.size(), 2);
}

TEST(GPUDecompressTest, PrepareChunksRejectsImpossibleStagingSize)
{
    // This fails if a header size that no host buffer can hold throws instead
    // of returning an error.
    const std::byte sentinel{};
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    gpu::ParsedFrames frames;
    frames.frames.push_back(
            { .frameHeaderSize = kMax,
              .frameSize       = kMax,
              .src_d           = nullptr,
              .ranges_h        = {
                      { .offset = 0, .bytes_h = { &sentinel, kMax } } } });

    gpu::DCtxPool pool;
    const gpu::Result<std::vector<gpu::PreparedGPUChunk>> result =
            gpu::prepareChunksForPlanning(frames, pool);

    ASSERT_TRUE(result.isError());
    EXPECT_EQ(ZL_errorCode(result.report()), ZL_ErrorCode_allocation);
}

} // namespace
} // namespace tests
} // namespace openzl
