// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/testkit/host_memory_backend.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>

#include "contrib/gpu/src/common/failure_report.hpp"
#include "contrib/gpu/src/device/platform.hpp"
#include "openzl/common/assertion.h"
#include "openzl/common/errors_internal.h"
#include "openzl/shared/xxhash.h"

namespace openzl::gpu::testkit {
namespace {

/// The checks of @c hostChecksumKernel, which report @p kCode.
template <ZL_ErrorCode kCode>
struct HostChecksumKernel {
    static bool accepts(const CodecRunInfo&)
    {
        return false;
    }

    static ZL_Report measure(
            poly::span<const CodecRunInfo> runs,
            ShardMeasure& measure)
    {
        measure         = {};
        measure.scratch = { .numDescriptors = runs.size(), .extraBytes = 0 };
        return ZL_returnSuccess();
    }

    static ZL_Report choose(
            poly::span<const ShardMeasure>,
            BatchChoices& choices)
    {
        choices                = {};
        choices.descriptorSize = sizeof(ChecksumDescriptor);
        choices.alignment      = alignof(ChecksumDescriptor);
        return ZL_returnSuccess();
    }

    static ZL_Report describe(
            const BatchChoices&,
            poly::span<const BoundCodecRun> runs,
            poly::span<std::byte> descriptors_h)
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        ZL_ERR_IF_NE(
                descriptors_h.size(),
                runs.size() * sizeof(ChecksumDescriptor),
                logicError,
                "checksum: the checks do not match their descriptors");
        for (size_t i = 0; i < runs.size(); ++i) {
            const BoundCodecRun& run = runs[i];
            ZL_ERR_IF(
                    run.inputs.size() != 2 || run.info.inputs.size() != 2,
                    logicError,
                    "checksum: a check has two inputs");
            const ChecksumDescriptor check{
                .data_d = static_cast<const std::byte*>(run.inputs[0].data_d),
                .size   = run.info.inputs[0].availableStorage.dataBytes,
                .expected_d =
                        static_cast<const std::byte*>(run.inputs[1].data_d),
                .frameIndex = run.info.frameIndex,
                .code       = static_cast<uint32_t>(kCode),
                .reportRank = run.info.reportRank,
            };
            std::memcpy(
                    descriptors_h.subspan(i * sizeof(check), sizeof(check))
                            .data(),
                    &check,
                    sizeof(check));
        }
        return ZL_returnSuccess();
    }

    static ZL_Report launch(
            const BatchChoices&,
            poly::span<const std::byte> descriptors_h,
            void*,
            size_t,
            FailureOutputs failure,
            void*)
    {
        for (size_t i = 0;
             i < descriptors_h.size() / sizeof(ChecksumDescriptor);
             ++i) {
            ChecksumDescriptor check;
            std::memcpy(
                    &check,
                    descriptors_h.subspan(i * sizeof(check), sizeof(check))
                            .data(),
                    sizeof(check));
            uint32_t stored = 0;
            for (unsigned b = 0; b < 4; ++b) {
                stored |= uint32_t{ static_cast<uint8_t>(check.expected_d[b]) }
                        << (8 * b);
            }
            if (static_cast<uint32_t>(XXH3_64bits(check.data_d, check.size))
                == stored) {
                continue;
            }
            reportDecodeFailureOnHost(
                    failure,
                    static_cast<ZL_ErrorCode>(check.code),
                    check.frameIndex,
                    check.reportRank);
        }
        return ZL_returnSuccess();
    }

    static constexpr DecodeKernel kKernel = {
        .name     = kCode == ZL_ErrorCode_compressedChecksumWrong
                    ? "checksum.compressed.host"
                    : "checksum.content.host",
        .accepts  = accepts,
        .measure  = measure,
        .choose   = choose,
        .describe = describe,
        .launch   = launch,
    };
};

namespace jt = jump_table;

/// Copies the trailer and the heads of @p frame to its base of @p data_h, and
/// returns its slot, as the CUDA gather kernel does.
jt::GatherSlot gatherHeads(const jt::GatherFrame& frame, std::byte* data_h)
{
    const jt::HeadsGather gather =
            jt::planHeadsGather(frame.src_d, frame.srcSize);
    if (gather.status == jt::GatherStatus::Ok && gather.size > frame.capacity) {
        return {
            static_cast<uint32_t>(jt::GatherStatus::Overflow), 0, gather.size, 0
        };
    }
    if (gather.status != jt::GatherStatus::Ok) {
        return { static_cast<uint32_t>(gather.status), 0, 0, 0 };
    }
    std::byte* const out = data_h + frame.base;
    uint64_t pos =
            jt::kLeadInSize + uint64_t{ gather.recordsSize } + jt::kTailSize;
    std::memcpy(out, frame.src_d + gather.trailerOffset, pos);
    std::memcpy(out + pos, frame.src_d, gather.frameHeadSize);
    pos += gather.frameHeadSize;
    // planHeadsGather checked every chunk.
    for (uint64_t i = 0; i < gather.directory.numChunks(); ++i) {
        jt::DirectoryChunk chunk{};
        gather.directory.chunk(i, chunk);
        const uint64_t headersSize =
                chunk.formalHeaderSize + chunk.transformHeadersSize;
        std::memcpy(out + pos, frame.src_d + chunk.offset, headersSize);
        pos += headersSize;
    }
    out[pos] = static_cast<std::byte>(frame.src_d[gather.frameSize - 1]);
    return { static_cast<uint32_t>(jt::GatherStatus::Ok),
             gather.recordsSize,
             gather.size,
             gather.frameSize };
}

/// Copies the ranges of @p frame to its base of @p data_h, and returns its
/// slot, as the CUDA gather kernel does. @c Stream::gatherJumpTables checked
/// the ranges.
jt::GatherSlot gatherRanges(
        const jt::GatherFrame& frame,
        poly::span<const jt::GatherRange> ranges,
        std::byte* data_h)
{
    uint64_t pos = 0;
    for (const jt::GatherRange& range : ranges.subspan(
                 static_cast<size_t>(frame.firstRange),
                 static_cast<size_t>(frame.numRanges))) {
        // A frame of 0 bytes can have no address.
        if (range.size == 0) {
            continue;
        }
        std::memcpy(
                data_h + frame.base + pos,
                frame.src_d + range.offset,
                range.size);
        pos += range.size;
    }
    return { static_cast<uint32_t>(jt::GatherStatus::Ok), 0, pos, 0 };
}

class HostMemoryPlatform final : public Platform {
   public:
    ZL_Report allocate(size_t size, size_t alignment, void*, void*& ptr_d)
            override
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        if (size == 0) {
            ptr_d = nullptr;
            return ZL_returnSuccess();
        }
        // std::aligned_alloc needs a size that is a multiple of the alignment.
        size_t const roundedSize =
                (size + alignment - 1) / alignment * alignment;
        ZL_ERR_IF_LT(roundedSize, size, allocation);
        void* const allocation = std::aligned_alloc(alignment, roundedSize);
        ZL_ERR_IF_NULL(allocation, allocation);
        ptr_d = allocation;
        return ZL_returnSuccess();
    }

    void deallocate(void* ptr_d, void*) noexcept override
    {
        std::free(ptr_d);
    }

    ZL_Report copyDeviceToDevice(
            poly::span<const DeviceToDeviceCopy> copies,
            void*) override
    {
        for (const DeviceToDeviceCopy& copy : copies) {
            if (copy.size != 0) {
                std::memcpy(copy.dst_d, copy.src_d, copy.size);
            }
        }
        return ZL_returnSuccess();
    }

    ZL_Report copyHostToDevice(poly::span<const HostToDeviceCopy> copies, void*)
            override
    {
        for (const HostToDeviceCopy& copy : copies) {
            if (!copy.src_h.empty()) {
                std::memcpy(copy.dst_d, copy.src_h.data(), copy.src_h.size());
            }
        }
        return ZL_returnSuccess();
    }
};

class HostMemoryBackend final : public Backend {
   public:
    HostMemoryBackend(size_t* roundTrips, size_t* bytesToHost)
            : Backend(std::make_unique<HostMemoryPlatform>()),
              roundTrips_(roundTrips),
              bytesToHost_(bytesToHost)
    {
    }

    static DeviceKernelTable kernelTable()
    {
        DeviceKernelTable kernels{};
        kernels[UtilityKernel::compressedChecksum] =
                hostChecksumKernel(ZL_ErrorCode_compressedChecksumWrong);
        kernels[UtilityKernel::contentChecksum] =
                hostChecksumKernel(ZL_ErrorCode_contentChecksumWrong);
        return kernels;
    }

   protected:
    ZL_Report doInitializeDecodeStatuses(
            const FailureOutputs& failure,
            poly::span<const uint32_t> frameStatuses_h,
            uint64_t planningFailure,
            void*,
            size_t numFrames) override
    {
        initializeStatusesOnHost(
                failure,
                frameStatuses_h.empty() ? nullptr : frameStatuses_h.data(),
                numFrames,
                planningFailure);
        return ZL_returnSuccess();
    }

    ZL_Report doFinishDecodeStatuses(
            const FailureOutputs& failure,
            void*,
            size_t numFrames) override
    {
        finishStatusesOnHost(failure, numFrames);
        return ZL_returnSuccess();
    }

    ZL_Report doCanGatherJumpTables() const override
    {
        return ZL_returnValue(1);
    }

    ZL_Report doGatherJumpTables(
            jt::GatherMode mode,
            poly::span<const jt::GatherFrame> frames,
            poly::span<const jt::GatherRange> ranges,
            uint64_t dataSize,
            GatheredJumpTables& gathered,
            void*) override
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        countRoundTrip();
        ZL_ERR_IF_GT(
                frames.size(), SIZE_MAX / sizeof(jt::GatherSlot), allocation);
        const size_t slotBytes = frames.size() * sizeof(jt::GatherSlot);
        ZL_ERR_IF_GT(dataSize, SIZE_MAX - slotBytes, allocation);
        std::shared_ptr<std::byte[]> storage_h{
            new std::byte[slotBytes + static_cast<size_t>(dataSize)]
        };
        auto* const slots_h =
                reinterpret_cast<jt::GatherSlot*>(storage_h.get());
        std::byte* const data_h = storage_h.get() + slotBytes;
        for (size_t f = 0; f < frames.size(); ++f) {
            slots_h[f] = mode == jt::GatherMode::Heads
                    ? gatherHeads(frames[f], data_h)
                    : gatherRanges(frames[f], ranges, data_h);
            if (slots_h[f].status
                == static_cast<uint32_t>(jt::GatherStatus::Ok)) {
                countBytesToHost(static_cast<size_t>(slots_h[f].size));
            }
        }
        gathered.slots_h   = { slots_h, frames.size() };
        gathered.data_h    = { data_h, static_cast<size_t>(dataSize) };
        gathered.storage_h = std::move(storage_h);
        return ZL_returnSuccess();
    }

   private:
    void countRoundTrip()
    {
        if (roundTrips_ != nullptr) {
            ++*roundTrips_;
        }
    }

    void countBytesToHost(size_t size)
    {
        if (bytesToHost_ != nullptr) {
            *bytesToHost_ += size;
        }
    }

    size_t* roundTrips_;
    size_t* bytesToHost_;
};

} // namespace

const DecodeKernel& hostChecksumKernel(ZL_ErrorCode code)
{
    ZL_ASSERT(
            code == ZL_ErrorCode_compressedChecksumWrong
                    || code == ZL_ErrorCode_contentChecksumWrong,
            "checksum: no kernel reports code %d",
            static_cast<int>(code));
    return code == ZL_ErrorCode_contentChecksumWrong
            ? HostChecksumKernel<ZL_ErrorCode_contentChecksumWrong>::kKernel
            : HostChecksumKernel<ZL_ErrorCode_compressedChecksumWrong>::kKernel;
}

std::unique_ptr<Backend> makeHostMemoryBackend(
        size_t* roundTrips,
        size_t* bytesToHost)
{
    try {
        return std::make_unique<HostMemoryBackend>(roundTrips, bytesToHost);
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}

std::unique_ptr<Device> makeHostMemoryDevice(
        size_t* roundTrips,
        size_t* bytesToHost)
{
    try {
        std::unique_ptr<Backend> backend =
                makeHostMemoryBackend(roundTrips, bytesToHost);
        if (backend == nullptr) {
            return nullptr;
        }
        return std::make_unique<Device>(
                std::move(backend),
                DeviceId{},
                HostMemoryBackend::kernelTable());
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}

} // namespace openzl::gpu::testkit
