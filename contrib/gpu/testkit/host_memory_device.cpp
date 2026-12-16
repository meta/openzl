// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/testkit/host_memory_device.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>

#include "openzl/common/assertion.h"
#include "openzl/common/errors_internal.h"
#include "openzl/shared/xxhash.h"

namespace openzl::gpu::testkit {
namespace {

/// Sets @p value to @p desired only if it holds 0, as the kernels' CAS does.
template <typename T>
void setIfClear(T& value, T desired)
{
    T expected = 0;
    __atomic_compare_exchange_n(
            &value,
            &expected,
            desired,
            false,
            __ATOMIC_RELAXED,
            __ATOMIC_RELAXED);
}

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
            setIfClear(
                    *failure.word_d,
                    (uint64_t{ check.code } << 32) | check.frameIndex);
            setIfClear(failure.frameStatuses_d[check.frameIndex], check.code);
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

class HostMemoryDevice final : public Device {
   public:
    HostMemoryDevice() : Device(kernelTable()) {}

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
        for (size_t f = 0; f < numFrames; ++f) {
            failure.frameStatuses_d[f] =
                    frameStatuses_h.empty() ? 0 : frameStatuses_h[f];
        }
        if (planningFailure != 0) {
            // Only the first failure stays, as with the kernels' CAS.
            uint64_t expected = 0;
            __atomic_compare_exchange_n(
                    failure.word_d,
                    &expected,
                    planningFailure,
                    false,
                    __ATOMIC_RELAXED,
                    __ATOMIC_RELAXED);
        }
        return ZL_returnSuccess();
    }

    ZL_Report doCopyToHostAndSynchronize(
            poly::span<const DeviceToHostCopy> copies,
            void*) override
    {
        for (const DeviceToHostCopy& copy : copies) {
            if (!copy.dst_h.empty()) {
                std::memcpy(copy.dst_h.data(), copy.src_d, copy.dst_h.size());
            }
        }
        return ZL_returnSuccess();
    }

    ZL_Report doAllocate(size_t size, size_t alignment, void*, void*& ptr_d)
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

    void doDeallocate(void* ptr_d, void*) noexcept override
    {
        std::free(ptr_d);
    }

    ZL_Report doCopyDeviceToDevice(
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

    ZL_Report doCopyHostToDevice(
            poly::span<const HostToDeviceCopy> copies,
            void*) override
    {
        for (const HostToDeviceCopy& copy : copies) {
            if (!copy.src_h.empty()) {
                std::memcpy(copy.dst_d, copy.src_h.data(), copy.src_h.size());
            }
        }
        return ZL_returnSuccess();
    }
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

std::unique_ptr<Device> makeHostMemoryDevice()
{
    return std::unique_ptr<Device>{ new (std::nothrow) HostMemoryDevice{} };
}

} // namespace openzl::gpu::testkit
