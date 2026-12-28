// Copyright (c) Meta Platforms, Inc. and affiliates.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#include "contrib/gpu/src/device/cuda_device.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <utility>
#include <vector>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/cuda_error_guard.hpp"
#include "contrib/gpu/src/common/cuda_target.hpp"
#include "contrib/gpu/src/common/cuda_target_probe.hpp"
#include "contrib/gpu/src/common/jump_table_format.hpp"
#include "contrib/gpu/src/common/result.hpp"
#include "contrib/gpu/src/device/cuda_decode_status.hpp"
#include "contrib/gpu/src/device/cuda_gather_jump_tables.cuh"
#include "contrib/gpu/src/device/cuda_kernel_table.hpp"
#include "contrib/gpu/src/device/cuda_pinned_staging_cache.hpp"
#include "contrib/gpu/src/device/cuda_platform.hpp"
#include "contrib/gpu/src/device/device.hpp"
#include "contrib/gpu/src/device/platform.hpp"
#include "openzl/common/assertion.h"
#include "openzl/common/errors_internal.h"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/zl_errors.h"

static_assert(
        CUDART_VERSION >= 12080,
        "The CUDA device requires CUDA 12.8 or newer");

namespace openzl::gpu {
namespace {

/**
 * Clears the runtime's per-thread last error after a failed call. The failure
 * reaches the caller through a @c ZL_Report, and a stale last error would make
 * the caller's own @c cudaGetLastError check report it again.
 */
void clearLastError()
{
    (void)cudaGetLastError();
}

ZL_Report copyToHostOnCurrentDevice(
        poly::span<const DeviceToHostCopy> copies,
        cudaStream_t stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);

    bool copyEnqueued = false;
    for (const DeviceToHostCopy& copy : copies) {
        if (copy.dst_h.empty()) {
            continue;
        }
        cudaError_t const result = cudaMemcpyAsync(
                copy.dst_h.data(),
                copy.src_d,
                copy.dst_h.size(),
                cudaMemcpyDeviceToHost,
                stream);
        if (result != cudaSuccess) {
            if (copyEnqueued) {
                // Destinations must outlive any copies queued before failure.
                (void)cudaStreamSynchronize(stream);
            }
            clearLastError();
            ZL_ERR(GENERIC,
                   "cudaMemcpyAsync failed: %s",
                   cudaGetErrorString(result));
        }
        copyEnqueued = true;
    }
    if (copyEnqueued) {
        cudaError_t const result = cudaStreamSynchronize(stream);
        if (result != cudaSuccess) {
            clearLastError();
            ZL_ERR(GENERIC,
                   "cudaStreamSynchronize failed: %s",
                   cudaGetErrorString(result));
        }
    }
    return ZL_returnSuccess();
}

PinnedStagingCache& pinnedStagingCache()
{
    // Never destroyed: the CUDA runtime may be gone when static objects die.
    static PinnedStagingCache* const cache =
            new PinnedStagingCache{ size_t{ 4 } << 30 };
    return *cache;
}

/// Destroys a CUDA event.
struct EventDestroyer {
    void operator()(CUevent_st* event) const noexcept
    {
        if (cudaEventDestroy(event) != cudaSuccess) {
            clearLastError();
        }
    }
};

using EventPtr = std::unique_ptr<CUevent_st, EventDestroyer>;

/**
 * Whether the current device can gather: the gather writes to pinned host
 * memory that the device maps.
 *
 * @returns 1 or 0, or @c GENERIC if CUDA cannot report the attributes.
 */
ZL_Report gatherSupportOfCurrentDevice()
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    int device         = 0;
    int canMap         = 0;
    int canRegister    = 0;
    cudaError_t result = cudaGetDevice(&device);
    if (result == cudaSuccess) {
        result = cudaDeviceGetAttribute(
                &canMap, cudaDevAttrCanMapHostMemory, device);
    }
    if (result == cudaSuccess) {
        result = cudaDeviceGetAttribute(
                &canRegister, cudaDevAttrHostRegisterSupported, device);
    }
    if (result != cudaSuccess) {
        clearLastError();
        ZL_ERR(GENERIC,
               "CUDA reports no gather support of the device: %s",
               cudaGetErrorString(result));
    }
    return ZL_returnValue(canMap != 0 && canRegister != 0 ? 1 : 0);
}

/**
 * Gathers into one mapped buffer from the pinned cache, which holds the frame
 * list, the slots, the range list, and the data. The kernel reads the lists
 * and writes only the slots and the bytes that it gathers, so the gather takes
 * no device memory and the host waits once.
 *
 * A stream that captures work would record the kernel instead of running it,
 * so such a stream cannot gather. The buffer and the event that marks the end
 * of the kernel exist before the launch. The wait can still fail while the
 * kernel runs: while another thread captures work in global mode, also on a
 * separate non-blocking stream, CUDA can reject the wait at once, and the
 * rejected wait can invalidate that capture. The buffer then waits in the cache
 * until the event completes (see @c PinnedStagingCache::holdUntil), and the
 * kernel can still read the frames.
 */
ZL_Report gatherJumpTablesOnCurrentDevice(
        jump_table::GatherMode mode,
        poly::span<const jump_table::GatherFrame> frames,
        poly::span<const jump_table::GatherRange> ranges,
        uint64_t dataSize,
        GatheredJumpTables& gathered,
        cudaStream_t stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    namespace jt = jump_table;
    static_assert(sizeof(jt::GatherFrame) % alignof(jt::GatherSlot) == 0);
    static_assert(sizeof(jt::GatherSlot) % alignof(jt::GatherRange) == 0);
    ZL_ERR_IF_GT(frames.size(), UINT32_MAX, parameter_invalid);
    ZL_TRY_LET_CONST(size_t, supported, gatherSupportOfCurrentDevice());
    ZL_ERR_IF_EQ(
            supported,
            0,
            temporaryLibraryLimitation,
            "The device cannot map pinned host memory");
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    const cudaError_t queried       = cudaStreamIsCapturing(stream, &capture);
    if (queried != cudaSuccess) {
        clearLastError();
        ZL_ERR(GENERIC,
               "CUDA reports no capture status of the stream: %s",
               cudaGetErrorString(queried));
    }
    ZL_ERR_IF_NE(
            capture,
            cudaStreamCaptureStatusNone,
            GENERIC,
            "A stream that captures work cannot gather jump tables");
    const size_t framesBytes = frames.size() * sizeof(jt::GatherFrame);
    const size_t rangesOffset =
            framesBytes + frames.size() * sizeof(jt::GatherSlot);
    ZL_ERR_IF_GT(
            ranges.size(),
            (SIZE_MAX - rangesOffset) / sizeof(jt::GatherRange),
            allocation);
    const size_t rangesBytes = ranges.size() * sizeof(jt::GatherRange);
    const size_t dataOffset  = rangesOffset + rangesBytes;
    ZL_ERR_IF_GT(dataSize, SIZE_MAX - dataOffset, allocation);
    std::shared_ptr<std::byte[]> buffer_h =
            pinnedStagingCache().take(dataOffset + dataSize);
    ZL_ERR_IF_NULL(
            buffer_h.get(), allocation, "No mapped host memory for the gather");
    void* buffer_d = nullptr;
    if (cudaHostGetDevicePointer(&buffer_d, buffer_h.get(), 0) != cudaSuccess) {
        clearLastError();
        ZL_ERR(allocation, "No device address for the gather's host memory");
    }
    std::copy_n(
            reinterpret_cast<const std::byte*>(frames.data()),
            framesBytes,
            buffer_h.get());
    std::copy_n(
            reinterpret_cast<const std::byte*>(ranges.data()),
            rangesBytes,
            buffer_h.get() + rangesOffset);
    if (!frames.empty()) {
        cudaEvent_t event = nullptr;
        if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming)
            != cudaSuccess) {
            clearLastError();
            ZL_ERR(allocation, "No event for the gather");
        }
        EventPtr done{ event };
        auto* const base_d     = static_cast<std::byte*>(buffer_d);
        const cudaError_t sent = launchGatherJumpTables(
                mode,
                reinterpret_cast<const jt::GatherFrame*>(base_d),
                static_cast<uint32_t>(frames.size()),
                reinterpret_cast<const jt::GatherRange*>(base_d + rangesOffset),
                ranges.size(),
                reinterpret_cast<jt::GatherSlot*>(base_d + framesBytes),
                base_d + dataOffset,
                stream);
        if (sent != cudaSuccess) {
            clearLastError();
            ZL_ERR(GENERIC,
                   "Gathering jump tables failed: %s",
                   cudaGetErrorString(sent));
        }
        const bool recorded = cudaEventRecord(event, stream) == cudaSuccess;
        if (!recorded) {
            clearLastError();
        }
        const cudaError_t synced = cudaStreamSynchronize(stream);
        if (synced != cudaSuccess) {
            clearLastError();
            // Without a recorded event, nothing marks the end of the kernel,
            // so the cache keeps the buffer.
            pinnedStagingCache().holdUntil(
                    std::move(buffer_h), recorded ? done.release() : nullptr);
            ZL_ERR(GENERIC,
                   "Waiting for the gather of jump tables failed: %s",
                   cudaGetErrorString(synced));
        }
    }
    gathered.slots_h = {
        reinterpret_cast<const jt::GatherSlot*>(buffer_h.get() + framesBytes),
        frames.size(),
    };
    gathered.data_h    = { buffer_h.get() + dataOffset, dataSize };
    gathered.storage_h = std::move(buffer_h);
    return ZL_returnSuccess();
}

ZL_Report queryCudaTarget(int ordinal, CudaTarget& target)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const cudaError_t err = queryCudaTargetStatus(ordinal, target);
    if (err != cudaSuccess) {
        ZL_ERR_IF(
                err == cudaErrorInvalidDevice,
                parameter_invalid,
                "Invalid CUDA device ordinal %d: %s",
                ordinal,
                cudaGetErrorString(err));
        ZL_ERR(GENERIC,
               "Querying CUDA device %d failed: %s",
               ordinal,
               cudaGetErrorString(err));
    }
    return ZL_returnSuccess();
}

class CudaDevice final : public Device {
   public:
    CudaDevice(
            int ordinal,
            DeviceKernelTable kernels,
            std::unique_ptr<Platform> platform) noexcept
            : Device(std::move(kernels)),
              id_{ ordinal },
              platform_{ std::move(platform) }
    {
        ZL_ASSERT_NN(platform_.get());
    }

   protected:
    ZL_Report doBindStream(void* native, const DeviceKernelTable*&) override
    {
        return platform_->bindStream(id_, native);
    }

    ZL_Report doCopyToHostAndSynchronize(
            poly::span<const DeviceToHostCopy> copies,
            void* native) override
    {
        return copyToHostOnCurrentDevice(
                copies, static_cast<cudaStream_t>(native));
    }

    ZL_Report doLaunchBatch(
            const DecodeKernel& kernel,
            const BatchChoices& choices,
            poly::span<const std::byte> descriptors_h,
            void* scratch_d,
            size_t scratchBytes,
            FailureOutputs failure,
            void* native) override
    {
        // Clears an error that the batch set only when the caller left no
        // error pending before the call.
        const cudaError_t pending = capturePendingCudaError();
        ZL_Report const result    = Device::doLaunchBatch(
                kernel,
                choices,
                descriptors_h,
                scratch_d,
                scratchBytes,
                failure,
                native);
        clearOwnCudaError(pending);
        return result;
    }

    ZL_Report doAllocate(
            size_t size,
            size_t alignment,
            void* native,
            void*& ptr_d) override
    {
        return platform_->allocate(size, alignment, native, ptr_d);
    }

    void doDeallocate(void* ptr_d, void* native) noexcept override
    {
        platform_->deallocate(ptr_d, native);
    }

    ZL_Report doCopyDeviceToDevice(
            poly::span<const DeviceToDeviceCopy> copies,
            void* native) override
    {
        return platform_->copyDeviceToDevice(copies, native);
    }

    ZL_Report doCopyHostToDevice(
            poly::span<const HostToDeviceCopy> copies,
            void* native) override
    {
        return platform_->copyHostToDevice(copies, native);
    }

    ZL_Report doCanGatherJumpTables() const override
    {
        return gatherSupportOfCurrentDevice();
    }

    ZL_Report doGatherJumpTables(
            jump_table::GatherMode mode,
            poly::span<const jump_table::GatherFrame> frames,
            poly::span<const jump_table::GatherRange> ranges,
            uint64_t dataSize,
            GatheredJumpTables& gathered,
            void* native) override
    {
        return gatherJumpTablesOnCurrentDevice(
                mode,
                frames,
                ranges,
                dataSize,
                gathered,
                static_cast<cudaStream_t>(native));
    }

    ZL_Report doInitializeDecodeStatuses(
            const FailureOutputs& failure,
            poly::span<const uint32_t> frameStatuses_h,
            uint64_t planningFailure,
            void* native,
            size_t numFrames) override
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        const cudaError_t pending = capturePendingCudaError();
        const cudaError_t result  = initializeCudaDecodeStatuses(
                failure.frameStatuses_d,
                frameStatuses_h.empty() ? nullptr : frameStatuses_h.data(),
                numFrames,
                failure.word_d,
                planningFailure,
                failure.reports_d,
                static_cast<cudaStream_t>(native));
        if (result != cudaSuccess) {
            clearOwnCudaError(pending);
            ZL_ERR(GENERIC,
                   "Initializing CUDA decode statuses failed: %s",
                   cudaGetErrorString(result));
        }
        return ZL_returnSuccess();
    }

    ZL_Report doFinishDecodeStatuses(
            const FailureOutputs& failure,
            void* native,
            size_t numFrames) override
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        const cudaError_t pending = capturePendingCudaError();
        const cudaError_t result  = finishCudaDecodeStatuses(
                failure.frameStatuses_d,
                numFrames,
                failure.word_d,
                failure.reports_d,
                static_cast<cudaStream_t>(native));
        if (result != cudaSuccess) {
            clearOwnCudaError(pending);
            ZL_ERR(GENERIC,
                   "Finishing CUDA decode statuses failed: %s",
                   cudaGetErrorString(result));
        }
        return ZL_returnSuccess();
    }

    ZL_Report doFork(void* native, size_t count, std::vector<void*>& branches)
            override
    {
        return platform_->fork(native, count, branches);
    }

    ZL_Report doJoin(void* native, poly::span<const Stream> branches) noexcept
            override
    {
        if (branches.empty()) {
            return ZL_returnSuccess();
        }
        ZL_Report firstError    = ZL_returnSuccess();
        constexpr size_t kChunk = 64;
        std::array<void*, kChunk> natives{};
        size_t n         = 0;
        const auto flush = [&]() {
            if (n == 0) {
                return;
            }
            const ZL_Report joined =
                    platform_->join(native, { natives.data(), n });
            if (ZL_isError(joined) && !ZL_isError(firstError)) {
                firstError = joined;
            }
            n = 0;
        };
        for (const Stream& branch : branches) {
            natives[n++] = branch.native();
            if (n == kChunk) {
                flush();
            }
        }
        flush();
        return firstError;
    }

   private:
    const DeviceId id_;
    std::unique_ptr<Platform> platform_;
};

} // namespace

Result<std::unique_ptr<Device>> makeCudaDevice(
        int ordinal,
        const CudaDeviceOptions& options)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    CudaTarget target{};
    ZL_ERR_IF_ERR(queryCudaTarget(ordinal, target));
    try {
        std::unique_ptr<Platform> platform = makeCudaPlatform();
        ZL_ERR_IF_NULL(
                platform.get(), allocation, "CUDA platform allocation failed");
        std::unique_ptr<Device> device = std::make_unique<CudaDevice>(
                ordinal, cudaKernelTable(options, target), std::move(platform));
        return device;
    } catch (const std::bad_alloc&) {
        ZL_ERR(allocation, "CUDA device allocation failed");
    }
}

std::unique_ptr<Device> makeCurrentCudaDevice(const CudaDeviceOptions& options)
{
    const cudaError_t pending = capturePendingCudaError();
    int ordinal               = 0;
    if (cudaGetDevice(&ordinal) != cudaSuccess) {
        clearOwnCudaError(pending);
        return nullptr;
    }
    Result<std::unique_ptr<Device>> created = makeCudaDevice(ordinal, options);
    if (created.isError()) {
        return nullptr;
    }
    return std::move(created).value();
}

} // namespace openzl::gpu
