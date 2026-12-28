// Copyright (c) Meta Platforms, Inc. and affiliates.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#include "contrib/gpu/src/device/cuda_platform.hpp"

#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <utility>
#include <vector>

#include "contrib/gpu/src/common/cuda_error_guard.hpp"
#include "contrib/gpu/src/device/platform.hpp"
#include "openzl/common/errors_internal.h"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/zl_errors.h"

static_assert(
        CUDART_VERSION >= 12080,
        "The CUDA platform requires CUDA 12.8 or newer");

namespace openzl::gpu {
namespace {

bool isSpecialCudaStream(cudaStream_t stream) noexcept
{
    return stream == nullptr || stream == cudaStreamLegacy
            || stream == cudaStreamPerThread;
}

ZL_Report
checkStreamOwnership(DeviceId target, cudaStream_t stream, cudaError_t pending)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF(
            !target.isBound() || *target.ordinal < 0,
            parameter_invalid,
            "CUDA device target is not bound to a valid GPU ordinal");
    int currentDevice           = 0;
    const cudaError_t devResult = cudaGetDevice(&currentDevice);
    if (devResult != cudaSuccess) {
        clearOwnCudaError(pending);
        ZL_ERR(GENERIC,
               "cudaGetDevice failed: %s",
               cudaGetErrorString(devResult));
    }
    ZL_ERR_IF_NE(
            currentDevice,
            *target.ordinal,
            parameter_invalid,
            "Device %d is current, but this device handle targets device %d",
            currentDevice,
            *target.ordinal);
    if (isSpecialCudaStream(stream)) {
        return ZL_returnSuccess();
    }
    int streamDevice         = 0;
    cudaError_t const result = cudaStreamGetDevice(stream, &streamDevice);
    if (result != cudaSuccess) {
        clearOwnCudaError(pending);
        // Other failures, such as a driver older than CUDA 12.8, are not
        // the caller's stream.
        ZL_ERR_IF(
                result == cudaErrorInvalidResourceHandle
                        || result == cudaErrorInvalidValue,
                parameter_invalid,
                "The stream is not a valid CUDA stream: %s",
                cudaGetErrorString(result));
        ZL_ERR(GENERIC,
               "cudaStreamGetDevice failed: %s",
               cudaGetErrorString(result));
    }
    ZL_ERR_IF_NE(
            streamDevice,
            *target.ordinal,
            parameter_invalid,
            "The stream belongs to device %d, but this device handle targets "
            "device %d",
            streamDevice,
            *target.ordinal);
    return ZL_returnSuccess();
}

/**
 * Creates a memory pool on @p device whose release threshold is
 * @c UINT64_MAX, so that the pool keeps the memory of freed blocks for later
 * allocations. With the default threshold of 0, a pool returns that memory to
 * the driver at each synchronization.
 */
cudaError_t createPrivatePool(int device, cudaMemPool_t& pool)
{
    cudaMemPoolProps props{};
    props.allocType     = cudaMemAllocationTypePinned;
    props.handleTypes   = cudaMemHandleTypeNone;
    props.location.type = cudaMemLocationTypeDevice;
    props.location.id   = device;
    // During a stream capture in global mode, the runtime rejects the creation
    // of a pool. Relaxed mode on this thread allows it, and the creation
    // enqueues no work on a stream.
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    cudaError_t result         = cudaThreadExchangeStreamCaptureMode(&mode);
    if (result != cudaSuccess) {
        return result;
    }
    cudaMemPool_t created = nullptr;
    result                = cudaMemPoolCreate(&created, &props);
    if (result == cudaSuccess) {
        uint64_t threshold = UINT64_MAX;
        result             = cudaMemPoolSetAttribute(
                created, cudaMemPoolAttrReleaseThreshold, &threshold);
        if (result == cudaSuccess) {
            pool = created;
        } else {
            (void)cudaMemPoolDestroy(created);
        }
    }
    (void)cudaThreadExchangeStreamCaptureMode(&mode);
    return result;
}

/**
 * The private pool of each CUDA device, by device ordinal, for the whole
 * process. The first allocation on a CUDA device creates its pool. Every later
 * @c CudaPlatform and call reuses the memory that the pool keeps.
 *
 * The platform never destroys a pool, so the reserved memory of a pool does not
 * shrink until the process exits. Queued work can still use a block whose
 * cudaFreeAsync has not run. The CUDA documentation allows cudaMemPoolDestroy
 * in that state. But after such a destruction, a later cudaMemPoolDestroy of
 * another pool can crash in the driver (seen with driver 580.126.09).
 */
class PrivatePools {
   public:
    PrivatePools()                               = default;
    PrivatePools(const PrivatePools&)            = delete;
    PrivatePools& operator=(const PrivatePools&) = delete;
    PrivatePools(PrivatePools&&)                 = delete;
    PrivatePools& operator=(PrivatePools&&)      = delete;
    ~PrivatePools()                              = delete;

    /**
     * Sets @p pool to the private pool of the current device, and creates the
     * pool at the first call for that device. Several threads can call it at
     * the same time.
     */
    cudaError_t ofCurrentDevice(cudaMemPool_t& pool);

   private:
    std::mutex creating_;
    std::atomic<bool> sized_{ false };
    std::vector<std::atomic<cudaMemPool_t>> pools_;
};

/**
 * The private pools of the process. The object is never destroyed, so a
 * @c CudaPlatform that a static object owns can still allocate during static
 * destruction.
 */
PrivatePools& processPools()
{
    static PrivatePools& pools = *new PrivatePools();
    return pools;
}

cudaError_t PrivatePools::ofCurrentDevice(cudaMemPool_t& pool)
{
    int device         = 0;
    cudaError_t result = cudaGetDevice(&device);
    if (result != cudaSuccess) {
        return result;
    }
    if (device < 0) {
        return cudaErrorInvalidDevice;
    }
    const auto ordinal = static_cast<size_t>(device);
    if (sized_.load(std::memory_order_acquire) && ordinal < pools_.size()) {
        pool = pools_.at(ordinal).load(std::memory_order_acquire);
        if (pool != nullptr) {
            return cudaSuccess;
        }
    }
    const std::lock_guard<std::mutex> lock{ creating_ };
    if (!sized_.load(std::memory_order_relaxed)) {
        int count = 0;
        result    = cudaGetDeviceCount(&count);
        if (result != cudaSuccess) {
            return result;
        }
        try {
            pools_ = std::vector<std::atomic<cudaMemPool_t>>(
                    static_cast<size_t>(count));
        } catch (const std::bad_alloc&) {
            return cudaErrorMemoryAllocation;
        }
        sized_.store(true, std::memory_order_release);
    }
    if (ordinal >= pools_.size()) {
        return cudaErrorInvalidDevice;
    }
    std::atomic<cudaMemPool_t>& slot = pools_.at(ordinal);
    pool                             = slot.load(std::memory_order_relaxed);
    if (pool != nullptr) {
        return cudaSuccess;
    }
    result = createPrivatePool(device, pool);
    if (result != cudaSuccess) {
        return result;
    }
    slot.store(pool, std::memory_order_release);
    return cudaSuccess;
}

ZL_Report allocateOnCurrentDevice(
        PrivatePools& pools,
        size_t size,
        size_t alignment,
        cudaStream_t stream,
        void*& ptr_d)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF(
            alignment == 0 || (alignment & (alignment - 1)) != 0,
            parameter_invalid,
            "The alignment %zu is not a power of two",
            alignment);
    if (size == 0) {
        ptr_d = nullptr;
        return ZL_returnSuccess();
    }
    const cudaError_t pending = capturePendingCudaError();
    void* allocation_d        = nullptr;
    cudaMemPool_t pool        = nullptr;
    cudaError_t result        = pools.ofCurrentDevice(pool);
    if (result == cudaSuccess) {
        result = cudaMallocFromPoolAsync(&allocation_d, size, pool, stream);
    }
    if (result == cudaErrorNotSupported) {
        // The device has no stream-ordered memory pool.
        clearOwnCudaError(pending);
        ZL_ERR(temporaryLibraryLimitation,
               "Stream-ordered memory pools are not supported on this device");
    }
    if (result != cudaSuccess) {
        clearOwnCudaError(pending);
        ZL_ERR(allocation,
               "Allocating %zu bytes from the private pool failed: %s",
               size,
               cudaGetErrorString(result));
    }
    // Stream-ordered pools align to at least 256 bytes, which covers every
    // alignment a layout asks for. Check it rather than rely on it.
    if (reinterpret_cast<uintptr_t>(allocation_d) % alignment != 0) {
        if (cudaFreeAsync(allocation_d, stream) != cudaSuccess) {
            clearOwnCudaError(pending);
        }
        ZL_ERR(allocation,
               "cudaMallocFromPoolAsync returned an address not aligned to %zu",
               alignment);
    }
    ptr_d = allocation_d;
    return ZL_returnSuccess();
}

ZL_Report copyDeviceToDeviceOnCurrentDevice(
        poly::span<const DeviceToDeviceCopy> copies,
        cudaStream_t stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const cudaError_t pending = capturePendingCudaError();
    for (const DeviceToDeviceCopy& copy : copies) {
        if (copy.size == 0) {
            continue;
        }
        cudaError_t const result = cudaMemcpyAsync(
                copy.dst_d,
                copy.src_d,
                copy.size,
                cudaMemcpyDeviceToDevice,
                stream);
        if (result != cudaSuccess) {
            clearOwnCudaError(pending);
            ZL_ERR(GENERIC,
                   "cudaMemcpyAsync failed: %s",
                   cudaGetErrorString(result));
        }
    }
    return ZL_returnSuccess();
}

ZL_Report copyHostToDeviceOnCurrentDevice(
        poly::span<const HostToDeviceCopy> copies,
        cudaStream_t stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const cudaError_t pending = capturePendingCudaError();
    for (const HostToDeviceCopy& copy : copies) {
        if (copy.src_h.empty()) {
            continue;
        }
        cudaError_t const result = cudaMemcpyAsync(
                copy.dst_d,
                copy.src_h.data(),
                copy.src_h.size(),
                cudaMemcpyHostToDevice,
                stream);
        if (result != cudaSuccess) {
            clearOwnCudaError(pending);
            ZL_ERR(GENERIC,
                   "cudaMemcpyAsync failed: %s",
                   cudaGetErrorString(result));
        }
    }
    return ZL_returnSuccess();
}

/**
 * Creates @p count non-blocking streams on the current device that wait for
 * the work enqueued on @p stream so far. On error, destroys the streams that
 * it created and leaves @p branches unchanged.
 */
ZL_Report forkOnCurrentDevice(
        cudaStream_t stream,
        size_t count,
        std::vector<void*>& branches)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    // Reserved before the event exists, so that nothing throws while it does.
    std::vector<void*> created;
    created.reserve(count);
    const cudaError_t pending = capturePendingCudaError();
    cudaEvent_t start         = nullptr;
    cudaError_t result =
            cudaEventCreateWithFlags(&start, cudaEventDisableTiming);
    if (result == cudaSuccess) {
        result = cudaEventRecord(start, stream);
    }
    while (result == cudaSuccess && created.size() < count) {
        cudaStream_t branch = nullptr;
        result = cudaStreamCreateWithFlags(&branch, cudaStreamNonBlocking);
        if (result != cudaSuccess) {
            break;
        }
        created.push_back(branch);
        result = cudaStreamWaitEvent(branch, start, 0);
    }
    // Destroying an event or a stream with pending work is safe: the runtime
    // releases it when the work completes.
    if (start != nullptr) {
        if (cudaEventDestroy(start) != cudaSuccess) {
            clearOwnCudaError(pending);
        }
    }
    if (result != cudaSuccess) {
        for (void* const branch : created) {
            (void)cudaStreamDestroy(static_cast<cudaStream_t>(branch));
        }
        clearOwnCudaError(pending);
        ZL_ERR(GENERIC,
               "Creating %zu concurrent streams failed: %s",
               count,
               cudaGetErrorString(result));
    }
    branches = std::move(created);
    return ZL_returnSuccess();
}

/**
 * Makes @p stream wait for the work enqueued on each of @p branches so far,
 * then destroys the branches. Every branch is destroyed, even on error. If
 * @p stream cannot wait for a branch, the host waits for it first. Reports the
 * first error encountered while waiting or cleaning up, after processing every
 * branch.
 */
ZL_Report joinOnCurrentDevice(
        cudaStream_t stream,
        poly::span<void* const> branches) noexcept
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    const cudaError_t pending = capturePendingCudaError();
    cudaError_t first         = cudaSuccess;
    const auto recordFirst    = [&first](cudaError_t err) noexcept {
        if (err != cudaSuccess && first == cudaSuccess) {
            first = err;
        }
    };
    for (void* const rawBranch : branches) {
        const auto branch = static_cast<cudaStream_t>(rawBranch);
        // A branch that is the parent stream needs no wait, and destroying
        // it would destroy the caller's stream.
        if (branch == stream) {
            continue;
        }
        cudaEvent_t done = nullptr;
        cudaError_t result =
                cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
        if (result == cudaSuccess) {
            result = cudaEventRecord(done, branch);
        }
        if (result == cudaSuccess) {
            result = cudaStreamWaitEvent(stream, done, 0);
        }
        if (result != cudaSuccess) {
            recordFirst(result);
            // Destroying a stream does not wait for its work, and nothing
            // orders that work before later frees on `stream`.
            (void)cudaStreamSynchronize(branch);
        }
        if (done != nullptr) {
            recordFirst(cudaEventDestroy(done));
        }
        recordFirst(cudaStreamDestroy(branch));
    }
    if (first != cudaSuccess) {
        clearOwnCudaError(pending);
        ZL_ERR(GENERIC,
               "Joining concurrent streams failed: %s",
               cudaGetErrorString(first));
    }
    return ZL_returnSuccess();
}

class CudaPlatform final : public Platform {
   public:
    ZL_Report bindStream(DeviceId target, void* native) override
    {
        const cudaError_t pending = capturePendingCudaError();
        return checkStreamOwnership(
                target, static_cast<cudaStream_t>(native), pending);
    }

    ZL_Report
    allocate(size_t size, size_t alignment, void* native, void*& ptr_d) override
    {
        return allocateOnCurrentDevice(
                processPools(),
                size,
                alignment,
                static_cast<cudaStream_t>(native),
                ptr_d);
    }

    void deallocate(void* ptr_d, void* native) noexcept override
    {
        if (ptr_d == nullptr) {
            return;
        }
        const cudaError_t pending = capturePendingCudaError();
        if (cudaFreeAsync(ptr_d, static_cast<cudaStream_t>(native))
            != cudaSuccess) {
            clearOwnCudaError(pending);
        }
    }

    ZL_Report copyDeviceToDevice(
            poly::span<const DeviceToDeviceCopy> copies,
            void* native) override
    {
        return copyDeviceToDeviceOnCurrentDevice(
                copies, static_cast<cudaStream_t>(native));
    }

    ZL_Report copyHostToDevice(
            poly::span<const HostToDeviceCopy> copies,
            void* native) override
    {
        return copyHostToDeviceOnCurrentDevice(
                copies, static_cast<cudaStream_t>(native));
    }

    ZL_Report fork(void* native, size_t count, std::vector<void*>& branches)
            override
    {
        return forkOnCurrentDevice(
                static_cast<cudaStream_t>(native), count, branches);
    }

    ZL_Report join(void* native, poly::span<void* const> branches) noexcept
            override
    {
        return joinOnCurrentDevice(static_cast<cudaStream_t>(native), branches);
    }
};

} // namespace

std::unique_ptr<Platform> makeCudaPlatform()
{
    return std::unique_ptr<Platform>{ new (std::nothrow) CudaPlatform{} };
}

} // namespace openzl::gpu
