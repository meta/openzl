// Copyright (c) Meta Platforms, Inc. and affiliates.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#include "contrib/gpu/src/device/cuda_device.hpp"

#include <cuda_runtime_api.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

#include "contrib/gpu/src/codecs/delta/decode_delta_cuda.hpp"
#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_cuda.hpp"
#include "contrib/gpu/src/device/cuda_capability_cache.hpp"
#include "contrib/gpu/src/device/cuda_decode_status.hpp"
#include "contrib/gpu/src/device/cuda_kernel_table.hpp"
#include "openzl/common/errors_internal.h"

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

#if CUDART_VERSION >= 12090
template <auto Query>
bool supportsKernelFeature(int ordinal)
{
    static auto& cache = *new detail::CudaCapabilityCache();
    return cache.supports(ordinal, [](int device) {
        const auto pending   = cudaPeekAtLastError();
        const auto supported = Query(device);
        if (!supported.has_value() && cudaPeekAtLastError() != pending) {
            clearLastError();
        }
        return supported;
    });
}
#endif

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
 * @c CudaDevice and call reuses the memory that the pool keeps.
 *
 * The backend never destroys a pool, so the reserved memory of a pool does not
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
 * @c CudaDevice that a static object owns can still allocate during static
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
        pools_ = std::vector<std::atomic<cudaMemPool_t>>(
                static_cast<size_t>(count));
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
    ZL_ASSERT(alignment != 0 && (alignment & (alignment - 1)) == 0);
    if (size == 0) {
        ptr_d = nullptr;
        return ZL_returnSuccess();
    }
    void* allocation_d = nullptr;
    cudaMemPool_t pool = nullptr;
    cudaError_t result = pools.ofCurrentDevice(pool);
    if (result == cudaSuccess) {
        result = cudaMallocFromPoolAsync(&allocation_d, size, pool, stream);
    }
    if (result == cudaErrorNotSupported) {
        // The device has no stream-ordered memory pool.
        clearLastError();
        ZL_ERR(temporaryLibraryLimitation,
               "Stream-ordered memory pools are not supported on this device");
    }
    if (result != cudaSuccess) {
        clearLastError();
        ZL_ERR(allocation,
               "Allocating %zu bytes from the private pool failed: %s",
               size,
               cudaGetErrorString(result));
    }
    // Stream-ordered pools align to at least 256 bytes, which covers every
    // alignment a layout asks for. Check it rather than rely on it.
    if (reinterpret_cast<uintptr_t>(allocation_d) % alignment != 0) {
        if (cudaFreeAsync(allocation_d, stream) != cudaSuccess) {
            clearLastError();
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
            clearLastError();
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
            clearLastError();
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
    cudaEvent_t start = nullptr;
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
        (void)cudaEventDestroy(start);
    }
    if (result != cudaSuccess) {
        for (void* const branch : created) {
            (void)cudaStreamDestroy(static_cast<cudaStream_t>(branch));
        }
        clearLastError();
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
 * @p stream cannot wait for a branch, the host waits for it first.
 */
ZL_Report joinOnCurrentDevice(
        cudaStream_t stream,
        poly::span<const Stream> branches) noexcept
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    cudaError_t first = cudaSuccess;
    for (const Stream& forked : branches) {
        const auto branch = static_cast<cudaStream_t>(forked.native());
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
        if (done != nullptr) {
            (void)cudaEventDestroy(done);
        }
        if (result != cudaSuccess) {
            // Destroying a stream does not wait for its work, and nothing
            // orders that work before later frees on `stream`.
            (void)cudaStreamSynchronize(branch);
            if (first == cudaSuccess) {
                first = result;
            }
        }
        (void)cudaStreamDestroy(branch);
    }
    if (first != cudaSuccess) {
        clearLastError();
        ZL_ERR(GENERIC,
               "Joining concurrent streams failed: %s",
               cudaGetErrorString(first));
    }
    return ZL_returnSuccess();
}

class CudaDevice final : public Device {
   public:
    explicit CudaDevice(const CudaDeviceOptions& options)
            : Device(cudaKernelTable(options)), options_(options)
    {
    }

   protected:
    ZL_Report doBindStream(void* native, const DeviceKernelTable*& kernels)
            override
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        int ordinal = 0;
        if (native != nullptr) {
            ZL_ERR_IF_ERR(checkStreamDevice(
                    static_cast<cudaStream_t>(native), ordinal));
        }
#if CUDART_VERSION >= 12090
        if (native == nullptr) {
            const auto pending = cudaPeekAtLastError();
            if (cudaGetDevice(&ordinal) != cudaSuccess) {
                if (cudaPeekAtLastError() != pending) {
                    clearLastError();
                }
                return ZL_returnSuccess();
            }
        }
        try {
            const bool transposeSplitWideStores =
                    supportsKernelFeature<queryTransposeSplitWideStores>(
                            ordinal);
#    if CUDART_VERSION >= 13000
            const bool deltaWidePackets =
                    supportsKernelFeature<queryDeltaWidePackets>(ordinal);
#    else
            constexpr bool deltaWidePackets = false;
#    endif
            const unsigned key = (transposeSplitWideStores ? 1u : 0u)
                    | (deltaWidePackets ? 2u : 0u);
            if (key != 0) {
                auto& entry = wideKernels_[key - 1];
                const DeviceKernelTable* wide =
                        entry.published.load(std::memory_order_acquire);
                if (wide == nullptr) {
                    const std::lock_guard<std::mutex> lock(wideKernelsMutex_);
                    wide = entry.published.load(std::memory_order_relaxed);
                    if (wide == nullptr) {
                        entry.table = std::make_unique<const DeviceKernelTable>(
                                cudaKernelTable(
                                        options_,
                                        transposeSplitWideStores,
                                        deltaWidePackets));
                        wide = entry.table.get();
                        entry.published.store(wide, std::memory_order_release);
                    }
                }
                kernels = wide;
            }
        } catch (const std::bad_alloc&) {
            // The baseline table decodes every run, so keep it on OOM.
        }
#else
        (void)kernels;
#endif
        return ZL_returnSuccess();
    }

    static ZL_Report checkStreamDevice(cudaStream_t stream, int& currentDevice)
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        int streamDevice         = 0;
        cudaError_t const result = cudaStreamGetDevice(stream, &streamDevice);
        if (result != cudaSuccess) {
            clearLastError();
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
        if (cudaGetDevice(&currentDevice) != cudaSuccess) {
            clearLastError();
            ZL_ERR(GENERIC, "cudaGetDevice failed");
        }
        ZL_ERR_IF_NE(
                streamDevice,
                currentDevice,
                parameter_invalid,
                "The stream belongs to device %d, but device %d is current",
                streamDevice,
                currentDevice);
        return ZL_returnSuccess();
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
        // Clears only an error that the batch set. An error that the caller
        // left pending before the call stays for the caller.
        cudaError_t const pending = cudaPeekAtLastError();
        ZL_Report const result    = Device::doLaunchBatch(
                kernel,
                choices,
                descriptors_h,
                scratch_d,
                scratchBytes,
                failure,
                native);
        if (cudaPeekAtLastError() != pending) {
            clearLastError();
        }
        return result;
    }

    ZL_Report doAllocate(
            size_t size,
            size_t alignment,
            void* native,
            void*& ptr_d) override
    {
        return allocateOnCurrentDevice(
                processPools(),
                size,
                alignment,
                static_cast<cudaStream_t>(native),
                ptr_d);
    }

    void doDeallocate(void* ptr_d, void* native) noexcept override
    {
        if (ptr_d == nullptr) {
            return;
        }
        if (cudaFreeAsync(ptr_d, static_cast<cudaStream_t>(native))
            != cudaSuccess) {
            clearLastError();
        }
    }

    ZL_Report doCopyDeviceToDevice(
            poly::span<const DeviceToDeviceCopy> copies,
            void* native) override
    {
        return copyDeviceToDeviceOnCurrentDevice(
                copies, static_cast<cudaStream_t>(native));
    }

    ZL_Report doCopyHostToDevice(
            poly::span<const HostToDeviceCopy> copies,
            void* native) override
    {
        return copyHostToDeviceOnCurrentDevice(
                copies, static_cast<cudaStream_t>(native));
    }

    ZL_Report doInitializeDecodeStatuses(
            const FailureOutputs& failure,
            poly::span<const uint32_t> frameStatuses_h,
            uint64_t planningFailure,
            void* native,
            size_t numFrames) override
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        const cudaError_t pending = cudaPeekAtLastError();
        const cudaError_t result  = initializeCudaDecodeStatuses(
                failure.frameStatuses_d,
                frameStatuses_h.empty() ? nullptr : frameStatuses_h.data(),
                numFrames,
                failure.word_d,
                planningFailure,
                failure.reports_d,
                static_cast<cudaStream_t>(native));
        if (result != cudaSuccess) {
            if (cudaPeekAtLastError() != pending) {
                clearLastError();
            }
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
        const cudaError_t pending = cudaPeekAtLastError();
        const cudaError_t result  = finishCudaDecodeStatuses(
                failure.frameStatuses_d,
                numFrames,
                failure.word_d,
                failure.reports_d,
                static_cast<cudaStream_t>(native));
        if (result != cudaSuccess) {
            if (cudaPeekAtLastError() != pending) {
                clearLastError();
            }
            ZL_ERR(GENERIC,
                   "Finishing CUDA decode statuses failed: %s",
                   cudaGetErrorString(result));
        }
        return ZL_returnSuccess();
    }

    ZL_Report doFork(void* native, size_t count, std::vector<void*>& branches)
            override
    {
        return forkOnCurrentDevice(
                static_cast<cudaStream_t>(native), count, branches);
    }

    ZL_Report doJoin(void* native, poly::span<const Stream> branches) noexcept
            override
    {
        return joinOnCurrentDevice(static_cast<cudaStream_t>(native), branches);
    }

   private:
    [[maybe_unused]] const CudaDeviceOptions options_;
#if CUDART_VERSION >= 12090
    struct WideKernelTable {
        std::atomic<const DeviceKernelTable*> published{ nullptr };
        std::unique_ptr<const DeviceKernelTable> table;
    };

    std::mutex wideKernelsMutex_;
    // The base table already covers the case with neither feature.
    std::array<WideKernelTable, 3> wideKernels_{};
#endif
};

} // namespace

std::unique_ptr<Device> makeCurrentCudaDevice(const CudaDeviceOptions& options)
{
    // The constructor builds the kernel table, which can throw.
    try {
        return std::make_unique<CudaDevice>(options);
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}

} // namespace openzl::gpu
