// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/device/cuda_pinned_staging_cache.hpp"

#include <cuda.h>
#include <cudaTypedefs.h>

#include <algorithm>
#include <atomic>
#include <new>
#include <optional>
#include <utility>

namespace openzl::gpu {
namespace {

constexpr size_t kMinCapacity = size_t{ 1 } << 20;

/// Clears the error that a failed call set, unless that error equals
/// @p pending, the error that the caller left before the call. The runtime
/// keeps one last error per thread, so a failed call with another code
/// already replaced the caller's error, which is then lost.
void clearErrorSince(cudaError_t pending)
{
    if (cudaPeekAtLastError() != pending) {
        (void)cudaGetLastError();
    }
}

/**
 * Relaxed stream capture mode on this thread while it exists. While another
 * thread captures work in global mode, CUDA rejects calls such as
 * @c cudaHostRegister, @c cudaHostUnregister, @c cudaFree, and
 * @c cudaEventQuery with @c cudaErrorStreamCaptureUnsupported, and each
 * rejected call invalidates that capture. In relaxed mode the calls run. The
 * cache enqueues no work on a stream, so no capture records its calls. The
 * destructor restores the caller's mode. If CUDA cannot change the mode, the
 * calls run in the caller's mode.
 */
class RelaxedCaptureMode {
   public:
    RelaxedCaptureMode() noexcept
    {
        const cudaError_t pending = cudaPeekAtLastError();
        exchanged_ = cudaThreadExchangeStreamCaptureMode(&mode_) == cudaSuccess;
        if (!exchanged_) {
            clearErrorSince(pending);
        }
    }

    ~RelaxedCaptureMode()
    {
        if (exchanged_) {
            const cudaError_t pending = cudaPeekAtLastError();
            if (cudaThreadExchangeStreamCaptureMode(&mode_) != cudaSuccess) {
                clearErrorSince(pending);
            }
        }
    }

    RelaxedCaptureMode(const RelaxedCaptureMode&)            = delete;
    RelaxedCaptureMode& operator=(const RelaxedCaptureMode&) = delete;
    RelaxedCaptureMode(RelaxedCaptureMode&&)                 = delete;
    RelaxedCaptureMode& operator=(RelaxedCaptureMode&&)      = delete;

   private:
    cudaStreamCaptureMode mode_ = cudaStreamCaptureModeRelaxed;
    bool exchanged_             = false;
};

/**
 * The driver's @c cuCtxGetId, which the runtime finds, so the library links
 * no driver library. Only a success is kept, so the next call tries a failed
 * lookup again.
 */
PFN_cuCtxGetId_v12000 contextIdFunction()
{
    static std::atomic<PFN_cuCtxGetId_v12000> resolved{ nullptr };
    PFN_cuCtxGetId_v12000 function = resolved.load(std::memory_order_acquire);
    if (function != nullptr) {
        return function;
    }
    const cudaError_t pending             = cudaPeekAtLastError();
    cudaDriverEntryPointQueryResult found = cudaDriverEntryPointSymbolNotFound;
    void* entry                           = nullptr;
    if (cudaGetDriverEntryPointByVersion(
                "cuCtxGetId", &entry, 12000, cudaEnableDefault, &found)
                != cudaSuccess
        || found != cudaDriverEntryPointSuccess || entry == nullptr) {
        clearErrorSince(pending);
        return nullptr;
    }
    function = reinterpret_cast<PFN_cuCtxGetId_v12000>(entry);
    resolved.store(function, std::memory_order_release);
    return function;
}

/**
 * Sets @p id to the ID that CUDA gives the current context for the life of
 * the process.
 *
 * @returns CUDA's result: @c CUDA_ERROR_INVALID_CONTEXT if no context is
 * current, @c CUDA_ERROR_CONTEXT_IS_DESTROYED if a reset destroyed it, an
 * error of earlier asynchronous work, or @c CUDA_ERROR_NOT_FOUND if the
 * runtime cannot find @c cuCtxGetId.
 */
CUresult currentContextId(unsigned long long& id)
{
    const PFN_cuCtxGetId_v12000 getId = contextIdFunction();
    return getId == nullptr ? CUDA_ERROR_NOT_FOUND : getId(nullptr, &id);
}

/// The ID of the current context, or nothing if CUDA cannot report it. It
/// never makes a context current.
std::optional<unsigned long long> currentContextIdIfAny()
{
    unsigned long long id = 0;
    if (currentContextId(id) != CUDA_SUCCESS) {
        return std::nullopt;
    }
    return id;
}

/**
 * The ID of the context that the runtime uses on this thread. A thread with
 * no current context yet, or whose context a reset destroyed, gets the
 * context that the runtime makes current for the current device, as at its
 * first call that needs one. A reset gives that context a new ID. Any other
 * error gives nothing.
 */
std::optional<unsigned long long> runtimeContextId()
{
    unsigned long long id = 0;
    CUresult result       = currentContextId(id);
    if (result == CUDA_ERROR_INVALID_CONTEXT
        || result == CUDA_ERROR_CONTEXT_IS_DESTROYED) {
        const cudaError_t pending = cudaPeekAtLastError();
        const RelaxedCaptureMode relaxed;
        if (cudaFree(nullptr) != cudaSuccess) {
            clearErrorSince(pending);
            return std::nullopt;
        }
        result = currentContextId(id);
    }
    if (result != CUDA_SUCCESS) {
        return std::nullopt;
    }
    return id;
}

/// Pins and maps @p buffer_h for every context. @returns CUDA's result.
cudaError_t pin(std::byte* buffer_h, size_t capacity)
{
    const cudaError_t pending = cudaPeekAtLastError();
    const RelaxedCaptureMode relaxed;
    const cudaError_t result = cudaHostRegister(
            buffer_h,
            capacity,
            cudaHostRegisterPortable | cudaHostRegisterMapped);
    if (result != cudaSuccess) {
        clearErrorSince(pending);
    }
    return result;
}

/// What CUDA reports about the pinning of a buffer of the cache.
enum class PinState { Pinned, Unregistered, Unknown };

/**
 * The pinning of @p buffer_h. Only a reset of the device that pinned it, or
 * the destruction of the context that pinned it, unregisters it. A failed
 * query proves nothing, so it gives @c PinState::Unknown.
 */
PinState pinStateOf(const std::byte* buffer_h)
{
    const cudaError_t pending = cudaPeekAtLastError();
    cudaPointerAttributes attributes{};
    if (cudaPointerGetAttributes(&attributes, buffer_h) != cudaSuccess) {
        clearErrorSince(pending);
        return PinState::Unknown;
    }
    switch (attributes.type) {
        case cudaMemoryTypeHost:
            return PinState::Pinned;
        case cudaMemoryTypeUnregistered:
            return PinState::Unregistered;
        case cudaMemoryTypeDevice:
        case cudaMemoryTypeManaged:
            return PinState::Unknown;
    }
    return PinState::Unknown;
}

/// @returns The pages, or nullptr if the allocation fails.
std::byte* allocatePages(size_t capacity)
{
    return static_cast<std::byte*>(::operator new[](
            capacity,
            std::align_val_t{ PinnedStagingCache::kAlignment },
            std::nothrow));
}

/// Frees pages that are not pinned.
void freePages(std::byte* buffer_h)
{
    ::operator delete[](
            buffer_h, std::align_val_t{ PinnedStagingCache::kAlignment });
}

/**
 * Unpins @p buffer_h. A reset of the device that pinned it already unpinned
 * it, and CUDA then reports @c cudaErrorHostMemoryNotRegistered.
 *
 * @returns Whether the pages are no longer pinned. After any other failure
 * CUDA can still pin the pages, and freed pinned pages would go back to the
 * allocator, so the pages must stay allocated.
 */
bool unpin(std::byte* buffer_h)
{
    const cudaError_t pending = cudaPeekAtLastError();
    const RelaxedCaptureMode relaxed;
    const cudaError_t result = cudaHostUnregister(buffer_h);
    if (result != cudaSuccess) {
        clearErrorSince(pending);
    }
    return result == cudaSuccess || result == cudaErrorHostMemoryNotRegistered;
}

/// Unpins and frees @p buffer_h, or leaves its pages allocated if CUDA can
/// still pin them (see @c unpin).
void release(std::byte* buffer_h)
{
    if (unpin(buffer_h)) {
        freePages(buffer_h);
    }
}

/**
 * @returns Whether the work before @p done completed. The context of @p done
 * must still exist. CUDA reports @c cudaErrorNotReady while the work runs; any
 * error leaves the work unfinished.
 */
bool hasCompleted(cudaEvent_t done)
{
    const cudaError_t pending = cudaPeekAtLastError();
    const RelaxedCaptureMode relaxed;
    if (cudaEventQuery(done) == cudaSuccess) {
        return true;
    }
    clearErrorSince(pending);
    return false;
}

void destroyEvent(cudaEvent_t done)
{
    const cudaError_t pending = cudaPeekAtLastError();
    if (cudaEventDestroy(done) != cudaSuccess) {
        clearErrorSince(pending);
    }
}

} // namespace

PinnedStagingCache::PinnedStagingCache(size_t maxFreeBytes)
        : maxFreeBytes_{ maxFreeBytes }
{
}

PinnedStagingCache::~PinnedStagingCache()
{
    const std::optional<unsigned long long> context = currentContextIdIfAny();
    for (const Buffer& buffer : free_) {
        if (buffer.done == nullptr && !buffer.kept) {
            release(buffer.buffer_h);
            continue;
        }
        // As in finishWaitingLocked. The cache leaks a buffer whose work can
        // still use it, and an event of a context that is not current.
        switch (pinStateOf(buffer.buffer_h)) {
            case PinState::Unregistered:
                freePages(buffer.buffer_h);
                break;
            case PinState::Pinned:
                if (!buffer.kept && context == buffer.context) {
                    if (hasCompleted(buffer.done)) {
                        release(buffer.buffer_h);
                    }
                    // CUDA frees an event whose work runs once the work ends.
                    destroyEvent(buffer.done);
                }
                break;
            case PinState::Unknown:
                break;
        }
    }
}

std::shared_ptr<std::byte[]> PinnedStagingCache::take(size_t size)
{
    const std::optional<unsigned long long> context = runtimeContextId();
    if (!context.has_value()) {
        return nullptr;
    }
    Buffer taken{ nullptr, 0, *context, nullptr, false, false, 0 };
    {
        std::unique_lock<std::mutex> lock{ mutex_ };
        finishWaitingLocked(*context);
        evictLocked(lock);
        auto best = free_.end();
        for (auto it = free_.begin(); it != free_.end(); ++it) {
            if (it->done == nullptr && !it->kept && !it->unpinning
                && it->context == *context && it->capacity >= size
                && (best == free_.end() || it->capacity <= best->capacity)) {
                best = it;
            }
        }
        if (best != free_.end()) {
            taken = *best;
            freeBytes_ -= taken.capacity;
            // The entry leaves free_, so its slot covers the buffer.
            free_.erase(best);
        } else {
            try {
                free_.reserve(free_.size() + handedOut_ + 1);
            } catch (const std::bad_alloc&) {
                return nullptr;
            }
        }
        ++handedOut_;
    }
    if (taken.buffer_h != nullptr) {
        switch (pinStateOf(taken.buffer_h)) {
            case PinState::Pinned:
                return handOut(taken);
            case PinState::Unknown:
                // A failed query proves nothing, so the buffer stays in the
                // cache, and the call gets no buffer.
                give(taken);
                return nullptr;
            case PinState::Unregistered:
                // A live context keeps its buffers pinned, so only code outside
                // the cache unregistered this one. Its pages go back.
                freePages(taken.buffer_h);
                break;
        }
    }
    return pinNew(size, *context);
}

void PinnedStagingCache::releaseSlot() noexcept
{
    const std::lock_guard<std::mutex> lock{ mutex_ };
    --handedOut_;
}

std::shared_ptr<std::byte[]> PinnedStagingCache::pinNew(
        size_t size,
        unsigned long long context)
{
    // The largest buffer that the cache can keep, in whole pages. A larger
    // buffer would pin and unpin again for every decode of its size.
    const size_t maxCapacity = maxFreeBytes_ / kAlignment * kAlignment;
    if (maxCapacity == 0 || size > maxCapacity) {
        releaseSlot();
        return nullptr;
    }
    // maxCapacity is a whole number of pages, so the rounding stays within it
    // and cannot wrap.
    size_t capacity = std::max(size, std::min(kMinCapacity, maxCapacity));
    capacity        = (capacity + kAlignment - 1) / kAlignment * kAlignment;
    const Buffer pinned{
        allocatePages(capacity), capacity, context, nullptr, false, false, 0
    };
    if (pinned.buffer_h == nullptr) {
        releaseSlot();
        return nullptr;
    }
    if (pin(pinned.buffer_h, pinned.capacity) != cudaSuccess) {
        // The cache never pinned these pages, so they go back as they came.
        freePages(pinned.buffer_h);
        releaseSlot();
        return nullptr;
    }
    return handOut(pinned);
}

std::shared_ptr<std::byte[]> PinnedStagingCache::handOut(
        const Buffer& buffer) noexcept
{
    try {
        return std::shared_ptr<std::byte[]>(
                buffer.buffer_h, Returner{ this, buffer });
    } catch (const std::bad_alloc&) {
        // The shared_ptr constructor called the returner, which gave the
        // buffer and its slot back.
        return nullptr;
    }
}

void PinnedStagingCache::holdUntil(
        std::shared_ptr<std::byte[]> buffer,
        cudaEvent_t done) noexcept
{
    Returner* const returner = std::get_deleter<Returner>(buffer);
    if (returner == nullptr) {
        // Not a buffer of this cache.
        if (done != nullptr) {
            destroyEvent(done);
        }
        return;
    }
    returner->buffer.done = done;
    returner->buffer.kept = done == nullptr;
    // The last owner gives the buffer back as a waiting buffer.
}

void PinnedStagingCache::give(const Buffer& buffer) noexcept
{
    std::unique_lock<std::mutex> lock{ mutex_ };
    // The slot that take reserved holds the entry, so this does not allocate.
    free_.push_back(buffer);
    free_.back().evictionPass = 0;
    --handedOut_;
    if (buffer.done != nullptr || buffer.kept) {
        return;
    }
    freeBytes_ += buffer.capacity;
    evictLocked(lock);
}

void PinnedStagingCache::finishWaitingLocked(
        unsigned long long context) noexcept
{
    auto kept = free_.begin();
    for (Buffer& buffer : free_) {
        if (buffer.done != nullptr || buffer.kept) {
            switch (pinStateOf(buffer.buffer_h)) {
                case PinState::Unknown:
                    // A failed query proves nothing: the buffer keeps
                    // waiting, and the cache does not touch its event.
                    break;
                case PinState::Unregistered:
                    // A reset or the destruction of the context that pinned
                    // the buffer ended the work and destroyed the event, which
                    // CUDA must not see again. The pages are not pinned.
                    freePages(buffer.buffer_h);
                    continue;
                case PinState::Pinned:
                    // A reset of another device or the destruction of another
                    // context can destroy an event at any time, so the cache
                    // checks only the events of the current context.
                    if (!buffer.kept && buffer.context == context
                        && hasCompleted(buffer.done)) {
                        destroyEvent(buffer.done);
                        buffer.done = nullptr;
                        freeBytes_ += buffer.capacity;
                    }
                    break;
            }
        }
        *kept++ = buffer;
    }
    free_.erase(kept, free_.end());
}

void PinnedStagingCache::evictLocked(
        std::unique_lock<std::mutex>& lock) noexcept
{
    // Evicts the oldest released buffers first, so the sizes of recent decodes
    // stay. No buffer is larger than maxFreeBytes_, so the last buffer stays.
    // The call marks the released buffers when it starts and tries each marked
    // buffer at most once. So a buffer that CUDA cannot unpin, or a buffer that
    // another thread gives back while the lock is free, cannot keep the call
    // running. A call that starts while the lock is free marks the buffers
    // again, and the earlier call then returns. A buffer that CUDA cannot unpin
    // moves to the end, as the newest, so later calls try the other buffers
    // first. If that buffer makes the released bytes exceed the limit after the
    // last call returned, the next call evicts.
    if (freeBytes_ <= maxFreeBytes_) {
        return;
    }
    const auto evictable = [](const Buffer& b) {
        return b.done == nullptr && !b.kept && !b.unpinning;
    };
    const unsigned long long pass = ++evictionPasses_;
    for (Buffer& b : free_) {
        if (evictable(b)) {
            b.evictionPass = pass;
        }
    }
    while (freeBytes_ > maxFreeBytes_) {
        const auto oldest =
                std::find_if(free_.begin(), free_.end(), [&](const Buffer& b) {
                    return b.evictionPass == pass && evictable(b);
                });
        if (oldest == free_.end()) {
            return;
        }
        // The entry stays in free_ while its pages stay allocated, so no other
        // buffer can get its address, and no call takes or evicts it.
        oldest->evictionPass   = 0;
        oldest->unpinning      = true;
        std::byte* const pages = oldest->buffer_h;
        freeBytes_ -= oldest->capacity;
        // Unpinning touches every page, so other calls do not wait for it.
        // CUDA unpins a buffer also from a context of another device.
        lock.unlock();
        const bool unpinned = unpin(pages);
        lock.lock();
        const auto entry =
                std::find_if(free_.begin(), free_.end(), [&](const Buffer& b) {
                    return b.unpinning && b.buffer_h == pages;
                });
        if (unpinned) {
            free_.erase(entry);
            // No entry holds the pages any more, so they go back without the
            // lock.
            lock.unlock();
            freePages(pages);
            lock.lock();
            continue;
        }
        // CUDA can still pin the pages, so the cache keeps the buffer, and a
        // later call tries again.
        entry->unpinning = false;
        freeBytes_ += entry->capacity;
        std::rotate(entry, entry + 1, free_.end());
    }
}

} // namespace openzl::gpu
