// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <memory>
#include <mutex>
#include <vector>

namespace openzl::gpu {

/**
 * Pinned host buffers that outlive one decode. Pinning a buffer locks every
 * page of it, so decodes reuse the buffers.
 *
 * The cache owns the memory and pins it with @c cudaHostRegister in the
 * current CUDA context. It also maps the memory, so a kernel can write to it
 * through the address from @c cudaHostGetDevicePointer. The cache gives a
 * buffer only to a request in the context that pinned it, which it knows by
 * the ID that CUDA gives each context for the life of the process. A reset of
 * the device or the destruction of the context unpins the buffers of the
 * context and ends its work, and the context that the runtime makes current
 * after a reset has a new ID. The released buffers of a context that ended
 * count toward the limit until the cache evicts them. Callers must not reset
 * a device or destroy a context while a call on it uses a buffer (see
 * @c ZL_GPU_Device_createCuda).
 *
 * Only the cache registers the pages of its buffers: code outside the cache
 * must not register or unregister them.
 *
 * The limit of the cache applies to each request and to the released buffers
 * that it keeps. It does not bound the buffers that callers hold at the same
 * time, or the buffers that wait for unfinished work (see @c holdUntil).
 *
 * The cache reserves a slot for each buffer that it hands out, so a buffer
 * returns to the cache without an allocation.
 *
 * Thread-safe. The cache must outlive every buffer that it hands out.
 */
class PinnedStagingCache {
   public:
    /// Buffers start and end on this boundary, a multiple of the 4 KiB and
    /// 64 KiB pages of the hosts that CUDA supports, so two buffers never
    /// share a page.
    static constexpr size_t kAlignment = size_t{ 64 } << 10;

    /// @p maxFreeBytes bounds the bytes of released buffers that the cache
    /// keeps. A larger request is not pinned.
    explicit PinnedStagingCache(size_t maxFreeBytes);
    ~PinnedStagingCache();

    PinnedStagingCache(const PinnedStagingCache&)            = delete;
    PinnedStagingCache& operator=(const PinnedStagingCache&) = delete;
    PinnedStagingCache(PinnedStagingCache&&)                 = delete;
    PinnedStagingCache& operator=(PinnedStagingCache&&)      = delete;

    /**
     * Returns pinned host memory of at least @p size bytes for the current
     * CUDA context. A thread with no current context, or whose context a
     * reset destroyed, gets the context that the runtime makes current for
     * the current device. Among released buffers of that context that fit,
     * it takes the smallest, and of those the one released last. Releasing
     * the last owner returns the buffer to the cache.
     *
     * @returns The memory, or nullptr if CUDA reports another error for the
     * context, such as an error of earlier work, the cache cannot keep a
     * buffer of this size or reserve its slot, CUDA cannot pin one or cannot
     * report whether the cached buffer that fits is pinned, or the owner of
     * the memory cannot be allocated. In the last case the buffer returns to
     * the cache.
     */
    std::shared_ptr<std::byte[]> take(size_t size);

    /**
     * Gives @p buffer, which @c take returned, back to the cache once its last
     * owner releases it, but reuses or frees it only after the work before
     * @p done completes. It is for work whose end the caller cannot wait for.
     * It allocates nothing, and the cache owns @p done.
     *
     * @p done must belong to the context of the call that took @p buffer.
     * @c take checks the pinning of each waiting buffer first:
     * - If CUDA reports the buffer unregistered, a reset or the destruction of
     *   its context ended the work and destroyed @p done. The cache then frees
     *   the buffer and never passes @p done to CUDA.
     * - If CUDA reports the buffer pinned, the cache checks @p done only while
     *   the context of the buffer is current, because a reset of another
     *   device or the destruction of another context can destroy an event at
     *   any time. It releases the buffer once @p done completes.
     * - If CUDA cannot report the pinning, the buffer keeps waiting.
     *
     * If @p done is null, the cache keeps the buffer until its context ends.
     */
    void holdUntil(
            std::shared_ptr<std::byte[]> buffer,
            cudaEvent_t done) noexcept;

   private:
    struct Buffer {
        std::byte* buffer_h;
        size_t capacity;
        /// The ID of the context that pinned the buffer.
        unsigned long long context;
        /// Not null while the buffer waits for its work (see @c holdUntil).
        cudaEvent_t done;
        /// Whether the buffer waits for work that no event marks.
        bool kept;
        /// Whether an eviction unpins the buffer, without the lock.
        bool unpinning;
        /// The eviction call that can still try to unpin the buffer, or 0.
        unsigned long long evictionPass;
    };

    /// Returns a buffer to the cache when its last owner releases it.
    struct Returner {
        PinnedStagingCache* cache;
        Buffer buffer;
        void operator()(std::byte*) const noexcept
        {
            cache->give(buffer);
        }
    };

    /// Pins a new buffer in the slot that @c take reserved. If it hands out
    /// no buffer, the slot goes back.
    std::shared_ptr<std::byte[]> pinNew(
            size_t size,
            unsigned long long context);
    /// @returns The owner of @p buffer, or nullptr if the owner cannot be
    /// allocated. The buffer and its slot then go back to the cache.
    std::shared_ptr<std::byte[]> handOut(const Buffer& buffer) noexcept;
    /// Gives back the slot of a buffer that @c take did not hand out.
    void releaseSlot() noexcept;
    void give(const Buffer& buffer) noexcept;
    /// Makes each waiting buffer of @p context, the current context, whose
    /// work completed a released buffer, and frees each waiting buffer whose
    /// context ended.
    void finishWaitingLocked(unsigned long long context) noexcept;
    /// Frees the oldest released buffers while they exceed the limit. Each
    /// call tries each buffer that is released when the call starts at most
    /// once. A buffer that CUDA cannot unpin stays in the cache, and a later
    /// call tries it again.
    void evictLocked(std::unique_lock<std::mutex>& lock) noexcept;

    const size_t maxFreeBytes_;
    std::mutex mutex_;
    /// The released buffers and the waiting buffers, oldest first. Its
    /// capacity always holds one more entry for each buffer handed out.
    std::vector<Buffer> free_;
    /// Bytes of the released buffers, without the waiting ones.
    size_t freeBytes_ = 0;
    /// The number of eviction calls that found released bytes over the limit.
    unsigned long long evictionPasses_ = 0;
    /// Buffers handed out and not given back.
    size_t handedOut_ = 0;
};

} // namespace openzl::gpu
