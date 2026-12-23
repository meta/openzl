// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <cstring>
#include <functional>
#include <memory>
#include <thread>

#include "contrib/gpu/src/device/cuda_pinned_staging_cache.hpp"

namespace openzl::gpu {
namespace {

constexpr size_t kMiB = size_t{ 1 } << 20;

bool isPinned(const std::byte* buffer)
{
    cudaPointerAttributes attributes{};
    return cudaPointerGetAttributes(&attributes, buffer) == cudaSuccess
            && attributes.type == cudaMemoryTypeHost;
}

/// Whether CUDA reports @p buffer unregistered. A failed query gives false.
bool isUnregistered(const std::byte* buffer)
{
    cudaPointerAttributes attributes{};
    return cudaPointerGetAttributes(&attributes, buffer) == cudaSuccess
            && attributes.type == cudaMemoryTypeUnregistered;
}

/**
 * A stream whose host function runs until @c finish or the destructor, as a
 * kernel that still runs would. The destructor also waits for the stream, so
 * an early exit of a test leaves no host function behind.
 */
class BusyStream {
   public:
    BusyStream()
    {
        if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking)
            != cudaSuccess) {
            stream_ = nullptr;
            return;
        }
        ok_ = cudaLaunchHostFunc(
                      stream_,
                      [](void* flag) {
                          while (!static_cast<std::atomic<bool>*>(flag)
                                          ->load()) {
                          }
                      },
                      &finish_)
                == cudaSuccess;
    }

    BusyStream(const BusyStream&)            = delete;
    BusyStream& operator=(const BusyStream&) = delete;

    ~BusyStream()
    {
        finish();
        if (stream_ != nullptr) {
            EXPECT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
            EXPECT_EQ(cudaStreamDestroy(stream_), cudaSuccess);
        }
    }

    bool ok() const
    {
        return ok_;
    }

    cudaStream_t get() const
    {
        return stream_;
    }

    void finish()
    {
        finish_ = true;
    }

   private:
    std::atomic<bool> finish_{ false };
    cudaStream_t stream_ = nullptr;
    bool ok_             = false;
};

/// An event that @p stream records after its work, or null.
cudaEvent_t eventAfter(cudaStream_t stream)
{
    cudaEvent_t done = nullptr;
    if (cudaEventCreateWithFlags(&done, cudaEventDisableTiming)
        != cudaSuccess) {
        return nullptr;
    }
    if (cudaEventRecord(done, stream) != cudaSuccess) {
        (void)cudaEventDestroy(done);
        return nullptr;
    }
    return done;
}

/// What a capture on another thread gave.
struct CaptureResult {
    cudaError_t began = cudaErrorUnknown;
    cudaError_t ended = cudaErrorUnknown;
    bool hasGraph     = false;
};

/**
 * Runs @p work on this thread while another thread captures a memset on its
 * own stream in global mode. Such a capture forbids calls such as
 * @c cudaHostRegister on every other thread, and a forbidden call
 * invalidates it. @p work must not stop with a fatal assertion.
 */
CaptureResult whileAnotherThreadCaptures(const std::function<void()>& work)
{
    std::atomic<bool> capturing{ false };
    std::atomic<bool> workDone{ false };
    CaptureResult result;
    std::thread capturer([&] {
        void* buffer_d      = nullptr;
        cudaStream_t stream = nullptr;
        if (cudaMalloc(&buffer_d, 256) == cudaSuccess
            && cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)
                    == cudaSuccess) {
            result.began =
                    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        }
        if (result.began == cudaSuccess) {
            (void)cudaMemsetAsync(buffer_d, 0, 256, stream);
        }
        capturing = true;
        while (!workDone.load()) {
        }
        if (result.began == cudaSuccess) {
            cudaGraph_t graph = nullptr;
            result.ended      = cudaStreamEndCapture(stream, &graph);
            result.hasGraph   = graph != nullptr;
            if (graph != nullptr) {
                (void)cudaGraphDestroy(graph);
            }
        }
        if (stream != nullptr) {
            (void)cudaStreamDestroy(stream);
        }
        (void)cudaFree(buffer_d);
    });
    while (!capturing.load()) {
    }
    work();
    workDone = true;
    capturer.join();
    return result;
}

TEST(PinnedStagingCacheTest, TakesTheBufferReleasedLastAmongEqualFits)
{
    PinnedStagingCache cache{ 64 * kMiB };
    std::shared_ptr<std::byte[]> first  = cache.take(2 * kMiB);
    std::shared_ptr<std::byte[]> second = cache.take(2 * kMiB);
    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);
    const std::byte* const releasedLast = second.get();
    first.reset();
    second.reset();

    const std::shared_ptr<std::byte[]> again = cache.take(2 * kMiB);

    EXPECT_EQ(again.get(), releasedLast);
}

TEST(PinnedStagingCacheTest, KeepsTheReleasedBufferWhenOlderBuffersFillIt)
{
    // Two 3 MiB buffers and a 4 MiB buffer exceed the 8 MiB limit. A new
    // allocation can reuse a freed address, so the address alone proves
    // nothing.
    PinnedStagingCache cache{ 8 * kMiB };
    std::shared_ptr<std::byte[]> oldest = cache.take(3 * kMiB);
    std::shared_ptr<std::byte[]> older  = cache.take(3 * kMiB);
    ASSERT_NE(oldest, nullptr);
    ASSERT_NE(older, nullptr);
    const std::byte* const oldestPtr = oldest.get();
    oldest.reset();
    older.reset();
    std::shared_ptr<std::byte[]> large = cache.take(4 * kMiB);
    ASSERT_NE(large, nullptr);
    const std::byte* const largePtr = large.get();

    large.reset();

    EXPECT_TRUE(isPinned(largePtr));
    EXPECT_FALSE(isPinned(oldestPtr));
}

TEST(PinnedStagingCacheTest, PinsNoBufferLargerThanItCanKeep)
{
    PinnedStagingCache cache{ 8 * kMiB };

    const std::shared_ptr<std::byte[]> buffer = cache.take(9 * kMiB);

    EXPECT_EQ(buffer, nullptr);
}

TEST(PinnedStagingCacheTest, PinsANewBufferAfterADeviceReset)
{
    // A device reset unpins host memory, and the context that the runtime
    // makes current afterwards is a new context. The cached buffer of the old
    // context stays allocated in the cache until eviction, so the new buffer
    // lies elsewhere. This fails if the cache hands out the unpinned buffer.
    PinnedStagingCache cache{ 64 * kMiB };
    std::shared_ptr<std::byte[]> buffer = cache.take(2 * kMiB);
    ASSERT_NE(buffer, nullptr);
    const std::byte* const ptr = buffer.get();
    buffer.reset();
    ASSERT_EQ(cudaDeviceReset(), cudaSuccess);

    const std::shared_ptr<std::byte[]> again = cache.take(2 * kMiB);

    ASSERT_NE(again, nullptr);
    EXPECT_NE(again.get(), ptr);
    EXPECT_TRUE(isPinned(again.get()));
    std::memset(again.get(), 0x5a, 2 * kMiB);
}

TEST(PinnedStagingCacheTest, KeepsAHeldBufferUntilItsWorkEnds)
{
    // A gather whose wait fails can still write to its buffer. The cache
    // keeps such a buffer until the event after that work completes, then
    // reuses it. Another owner can still hold the buffer when the gather
    // hands it over. This fails if take() hands out the buffer while the work
    // runs or while another owner holds it, or if the buffer never goes back
    // to the cache.
    PinnedStagingCache cache{ 64 * kMiB };
    std::shared_ptr<std::byte[]> buffer = cache.take(2 * kMiB);
    ASSERT_NE(buffer, nullptr);
    const std::byte* const ptr = buffer.get();
    BusyStream stream;
    ASSERT_TRUE(stream.ok());
    cudaEvent_t const done = eventAfter(stream.get());
    ASSERT_NE(done, nullptr);
    std::shared_ptr<std::byte[]> otherOwner = buffer;
    cache.holdUntil(std::move(buffer), done);

    const std::shared_ptr<std::byte[]> whileOwned = cache.take(2 * kMiB);
    otherOwner.reset();
    const std::shared_ptr<std::byte[]> whileRunning = cache.take(2 * kMiB);
    stream.finish();
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
    const std::shared_ptr<std::byte[]> afterwards = cache.take(2 * kMiB);

    ASSERT_NE(whileOwned, nullptr);
    ASSERT_NE(whileRunning, nullptr);
    EXPECT_NE(whileOwned.get(), ptr);
    EXPECT_NE(whileRunning.get(), ptr);
    EXPECT_EQ(afterwards.get(), ptr);
}

TEST(PinnedStagingCacheTest, NeverReusesAHeldBufferWithoutAnEvent)
{
    // If CUDA cannot record the event after a gather, nothing marks the end
    // of the work, so the cache keeps the buffer for good. This fails if
    // take() hands out such a buffer again.
    PinnedStagingCache cache{ 64 * kMiB };
    std::shared_ptr<std::byte[]> buffer = cache.take(2 * kMiB);
    ASSERT_NE(buffer, nullptr);
    const std::byte* const ptr = buffer.get();

    cache.holdUntil(std::move(buffer), nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const std::shared_ptr<std::byte[]> again = cache.take(2 * kMiB);

    ASSERT_NE(again, nullptr);
    EXPECT_NE(again.get(), ptr);
}

TEST(PinnedStagingCacheTest, FreesAHeldBufferAfterAResetOfItsDevice)
{
    // A reset destroys the event after the work and all work of the device,
    // and it unpins the buffer. The cache then frees the buffer without
    // passing the destroyed event to CUDA, and pins a new buffer for the new
    // context. This fails if the cache hands out the unpinned buffer, or uses
    // the destroyed event, which can crash the driver.
    PinnedStagingCache cache{ 64 * kMiB };
    std::shared_ptr<std::byte[]> buffer = cache.take(2 * kMiB);
    ASSERT_NE(buffer, nullptr);
    cudaEvent_t const done = eventAfter(nullptr);
    ASSERT_NE(done, nullptr);
    cache.holdUntil(std::move(buffer), done);
    ASSERT_EQ(cudaDeviceReset(), cudaSuccess);

    const std::shared_ptr<std::byte[]> again = cache.take(2 * kMiB);

    ASSERT_NE(again, nullptr);
    EXPECT_TRUE(isPinned(again.get()));
}

TEST(PinnedStagingCacheTest, GivesABufferOnlyToTheDeviceThatPinnedIt)
{
    // A reset of one device unpins the buffers that it pinned, also while
    // another device uses them. This fails if a request on another device
    // gets a buffer that the first device pinned.
    int devices = 0;
    ASSERT_EQ(cudaGetDeviceCount(&devices), cudaSuccess);
    if (devices < 2) {
        GTEST_SKIP() << "The test needs two CUDA devices";
    }
    PinnedStagingCache cache{ 64 * kMiB };
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    std::shared_ptr<std::byte[]> buffer = cache.take(2 * kMiB);
    ASSERT_NE(buffer, nullptr);
    const std::byte* const ptr = buffer.get();
    buffer.reset();

    ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
    const std::shared_ptr<std::byte[]> other = cache.take(2 * kMiB);
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    const std::shared_ptr<std::byte[]> same = cache.take(2 * kMiB);

    ASSERT_NE(other, nullptr);
    EXPECT_NE(other.get(), ptr);
    EXPECT_EQ(same.get(), ptr);
}

TEST(PinnedStagingCacheTest, GivesAFreshThreadTheBuffersOfTheRuntimeContext)
{
    // A thread with no current context gets the context that the runtime
    // makes current, the same context as the main thread's. This fails if
    // the first request of a fresh thread gets no buffer, or a buffer that
    // the main thread cannot reuse.
    PinnedStagingCache cache{ 64 * kMiB };
    ASSERT_EQ(cudaFree(nullptr), cudaSuccess);
    const std::byte* fromThread = nullptr;
    bool pinned                 = false;

    std::thread([&] {
        const std::shared_ptr<std::byte[]> buffer = cache.take(2 * kMiB);
        fromThread                                = buffer.get();
        pinned = buffer != nullptr && isPinned(buffer.get());
    }).join();
    const std::shared_ptr<std::byte[]> again = cache.take(2 * kMiB);

    ASSERT_NE(fromThread, nullptr);
    EXPECT_TRUE(pinned);
    EXPECT_EQ(again.get(), fromThread);
}

/// The driver functions that the context test needs, from the runtime's
/// driver entry points, so the test links no driver library.
struct DriverContexts {
    PFN_cuDeviceGet_v2000 deviceGet      = nullptr;
    PFN_cuCtxCreate_v3020 create         = nullptr;
    PFN_cuCtxDestroy_v4000 destroy       = nullptr;
    PFN_cuCtxSetCurrent_v4000 setCurrent = nullptr;

    bool load()
    {
        return entry("cuDeviceGet", 2000, deviceGet)
                && entry("cuCtxCreate", 3020, create)
                && entry("cuCtxDestroy", 4000, destroy)
                && entry("cuCtxSetCurrent", 4000, setCurrent);
    }

   private:
    template <typename Function>
    static bool entry(const char* name, unsigned version, Function& function)
    {
        cudaDriverEntryPointQueryResult found =
                cudaDriverEntryPointSymbolNotFound;
        void* pointer = nullptr;
        if (cudaGetDriverEntryPointByVersion(
                    name, &pointer, version, cudaEnableDefault, &found)
                    != cudaSuccess
            || found != cudaDriverEntryPointSuccess) {
            return false;
        }
        function = reinterpret_cast<Function>(pointer);
        return function != nullptr;
    }
};

TEST(PinnedStagingCacheTest, GivesEachContextOfADeviceOnlyItsOwnBuffers)
{
    // Two contexts of one device, one after the other, as two libraries can
    // create them. Context B gets a buffer of its own, and the buffer waits
    // for B's event when B ends. The destruction of B unpins that buffer and
    // destroys the event, so the cache frees the buffer without passing the
    // event to CUDA, and context A still reuses its own buffer. This fails if
    // B gets A's buffer, if A loses its buffer, or if the cache uses B's
    // destroyed event.
    DriverContexts driver;
    ASSERT_TRUE(driver.load());
    CUdevice device = 0;
    ASSERT_EQ(driver.deviceGet(&device, 0), CUDA_SUCCESS);
    CUcontext a = nullptr;
    CUcontext b = nullptr;
    ASSERT_EQ(driver.create(&a, 0, device), CUDA_SUCCESS);
    PinnedStagingCache cache{ 64 * kMiB };
    std::shared_ptr<std::byte[]> inA = cache.take(2 * kMiB);
    ASSERT_NE(inA, nullptr);
    const std::byte* const ptrA = inA.get();
    inA.reset();
    ASSERT_EQ(driver.create(&b, 0, device), CUDA_SUCCESS);
    std::shared_ptr<std::byte[]> inB = cache.take(2 * kMiB);
    ASSERT_NE(inB, nullptr);
    const std::byte* const ptrB = inB.get();
    cudaEvent_t const done      = eventAfter(nullptr);
    ASSERT_NE(done, nullptr);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    cache.holdUntil(std::move(inB), done);
    ASSERT_EQ(driver.destroy(b), CUDA_SUCCESS);
    ASSERT_EQ(driver.setCurrent(a), CUDA_SUCCESS);

    std::shared_ptr<std::byte[]> again = cache.take(2 * kMiB);

    EXPECT_NE(ptrB, ptrA);
    EXPECT_EQ(again.get(), ptrA);
    EXPECT_TRUE(isPinned(again.get()));
    again.reset();
    EXPECT_EQ(driver.destroy(a), CUDA_SUCCESS);
}

TEST(PinnedStagingCacheTest, PinsABufferWhileAnotherThreadCapturesInGlobalMode)
{
    // The request comes from a fresh thread, so the cache also makes the
    // runtime's context current. Another thread's capture in global mode
    // forbids that call and the pin, and either call would invalidate the
    // capture. This fails if the request gets no pinned buffer, or if the
    // capture fails.
    PinnedStagingCache cache{ 64 * kMiB };
    std::shared_ptr<std::byte[]> buffer;
    bool pinned = false;

    const CaptureResult capture = whileAnotherThreadCaptures([&] {
        std::thread fresh([&] {
            buffer = cache.take(2 * kMiB);
            pinned = buffer != nullptr && isPinned(buffer.get());
        });
        fresh.join();
    });

    ASSERT_EQ(capture.began, cudaSuccess);
    EXPECT_EQ(capture.ended, cudaSuccess);
    EXPECT_TRUE(capture.hasGraph);
    EXPECT_NE(buffer, nullptr);
    EXPECT_TRUE(pinned);
}

TEST(PinnedStagingCacheTest,
     EvictsABufferWhileAnotherThreadCapturesInGlobalMode)
{
    // Two 3 MiB buffers exceed the 4 MiB limit, so the release of the newer
    // one evicts the older one while another thread captures in global mode.
    // This fails if the unpin invalidates the capture, or if the evicted
    // buffer stays pinned.
    PinnedStagingCache cache{ 4 * kMiB };
    std::shared_ptr<std::byte[]> older = cache.take(3 * kMiB);
    std::shared_ptr<std::byte[]> newer = cache.take(3 * kMiB);
    ASSERT_NE(older, nullptr);
    ASSERT_NE(newer, nullptr);
    const std::byte* const olderPtr = older.get();
    const std::byte* const newerPtr = newer.get();
    older.reset();

    const CaptureResult capture =
            whileAnotherThreadCaptures([&] { newer.reset(); });

    ASSERT_EQ(capture.began, cudaSuccess);
    EXPECT_EQ(capture.ended, cudaSuccess);
    EXPECT_TRUE(capture.hasGraph);
    EXPECT_TRUE(isUnregistered(olderPtr));
    EXPECT_TRUE(isPinned(newerPtr));
}

TEST(PinnedStagingCacheTest, PinsWholePagesWithinALimitOfPartPages)
{
    // A limit below the floor and not a whole number of pages still keeps
    // its whole pages, and a limit below one page keeps nothing. A released
    // buffer within the limit stays pinned in the cache. This fails if the
    // cache rounds a buffer above its limit, and so rejects every request or
    // evicts the buffer at once, or returns a buffer that it cannot keep.
    PinnedStagingCache partPages{ 100000 };
    PinnedStagingCache none{ 0 };

    std::shared_ptr<std::byte[]> buffer = partPages.take(1);

    ASSERT_NE(buffer, nullptr);
    const std::byte* const ptr = buffer.get();
    EXPECT_TRUE(isPinned(ptr));
    buffer.reset();
    EXPECT_TRUE(isPinned(ptr));
    EXPECT_EQ(none.take(0), nullptr);
}

} // namespace
} // namespace openzl::gpu
