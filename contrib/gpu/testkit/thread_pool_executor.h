// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#include "contrib/gpu/src/common/gpu_executor.h"

namespace openzl::gpu::testkit {

/**
 * A fixed set of threads behind a @c ZL_GPU_Executor, for tests and
 * benchmarks. The thread that calls @c parallelFor runs tasks too. It takes
 * one @c parallelFor at a time.
 */
class ThreadPoolExecutor {
   public:
    /// Runs tasks on @p numThreads threads: the caller and the rest of them.
    explicit ThreadPoolExecutor(size_t numThreads);
    ~ThreadPoolExecutor();

    ThreadPoolExecutor(const ThreadPoolExecutor&)            = delete;
    ThreadPoolExecutor& operator=(const ThreadPoolExecutor&) = delete;

    /// The executor to pass to @c ZL_GPU_DCtx_refExecutor, valid while this
    /// object lives.
    const ZL_GPU_Executor* executor() const
    {
        return &executor_;
    }

   private:
    static void parallelFor(
            void* opaque,
            ZL_GPU_Task task,
            void* taskState,
            size_t numTasks);
    void run(ZL_GPU_Task task, void* taskState, size_t numTasks);
    void runTasks();
    void work();
    void stopWorkers();

    std::mutex mutex_;
    std::condition_variable wake_;
    std::condition_variable done_;
    ZL_GPU_Task task_ = nullptr;
    void* taskState_  = nullptr;
    size_t numTasks_  = 0;
    std::atomic<size_t> nextTask_{ 0 };
    size_t busyWorkers_  = 0;
    uint64_t generation_ = 0;
    bool stop_           = false;
    std::vector<std::thread> workers_;
    ZL_GPU_Executor executor_;
};

} // namespace openzl::gpu::testkit
