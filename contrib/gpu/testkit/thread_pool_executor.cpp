// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/testkit/thread_pool_executor.h"

namespace openzl::gpu::testkit {

ThreadPoolExecutor::ThreadPoolExecutor(size_t numThreads)
        : executor_{ .opaque = this, .parallelFor = &parallelFor }
{
    try {
        for (size_t i = 1; i < numThreads; ++i) {
            workers_.emplace_back([this] { work(); });
        }
    } catch (...) {
        // The destructor does not run when the constructor throws, and a
        // joinable std::thread calls std::terminate when it is destroyed.
        stopWorkers();
        throw;
    }
}

ThreadPoolExecutor::~ThreadPoolExecutor()
{
    stopWorkers();
}

void ThreadPoolExecutor::stopWorkers()
{
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    wake_.notify_all();
    for (std::thread& worker : workers_) {
        worker.join();
    }
}

void ThreadPoolExecutor::parallelFor(
        void* opaque,
        ZL_GPU_Task task,
        void* taskState,
        size_t numTasks)
{
    static_cast<ThreadPoolExecutor*>(opaque)->run(task, taskState, numTasks);
}

void ThreadPoolExecutor::run(ZL_GPU_Task task, void* taskState, size_t numTasks)
{
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        task_        = task;
        taskState_   = taskState;
        numTasks_    = numTasks;
        nextTask_    = 0;
        busyWorkers_ = workers_.size();
        ++generation_;
    }
    wake_.notify_all();
    runTasks();
    std::unique_lock<std::mutex> lock(mutex_);
    done_.wait(lock, [this] { return busyWorkers_ == 0; });
}

void ThreadPoolExecutor::runTasks()
{
    for (size_t i = nextTask_.fetch_add(1); i < numTasks_;
         i        = nextTask_.fetch_add(1)) {
        task_(taskState_, i);
    }
}

void ThreadPoolExecutor::work()
{
    uint64_t seen = 0;
    while (true) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [&] { return stop_ || generation_ != seen; });
            if (stop_) {
                return;
            }
            seen = generation_;
        }
        runTasks();
        const std::lock_guard<std::mutex> lock(mutex_);
        if (--busyWorkers_ == 0) {
            done_.notify_one();
        }
    }
}

} // namespace openzl::gpu::testkit
