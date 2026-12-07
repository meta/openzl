// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <algorithm>
#include <cstddef>
#include <exception>
#include <vector>

#include "contrib/gpu/src/common/gpu_executor.h"

namespace openzl::gpu {

/**
 * Runs independent tasks on the caller's executor, or one after another on
 * the calling thread when the caller gave none.
 */
class Executor {
   public:
    /// Runs every task on the calling thread.
    Executor() = default;

    /**
     * Runs tasks on a copy of @p executor, or on the calling thread if it is
     * null. The state behind its @c opaque must outlive this object.
     */
    explicit Executor(const ZL_GPU_Executor* executor)
            : executor_(executor == nullptr ? ZL_GPU_Executor{} : *executor)
    {
    }

    /// Whether tasks can run on other threads.
    bool isParallel() const
    {
        return executor_.parallelFor != nullptr;
    }

    /**
     * Calls @p task(i) once for each i below @p numTasks, and returns after
     * every call has returned.
     *
     * @throws The exception of the task with the lowest index that throws.
     * Without an executor, that task is the last one that runs.
     */
    template <typename Task>
    void parallelFor(size_t numTasks, Task& task) const
    {
        if (!isParallel() || numTasks < 2) {
            for (size_t i = 0; i < numTasks; ++i) {
                task(i);
            }
            return;
        }
        // An exception must not leave a task, because the caller's executor
        // runs the tasks.
        std::vector<std::exception_ptr> exceptions(numTasks);
        auto catchingTask = [&](size_t i) {
            try {
                task(i);
            } catch (...) {
                exceptions[i] = std::current_exception();
            }
        };
        executor_.parallelFor(
                executor_.opaque,
                &call<decltype(catchingTask)>,
                &catchingTask,
                numTasks);
        for (const std::exception_ptr& exception : exceptions) {
            if (exception != nullptr) {
                std::rethrow_exception(exception);
            }
        }
    }

    /**
     * Calls @p task(begin, end) for consecutive ranges that cover the items
     * below @p numItems, each with at most @p itemsPerBlock items, as
     * @c parallelFor calls its tasks. Without an executor, or if
     * @p itemsPerBlock is 0, it makes one call for all the items.
     */
    template <typename Task>
    void parallelForBlocks(size_t numItems, size_t itemsPerBlock, Task& task)
            const
    {
        if (!isParallel() || itemsPerBlock == 0 || numItems <= itemsPerBlock) {
            if (numItems != 0) {
                task(size_t{ 0 }, numItems);
            }
            return;
        }
        auto block = [&](size_t b) {
            const size_t begin = b * itemsPerBlock;
            task(begin, begin + std::min(itemsPerBlock, numItems - begin));
        };
        parallelFor(1 + (numItems - 1) / itemsPerBlock, block);
    }

   private:
    template <typename Task>
    static void call(void* task, size_t index) noexcept
    {
        (*static_cast<Task*>(task))(index);
    }

    ZL_GPU_Executor executor_{};
};

} // namespace openzl::gpu
