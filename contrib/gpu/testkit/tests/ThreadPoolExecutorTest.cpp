// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <memory>
#include <vector>

#include "contrib/gpu/testkit/thread_pool_executor.h"

namespace openzl::gpu::testkit {
namespace {

void countTask(void* counts, size_t index) noexcept
{
    ++static_cast<std::atomic<int>*>(counts)[index];
}

std::vector<int> runCounted(const ZL_GPU_Executor& executor, size_t numTasks)
{
    const auto counts = std::make_unique<std::atomic<int>[]>(numTasks);
    executor.parallelFor(executor.opaque, &countTask, counts.get(), numTasks);
    return { counts.get(), counts.get() + numTasks };
}

TEST(ThreadPoolExecutorTest, RunsEachTaskOnce)
{
    for (const size_t numThreads : { 1, 4 }) {
        ThreadPoolExecutor pool{ numThreads };
        EXPECT_EQ(
                runCounted(*pool.executor(), 10000), std::vector<int>(10000, 1))
                << numThreads << " threads";
    }
}

TEST(ThreadPoolExecutorTest, RunsEachTaskOnceInManyCallsInARow)
{
    // Each call hands new work to the same workers.
    ThreadPoolExecutor pool{ 4 };
    for (size_t numTasks = 0; numTasks < 200; ++numTasks) {
        ASSERT_EQ(
                runCounted(*pool.executor(), numTasks),
                std::vector<int>(numTasks, 1));
    }
}

} // namespace
} // namespace openzl::gpu::testkit
