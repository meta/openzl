// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <vector>

#include "contrib/gpu/testkit/thread_pool_executor.h"

namespace openzl::gpu::testkit {
namespace {

void countTask(void* counts, size_t index)
{
    ++(*static_cast<std::vector<std::atomic<int>>*>(counts))[index];
}

std::vector<int> runCounted(const ZL_GPU_Executor& executor, size_t numTasks)
{
    std::vector<std::atomic<int>> counts(numTasks);
    executor.parallelFor(executor.opaque, &countTask, &counts, numTasks);
    return { counts.begin(), counts.end() };
}

TEST(ThreadPoolExecutorTest, RunsEachTaskOnce)
{
    for (const size_t numThreads : { 1, 4 }) {
        const ThreadPoolExecutor pool{ numThreads };
        EXPECT_EQ(
                runCounted(*pool.executor(), 10000), std::vector<int>(10000, 1))
                << numThreads << " threads";
    }
}

TEST(ThreadPoolExecutorTest, RunsEachTaskOnceInManyCallsInARow)
{
    // Each call hands new work to the same workers. This fails if a worker
    // runs a task of an earlier call or misses a call.
    const ThreadPoolExecutor pool{ 4 };
    for (size_t numTasks = 0; numTasks < 200; ++numTasks) {
        ASSERT_EQ(
                runCounted(*pool.executor(), numTasks),
                std::vector<int>(numTasks, 1));
    }
}

} // namespace
} // namespace openzl::gpu::testkit
