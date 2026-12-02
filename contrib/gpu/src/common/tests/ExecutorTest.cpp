// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "contrib/gpu/src/common/executor.hpp"
#include "contrib/gpu/testkit/thread_pool_executor.h"

namespace openzl::gpu {
namespace {

TEST(ExecutorTest, RunsTasksInOrderOnTheCallingThreadWithoutAnExecutor)
{
    for (const Executor& executor : { Executor{}, Executor{ nullptr } }) {
        std::vector<size_t> order;
        std::vector<std::thread::id> threads;
        auto task = [&](size_t i) {
            order.push_back(i);
            threads.push_back(std::this_thread::get_id());
        };

        executor.parallelFor(3, task);

        EXPECT_FALSE(executor.isParallel());
        EXPECT_EQ(order, (std::vector<size_t>{ 0, 1, 2 }));
        EXPECT_EQ(
                threads,
                std::vector<std::thread::id>(3, std::this_thread::get_id()));
    }
}

TEST(ExecutorTest, RunsEachTaskOnceOnTheCallersExecutor)
{
    const testkit::ThreadPoolExecutor pool{ 4 };
    const Executor executor{ pool.executor() };
    std::vector<std::atomic<int>> counts(1000);
    auto task = [&](size_t i) { ++counts[i]; };

    executor.parallelFor(counts.size(), task);

    EXPECT_TRUE(executor.isParallel());
    EXPECT_EQ(
            std::vector<int>(counts.begin(), counts.end()),
            std::vector<int>(1000, 1));
}

TEST(ExecutorTest, ThrowsTheExceptionOfTheLowestTaskThatThrows)
{
    const testkit::ThreadPoolExecutor pool{ 4 };
    const Executor executor{ pool.executor() };
    std::vector<std::atomic<int>> counts(100);
    auto task = [&](size_t i) {
        ++counts[i];
        if (i == 30 || i == 70) {
            throw std::runtime_error(std::to_string(i));
        }
    };

    try {
        executor.parallelFor(counts.size(), task);
        FAIL() << "parallelFor did not throw";
    } catch (const std::runtime_error& e) {
        EXPECT_STREQ(e.what(), "30");
    }
    EXPECT_EQ(
            std::vector<int>(counts.begin(), counts.end()),
            std::vector<int>(100, 1));
}

TEST(ExecutorTest, CoversEveryItemOnceWithBlocks)
{
    const testkit::ThreadPoolExecutor pool{ 4 };
    for (const Executor& executor :
         { Executor{}, Executor{ pool.executor() } }) {
        std::vector<std::atomic<int>> counts(1001);
        std::atomic<size_t> largestBlock{ 0 };
        auto task = [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) {
                ++counts[i];
            }
            size_t largest = largestBlock.load();
            while (end - begin > largest
                   && !largestBlock.compare_exchange_weak(
                           largest, end - begin)) {
            }
        };

        executor.parallelForBlocks(counts.size(), 100, task);

        EXPECT_EQ(
                std::vector<int>(counts.begin(), counts.end()),
                std::vector<int>(1001, 1));
        EXPECT_EQ(largestBlock.load(), executor.isParallel() ? 100 : 1001);
    }
}

} // namespace
} // namespace openzl::gpu
