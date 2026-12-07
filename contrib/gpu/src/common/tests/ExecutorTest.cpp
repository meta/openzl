// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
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
    testkit::ThreadPoolExecutor pool{ 4 };
    const Executor executor{ pool.executor() };
    constexpr size_t kNumTasks = 1000;
    const auto counts = std::make_unique<std::atomic<int>[]>(kNumTasks);
    auto task         = [&](size_t i) { ++counts[i]; };

    executor.parallelFor(kNumTasks, task);

    EXPECT_TRUE(executor.isParallel());
    EXPECT_EQ(
            std::vector<int>(counts.get(), counts.get() + kNumTasks),
            std::vector<int>(kNumTasks, 1));
}

TEST(ExecutorTest, ThrowsTheExceptionOfTheLowestTaskThatThrows)
{
    testkit::ThreadPoolExecutor pool{ 4 };
    const Executor executor{ pool.executor() };
    constexpr size_t kNumTasks = 100;
    const auto counts = std::make_unique<std::atomic<int>[]>(kNumTasks);
    auto task         = [&](size_t i) {
        ++counts[i];
        if (i == 30 || i == 70) {
            throw std::runtime_error(std::to_string(i));
        }
    };

    try {
        executor.parallelFor(kNumTasks, task);
        FAIL() << "parallelFor did not throw";
    } catch (const std::runtime_error& e) {
        EXPECT_STREQ(e.what(), "30");
    }
    EXPECT_EQ(
            std::vector<int>(counts.get(), counts.get() + kNumTasks),
            std::vector<int>(kNumTasks, 1));
}

TEST(ExecutorTest, CoversEveryItemOnceWithBlocks)
{
    testkit::ThreadPoolExecutor pool{ 4 };
    constexpr size_t kNumItems = 1001;
    for (const Executor& executor :
         { Executor{}, Executor{ pool.executor() } }) {
        const auto counts = std::make_unique<std::atomic<int>[]>(kNumItems);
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

        executor.parallelForBlocks(kNumItems, 100, task);

        EXPECT_EQ(
                std::vector<int>(counts.get(), counts.get() + kNumItems),
                std::vector<int>(kNumItems, 1));
        EXPECT_EQ(largestBlock.load(), executor.isParallel() ? 100 : kNumItems);
    }
}

TEST(ExecutorTest, MakesOneCallForAllItemsWhenItemsPerBlockIsZero)
{
    testkit::ThreadPoolExecutor pool{ 4 };
    const Executor executor{ pool.executor() };
    std::vector<std::pair<size_t, size_t>> calls;
    auto task = [&](size_t begin, size_t end) {
        calls.emplace_back(begin, end);
    };

    executor.parallelForBlocks(5, 0, task);

    EXPECT_EQ(calls, (std::vector<std::pair<size_t, size_t>>{ { 0, 5 } }));
}

TEST(ExecutorTest, CoversItemCountsNearTheLimitOfSizeT)
{
    // Near SIZE_MAX, the block count or the end of a block can wrap around.
    testkit::ThreadPoolExecutor pool{ 4 };
    const Executor executor{ pool.executor() };
    constexpr size_t kNumItems      = std::numeric_limits<size_t>::max();
    constexpr size_t kItemsPerBlock = kNumItems / 2 + 1;
    std::mutex callsMutex;
    std::vector<std::pair<size_t, size_t>> calls;
    auto task = [&](size_t begin, size_t end) {
        const std::lock_guard<std::mutex> lock{ callsMutex };
        calls.emplace_back(begin, end);
    };

    executor.parallelForBlocks(kNumItems, kItemsPerBlock, task);

    std::sort(calls.begin(), calls.end());
    const std::vector<std::pair<size_t, size_t>> expected{
        { 0, kItemsPerBlock }, { kItemsPerBlock, kNumItems }
    };
    EXPECT_EQ(calls, expected);
}

} // namespace
} // namespace openzl::gpu
