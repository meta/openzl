// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <cstddef>

#include "contrib/gpu/src/common/slice_plan.cuh"

namespace openzl::gpu {
namespace {

TEST(SlicePlanTest, SmallBatchesGetSmallerSlices)
{
    // A 1 MiB frame of 4-byte elements takes the smallest slices.
    EXPECT_EQ(sliceEltsForBatch(256 * 1024, 2048, 16384, 4), 2048u);
    // A batch of kTargetSlices full slices keeps the full size.
    EXPECT_EQ(sliceEltsForBatch(kTargetSlices * 16384, 2048, 16384, 4), 16384u);
    // In between, about kTargetSlices slices, rounded up to the vector.
    EXPECT_EQ(
            sliceEltsForBatch(kTargetSlices * 3000 + 1, 2048, 16384, 8), 3008u);
}

TEST(SlicePlanTest, SliceSizeStaysWithinTheMaximum)
{
    // A maximum below the minimum wins.
    EXPECT_EQ(sliceEltsForBatch(size_t{ 1 } << 30, 2048, 500, 4), 500u);
    EXPECT_EQ(sliceEltsForBatch(0, 2048, 16384, 4), 2048u);
}

} // namespace
} // namespace openzl::gpu
