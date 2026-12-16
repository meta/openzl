// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "contrib/gpu/src/common/failure_word.cuh"
#include "contrib/gpu/src/decompress/tests/decompress_on_gpu.h"

namespace openzl::gpu::testkit {

/**
 * Checks how a codec reports corrupt frames. The frames of @p frames decode to
 * @p data. Each frame in @p corrupt then gets one byte set to 0 (see
 * corruptFrame), so a kernel of the codec finds bad data with @p code.
 * Checks, with gtest:
 * - The unchanged batch decodes and leaves the failure word at 0.
 * - The changed batch plans every frame. The entry of each corrupt frame holds
 *   @p code, the other entries hold 0, the word holds the failure of one
 *   corrupt frame, and the other frames decode byte-exact.
 */
inline void expectEachCorruptFrameReported(
        std::vector<std::string> frames,
        const std::vector<std::string>& data,
        const std::vector<size_t>& corrupt,
        ZL_ErrorCode code = ZL_ErrorCode_corruption)
{
    std::vector<size_t> capacities;
    capacities.reserve(data.size());
    for (const std::string& values : data) {
        capacities.push_back(values.size());
    }
    const BatchReport valid = decompressHostFrames(frames, capacities);
    ASSERT_FALSE(ZL_isError(valid.result))
            << ZL_ErrorCode_toString(ZL_errorCode(valid.result));
    ASSERT_EQ(valid.failure, 0u);
    ASSERT_TRUE(valid.buffers == data);
    std::vector<uint32_t> expectedStatuses(frames.size(), 0);
    std::set<uint64_t> corruptWords;
    for (const size_t f : corrupt) {
        frames[f] = corruptFrame(frames[f]);
        ASSERT_TRUE(coreRejects(frames[f])) << "frame " << f;
        expectedStatuses[f] = code;
        corruptWords.insert(failureWordValue(code, static_cast<uint32_t>(f)));
    }

    const BatchReport report = decompressHostFrames(frames, capacities);

    ASSERT_FALSE(ZL_isError(report.result))
            << ZL_ErrorCode_toString(ZL_errorCode(report.result));
    EXPECT_EQ(ZL_validResult(report.result), frames.size());
    EXPECT_EQ(report.cpuFallback, std::vector<uint32_t>(frames.size(), 0u));
    EXPECT_EQ(report.frameStatuses, expectedStatuses);
    EXPECT_EQ(corruptWords.count(report.failure), 1u) << report.failure;
    for (size_t f = 0; f < frames.size(); ++f) {
        if (expectedStatuses[f] == 0) {
            EXPECT_TRUE(report.buffers[f] == data[f]) << "frame " << f;
        }
    }
}

} // namespace openzl::gpu::testkit
