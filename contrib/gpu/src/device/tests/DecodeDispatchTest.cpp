// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/device/decode_dispatch.hpp"
#include "openzl/common/errors_internal.h"

namespace openzl::gpu {
namespace {

// A run's frameFormatVersion is its ID in these tests, and a one-byte codec
// header marks a run that only the "fallback" kernel accepts. The descriptor of
// a run is its ID, as a uint32_t.
constexpr ZL_IDType kSupportedTransform = 1;
constexpr ZL_IDType kUnknownTransform   = 3;

struct Launched {
    std::string kernel;
    std::vector<uint32_t> runIds;
    void* scratch_d     = nullptr;
    size_t scratchBytes = 0;
    void* stream        = nullptr;

    bool operator==(const Launched& other) const
    {
        return kernel == other.kernel && runIds == other.runIds
                && scratch_d == other.scratch_d
                && scratchBytes == other.scratchBytes && stream == other.stream;
    }
};

std::vector<Launched>& launched()
{
    static std::vector<Launched> calls;
    return calls;
}

/// A failure word in host memory, for kernels that never set it.
uint64_t* failureWord()
{
    static uint64_t word = 0;
    return &word;
}

/// Failure outputs for the tests that read neither buffer. The test device
/// uses host memory as device memory.
FailureOutputs failureOutputs()
{
    static uint32_t frameStatuses[64]          = {};
    alignas(8) static uint64_t reports[64 + 2] = {};
    return { .word_d          = failureWord(),
             .frameStatuses_d = frameStatuses,
             .reports_d       = reports };
}

ZL_Report record(
        const char* kernel,
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        size_t scratchBytes,
        void* stream)
{
    Launched call{ kernel, {}, scratch_d, scratchBytes, stream };
    call.runIds.resize(descriptors_h.size() / sizeof(uint32_t));
    std::memcpy(
            call.runIds.data(),
            descriptors_h.data(),
            call.runIds.size() * sizeof(uint32_t));
    launched().push_back(call);
    return ZL_returnSuccess();
}

bool acceptsAll(const CodecRunInfo&)
{
    return true;
}

bool acceptsUnmarked(const CodecRunInfo& run)
{
    return run.codecHeader_h.empty();
}

ZL_Report launchAsFast(
        const BatchChoices&,
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        size_t scratchBytes,
        FailureOutputs,
        void* stream)
{
    return record("fast", descriptors_h, scratch_d, scratchBytes, stream);
}

ZL_Report launchAsFallback(
        const BatchChoices&,
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        size_t scratchBytes,
        FailureOutputs,
        void* stream)
{
    return record("fallback", descriptors_h, scratch_d, scratchBytes, stream);
}

ZL_Report fail(
        const BatchChoices&,
        poly::span<const std::byte>,
        void*,
        size_t,
        FailureOutputs,
        void*)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR(transform_executionFailure, "injected failure");
}

ZL_Report limit(
        const BatchChoices&,
        poly::span<const std::byte>,
        void*,
        size_t,
        FailureOutputs,
        void*)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR(temporaryLibraryLimitation, "injected limitation");
}

constexpr DecodeKernel kFast{ .name    = "fast",
                              .accepts = acceptsUnmarked,
                              .launch  = launchAsFast };
constexpr DecodeKernel kFallback{ .name    = "fallback",
                                  .accepts = acceptsAll,
                                  .launch  = launchAsFallback };
constexpr DecodeKernel kFailing{ .name    = "failing",
                                 .accepts = acceptsAll,
                                 .launch  = fail };
constexpr DecodeKernel kLimited{ .name    = "limited",
                                 .accepts = acceptsAll,
                                 .launch  = limit };

/// The descriptors of the runs with @p runIds.
poly::span<const std::byte> descriptorsOf(poly::span<const uint32_t> runIds)
{
    return { reinterpret_cast<const std::byte*>(runIds.data()),
             runIds.size() * sizeof(uint32_t) };
}

constexpr DecodeKernel kTestKernels[] = { kFast, kFallback };

const DecodeKernelTable& testTable()
{
    static const DecodeKernelTable table = [] {
        DecodeKernelTable kernels{};
        kernels[kSupportedTransform] = kTestKernels;
        return kernels;
    }();
    return table;
}

const std::byte kMark[1] = {};

CodecRunInfo makeRun(uint32_t id, ZL_IDType trid, bool marked)
{
    CodecRunInfo run;
    run.transform          = { trt_standard, trid };
    run.frameFormatVersion = id;
    if (marked) {
        run.codecHeader_h = kMark;
    }
    return run;
}

/// Each shard's kernel name and run indexes.
std::vector<std::pair<std::string, std::vector<size_t>>> describe(
        const std::vector<DecodeShard>& shards)
{
    std::vector<std::pair<std::string, std::vector<size_t>>> described;
    described.reserve(shards.size());
    for (const DecodeShard& shard : shards) {
        described.emplace_back(shard.kernel->name, shard.runs);
    }
    return described;
}

class DecodeDispatchTest : public ::testing::Test {
   protected:
    void SetUp() override
    {
        launched().clear();
    }
};

TEST_F(DecodeDispatchTest, ListsKernelsOfStandardTransformsOnly)
{
    // Custom transforms share IDs with standard ones. This fails if a custom
    // transform finds a standard transform's kernels, or if an ID past the
    // table reads outside it.
    EXPECT_EQ(
            kernelsFor(testTable(), { trt_standard, kSupportedTransform })
                    .size(),
            2);
    EXPECT_TRUE(kernelsFor(testTable(), { trt_custom, kSupportedTransform })
                        .empty());
    EXPECT_TRUE(
            kernelsFor(
                    testTable(), { trt_standard, ZL_StandardTransformID_end })
                    .empty());
}

TEST_F(DecodeDispatchTest, SelectsFirstAcceptingKernel)
{
    // This fails if selection ignores preference order, or picks a kernel that
    // rejects the run.
    const poly::span<const DecodeKernel> candidates =
            kernelsFor(testTable(), { trt_standard, kSupportedTransform });

    EXPECT_EQ(
            selectDecodeKernel(
                    candidates, makeRun(0, kSupportedTransform, false))
                    ->name,
            std::string{ "fast" });
    EXPECT_EQ(
            selectDecodeKernel(
                    candidates, makeRun(0, kSupportedTransform, true))
                    ->name,
            std::string{ "fallback" });
    EXPECT_EQ(
            selectDecodeKernel({}, makeRun(0, kSupportedTransform, false)),
            nullptr);
    EXPECT_EQ(
            selectDecodeKernel(
                    poly::span<const DecodeKernel>{ &kFast, 1 },
                    makeRun(0, kSupportedTransform, true)),
            nullptr);
}

TEST_F(DecodeDispatchTest, GroupsRunsByKernelIntoShards)
{
    // This fails if runs that choose the same kernel are split across shards,
    // if a shard reorders its runs, or if shards are not in the order their
    // kernels are first chosen.
    const std::vector<CodecRunInfo> runs{
        makeRun(0, kSupportedTransform, true),
        makeRun(1, kSupportedTransform, false),
        makeRun(2, kSupportedTransform, true),
        makeRun(3, kSupportedTransform, false),
    };
    std::vector<DecodeShard> shards;

    ZL_Report const result = chooseDecodeShards(testTable(), runs, shards);

    ASSERT_FALSE(ZL_isError(result));
    const std::vector<std::pair<std::string, std::vector<size_t>>> expected{
        { "fallback", { 0, 2 } },
        { "fast", { 1, 3 } },
    };
    EXPECT_EQ(describe(shards), expected);
}

TEST_F(DecodeDispatchTest, RejectsARunThatNoKernelAccepts)
{
    // A caller falls back to the CPU on this error. This fails if the error
    // differs, or if the shards of the runs before it are returned.
    const std::vector<CodecRunInfo> runs{
        makeRun(0, kSupportedTransform, false),
        makeRun(1, kUnknownTransform, false),
    };
    std::vector<DecodeShard> shards;

    ZL_Report const result = chooseDecodeShards(testTable(), runs, shards);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_temporaryLibraryLimitation);
    EXPECT_TRUE(shards.empty());
}

TEST_F(DecodeDispatchTest, PassesTheDescriptorsScratchAndStreamToTheKernel)
{
    int marker[2]{};
    const uint32_t runIds[] = { 0, 1 };

    ZL_Report const result = launchBatchWith(
            kFast,
            BatchChoices{},
            descriptorsOf(runIds),
            &marker[0],
            64,
            failureOutputs(),
            &marker[1]);

    ASSERT_FALSE(ZL_isError(result));
    const std::vector<Launched> expected{
        { "fast", { 0, 1 }, &marker[0], 64, &marker[1] },
    };
    EXPECT_EQ(launched(), expected);
}

TEST_F(DecodeDispatchTest, ForwardsAKernelError)
{
    // This fails if a kernel's error is replaced.
    const uint32_t runIds[] = { 0 };

    ZL_Report const result = launchBatchWith(
            kFailing,
            BatchChoices{},
            descriptorsOf(runIds),
            nullptr,
            0,
            failureOutputs(),
            nullptr);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_transform_executionFailure);
}

TEST_F(DecodeDispatchTest, ReportsALateLimitationAsAFailure)
{
    // A caller decodes on the CPU after temporaryLibraryLimitation. This fails
    // if a kernel can return that code after earlier batches may have enqueued
    // work.
    const uint32_t runIds[] = { 0 };

    ZL_Report const result = launchBatchWith(
            kLimited,
            BatchChoices{},
            descriptorsOf(runIds),
            nullptr,
            0,
            failureOutputs(),
            nullptr);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_transform_executionFailure);
}

TEST_F(DecodeDispatchTest, LaunchesNothingForAnEmptyBatch)
{
    // This fails if an empty batch reaches a kernel.
    ZL_Report const result = launchBatchWith(
            kFast, BatchChoices{}, {}, nullptr, 0, failureOutputs(), nullptr);

    ASSERT_FALSE(ZL_isError(result));
    EXPECT_TRUE(launched().empty());
}

TEST_F(DecodeDispatchTest, DispatchesAndLooksUpUtilitiesFromDeviceKernelTable)
{
    // Protects DeviceKernelTable dispatch and utility lookup independent of
    // Backend. Fails if either symbol requires Backend or returns the wrong
    // kernel.
    DeviceKernelTable table{};
    table.decode[kSupportedTransform]        = kTestKernels;
    table[UtilityKernel::compressedChecksum] = kFast;

    const std::vector<CodecRunInfo> runs{
        makeRun(0, kSupportedTransform, false),
        makeRun(1, kSupportedTransform, true),
    };
    std::vector<DecodeShard> shards;
    ASSERT_FALSE(ZL_isError(chooseDecodeShards(table, runs, shards)));
    const std::vector<std::pair<std::string, std::vector<size_t>>> expected{
        { "fast", { 0 } },
        { "fallback", { 1 } },
    };
    EXPECT_EQ(describe(shards), expected);

    const DecodeKernel* const compressed =
            table.utilityKernel(UtilityKernel::compressedChecksum);
    ASSERT_NE(compressed, nullptr);
    EXPECT_EQ(compressed->name, std::string{ "fast" });
    EXPECT_EQ(table.utilityKernel(UtilityKernel::contentChecksum), nullptr);
}

} // namespace
} // namespace openzl::gpu
