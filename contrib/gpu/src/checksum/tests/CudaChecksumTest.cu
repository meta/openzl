// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/checksum/checksum_batch.hpp"
#include "contrib/gpu/src/checksum/cuda_checksum.hpp"
#include "contrib/gpu/src/checksum/host_xxh3.hpp"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/device/cuda_decode_status.hpp"
#include "openzl/common/assertion.h"

namespace openzl::gpu {
namespace {

std::vector<std::byte> randomBytes(size_t size, uint32_t seed)
{
    std::mt19937 rng{ seed };
    std::vector<std::byte> bytes(size);
    for (std::byte& b : bytes) {
        b = static_cast<std::byte>(rng());
    }
    return bytes;
}

/// @p bytes in device memory, in one allocation of exactly their size.
DevicePtr<std::byte> toDevice(const std::vector<std::byte>& bytes)
{
    DevicePtr<std::byte> bytes_d =
            deviceAlloc<std::byte>(std::max<size_t>(bytes.size(), 1));
    ZL_CUDA_CHECK(cudaMemcpy(
            bytes_d.get(), bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
    return bytes_d;
}

/// Appends @p checksum to @p bytes as core stores it: 4 little-endian bytes.
void appendChecksum(std::vector<std::byte>& bytes, uint32_t checksum)
{
    for (unsigned b = 0; b < 4; ++b) {
        bytes.push_back(static_cast<std::byte>(checksum >> (8 * b)));
    }
}

/// What a batch reported: the failure word and one status for each frame.
struct Reports {
    uint64_t word = 0;
    std::vector<uint32_t> statuses;
};

/**
 * Runs @p checks as one batch of the kernel that reports @p code, in two
 * shards as the engine merges them, and returns what the batch reported for
 * frames 0 to @p numFrames - 1.
 */
Reports runChecks(
        const std::vector<ChecksumDescriptor>& checks,
        ZL_ErrorCode code,
        size_t numFrames)
{
    const DecodeKernel& kernel = cudaChecksumKernel(code);
    ChecksumBatch batch;
    if (ZL_isError(planChecksumBatch(kernel, checks, 2, batch))) {
        throw std::runtime_error("planning the checks failed");
    }
    DevicePtr<uint64_t> word_d = deviceAlloc<uint64_t>(1);
    DevicePtr<uint32_t> statuses_d =
            deviceAlloc<uint32_t>(std::max<size_t>(numFrames, 1));
    ZL_CUDA_CHECK(cudaMemset(word_d.get(), 0, sizeof(uint64_t)));
    ZL_CUDA_CHECK(
            cudaMemset(statuses_d.get(), 0, numFrames * sizeof(uint32_t)));
    // Bytes of 0xFF clear the report state, as the start of a call does.
    const size_t reportsBytes = reportsWordsOf(numFrames) * sizeof(uint64_t);
    DevicePtr<uint64_t> reports_d = deviceAlloc<uint64_t>(reportsBytes / 8);
    ZL_CUDA_CHECK(cudaMemset(reports_d.get(), 0xFF, reportsBytes));
    DevicePtr<std::byte> scratch_d =
            deviceAlloc<std::byte>(std::max<size_t>(batch.scratchBytes, 1));
    if (ZL_isError(kernel.launch(
                batch.choices,
                batch.descriptors_h,
                scratch_d.get(),
                batch.scratchBytes,
                { .word_d          = word_d.get(),
                  .frameStatuses_d = statuses_d.get(),
                  .reports_d       = reports_d.get() },
                nullptr))) {
        throw std::runtime_error("launching the checks failed");
    }
    ZL_CUDA_CHECK(finishCudaDecodeStatuses(
            statuses_d.get(),
            numFrames,
            word_d.get(),
            reports_d.get(),
            nullptr));
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    Reports reports;
    reports.statuses.resize(numFrames);
    ZL_CUDA_CHECK(cudaMemcpy(
            reports.statuses.data(),
            statuses_d.get(),
            numFrames * sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
    ZL_CUDA_CHECK(cudaMemcpy(
            &reports.word,
            word_d.get(),
            sizeof(uint64_t),
            cudaMemcpyDeviceToHost));
    return reports;
}

/// One input to check, at @c offset in a test's bytes.
struct Range {
    size_t offset;
    size_t size;
};

/**
 * Expects each range of @p bytes_h, whose device copy is at @p bytes_d, to
 * match core's checksum on the device: every check passes with core's
 * checksum, and every check reports with a checksum that differs in 1 bit.
 */
void expectCoreChecksums(
        const std::vector<std::byte>& bytes_h,
        const std::byte* bytes_d,
        const std::vector<Range>& ranges)
{
    std::vector<std::byte> stored_h;
    std::vector<std::byte> wrong_h;
    for (const Range& range : ranges) {
        const auto checksum = static_cast<uint32_t>(
                hostXxh3(bytes_h.data() + range.offset, range.size));
        appendChecksum(stored_h, checksum);
        appendChecksum(wrong_h, checksum ^ (1u << 31));
    }
    const DevicePtr<std::byte> stored_d = toDevice(stored_h);
    const DevicePtr<std::byte> wrong_d  = toDevice(wrong_h);
    std::vector<ChecksumDescriptor> checks;
    for (size_t i = 0; i < ranges.size(); ++i) {
        checks.push_back(
                { .data_d     = bytes_d + ranges[i].offset,
                  .size       = ranges[i].size,
                  .expected_d = stored_d.get() + 4 * i,
                  .frameIndex = static_cast<uint32_t>(i) });
    }
    const Reports passed = runChecks(
            checks, ZL_ErrorCode_compressedChecksumWrong, ranges.size());
    EXPECT_EQ(passed.word, 0u);
    EXPECT_EQ(passed.statuses, std::vector<uint32_t>(ranges.size(), 0));
    for (size_t i = 0; i < ranges.size(); ++i) {
        checks[i].expected_d = wrong_d.get() + 4 * i;
    }
    const Reports failed = runChecks(
            checks, ZL_ErrorCode_compressedChecksumWrong, ranges.size());
    EXPECT_EQ(
            failed.statuses,
            std::vector<uint32_t>(
                    ranges.size(), ZL_ErrorCode_compressedChecksumWrong));
}

TEST(CudaChecksumTest, MatchesCoreForEverySizeUpToThreeBlocks)
{
    // Protects the short, the one-thread and the one-warp paths of the hash
    // against core's XXH3: a wrong hash of any size or start alignment fails
    // the passing run or the failing run. Every input ends at most 15 bytes
    // before the end of the allocation, so the start alignments cover every
    // residue and a read past the end of an input shows up under
    // compute-sanitizer.
    constexpr size_t kMaxSize            = 3 * 1024 + 64;
    constexpr size_t kMaxPad             = 15;
    const std::vector<std::byte> bytes_h = randomBytes(kMaxSize + kMaxPad, 1);
    const DevicePtr<std::byte> bytes_d   = toDevice(bytes_h);
    std::vector<Range> ranges;
    for (size_t pad = 0; pad <= kMaxPad; ++pad) {
        for (size_t size = 0; size <= kMaxSize; ++size) {
            ranges.push_back(
                    { .offset = bytes_h.size() - pad - size, .size = size });
        }
    }
    expectCoreChecksums(bytes_h, bytes_d.get(), ranges);
}

TEST(CudaChecksumTest, MatchesCoreForInputsThatSumTheirBlocksOnEverySm)
{
    // Protects the tiled path, in which many blocks sum the items of one input
    // and the block of its last tile chains them: a wrong tile, row or chain
    // fails the passing run or the failing run. 64 KiB is the largest input
    // that one warp hashes alone. The small inputs share the batch, as the
    // chunks of a batch do, and the two shards split the large inputs. Each
    // input starts at its shift from a 16-byte boundary, so the tiled inputs
    // take the 16-byte, 8-byte, and unaligned loads.
    struct Input {
        size_t size;
        size_t shift;
    };
    const std::vector<Input> inputs = {
        { 65'535, 3 },           { 65'536, 8 },    { 65'537, 0 },
        { 66'560, 8 },           { 1'048'577, 3 }, { 4'194'301, 13 },
        { 16'777'216 + 777, 8 }, { 100, 0 },       { 5'000, 5 },
    };
    const auto regionOf = [](size_t size) { return (size + 31) / 16 * 16; };
    size_t total        = 0;
    for (const Input& input : inputs) {
        total += regionOf(input.size);
    }
    const std::vector<std::byte> bytes_h = randomBytes(total, 2);
    const DevicePtr<std::byte> bytes_d   = toDevice(bytes_h);
    std::vector<Range> ranges;
    size_t offset = 0;
    for (const Input& input : inputs) {
        ranges.push_back(
                { .offset = offset + input.shift, .size = input.size });
        offset += regionOf(input.size);
    }
    expectCoreChecksums(bytes_h, bytes_d.get(), ranges);
}

TEST(CudaChecksumTest, ReportsEachMismatchWithTheCodeOfItsKernel)
{
    // Protects the reports: each kernel reports its own code, in the entry of
    // the frame of the check, and the word names one of the reported frames.
    // It fails if a kernel reports the other kernel's code, reports a check
    // that matches, or writes another frame's entry. One short, one
    // warp-sized and one tiled input, each stored once with its checksum and
    // once with a wrong one. The frames run in the reverse order of the
    // checks, so a report for the check index fails too.
    const std::vector<size_t> sizes = { 200, 10'000, 300'000 };
    std::vector<std::byte> bytes_h;
    std::vector<size_t> offsets;
    for (const size_t size : sizes) {
        const std::vector<std::byte> data = randomBytes(size, size);
        for (const bool wrong : { false, true }) {
            offsets.push_back(bytes_h.size());
            bytes_h.insert(bytes_h.end(), data.begin(), data.end());
            const auto stored =
                    static_cast<uint32_t>(hostXxh3(data.data(), data.size()));
            appendChecksum(bytes_h, stored ^ (wrong ? 1u << 7 : 0));
        }
    }
    const DevicePtr<std::byte> bytes_d = toDevice(bytes_h);
    std::vector<ChecksumDescriptor> checks;
    for (size_t c = 0; c < offsets.size(); ++c) {
        const size_t size = sizes[c / 2];
        checks.push_back(
                { .data_d     = bytes_d.get() + offsets[c],
                  .size       = size,
                  .expected_d = bytes_d.get() + offsets[c] + size,
                  .frameIndex =
                          static_cast<uint32_t>(offsets.size() - 1 - c) });
    }
    for (const ZL_ErrorCode code : { ZL_ErrorCode_compressedChecksumWrong,
                                     ZL_ErrorCode_contentChecksumWrong }) {
        const Reports reports = runChecks(checks, code, checks.size());
        const std::vector<uint32_t> expected = {
            uint32_t(code), 0, uint32_t(code), 0, uint32_t(code), 0,
        };
        EXPECT_EQ(reports.statuses, expected);
        EXPECT_EQ(reports.word, uint64_t(code) << 32);
    }
}

TEST(CudaChecksumTest, RejectsScratchThatIsTooSmall)
{
    // Protects the launch's check of its scratch: a batch whose scratch is
    // one byte short must fail before it enqueues work, not write past the
    // scratch. The engine sizes the scratch, so a short one is a bug of the
    // engine, which core reports as a logic error: it aborts in builds with
    // asserts.
    const std::vector<std::byte> bytes_h = randomBytes((1 << 20) + 4, 3);
    const DevicePtr<std::byte> bytes_d   = toDevice(bytes_h);
    const std::vector<ChecksumDescriptor> checks = {
        { .data_d     = bytes_d.get(),
          .size       = 1 << 20,
          .expected_d = bytes_d.get() + (1 << 20) },
    };
    const DecodeKernel& kernel =
            cudaChecksumKernel(ZL_ErrorCode_compressedChecksumWrong);
    ChecksumBatch batch;
    ASSERT_FALSE(ZL_isError(planChecksumBatch(kernel, checks, 1, batch)));
    DevicePtr<std::byte> scratch_d = deviceAlloc<std::byte>(batch.scratchBytes);
    DevicePtr<uint64_t> word_d     = deviceAlloc<uint64_t>(1);
    DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(1);
    DevicePtr<uint64_t> reports_d  = deviceAlloc<uint64_t>(reportsWordsOf(1));
    const auto launchShort         = [&] {
        return kernel.launch(
                batch.choices,
                batch.descriptors_h,
                scratch_d.get(),
                batch.scratchBytes - 1,
                { .word_d          = word_d.get(),
                          .frameStatuses_d = statuses_d.get(),
                          .reports_d       = reports_d.get() },
                nullptr);
    };
#if ZL_ENABLE_ASSERT
    // The process has a CUDA context, which a forked child must not reuse.
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_DEATH((void)launchShort(), "Logic error");
#else
    EXPECT_EQ(ZL_errorCode(launchShort()), ZL_ErrorCode_logicError);
#endif
}

TEST(CudaChecksumTest, MatchesEmptyNullInputAndEveryChecksumBitAtAnyAlignment)
{
    // Protects zero-byte inputs with a null data pointer, expected checksums at
    // every 4-byte alignment residue, and all 32 bit positions across the
    // short, warp, and tiled paths. Fails if a zero-byte check dereferences
    // data_d, if readLE32 assumes alignment, or if any checksum bit is masked.
    for (const size_t size : { size_t{ 0 },
                               size_t{ 17 },
                               size_t{ 240 },
                               size_t{ 241 },
                               size_t{ 65'536 },
                               size_t{ 65'537 },
                               size_t{ 131'073 } }) {
        const std::vector<std::byte> data_h = randomBytes(size + 3, size + 1);
        const DevicePtr<std::byte> data_d   = toDevice(data_h);
        const uint32_t good =
                static_cast<uint32_t>(hostXxh3(data_h.data() + 3, size));
        // 33 checks at 5-byte stride cycle expected_d mod 4 through 0..3: check
        // Checks 0..3 hold the exact checksum at every 4-byte alignment residue
        // (0, 1, 2, 3); checks 4..35 flip bit i - 4.
        std::vector<std::byte> exp_h(36 * 5, std::byte{ 0xCC });
        for (size_t i = 0; i < 36; ++i) {
            const uint32_t val = i < 4 ? good : (good ^ (1u << (i - 4)));
            for (unsigned b = 0; b < 4; ++b) {
                exp_h[i * 5 + b] = static_cast<std::byte>(val >> (8 * b));
            }
        }
        const DevicePtr<std::byte> exp_d = toDevice(exp_h);
        std::vector<ChecksumDescriptor> checks;
        for (size_t i = 0; i < 36; ++i) {
            checks.push_back(
                    { .data_d     = size == 0 ? nullptr : data_d.get() + 3,
                      .size       = size,
                      .expected_d = exp_d.get() + i * 5,
                      .frameIndex = static_cast<uint32_t>(i) });
        }
        const Reports reports = runChecks(
                checks, ZL_ErrorCode_compressedChecksumWrong, checks.size());
        std::vector<uint32_t> expected(
                checks.size(), ZL_ErrorCode_compressedChecksumWrong);
        for (size_t i = 0; i < 4; ++i) {
            expected[i] = 0;
        }
        EXPECT_EQ(reports.statuses, expected) << "size " << size;
    }
}

TEST(CudaChecksumTest, ChecksExactEndTiledBoundariesAllLargeAndGridStrideWrap)
{
    // Protects unaligned tiled loads right at the end of separate device
    // allocations, stage and tile transitions, an all-large launch
    // (directBlocks == 0) for both matching and mismatching checksums, and
    // large-before-small grid-stride wrap (11 large checks before 2 small
    // checks with 8 direct warps). Fails on an OOB read under memcheck, a wrong
    // stage/tile count, a broken all-large launch, or a skipped small check
    // after the first stride.
    const std::vector<size_t> sizes = {
        65'537,  65'600,  65'601,  131'071, 131'072, 131'073,
        196'608, 196'609, 262'143, 262'144, 262'145,
    };
    std::vector<DevicePtr<std::byte>> allocs;
    std::vector<std::byte> exp_h;
    std::vector<std::byte> badExp_h;
    std::vector<ChecksumDescriptor> largeChecks;
    for (size_t i = 0; i < sizes.size(); ++i) {
        const size_t shift             = (i * 3 + 1) % 16;
        const std::vector<std::byte> h = randomBytes(shift + sizes[i], 100 + i);
        allocs.push_back(toDevice(h));
        const uint32_t good =
                static_cast<uint32_t>(hostXxh3(h.data() + shift, sizes[i]));
        appendChecksum(exp_h, good);
        appendChecksum(badExp_h, good ^ (1u << (i % 32)));
        largeChecks.push_back(
                { .data_d     = allocs.back().get() + shift,
                  .size       = sizes[i],
                  .expected_d = nullptr,
                  .frameIndex = static_cast<uint32_t>(i) });
    }
    const DevicePtr<std::byte> exp_d    = toDevice(exp_h);
    const DevicePtr<std::byte> badExp_d = toDevice(badExp_h);
    for (size_t i = 0; i < largeChecks.size(); ++i) {
        largeChecks[i].expected_d = exp_d.get() + 4 * i;
    }

    ChecksumBatch allLargePlan;
    ASSERT_FALSE(ZL_isError(planChecksumBatch(
            cudaChecksumKernel(ZL_ErrorCode_compressedChecksumWrong),
            largeChecks,
            1,
            allLargePlan)));
    ASSERT_EQ(allLargePlan.choices.values[0], largeChecks.size());

    const Reports allLarge = runChecks(
            largeChecks,
            ZL_ErrorCode_compressedChecksumWrong,
            largeChecks.size());
    EXPECT_EQ(allLarge.word, 0u);
    EXPECT_EQ(allLarge.statuses, std::vector<uint32_t>(largeChecks.size(), 0));

    std::vector<ChecksumDescriptor> badLargeChecks = largeChecks;
    for (size_t i = 0; i < badLargeChecks.size(); ++i) {
        badLargeChecks[i].expected_d = badExp_d.get() + 4 * i;
    }
    const Reports allLargeBad = runChecks(
            badLargeChecks,
            ZL_ErrorCode_compressedChecksumWrong,
            badLargeChecks.size());
    EXPECT_EQ(
            allLargeBad.statuses,
            std::vector<uint32_t>(
                    badLargeChecks.size(),
                    ZL_ErrorCode_compressedChecksumWrong));

    std::vector<std::byte> small_h = randomBytes(500, 777);
    appendChecksum(
            small_h, static_cast<uint32_t>(hostXxh3(small_h.data(), 50)) ^ 1u);
    appendChecksum(
            small_h,
            static_cast<uint32_t>(hostXxh3(small_h.data() + 100, 300)) ^ 1u);
    const DevicePtr<std::byte> small_d  = toDevice(small_h);
    std::vector<ChecksumDescriptor> mix = largeChecks;
    mix.push_back(
            { .data_d     = small_d.get(),
              .size       = 50,
              .expected_d = small_d.get() + 500,
              .frameIndex = static_cast<uint32_t>(largeChecks.size()) });
    mix.push_back(
            { .data_d     = small_d.get() + 100,
              .size       = 300,
              .expected_d = small_d.get() + 504,
              .frameIndex = static_cast<uint32_t>(largeChecks.size() + 1) });
    const Reports wrapped =
            runChecks(mix, ZL_ErrorCode_compressedChecksumWrong, mix.size());
    std::vector<uint32_t> expected(mix.size(), 0);
    expected[largeChecks.size()]     = ZL_ErrorCode_compressedChecksumWrong;
    expected[largeChecks.size() + 1] = ZL_ErrorCode_compressedChecksumWrong;
    EXPECT_EQ(wrapped.statuses, expected);
}

TEST(CudaChecksumTest, RejectsMeasureAndChooseOverflowAndNoOpsOnEmptyLaunch)
{
    // Protects host overflow checks in measure and choose and empty direct
    // launches. Fails if huge sizes wrap scratch counts instead of returning an
    // error, if unchecked tile addition wraps UINT64_MAX + 1 to 0, or if an
    // empty launch fails with invalid grid configuration.
    const DecodeKernel& kernel =
            cudaChecksumKernel(ZL_ErrorCode_compressedChecksumWrong);
    const uint64_t hugeSize = std::numeric_limits<uint64_t>::max();
    std::vector<InputStreamInfo> inputs(32);
    std::vector<CodecRunInfo> runs(16);
    for (size_t i = 0; i < runs.size(); ++i) {
        inputs[2 * i].availableStorage.dataBytes     = hugeSize;
        inputs[2 * i + 1].availableStorage.dataBytes = 4;
        runs[i].inputs =
                poly::span<const InputStreamInfo>{ inputs }.subspan(2 * i, 2);
    }
    ShardMeasure measured{};
    EXPECT_EQ(
            ZL_errorCode(kernel.measure(runs, measured)),
            ZL_ErrorCode_allocation);

    ShardMeasure maxShard{};
    maxShard.values = { 1, 1, std::numeric_limits<uint64_t>::max(), 0 };
    ShardMeasure oneTile{};
    oneTile.values              = { 0, 0, 1, 0 };
    const ShardMeasure shards[] = { maxShard, oneTile };
    BatchChoices choices{};
    EXPECT_EQ(
            ZL_errorCode(kernel.choose(
                    poly::span<const ShardMeasure>{ shards, 2 }, choices)),
            ZL_ErrorCode_temporaryLibraryLimitation);

    BatchChoices emptyChoices{};
    ASSERT_FALSE(ZL_isError(kernel.choose({}, emptyChoices)));
    DevicePtr<uint64_t> word_d     = deviceAlloc<uint64_t>(1);
    DevicePtr<uint32_t> statuses_d = deviceAlloc<uint32_t>(1);
    DevicePtr<uint64_t> reports_d  = deviceAlloc<uint64_t>(reportsWordsOf(1));
    EXPECT_FALSE(ZL_isError(kernel.launch(
            emptyChoices,
            {},
            nullptr,
            0,
            { .word_d          = word_d.get(),
              .frameStatuses_d = statuses_d.get(),
              .reports_d       = reports_d.get() },
            nullptr)));
}

} // namespace
} // namespace openzl::gpu
