// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

// How a report of bad data reaches the failure outputs of its call, so that
// every run of a call leaves the same outputs, whatever the order of the
// reports. CUDA kernels report through `reportDecodeFailure` in
// `common/failure_word.cuh`, and the test devices of host memory through
// `reportDecodeFailureOnHost`.
//
// A report goes to the report state of its call (`FailureOutputs::reports_d`):
// one atomic minimum on the word of its frame. The call's last step,
// `Stream::finishDecodeStatuses`, writes the frame statuses and the failure
// word from that state. So a kernel that reports runs one atomic, and a call
// pays one clear of the state and that step.

#include <cstddef>
#include <cstdint>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/zl_errors.h"

#if defined(__CUDACC__)
#    define ZL_GPU_HOST_DEVICE __host__ __device__
#else
#    define ZL_GPU_HOST_DEVICE
#endif

namespace openzl::gpu {

/**
 * The failure word value that reports bad data with @p code in frame
 * @p frameIndex of a call: the code in the high 32 bits, and the frame index
 * in the low 32 bits. A @p code of `ZL_ErrorCode_no_error` becomes
 * `ZL_ErrorCode_GENERIC`, so a report is never 0.
 */
ZL_GPU_HOST_DEVICE constexpr uint64_t failureWordValue(
        ZL_ErrorCode code,
        uint32_t frameIndex)
{
    const auto reported = static_cast<uint32_t>(
            code == ZL_ErrorCode_no_error ? ZL_ErrorCode_GENERIC : code);
    return (static_cast<uint64_t>(reported) << 32) | frameIndex;
}

namespace failure_report {

/**
 * The words of @c FailureOutputs::reports_d:
 * - Word 0 is @c kEveryFramePlanned when every frame of the call planned.
 *   Otherwise it is the planning failure of the call, the failure word value
 *   of its lowest broken frame, or 0 if no frame is broken. Initialization
 *   then also writes the statuses of the frames that did not plan.
 * - Word 1 + i is the lowest report of frame i: its rank and its code, so that
 *   the lowest value is the report that core's CPU decoder makes first, and
 *   the lower code among reports of one rank. @c kNoReport if frame i has
 *   none.
 * Bytes of 0xFF give every word the value of a call whose frames all planned.
 */
constexpr uint64_t kEveryFramePlanned = ~uint64_t{ 0 };
constexpr uint64_t kNoReport          = ~uint64_t{ 0 };
constexpr size_t kModeWord            = 0;
constexpr size_t kFirstReportWord     = 1;
static_assert(ZL_ErrorCode_maxCode < (1 << 16));

/// The report word of @p code at @p rank, which @c reportRankOf gives.
ZL_GPU_HOST_DEVICE constexpr uint64_t reportOf(uint64_t rank, uint32_t code)
{
    return (rank << 16) | code;
}

ZL_GPU_HOST_DEVICE constexpr uint32_t codeOf(uint64_t report)
{
    return static_cast<uint32_t>(report & 0xFFFF);
}

/// The code that a report of @p code writes: never 0.
ZL_GPU_HOST_DEVICE constexpr uint32_t reportedCode(ZL_ErrorCode code)
{
    return static_cast<uint32_t>(failureWordValue(code, 0) >> 32);
}

/**
 * The failure word value that the end of a call sets, if the word holds 0:
 * the lower frame of the planning failure in @p mode and of @p firstFrame,
 * the lowest frame with a kernel report, whose report is @p report. 0 if the
 * call has neither.
 */
ZL_GPU_HOST_DEVICE constexpr uint64_t
finalWord(uint64_t mode, uint64_t firstFrame, uint64_t report)
{
    const bool planningFailed = mode != kEveryFramePlanned && mode != 0;
    if (firstFrame == kNoReport) {
        return planningFailed ? mode : 0;
    }
    if (planningFailed && static_cast<uint32_t>(mode) < firstFrame) {
        return mode;
    }
    return failureWordValue(
            static_cast<ZL_ErrorCode>(codeOf(report)),
            static_cast<uint32_t>(firstFrame));
}

} // namespace failure_report

/**
 * Initializes the statuses of @p failure for a call of @p numFrames frames,
 * from @p frameStatuses_h, and its word or its report state, as
 * @c Stream::initializeDecodeStatuses does on the device. The test devices
 * whose device memory is host memory use it.
 */
inline void initializeStatusesOnHost(
        const FailureOutputs& failure,
        const uint32_t* frameStatuses_h,
        size_t numFrames,
        uint64_t planningFailure)
{
    if (numFrames == 0) {
        return;
    }
    using failure_report::kEveryFramePlanned;
    using failure_report::kFirstReportWord;
    using failure_report::kModeWord;
    using failure_report::kNoReport;
    bool everyFramePlanned = planningFailure == 0;
    for (size_t f = 0; f < numFrames; ++f) {
        const uint32_t status =
                frameStatuses_h == nullptr ? 0 : frameStatuses_h[f];
        everyFramePlanned          = everyFramePlanned && status == 0;
        failure.frameStatuses_d[f] = status;
    }
    if (failure.reports_d == nullptr) {
        uint64_t clearWord = 0;
        if (planningFailure != 0) {
            __atomic_compare_exchange_n(
                    failure.word_d,
                    &clearWord,
                    planningFailure,
                    false,
                    __ATOMIC_RELAXED,
                    __ATOMIC_RELAXED);
        }
        return;
    }
    failure.reports_d[kModeWord] =
            everyFramePlanned ? kEveryFramePlanned : planningFailure;
    for (size_t f = 0; f < numFrames; ++f) {
        failure.reports_d[kFirstReportWord + f] = kNoReport;
    }
}

/**
 * Reports bad data with @p code at @p rank in frame @p frameIndex to
 * @p failure, from host code, as @c reportDecodeFailure does on the device.
 * The test devices whose device memory is host memory use it.
 */
inline void reportDecodeFailureOnHost(
        const FailureOutputs& failure,
        ZL_ErrorCode code,
        uint32_t frameIndex,
        uint64_t rank)
{
    uint64_t* const report_p =
            failure.reports_d + failure_report::kFirstReportWord + frameIndex;
    const uint64_t mine =
            failure_report::reportOf(rank, failure_report::reportedCode(code));
    uint64_t old = __atomic_load_n(report_p, __ATOMIC_RELAXED);
    while (mine < old
           && !__atomic_compare_exchange_n(
                   report_p,
                   &old,
                   mine,
                   false,
                   __ATOMIC_RELAXED,
                   __ATOMIC_RELAXED)) {
    }
}

/**
 * Writes the statuses and the word of @p failure, a call of @p numFrames
 * frames, from its report state, as @c Stream::finishDecodeStatuses does on
 * the device. The test devices whose device memory is host memory use it.
 */
inline void finishStatusesOnHost(
        const FailureOutputs& failure,
        size_t numFrames)
{
    using failure_report::codeOf;
    using failure_report::finalWord;
    using failure_report::kEveryFramePlanned;
    using failure_report::kFirstReportWord;
    using failure_report::kModeWord;
    using failure_report::kNoReport;
    if (failure.reports_d == nullptr || numFrames == 0) {
        return;
    }
    const uint64_t mode = failure.reports_d[kModeWord];
    uint64_t firstFrame = kNoReport;
    for (size_t f = 0; f < numFrames; ++f) {
        const uint64_t report = failure.reports_d[kFirstReportWord + f];
        if (report != kNoReport) {
            failure.frameStatuses_d[f] = codeOf(report);
            firstFrame = firstFrame == kNoReport ? f : firstFrame;
        } else if (mode == kEveryFramePlanned) {
            failure.frameStatuses_d[f] = 0;
        }
    }
    const uint64_t value = finalWord(
            mode,
            firstFrame,
            firstFrame == kNoReport
                    ? kNoReport
                    : failure.reports_d[kFirstReportWord + firstFrame]);
    if (value != 0) {
        uint64_t clearWord = 0;
        __atomic_compare_exchange_n(
                failure.word_d,
                &clearWord,
                value,
                false,
                __ATOMIC_RELAXED,
                __ATOMIC_RELAXED);
    }
}

} // namespace openzl::gpu
