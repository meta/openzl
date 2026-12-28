// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstdint>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/device/backend.hpp"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/zl_errors.h"

namespace openzl::gpu::testkit {

/**
 * Runs the full @c DecodeKernel lifecycle (@c measure, @c choose, @c describe,
 * @c launch) for @p runs as a single-shard batch on @p stream, returning
 * without waiting for the device.
 *
 * Allocates and frees batch scratch on @p stream. Intended for kernel unit
 * tests that do not construct a full @c DecodePlan.
 *
 * @param failure The failure word and the frame status array that the launch
 * gets, as @c DecodeKernel::launch describes them. Without report state, the
 * runs get their own for at most @c kMaxFramesWithoutReports frames, and the
 * batch ends with @c Stream::finishDecodeStatuses, so the word and the
 * statuses get the reports as at the end of a call.
 * @returns Success, or the first kernel or stream error.
 */
/// The most frames that @c launchRuns gives its own report state.
constexpr uint32_t kMaxFramesWithoutReports = 4096;

ZL_Report launchRuns(
        const Stream& stream,
        const DecodeKernel& kernel,
        poly::span<const BoundCodecRun> runs,
        FailureOutputs failure);

} // namespace openzl::gpu::testkit
