// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/device/device.hpp"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/zl_errors.h"

namespace openzl::gpu::testkit {

/**
 * Enqueues the decode of @p runs with @p kernel on @p stream, as the executor
 * enqueues a merged batch with one part, and returns without waiting for the
 * device.
 *
 * It runs each entry of the kernel once, allocates the scratch on @p stream,
 * and frees the scratch on @p stream after the launch. Kernel tests use it to
 * run a kernel without a plan.
 *
 * @returns Success, or the first error of the kernel or the stream.
 */
ZL_Report launchRuns(
        const Stream& stream,
        const DecodeKernel& kernel,
        poly::span<const BoundCodecRun> runs);

} // namespace openzl::gpu::testkit
