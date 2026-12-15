// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"

namespace openzl::gpu::testkit {

/// The number of entries of the array of @c withUnreadFrameStatuses. A kernel
/// test that uses the array must keep each frame index below it.
inline constexpr size_t kMaxUnreadFrames = size_t{ 1 } << 16;

/**
 * The failure outputs of a CUDA kernel test that reads only the failure word:
 * @p word_d and a frame status array of @c kMaxUnreadFrames entries in memory
 * of the current device. Each device has its own array. Each call waits for
 * the device, so no earlier work still writes the array, and then sets every
 * entry to 0. The arrays live until the process ends.
 */
FailureOutputs withUnreadFrameStatuses(uint64_t* word_d);

} // namespace openzl::gpu::testkit
