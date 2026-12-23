// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <string>

namespace openzl::gpu::testkit {

/**
 * Returns @p frame followed by its jump table, also for a frame of one chunk.
 * The writer of the C API gives no table to such a frame, but the decoder
 * sends a device-only frame without a table to the CPU, so a test of a
 * device-only frame needs one.
 *
 * Throws `std::runtime_error` if @p frame does not parse, such as a corrupt
 * frame. A test of such a frame uploads it without a table.
 */
std::string withJumpTable(const std::string& frame);

} // namespace openzl::gpu::testkit
