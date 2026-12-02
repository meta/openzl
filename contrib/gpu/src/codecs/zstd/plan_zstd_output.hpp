// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>

#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

/// How many bytes at the start of a zstd input its planner reads to find the
/// output size.
size_t zstdPlanningBytes();

/**
 * Plans the stream that zstd decompression regenerates.
 *
 * The output size is in the zstd frame header, which is in the input itself.
 * The planner reads it from @c StreamPlanningInput::planningPrefix_h, with the
 * checks that the core decoder makes, so a stored input must have its first
 * @c zstdPlanningBytes() bytes staged. @p outputs must contain exactly one
 * slot; that slot is unchanged on error.
 *
 * @returns The regenerated output count, which is one;
 * @c temporaryLibraryLimitation if the input is not stored in the frame, so its
 * first bytes are not on the host; or the error that the core decoder would
 * report.
 */
ZL_Report planZstdOutputs(
        const CodecDecodePlanningContext& codec,
        poly::span<const StreamPlanningInput> inputs,
        poly::span<CodecDecodeOutputPlan> outputs,
        ZL_OperationContext* opCtx);

} // namespace openzl::gpu
