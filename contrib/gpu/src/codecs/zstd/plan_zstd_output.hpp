// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

#include "contrib/gpu/src/common/codec_decode_planning.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

/// Bytes at the start of a zstd input that hold the element width and the zstd
/// frame header: a varint of up to 10 bytes, then a frame header of up to 18
/// bytes (ZSTD_FRAMEHEADERSIZE_MAX).
constexpr size_t kZstdInputPrefixMax = 28;

/// Header fields parsed from the start of a zstd codec input stream.
struct ZstdInputInfo {
    /// Width of each decompressed element.
    size_t dstEltWidth = 0;
    /// Decompressed size in bytes.
    uint64_t dstSize = 0;
    /// Bytes before the zstd frame.
    size_t frameOffset = 0;
    /// Dictionary ID named by the frame header, or 0.
    unsigned dictID = 0;
    /// Whether the frame omits the zstd magic number (ZSTD_f_zstd1_magicless).
    bool magicless = false;
};

/// How many bytes at the start of a zstd input its planner reads to find the
/// output size.
size_t zstdPlanningBytes();

/**
 * Reads the element width and zstd frame header at the start of a zstd input,
 * matching the checks and error codes of core's zstd decoder.
 *
 * Reads at most @c kZstdInputPrefixMax bytes, so a caller holding only the
 * staged prefix can pass that span. Leaves @p out unchanged on error.
 */
ZL_Report readZstdInputInfo(
        poly::span<const std::byte> src_h,
        uint32_t formatVersion,
        ZstdInputInfo& out,
        ZL_OperationContext* opCtx = nullptr);

/**
 * Whether the zstd frame that starts at @p frame_h is a skippable frame. Only
 * a frame with a magic number can be skippable. Core's input checks accept a
 * skippable frame: libzstd reports the size of its skipped bytes as its
 * content size. The GPU decoder does not decode skippable frames.
 */
bool isSkippableZstdFrame(poly::span<const std::byte> frame_h, bool magicless);

/**
 * Plans the stream that zstd decompression regenerates.
 *
 * The planner reads the output size from the zstd frame header in
 * @c StreamPlanningInput::planningPrefix_h, matching the checks of core's zstd
 * decoder, so a stored input must have its first @c zstdPlanningBytes() bytes
 * staged. @p outputs must contain exactly one slot. That slot is unchanged on
 * error.
 *
 * @returns 1, the output count; @c temporaryLibraryLimitation if the input is
 * not stored in the frame, so its first bytes are not on the host, or if it is
 * a skippable frame; or the error that the core decoder would report.
 */
ZL_Report planZstdOutputs(
        const CodecDecodePlanningContext& codec,
        poly::span<const StreamPlanningInput> inputs,
        poly::span<CodecDecodeOutputPlan> outputs,
        ZL_OperationContext* opCtx);

} // namespace openzl::gpu
