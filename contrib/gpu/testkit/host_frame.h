// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>

#include "contrib/gpu/src/decompress/gpu_decompress.h"
#include "contrib/gpu/src/decompress/gpu_decompress.hpp"
#include "contrib/gpu/src/device/backend.hpp"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu::testkit {

/// A frame that has only a host copy, as @c parseFrames takes it.
inline ZL_GPU_Frame hostFrame(poly::span<const std::byte> frame_h)
{
    return {
        .src_d   = nullptr,
        .src_h   = frame_h.data(),
        .srcSize = frame_h.size(),
    };
}

/// Parses the host frame @p frame_h and appends it to @p parsed, as
/// @c parseFrames does. @c parseFrames does not use @p stream for a host
/// frame, so any stream works. Returns the error of the call, or else the
/// code that rejected the frame, if any.
inline ZL_Report appendHostFrame(
        const Stream& stream,
        poly::span<const std::byte> frame_h,
        ParsedFrames& parsed)
{
    const ZL_GPU_Frame frame = hostFrame(frame_h);
    const ZL_Report report   = parseFrames(stream, { &frame, 1 }, parsed);
    if (ZL_isError(report) || parsed.frames.back().status == 0) {
        return report;
    }
    return ZL_returnError(
            static_cast<ZL_ErrorCode>(parsed.frames.back().status));
}

} // namespace openzl::gpu::testkit
