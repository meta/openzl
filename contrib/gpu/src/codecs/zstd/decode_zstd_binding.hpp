// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <optional>

#include "contrib/gpu/src/codecs/zstd/zstd_frame.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"

namespace openzl::gpu {

/** What planning can learn about one zstd frame, without addresses. */
struct ZstdFrameInfo {
    /// Offset of the frame in the input, after the element-width varint.
    size_t frameOffset = 0;
    /// Size of the frame in bytes, to the end of the input.
    size_t srcSize = 0;
    /// Frame content size, which equals the output size.
    size_t dstSize = 0;
    /// Whether the frame omits the 4-byte magic number.
    bool magicless = false;
};

/**
 * Reads the frame info of @p run from the input's staged first bytes, with
 * the core decoder's checks.
 *
 * @returns The info, or no value if @p run is not a zstd run with a serial
 * byte input and output, staged first bytes that fit in the input, a frame
 * without a dictionary, an element width of 1, a content size equal to the
 * output size, and output storage of at least that size.
 */
std::optional<ZstdFrameInfo> zstdFrameInfoOf(const CodecRunInfo& run);

/**
 * Describes @p run as one zstd frame to decode.
 *
 * @returns The frame, or no value if @p run fails @c zstdFrameInfoOf, or has
 * bytes and a null address.
 */
std::optional<ZstdFrame> asZstdFrame(const BoundCodecRun& run);

} // namespace openzl::gpu
