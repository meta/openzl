// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

// Frame descriptors, scratch budgets, and per-frame status codes of the CUDA
// zstd decoder. This header has no CUDA or OpenZL dependency, so host code,
// tests, and kernels share it.

namespace openzl::gpu {

/**
 * One zstd frame to decode on the device.
 *
 * The decoder reads exactly @c srcSize bytes at @c src_d and writes exactly
 * @c dstSize bytes at @c dst_d. The source and destination must not overlap,
 * and destinations of different frames must not overlap.
 */
struct ZstdFrame {
    /// First byte of the zstd frame: the magic number, or the frame header
    /// when @c magicless is set. For an OpenZL zstd stream, this is the byte
    /// after the element-width varint.
    const uint8_t* src_d;
    size_t srcSize;
    uint8_t* dst_d;
    /// Frame content size from the frame header. The decoder checks it.
    size_t dstSize;
    /// Whether the frame omits the 4-byte magic number
    /// (`ZSTD_f_zstd1_magicless`), as OpenZL frame format version 9 and later
    /// produce.
    bool magicless;
    /// The index of the OpenZL frame that holds this zstd frame, among the
    /// frames of the decode call (see CodecRunInfo::frameIndex). The decoder
    /// reports it to the failure outputs if this zstd frame fails.
    uint32_t frameIndex;
    /// The place of this zstd frame's run in core's decode order of its
    /// OpenZL frame (see CodecRunInfo::reportRank).
    uint64_t reportRank;
};

/**
 * Pipeline scratch of a batch of frames, in block descriptors and sequence
 * slots. Each frame takes the budget of its own content size
 * (`zstdFrameScratchBudget`), and a batch takes the sum of the budgets of its
 * frames.
 */
struct ZstdScratchBudget {
    uint64_t blocks = 0;
    uint64_t seqs   = 0;
    /// Positions of the pointer-jump state: the content size of each frame
    /// that resolves its matches by pointer jumping, rounded up to a multiple
    /// of 4, and at least 4. A frame below the jump minimum of its launch
    /// takes none. A batch without them, or with 2^32 - 4096 or more,
    /// executes its sequences serially.
    uint64_t jumpPositions = 0;

    constexpr ZstdScratchBudget& operator+=(const ZstdScratchBudget& other)
    {
        blocks += other.blocks;
        seqs += other.seqs;
        jumpPositions += other.jumpPositions;
        return *this;
    }
};

/**
 * How the block pipeline of the zstd decoder copies the matches of a launch.
 * The other decode paths always execute the sequences of a frame in order.
 */
enum class ZstdMatchResolution {
    /// One warp per frame executes the sequences of the frame in order. It
    /// takes the least scratch and memory traffic.
    serial,
    /// The default. Each frame of at least kZstdPointerJumpMinBytes content
    /// bytes resolves its matches by pointer jumping: every match byte points
    /// to its source byte, and one kernel follows each pointer chain to its
    /// literal byte and copies that byte, for all bytes of these frames at
    /// the same time. Smaller frames execute serially in the same launch.
    /// This lowers the latency of a call with large zstd frames, and adds
    /// about 4 bytes of scratch per content byte of each jumping frame. A
    /// launch whose jump positions do not fit in 32 bits executes serially
    /// (ZstdScratchBudget::jumpPositions).
    pointerJump,
};

/// The smallest frame, in content bytes, that ZstdMatchResolution::pointerJump
/// resolves by pointer jumping.
constexpr uint64_t kZstdPointerJumpMinBytes = 16 * 1024;

/// A jump minimum that no frame reaches: every frame executes serially.
constexpr uint64_t kZstdNoPointerJump = UINT64_MAX;

/// The jump minimum of @p resolution: the smallest frame, in content bytes,
/// that resolves its matches by pointer jumping.
constexpr uint64_t zstdJumpMinBytes(ZstdMatchResolution resolution)
{
    return resolution == ZstdMatchResolution::pointerJump
            ? kZstdPointerJumpMinBytes
            : kZstdNoPointerJump;
}

/// Decode result of one frame, written by the device.
enum class ZstdFrameStatus : uint32_t {
    ok = 0,
    /// The frame is malformed, or it decodes to a size other than @c dstSize.
    corruption = 1,
    /// The frame header names a dictionary. The GPU decoder has no
    /// dictionaries.
    unsupportedDictionary = 2,
    /// The input is a skippable frame.
    unsupportedSkippableFrame = 3,
    /// The frame header has no content size.
    unsupportedUnknownContentSize = 4,
    /// The window size is larger than libzstd accepts (window log above 31).
    unsupportedWindowSize = 5,
    /// The frame content size differs from @c dstSize.
    contentSizeMismatch = 6,
    /// The input has bytes after the end of the frame.
    trailingBytes = 7,
};

/// Stable name of @p status for logs and test output.
inline const char* zstdFrameStatusName(ZstdFrameStatus status)
{
    switch (status) {
        case ZstdFrameStatus::ok:
            return "ok";
        case ZstdFrameStatus::corruption:
            return "corruption";
        case ZstdFrameStatus::unsupportedDictionary:
            return "unsupportedDictionary";
        case ZstdFrameStatus::unsupportedSkippableFrame:
            return "unsupportedSkippableFrame";
        case ZstdFrameStatus::unsupportedUnknownContentSize:
            return "unsupportedUnknownContentSize";
        case ZstdFrameStatus::unsupportedWindowSize:
            return "unsupportedWindowSize";
        case ZstdFrameStatus::contentSizeMismatch:
            return "contentSizeMismatch";
        case ZstdFrameStatus::trailingBytes:
            return "trailingBytes";
    }
    return "unknown";
}

} // namespace openzl::gpu
