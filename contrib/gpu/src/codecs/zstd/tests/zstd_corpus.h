// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

// zstd frames for the CUDA zstd decoder tests and benchmarks: synthetic data
// kinds, libzstd frames with controlled parameters, the zstd streams of real
// OpenZL frames, and a header inspector that counts format features.

namespace openzl::gpu::test {

/// Kinds of synthetic content.
enum class DataKind : int {
    lowEntropyInts,     // little-endian int32 random walk
    text,               // Zipf-distributed pseudo-words
    bf16,               // bf16 bit patterns of N(0, 0.02) values
    highlyCompressible, // long repeats and zero runs
    nearIncompressible, // skewed random bytes, about 7.9 bits per byte
    random,             // uniform random bytes
};

const char* dataKindName(DataKind kind);

/// @returns @p size bytes of @p kind, the same for each @p seed.
std::vector<uint8_t> makeData(DataKind kind, size_t size, uint64_t seed);

/// libzstd compression parameters. The content size is always written unless
/// @c contentSize is false.
struct LibzstdParams {
    int level        = 3;
    bool magicless   = true;
    bool checksum    = false;
    bool contentSize = true;
    /// 0 keeps the libzstd default.
    int windowLog = 0;
    /// Store literals uncompressed, as OpenZL does at decompression level 1.
    bool rawLiterals = false;
    /// Bytes per ZSTD_e_flush call; 0 compresses in one call. Each flush ends
    /// a block, which gives small and many blocks.
    size_t flushEvery = 0;
};

/// Compresses @p size bytes at @p data into one zstd frame.
std::vector<uint8_t>
compressLibzstd(const uint8_t* data, size_t size, const LibzstdParams& params);

/**
 * Decompresses one frame with libzstd into exactly @p contentSize bytes.
 * Ignores content checksums.
 *
 * @returns false if libzstd rejects the frame or the size differs.
 */
bool decompressLibzstd(
        const uint8_t* src,
        size_t srcSize,
        bool magicless,
        size_t contentSize,
        std::vector<uint8_t>& out);

/// One zstd frame and its decompressed content.
struct HostFrame {
    std::vector<uint8_t> frame;
    std::vector<uint8_t> content;
    bool magicless = true;
};

/// @returns @p magiclessFrame with the 4-byte zstd magic number in front.
std::vector<uint8_t> withMagic(const std::vector<uint8_t>& magiclessFrame);

/**
 * Compresses @p data with OpenZL through a zstd graph and returns the zstd
 * frames that OpenZL stored, read back with the reflection API. Each OpenZL
 * zstd stream is `varint(eltWidth)` then a magicless frame; the varint is
 * stripped. @p eltWidth 1 gives a serial input; 2, 4, or 8 a numeric input.
 */
std::vector<HostFrame>
openzlZstdFrames(const std::vector<uint8_t>& data, size_t eltWidth, int level);

/**
 * Compresses bf16 bit patterns with OpenZL float_deconstruct, both outputs
 * going to zstd, and returns the two zstd frames.
 */
std::vector<HostFrame> openzlBf16DeconstructZstdFrames(
        const std::vector<uint8_t>& bf16,
        int level);

/// Header-level format features of zstd frames, for coverage accounting.
struct FrameFeatures {
    uint64_t frames           = 0;
    uint64_t rawBlocks        = 0;
    uint64_t rleBlocks        = 0;
    uint64_t compressedBlocks = 0;
    uint64_t rawLiterals      = 0;
    uint64_t rleLiterals      = 0;
    uint64_t huf1Stream       = 0;
    uint64_t huf4Streams      = 0;
    uint64_t treeless         = 0;
    uint64_t zeroSeqBlocks    = 0;
    uint64_t seqMode[4]       = {}; // predefined, RLE, FSE, repeat; per type
    uint64_t singleSegment    = 0;
    uint64_t windowDescriptor = 0;
    uint64_t checksum         = 0;
    uint64_t multiBlockFrames = 0;
    uint64_t sequences        = 0;
    uint64_t maxBlocksInFrame = 0;
    // Blocks with 1 to 32 sequences and 8 KiB of literals or more; the GPU
    // decoder moves their literals in a separate kernel.
    uint64_t literalHeavyBlocks = 0;

    void add(const FrameFeatures& o);
};

/**
 * Adds the features of one valid frame to @p f. The inspector reads headers
 * and does not validate the frame, so a malformed frame can also return true.
 *
 * @returns false, and leaves @p f unchanged, if a block header or a compressed
 * block runs past @p size, or if a block type is reserved.
 */
bool inspectFrame(
        const uint8_t* src,
        size_t size,
        bool magicless,
        FrameFeatures& f);

} // namespace openzl::gpu::test
