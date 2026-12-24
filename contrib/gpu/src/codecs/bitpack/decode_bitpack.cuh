// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime_api.h>

#include "contrib/gpu/src/codecs/bitpack/decode_bitpack_binding.hpp"

namespace openzl::gpu {

enum class BitpackRoute {
    Warp,
    DirectU8Warp,
    StagedU32Warp,
    Block,
    DirectU8Block,
    StagedU32Block
};

constexpr bool isBitpackWarp(BitpackRoute route)
{
    return route == BitpackRoute::Warp || route == BitpackRoute::DirectU8Warp
            || route == BitpackRoute::StagedU32Warp;
}

constexpr size_t kBitpackDefaultChunkBytes = 4 * 1024;
constexpr size_t kBitpackPacketChunkBytes  = 16 * 1024;

constexpr bool canUseInterleavedBitpack(unsigned width, unsigned bits)
{
    return (width == 1 || width == 2 || width == 4 || width == 8) && bits >= 1
            && bits <= 31 && bits < width * 8;
}

constexpr bool usesStagedBytePackets(unsigned width, unsigned bits)
{
    return width == 1 && (bits == 2 || bits == 5 || bits == 7);
}

// A format describes the staged packet kernel for an ordinary CTA wave.
// Copies and dedicated routes do not use this selector.
constexpr unsigned stagedPacketFormat(unsigned width, unsigned bits)
{
    const bool numeric =
            (width == 4 || width == 8) && bits != 0 && bits < width * 8;
    return numeric || usesStagedBytePackets(width, bits) ? (width << 7) | bits
                                                         : 0;
}

constexpr unsigned stagedPacketWidth(unsigned format)
{
    return format >> 7;
}

constexpr unsigned stagedPacketBits(unsigned format)
{
    return format & 127;
}

// A dense batch shares its packed field width and tile geometry. Keep
// them independent so both decoding and copying use the same scheduler.
struct BitpackUniform {
    enum class Shape : uint8_t { None, Short32, Short128, Long, LongWithEdges };

    Shape shape   = Shape::None;
    unsigned bits = 0;

    constexpr bool hasEdges() const
    {
        return shape == Shape::LongWithEdges;
    }

    constexpr bool compact() const
    {
        return shape != Shape::None && !hasEdges();
    }

    constexpr bool operator==(BitpackUniform other) const
    {
        return shape == other.shape && bits == other.bits;
    }
};

struct alignas(16) BitpackPlanes {
    const uint8_t* src_d;
    uint8_t* dst_d;
};

// A staged packet launch shares its format across all bounded CTA tiles.
struct BitpackPacketTile {
    const uint8_t* src_d;
    uint8_t* dst_d;
    uint32_t srcBytes;
    uint32_t elts;

    __host__ __device__ BitpackRange range(unsigned width, unsigned bits) const
    {
        return { src_d, dst_d, srcBytes, elts, width, bits };
    }
};

inline BitpackPacketTile bitpackPacketTile(const BitpackRange& range)
{
    // The staged CTA route tiles both extents well below the count limits.
    return { range.src_d,
             range.dst_d,
             static_cast<uint32_t>(range.srcBytes),
             static_cast<uint32_t>(range.nbElts) };
}

// A dense Int33 tile in a wave that contains partial groups. The group
// flag is set only when all following tiles fit in the same original run.
struct BitpackInt33Tile {
    const uint8_t* src_d;
    uint8_t* dst_d;
    uint32_t elts;
    uint32_t wholeGroup;
};

__host__ __device__ constexpr unsigned uniformBlockElements(unsigned bits)
{
    return bits == 33 ? 256 : 512;
}

constexpr unsigned kBitpackInt33BulkTiles = 4;
constexpr unsigned kBitpackDenseWarpRuns  = 4096;
constexpr unsigned kBitpackBulkBlockTiles = 16384;

constexpr unsigned uniformBlockGroup(unsigned bits)
{
    return bits == 33 ? kBitpackInt33BulkTiles : 1;
}

void launchDenseU64Bitpack(
        BitpackUniform layout,
        const BitpackPlanes* planes_d,
        uint32_t count,
        cudaStream_t stream);

void launchDenseU64BitpackWithEdges(
        BitpackUniform layout,
        const void* tiles_d,
        uint32_t count,
        cudaStream_t stream);

// Split complete units nearly evenly; the last chunk also gets any
// fractional unit. The same rule can subdivide a CTA's work among its warps.
__host__ __device__ inline size_t
bitpackChunkStart(size_t elts, size_t unit, size_t chunks, size_t index)
{
    if (index == chunks) {
        return elts;
    }
    const size_t units = elts / unit;
    const size_t extra = units % chunks;
    return (index * (units / chunks) + (index < extra ? index : extra)) * unit;
}

// Every partition start is a multiple of eight elements, so no chunk
// shares a byte with its neighbors, even for odd packed widths.
__host__ __device__ inline BitpackRange
bitpackSubrange(const BitpackRange& range, size_t first, size_t end)
{
    const size_t count = end - first;
    const size_t bits  = count * range.nbBits;
    return {
        range.src_d + (first / 8) * range.nbBits,
        range.dst_d + first * range.eltWidth,
        bits / 8 + (bits % 8 != 0),
        count,
        range.eltWidth,
        range.nbBits,
    };
}

/// A run stays on its own route regardless of its neighbors. A long run
/// gets at least two CTA descriptors; starts preserve its alignment and
/// packed byte phase. The small sizes below are decoded bytes.
class BitpackTiles {
   public:
    BitpackTiles(size_t elts, unsigned width, unsigned bits) : elts_(elts)
    {
        if (elts == 0) {
            return;
        }
        count_                 = 1;
        const bool directU8    = width == 1 && bits == 3;
        const bool stagedU32   = width == 4 && bits == 17;
        const bool fullWidth   = bits == width * 8;
        const size_t warpBytes = stagedU32
                ? 8192
                : (fullWidth ? 4096 : (width == 1 && !directU8 ? 1024 : 2048));
        if (elts <= warpBytes / width) {
            // The packet formats can amortize vector work within a warp
            // without dedicating an entire CTA to these runs.
            if (directU8 && elts >= 512) {
                route_ = BitpackRoute::DirectU8Warp;
            } else if (stagedU32 && elts >= 482) {
                route_ = BitpackRoute::StagedU32Warp;
            }
            return;
        }
        route_              = directU8   ? BitpackRoute::DirectU8Block
                             : stagedU32 ? BitpackRoute::StagedU32Block
                                         : BitpackRoute::Block;
        unit_               = stagedU32 ? 256 : 128;
        const size_t target = ((directU8 || stagedU32)
                                       ? kBitpackPacketChunkBytes
                                       : (bits > 32 && !fullWidth
                                                  ? 2048
                                                  : kBitpackDefaultChunkBytes))
                / width;
        const size_t tiles = 1 + (elts - 1) / target;
        count_             = tiles < 2 ? 2 : tiles;
    }

    BitpackRoute route() const
    {
        return route_;
    }

    size_t size() const
    {
        return count_;
    }

    BitpackRange at(const BitpackRange& range, size_t tile) const
    {
        if (count_ == 1) {
            return range;
        }
        return bitpackSubrange(
                range,
                bitpackChunkStart(elts_, unit_, count_, tile),
                bitpackChunkStart(elts_, unit_, count_, tile + 1));
    }

   private:
    size_t elts_;
    size_t unit_        = 0;
    size_t count_       = 0;
    BitpackRoute route_ = BitpackRoute::Warp;
};

/// Classifies validated host descriptors for one launch. The CUDA adapter and
/// the standalone benchmark use the same selector. Empty runs are ignored.
class BitpackLaunch {
   public:
    explicit BitpackLaunch(BitpackRoute route, bool interleaved = true)
            : route_(route), interleaved_(interleaved)
    {
    }

    void addRun(const BitpackRange& run);

    /// The descriptors and their disjoint input and output regions must
    /// remain accessible on the device until stream work completes. No
    /// padding or particular input/output alignment is required.
    void launch(const BitpackRange* runs_d, uint32_t count, cudaStream_t stream)
            const;

   private:
    BitpackRoute route_;
    bool alignedInput_  = true;
    bool alignedOutput_ = true;
    bool shiftedOutput_ = false;
    bool interleaved_   = true;
};

} // namespace openzl::gpu
