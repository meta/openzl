// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime_api.h>

#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_binding.hpp"

namespace openzl::gpu {

inline constexpr uint32_t kTransposeMaxBlocks       = 65535;
inline constexpr unsigned kTransposeBlockThreads    = 128;
inline constexpr size_t kTransposeMaxPlanesPerRange = 8;
inline constexpr size_t kTransposeStageBytes        = 1024;
inline constexpr size_t kTransposeBlockBytes        = 8192;
inline constexpr size_t kTransposeWarpBytes         = 16384;
inline constexpr size_t kTransposeFallbackWarpBytes = 1024;
inline constexpr unsigned kTransposeBlockTileShift  = 4;
inline constexpr size_t kTransposeWideRangeElts =
        (kTransposeBlockBytes << kTransposeBlockTileShift) / 8;

inline bool usesTransposeSplitStaging(size_t width)
{
    return width == 4 || width == 8;
}

enum TransposeSplitFlags : uint8_t {
    kTransposeNotWidth2      = 1u << 0,
    kTransposeNotWidth8      = 1u << 1,
    kTransposeSkewedPlanes   = 1u << 2,
    kTransposeSkewedOutput32 = 1u << 3,
    kTransposeNeedsBounded   = 1u << 4,
    kTransposeNotWidth4      = 1u << 5,
};

/// A descriptor header followed by the device addresses of its byte planes.
/// Each batch uses the same stride, sized to its largest plane group. A wide
/// record can use several ranges writing disjoint bytes of the same records.
struct TransposeSplitDescriptor {
    uint8_t* dst_d;
    uint32_t dstStride;
    uint16_t numElts;
    uint8_t numPlanes;
    uint8_t flags;
};

struct TransposeSplitDescriptors {
    const std::byte* data_d;
    size_t stride;
    uint32_t count;
};

#ifdef __CUDACC__
__device__ __forceinline__ const TransposeSplitDescriptor& transposeSplitAt(
        TransposeSplitDescriptors descriptors,
        size_t i)
{
    return *reinterpret_cast<const TransposeSplitDescriptor*>(
            descriptors.data_d + i * descriptors.stride);
}

__device__ __forceinline__ TransposeSplitRange
transposeSplitRange(const TransposeSplitDescriptor& descriptor)
{
    return { reinterpret_cast<const uint8_t* const*>(&descriptor + 1),
             descriptor.dst_d,
             descriptor.numElts,
             descriptor.numPlanes };
}

/// Split a descriptor between the four warps of a block. Every slice starts
/// on a staging-tile boundary, including in the partial last descriptor.
template <unsigned Width>
__device__ __forceinline__ size_t transposeSplitBlockWarpRange(
        TransposeSplitRange& run,
        unsigned tileShift,
        unsigned warp)
{
    constexpr unsigned tileElts     = kTransposeBlockBytes / Width;
    constexpr unsigned warpTileElts = kTransposeStageBytes / Width;
    constexpr unsigned blockElts = warpTileElts * (kTransposeBlockThreads / 32);
    const unsigned tile          = blockIdx.x & ((1u << tileShift) - 1);
    const size_t tileOffset      = tile * tileElts;
    if (tileOffset >= run.numElts) {
        run.numElts = 0;
        return 0;
    }
    const size_t count    = tileShift == 0
               ? run.numElts
               : min(run.numElts - tileOffset, size_t{ tileElts });
    const size_t warpElts = (count + blockElts - 1) / blockElts * warpTileElts;
    const size_t warpOffset = warp * warpElts;
    if (warpOffset >= count) {
        run.numElts = 0;
        return 0;
    }
    const size_t offset = tileOffset + warpOffset;
    run.numElts         = min(count - warpOffset, warpElts);
    run.dst_d += offset * Width;
    return offset;
}

/// Load four bytes without touching storage before or past the source plane.
__device__ __forceinline__ uint32_t
transposeSplitPlaneWord(const uint8_t* src_d, size_t elt, size_t count)
{
    const auto* ptr_d   = src_d + elt;
    const unsigned skew = reinterpret_cast<uintptr_t>(ptr_d) & 3;
    if (skew == 0) {
        return *reinterpret_cast<const uint32_t*>(ptr_d);
    }
    if (elt >= skew && count - elt >= 8 - skew) {
        const auto* aligned_d = reinterpret_cast<const uint32_t*>(ptr_d - skew);
        return __funnelshift_r(aligned_d[0], aligned_d[1], 8 * skew);
    }
    return uint32_t{ ptr_d[0] } | (uint32_t{ ptr_d[1] } << 8)
            | (uint32_t{ ptr_d[2] } << 16) | (uint32_t{ ptr_d[3] } << 24);
}
#endif

enum class TransposeSplitSchedule { Warp, Block };
enum class TransposeSplitPath { Bytes, Packed2, Staged, Shifted, Wide8 };

struct TransposeSplitLaunch {
    TransposeSplitPath path;
    TransposeSplitSchedule schedule;
    uint32_t blocks;
    unsigned threads;
    bool bulkOnly;
    bool width8;
    unsigned blockTileShift;
};

/// Selects the launch for a descriptor batch. The caller supplies the bitwise
/// OR of the descriptor flags and the device's wide-store capability.
TransposeSplitLaunch planTransposeSplitLaunch(
        uint32_t count,
        uint8_t flags,
        TransposeSplitSchedule schedule,
        unsigned blockTileShift,
        bool wideStores);

TransposeSplitLaunch planDescribedTransposeSplitLaunch(
        const BatchChoices& choices,
        poly::span<const std::byte> descriptors_h,
        bool wideStores);

/// The descriptors and payload buffers must stay valid until decode completes.
void launchTransposeSplit(
        const TransposeSplitLaunch& launch,
        TransposeSplitDescriptors descriptors,
        cudaStream_t stream);

} // namespace openzl::gpu
