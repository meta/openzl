// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_staged.cuh"
#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_wide.cuh"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_launch.cuh"

namespace openzl::gpu {
namespace {

constexpr unsigned kWarp = 32;

template <bool Aligned>
__device__ __forceinline__ uint2
loadPlanePair(const uint8_t* src_d, unsigned elt, unsigned count)
{
    if constexpr (Aligned) {
        return *reinterpret_cast<const uint2*>(src_d + elt);
    } else {
        return { transposeSplitPlaneWord(src_d, elt, count),
                 transposeSplitPlaneWord(src_d, elt + 4, count) };
    }
}

template <bool Aligned>
__device__ __forceinline__ void
decodePackedPairs(TransposeSplitRange run, unsigned lane, unsigned lanes)
{
    const auto* const lo_d = run.planes_d[0];
    const auto* const hi_d = run.planes_d[1];
    const auto count       = static_cast<unsigned>(run.numElts);
    auto* const dst_d      = reinterpret_cast<uint4*>(run.dst_d);
    for (unsigned vec = lane; vec < count / 8; vec += lanes) {
        const auto lo = loadPlanePair<Aligned>(lo_d, vec * 8, count);
        const auto hi = loadPlanePair<Aligned>(hi_d, vec * 8, count);
        dst_d[vec]    = make_uint4(
                __byte_perm(lo.x, hi.x, 0x5140),
                __byte_perm(lo.x, hi.x, 0x7362),
                __byte_perm(lo.y, hi.y, 0x5140),
                __byte_perm(lo.y, hi.y, 0x7362));
    }
}

__device__ __forceinline__ void
decodePacked2(TransposeSplitRange run, unsigned lane, unsigned lanes)
{
    const auto count       = static_cast<unsigned>(run.numElts);
    const auto* const lo_d = run.planes_d[0];
    const auto* const hi_d = run.planes_d[1];
    if (reinterpret_cast<uintptr_t>(run.dst_d) % alignof(uint16_t) != 0) {
        for (unsigned elt = lane; elt < count; elt += lanes) {
            run.dst_d[2 * elt]     = lo_d[elt];
            run.dst_d[2 * elt + 1] = hi_d[elt];
        }
        return;
    }
    auto* const dst_d = reinterpret_cast<uint16_t*>(run.dst_d);
    unsigned first    = 0;
    if (reinterpret_cast<uintptr_t>(dst_d) % alignof(uint4) == 0) {
        const auto addresses = reinterpret_cast<uintptr_t>(lo_d)
                | reinterpret_cast<uintptr_t>(hi_d);
        if (addresses % alignof(uint2) == 0) {
            decodePackedPairs<true>(run, lane, lanes);
        } else {
            decodePackedPairs<false>(run, lane, lanes);
        }
        first = count / 8 * 8;
    }
    for (unsigned elt = first + lane; elt < count; elt += lanes) {
        dst_d[elt] = static_cast<uint16_t>(lo_d[elt] | (hi_d[elt] << 8));
    }
}

__device__ __forceinline__ void
decodePacked4(TransposeSplitRange run, unsigned lane, unsigned lanes)
{
    const auto count = static_cast<unsigned>(run.numElts);
    const auto* a_d  = run.planes_d[0];
    const auto* b_d  = run.planes_d[1];
    const auto* c_d  = run.planes_d[2];
    const auto* d_d  = run.planes_d[3];
    auto* vec_d      = reinterpret_cast<uint4*>(run.dst_d);
    for (unsigned vec = lane; vec < count / 4; vec += lanes) {
        const unsigned elt = vec * 4;
        const auto a       = transposeSplitPlaneWord(a_d, elt, count);
        const auto b       = transposeSplitPlaneWord(b_d, elt, count);
        const auto c       = transposeSplitPlaneWord(c_d, elt, count);
        const auto d       = transposeSplitPlaneWord(d_d, elt, count);
        const auto ab01    = __byte_perm(a, b, 0x5140);
        const auto cd01    = __byte_perm(c, d, 0x5140);
        const auto ab23    = __byte_perm(a, b, 0x7362);
        const auto cd23    = __byte_perm(c, d, 0x7362);
        vec_d[vec]         = make_uint4(
                __byte_perm(ab01, cd01, 0x5410),
                __byte_perm(ab01, cd01, 0x7632),
                __byte_perm(ab23, cd23, 0x5410),
                __byte_perm(ab23, cd23, 0x7632));
    }
    auto* dst_d = reinterpret_cast<uint32_t*>(run.dst_d);
    for (unsigned elt = count / 4 * 4 + lane; elt < count; elt += lanes) {
        dst_d[elt] = uint32_t{ a_d[elt] } | uint32_t{ b_d[elt] } << 8
                | uint32_t{ c_d[elt] } << 16 | uint32_t{ d_d[elt] } << 24;
    }
}

__device__ __forceinline__ void
decodePacked3(TransposeSplitRange run, unsigned lane, unsigned lanes)
{
    const auto count = static_cast<unsigned>(run.numElts);
    const auto* a_d  = run.planes_d[0];
    const auto* b_d  = run.planes_d[1];
    const auto* c_d  = run.planes_d[2];
    unsigned first   = 0;
    if (reinterpret_cast<uintptr_t>(run.dst_d) % alignof(uint32_t) == 0) {
        auto* const words_d = reinterpret_cast<uint32_t*>(run.dst_d);
        for (unsigned vec = lane; vec < count / 4; vec += lanes) {
            const unsigned elt   = vec * 4;
            const auto a         = transposeSplitPlaneWord(a_d, elt, count);
            const auto b         = transposeSplitPlaneWord(b_d, elt, count);
            const auto c         = transposeSplitPlaneWord(c_d, elt, count);
            const auto ab01      = __byte_perm(a, b, 0x5140);
            const auto ab23      = __byte_perm(a, b, 0x7362);
            const auto middle    = __byte_perm(ab01, ab23, 0x5433);
            words_d[3 * vec]     = __byte_perm(ab01, c, 0x2410);
            words_d[3 * vec + 1] = __byte_perm(middle, c, 0x3250);
            words_d[3 * vec + 2] = __byte_perm(ab23, c, 0x7326);
        }
        first = count / 4 * 4;
    }
    for (unsigned elt = first + lane; elt < count; elt += lanes) {
        run.dst_d[3 * elt]     = a_d[elt];
        run.dst_d[3 * elt + 1] = b_d[elt];
        run.dst_d[3 * elt + 2] = c_d[elt];
    }
}

template <bool Packed2>
__device__ void decode(
        const TransposeSplitDescriptor& descriptor,
        unsigned lane,
        unsigned lanes)
{
    const auto run = transposeSplitRange(descriptor);
    if constexpr (Packed2) {
        decodePacked2(run, lane, lanes);
    } else {
        if ((descriptor.flags & kTransposeNotWidth2) == 0) {
            decodePacked2(run, lane, lanes);
            return;
        }
        if ((descriptor.flags & kTransposeNotWidth4) == 0
            && reinterpret_cast<uintptr_t>(run.dst_d) % alignof(uint4) == 0) {
            decodePacked4(run, lane, lanes);
            return;
        }
        const unsigned width = descriptor.numPlanes;
        if (width == 3 && descriptor.dstStride == 3) {
            decodePacked3(run, lane, lanes);
            return;
        }
        const unsigned bytes = descriptor.numElts * width;
        // Neighboring lanes write neighboring bytes within a plane group.
        for (unsigned byte = lane; byte < bytes; byte += lanes) {
            const unsigned elt   = byte / width;
            const unsigned plane = byte - elt * width;
            const size_t out     = descriptor.dstStride == width
                        ? byte
                        : size_t{ elt } * descriptor.dstStride + plane;
            run.dst_d[out]       = run.planes_d[plane][elt];
        }
    }
}

template <bool Block, bool Packed2>
__global__ void transposeSplitKernel(TransposeSplitDescriptors descriptors)
{
    constexpr unsigned lanes  = Block ? kTransposeBlockThreads : kWarp;
    constexpr unsigned ranges = kTransposeBlockThreads / lanes;
    for (size_t i = size_t{ blockIdx.x } * ranges + threadIdx.x / lanes;
         i < descriptors.count;
         i += size_t{ gridDim.x } * ranges) {
        decode<Packed2>(
                transposeSplitAt(descriptors, i), threadIdx.x % lanes, lanes);
    }
}

} // namespace

TransposeSplitLaunch planTransposeSplitLaunch(
        uint32_t count,
        uint8_t flags,
        TransposeSplitSchedule schedule,
        unsigned blockTileShift,
        bool wideStores)
{
    const bool block      = schedule == TransposeSplitSchedule::Block;
    const bool bulkOnly   = (flags & kTransposeNeedsBounded) == 0;
    const bool width8Only = (flags & kTransposeNotWidth8) == 0;
    const bool staged     = width8Only || (flags & kTransposeNotWidth4) == 0;
    const bool aligned    = (flags & kTransposeSkewedPlanes) == 0;
    unsigned threads      = kTransposeBlockThreads;
    TransposeSplitPath path;
    if (!staged) {
        path = flags & kTransposeNotWidth2 ? TransposeSplitPath::Bytes
                                           : TransposeSplitPath::Packed2;
    } else if (
            aligned && width8Only && wideStores
            && (flags & kTransposeSkewedOutput32) == 0) {
        path    = TransposeSplitPath::Wide8;
        threads = block ? kTransposeBlockThreads : 64;
    } else {
        path = aligned ? TransposeSplitPath::Staged
                       : TransposeSplitPath::Shifted;
        threads =
                block || (aligned && width8Only) ? kTransposeBlockThreads : 64;
    }
    const unsigned ranges = block ? 1 : threads / kWarp;
    const unsigned shift  = block && width8Only
             ? std::min(blockTileShift, kTransposeBlockTileShift)
             : 0;
    const uint32_t blocks = count == 0
            ? 0
            : std::min(1 + (count - 1) / ranges, kTransposeMaxBlocks >> shift)
                    << shift;
    return { path, schedule, blocks, threads, bulkOnly, width8Only, shift };
}

void launchTransposeSplit(
        const TransposeSplitLaunch& launch,
        TransposeSplitDescriptors descriptors,
        cudaStream_t stream)
{
    if (launch.blocks == 0) {
        return;
    }
    const bool block = launch.schedule == TransposeSplitSchedule::Block;
    switch (launch.path) {
        case TransposeSplitPath::Bytes:
        case TransposeSplitPath::Packed2: {
            const bool packed = launch.path == TransposeSplitPath::Packed2;
            const auto kernel = block
                    ? (packed ? transposeSplitKernel<true, true>
                              : transposeSplitKernel<true, false>)
                    : (packed ? transposeSplitKernel<false, true>
                              : transposeSplitKernel<false, false>);
            ZL_CUDA_CHECK(launchKernel(
                    kernel,
                    launch.blocks,
                    launch.threads,
                    0,
                    stream,
                    descriptors));
            return;
        }
        case TransposeSplitPath::Staged:
        case TransposeSplitPath::Shifted:
            detail::launchStagedTransposeSplit(launch, descriptors, stream);
            return;
        case TransposeSplitPath::Wide8:
            detail::launchWideTransposeSplit8(launch, descriptors, stream);
            return;
    }
}

} // namespace openzl::gpu
