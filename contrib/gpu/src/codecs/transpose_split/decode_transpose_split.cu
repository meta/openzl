// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_staged.cuh"
#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_wide.cuh"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_launch.cuh"

namespace openzl::gpu {
namespace {

constexpr unsigned kWarp = 32;

template <bool Packed2>
__device__ void decode(
        const TransposeSplitDescriptor& descriptor,
        unsigned lane,
        unsigned lanes)
{
    const auto run = transposeSplitRange(descriptor);
    if constexpr (Packed2) {
        const auto* const lo = run.planes_d[0];
        const auto* const hi = run.planes_d[1];
        auto* const dst      = reinterpret_cast<uint16_t*>(run.dst_d);
        for (unsigned elt = lane; elt < descriptor.numElts; elt += lanes) {
            dst[elt] = static_cast<uint16_t>(lo[elt] | (hi[elt] << 8));
        }
    } else {
        const unsigned width = descriptor.numPlanes;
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

struct DescriptorUpload {
    // Fits in the standard 4 KiB CUDA parameter space with the other args.
    uint64_t words[480];
};

__global__ void uploadDescriptorWords(
        uint64_t* dst,
        const __grid_constant__ DescriptorUpload src,
        unsigned words)
{
    for (unsigned i = threadIdx.x; i < words; i += blockDim.x) {
        dst[i] = src.words[i];
    }
}

} // namespace

TransposeSplitLaunch planTransposeSplitLaunch(
        uint32_t count,
        uint8_t flags,
        TransposeSplitSchedule schedule,
        bool staged,
        bool wideStores)
{
    const bool block      = schedule == TransposeSplitSchedule::Block;
    const bool bulkOnly   = (flags & kTransposeNeedsBounded) == 0;
    const bool width8Only = (flags & kTransposeNotWidth8) == 0;
    const bool aligned    = (flags & kTransposeSkewedPlanes) == 0;
    unsigned threads      = kTransposeBlockThreads;
    TransposeSplitPath path;
    if (!staged) {
        path = flags & kTransposeNotPacked2 ? TransposeSplitPath::Bytes
                                            : TransposeSplitPath::Packed2;
    } else if (
            aligned && width8Only && (block || bulkOnly) && wideStores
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
    const uint32_t blocks = count == 0
            ? 0
            : std::min(1 + (count - 1) / ranges, kTransposeMaxBlocks);
    return { path, schedule, blocks, threads, bulkOnly };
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

void uploadCapturedTransposeSplitDescriptors(
        void* dst_d,
        poly::span<const std::byte> src_h,
        cudaStream_t stream)
{
    auto* dst = static_cast<uint64_t*>(dst_d);
    while (!src_h.empty()) {
        DescriptorUpload upload{};
        const size_t bytes = std::min(src_h.size(), sizeof(upload));
        std::memcpy(&upload, src_h.data(), bytes);
        const auto words = static_cast<unsigned>(bytes / sizeof(*dst));
        // CUDA records kernel arguments by value in the graph, unlike the
        // host address in a memcpy node. Scratch stays caller-owned.
        ZL_CUDA_CHECK(launchKernel(
                uploadDescriptorWords,
                1,
                kTransposeBlockThreads,
                0,
                stream,
                dst,
                upload,
                words));
        dst += words;
        src_h = src_h.subspan(bytes);
    }
}

} // namespace openzl::gpu
