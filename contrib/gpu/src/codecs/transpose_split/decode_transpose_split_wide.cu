// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_wide.cuh"

#include <cstddef>

#include <cuda_pipeline.h>

#include "contrib/gpu/src/common/cuda_launch.cuh"
#include "contrib/gpu/src/common/cuda_target.hpp"

namespace openzl::gpu::detail {
namespace {

constexpr unsigned kWidth         = 8;
constexpr unsigned kWarp          = 32;
constexpr unsigned kFullWarp      = 0xffffffffu;
constexpr unsigned kCopyBytes     = 16;
constexpr unsigned kStoreBytes    = 32;
constexpr unsigned kLaneElts      = kStoreBytes / kWidth;
constexpr unsigned kSliceElts     = kWarp * kLaneElts;
constexpr unsigned kSliceBytes    = kSliceElts * kWidth;
constexpr unsigned kLanesPerRow   = kSliceElts / kCopyBytes;
constexpr unsigned kSlicesPerSlot = 2;
constexpr unsigned kSlotBytes     = kSlicesPerSlot * kSliceBytes;

__device__ __forceinline__ void stageSlice(
        uint8_t* rowPacket,
        const uint8_t* lowPlane_d,
        const uint8_t* highPlane_d)
{
    // Eight lanes copy one contiguous 128-byte row per instruction.
    __pipeline_memcpy_async(rowPacket, lowPlane_d, kCopyBytes);
    __pipeline_memcpy_async(
            rowPacket + kSliceBytes / 2, highPlane_d, kCopyBytes);
}

__device__ __forceinline__ void stageSlot(
        uint8_t* rowPacket,
        const uint8_t* lowPlane_d,
        const uint8_t* highPlane_d,
        size_t remainingSlices)
{
    stageSlice(rowPacket, lowPlane_d, highPlane_d);
    if (remainingSlices >= kSlicesPerSlot) {
        stageSlice(
                rowPacket + kSliceBytes,
                lowPlane_d + kSliceElts,
                highPlane_d + kSliceElts);
    }
    __pipeline_commit();
}

template <unsigned Plane>
__device__ __forceinline__ uint32_t readRow(uint32_t addr)
{
    uint32_t word;
    // Each lane reads four adjacent fields without shared bank conflicts.
    asm volatile("ld.shared.b32 %0, [%1 + %2];"
                 : "=r"(word)
                 : "r"(addr), "n"(Plane * kSliceElts)
                 : "memory");
    return word;
}

template <unsigned FirstPlane>
__device__ __forceinline__ uint4 transposeFourRows(uint32_t addr)
{
    const uint32_t a    = readRow<FirstPlane>(addr);
    const uint32_t b    = readRow<FirstPlane + 1>(addr);
    const uint32_t c    = readRow<FirstPlane + 2>(addr);
    const uint32_t d    = readRow<FirstPlane + 3>(addr);
    const uint32_t ab01 = __byte_perm(a, b, 0x5140);
    const uint32_t cd01 = __byte_perm(c, d, 0x5140);
    const uint32_t ab23 = __byte_perm(a, b, 0x7362);
    const uint32_t cd23 = __byte_perm(c, d, 0x7362);
    return make_uint4(
            __byte_perm(ab01, cd01, 0x5410),
            __byte_perm(ab01, cd01, 0x7632),
            __byte_perm(ab23, cd23, 0x5410),
            __byte_perm(ab23, cd23, 0x7632));
}

__device__ __forceinline__ void writeSlice(uint8_t* dst_d, uint32_t addr)
{
    const uint4 lo = transposeFourRows<0>(addr);
    const uint4 hi = transposeFourRows<4>(addr);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && CUDART_VERSION >= 12090
    // Four independent 8-byte fields per lane, one contiguous 32-byte store.
    asm volatile(
            "{ .reg .b64 a, b, c, d;\n\t"
            "mov.b64 a, {%1, %2};\n\t"
            "mov.b64 b, {%3, %4};\n\t"
            "mov.b64 c, {%5, %6};\n\t"
            "mov.b64 d, {%7, %8};\n\t"
            "st.global.v4.b64 [%0], {a, b, c, d};\n\t"
            "}"
            :
            : "l"(dst_d),
              "r"(lo.x),
              "r"(hi.x),
              "r"(lo.y),
              "r"(hi.y),
              "r"(lo.z),
              "r"(hi.z),
              "r"(lo.w),
              "r"(hi.w)
            : "memory");
#else
    // A build may run PTX compiled for an older architecture on SM100.
    auto* const out_d = reinterpret_cast<uint4*>(dst_d);
    out_d[0]          = make_uint4(lo.x, hi.x, lo.y, hi.y);
    out_d[1]          = make_uint4(lo.z, hi.z, lo.w, hi.w);
#endif
}

__device__ __forceinline__ void decodeSlices(
        uint8_t* tile,
        const uint8_t* lowPlane_d,
        const uint8_t* highPlane_d,
        uint8_t* out_d,
        size_t slices,
        unsigned lane)
{
    const unsigned rowPacket =
            lane / kLanesPerRow * kSliceElts + lane % kLanesPerRow * kCopyBytes;
    auto* const packet = tile + rowPacket;
    const uint32_t row = static_cast<uint32_t>(__cvta_generic_to_shared(tile))
            + lane * kLaneElts;
    unsigned readSlot  = 0;
    unsigned writeSlot = 1;
    stageSlot(packet, lowPlane_d, highPlane_d, slices);
    for (size_t slice = 0; slice < slices; slice += kSlicesPerSlot) {
        const size_t remaining = slices - slice;
        if (remaining > kSlicesPerSlot) {
            const size_t nextElt = (slice + kSlicesPerSlot) * kSliceElts;
            stageSlot(
                    packet + writeSlot * kSlotBytes,
                    lowPlane_d + nextElt,
                    highPlane_d + nextElt,
                    remaining - kSlicesPerSlot);
            __pipeline_wait_prior(1);
        } else {
            __pipeline_wait_prior(0);
        }
        // Copies are per lane; all rows must be ready before any lane reads.
        __syncwarp(kFullWarp);
        auto* const dst_d      = out_d + slice * kSliceBytes;
        const uint32_t address = row + readSlot * kSlotBytes;
        writeSlice(dst_d, address);
        if (remaining >= kSlicesPerSlot) {
            writeSlice(dst_d + kSliceBytes, address + kSliceBytes);
        }
        // Do not let the next copy overwrite data another lane still needs.
        __syncwarp(kFullWarp);
        writeSlot = readSlot;
        readSlot ^= 1;
    }
}

template <bool Block>
__global__ void transposeSplitWide8Kernel(
        TransposeSplitDescriptors descriptors,
        unsigned tileShift)
{
    extern __shared__ __align__(kCopyBytes) uint8_t tiles[];
    const unsigned lane   = threadIdx.x % kWarp;
    const unsigned warp   = threadIdx.x / kWarp;
    const unsigned ranges = Block ? 1 : blockDim.x / kWarp;
    auto* const tile      = tiles + warp * 2 * kSlotBytes;
    const unsigned group  = Block ? blockIdx.x >> tileShift : blockIdx.x;
    const unsigned groups = Block ? gridDim.x >> tileShift : gridDim.x;
    for (size_t i = size_t{ group } * ranges + (Block ? 0 : warp);
         i < descriptors.count;
         i += size_t{ groups } * ranges) {
        auto run = transposeSplitRange(transposeSplitAt(descriptors, i));
        size_t planeOffset = 0;
        if constexpr (Block) {
            planeOffset =
                    transposeSplitBlockWarpRange<kWidth>(run, tileShift, warp);
            if (run.numElts == 0) {
                continue;
            }
        }
        const unsigned plane  = lane / kLanesPerRow;
        const unsigned packet = lane % kLanesPerRow * kCopyBytes;
        const size_t slices   = run.numElts / kSliceElts;
        if (slices != 0) {
            decodeSlices(
                    tile,
                    run.planes_d[plane] + planeOffset + packet,
                    run.planes_d[plane + kWidth / 2] + planeOffset + packet,
                    run.dst_d + lane * kStoreBytes,
                    slices,
                    lane);
        }

        // A partial slice is smaller than a full warp of vector stores.
        auto* const dst_d = reinterpret_cast<uint64_t*>(run.dst_d);
        for (size_t elt = slices * kSliceElts + lane; elt < run.numElts;
             elt += kWarp) {
            uint64_t word = 0;
#pragma unroll
            for (unsigned b = 0; b < kWidth; ++b) {
                word |= uint64_t{ run.planes_d[b][planeOffset + elt] }
                        << (8 * b);
            }
            dst_d[elt] = word;
        }
    }
}

} // namespace

void launchWideTransposeSplit8(
        const TransposeSplitLaunch& launch,
        TransposeSplitDescriptors descriptors,
        cudaStream_t stream)
{
    const bool block = launch.schedule == TransposeSplitSchedule::Block;
    ZL_CUDA_CHECK(launchKernel(
            block ? transposeSplitWide8Kernel<true>
                  : transposeSplitWide8Kernel<false>,
            launch.blocks,
            launch.threads,
            (launch.threads / kWarp) * 2 * kSlotBytes,
            stream,
            descriptors,
            launch.blockTileShift));
}

bool transposeSplitWideBuiltFor(int major, int minor) noexcept
{
#if CUDART_VERSION >= 12090
    return cudaBuildSupportsMinArch(1000, major, minor);
#else
    (void)major;
    (void)minor;
    return false;
#endif
}

} // namespace openzl::gpu::detail
