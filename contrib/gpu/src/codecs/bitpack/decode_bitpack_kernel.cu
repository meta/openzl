// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/bitpack/decode_bitpack_kernel.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/bitpack/bitpack.hpp"
#include "contrib/gpu/src/common/cuda_launch.cuh"
#include "contrib/gpu/src/common/mem.cuh"

namespace openzl::gpu {
namespace {

constexpr int kThreads            = 256;
constexpr int kUnroll             = 4;
constexpr uint32_t kMaxGridBlocks = 65535u;

/// Reads the 8-byte aligned word at @p wordAddr with bytes outside
/// `[@p lo, @p hi)` zero-filled. Performs range checks on `uintptr_t` and
/// derives pointers only from @p lo at in-bounds offsets so no out-of-bounds
/// pointer is formed on partial edge words.
__device__ __forceinline__ uint64_t
loadBitpackWordClamped(uintptr_t wordAddr, const uint8_t* lo, const uint8_t* hi)
{
    const uintptr_t loAddr = reinterpret_cast<uintptr_t>(lo);
    const uintptr_t hiAddr = reinterpret_cast<uintptr_t>(hi);
    if (wordAddr >= loAddr && wordAddr <= hiAddr
        && hiAddr - wordAddr >= uintptr_t{ 8 }) {
        return __ldg(
                reinterpret_cast<const uint64_t*>(
                        static_cast<const void*>(lo + (wordAddr - loAddr))));
    }
    uint64_t value = 0;
    for (uintptr_t k = 0; k < uintptr_t{ 8 }; ++k) {
        const uintptr_t addr = wordAddr + k;
        if (addr >= loAddr && addr < hiAddr) {
            value |= static_cast<uint64_t>(loadByte(lo + (addr - loAddr)))
                    << (8u * static_cast<uint32_t>(k));
        }
    }
    return value;
}

__device__ __forceinline__ uint64_t
decodeBitpackDeviceElt(const BitpackRange& slice, size_t eltIdx)
{
    return decodeBitpackEltFrom(
            slice.src_d,
            slice.srcEnd_d,
            slice.bitOffset,
            slice.nbBits,
            eltIdx,
            loadBitpackWordClamped);
}

/// Decodes each slice with one block: every thread reads the one or two
/// aligned 8-byte words covering its element and stores the low eltWidth bytes.
__global__ void decodeBitpackSlicesKernel(
        const BitpackRange* __restrict__ slices,
        uint32_t numSlices)
{
    for (size_t s = blockIdx.x; s < numSlices; s += gridDim.x) {
        const BitpackRange slice = slices[s];
        const size_t n           = slice.nbElts;
        const size_t stride      = blockDim.x;
        const size_t unrollSpan  = static_cast<size_t>(kUnroll - 1) * stride;
        size_t i                 = threadIdx.x;
        if (n > unrollSpan) {
            const size_t limit = n - unrollSpan;
            for (; i < limit; i += static_cast<size_t>(kUnroll) * stride) {
                uint64_t values[kUnroll];
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    values[u] = decodeBitpackDeviceElt(
                            slice, i + static_cast<size_t>(u) * stride);
                }
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const size_t idx = i + static_cast<size_t>(u) * stride;
                    storeBitpackElt(
                            slice.dst_d + idx * slice.eltWidth,
                            slice.eltWidth,
                            values[u]);
                }
            }
        }
        for (; i < n; i += stride) {
            storeBitpackElt(
                    slice.dst_d + i * slice.eltWidth,
                    slice.eltWidth,
                    decodeBitpackDeviceElt(slice, i));
        }
    }
}

} // namespace

cudaError_t bitpackDecodeSlices(
        const BitpackRange* slices_h,
        uint32_t numSlices,
        void* scratch_d,
        size_t scratchBytes,
        cudaStream_t stream) noexcept
{
    if (numSlices == 0u) {
        return cudaSuccess;
    }
    if (slices_h == nullptr || scratch_d == nullptr) {
        return cudaErrorInvalidValue;
    }
    if constexpr (sizeof(size_t) < sizeof(uint64_t)) {
        if (numSlices
            > std::numeric_limits<size_t>::max() / sizeof(BitpackRange)) {
            return cudaErrorInvalidValue;
        }
    }
    const size_t bytes = static_cast<size_t>(numSlices) * sizeof(BitpackRange);
    if (scratchBytes < bytes
        || reinterpret_cast<uintptr_t>(scratch_d) % alignof(BitpackRange)
                != 0u) {
        return cudaErrorInvalidValue;
    }
    auto* const slices_d      = static_cast<BitpackRange*>(scratch_d);
    const cudaError_t copyErr = cudaMemcpyAsync(
            slices_d, slices_h, bytes, cudaMemcpyHostToDevice, stream);
    if (copyErr != cudaSuccess) {
        return copyErr;
    }
    const uint32_t grid = std::min<uint32_t>(numSlices, kMaxGridBlocks);
    return launchKernel(
            decodeBitpackSlicesKernel,
            grid,
            kThreads,
            0,
            stream,
            slices_d,
            numSlices);
}

KernelLaunchInfo bitpackDecodeLaunchInfo()
{
    return launchInfoFor(
            reinterpret_cast<const void*>(decodeBitpackSlicesKernel), kThreads);
}

} // namespace openzl::gpu
