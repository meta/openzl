// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/delta/decode_delta.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include <cub/block/block_scan.cuh>

#include "contrib/gpu/src/common/cuda_launch.cuh"

namespace openzl::gpu {
namespace {

constexpr int kThreads      = 128;
constexpr uint32_t kMaxGrid = 65535;

template <typename T>
__device__ __forceinline__ bool alignedFor(const void* ptr)
{
    return reinterpret_cast<uintptr_t>(ptr) % alignof(T) == 0;
}

template <typename T>
__device__ __forceinline__ T loadValue(const uint8_t* src, bool aligned)
{
    if (aligned) {
        return *reinterpret_cast<const T*>(src);
    }
    // Read exactly these bytes, including for a skewed stream with no padding.
    T value;
    memcpy(&value, src, sizeof(T));
    return value;
}

template <typename T>
__device__ __forceinline__ void storeValue(uint8_t* dst, T value, bool aligned)
{
    if (aligned) {
        *reinterpret_cast<T*>(dst) = value;
    } else {
        memcpy(dst, &value, sizeof(T));
    }
}

template <typename T>
__device__ void decodeDeltaRange(const DeltaRange& run)
{
    // Unsigned addition and truncation implement the wire format's modular
    // arithmetic, including wraparound at both 32 and 64 bits.
    using Sum  = std::conditional_t<sizeof(T) == 8, uint64_t, uint32_t>;
    using Scan = cub::BlockScan<Sum, kThreads, cub::BLOCK_SCAN_WARP_SCANS>;
    __shared__ typename Scan::TempStorage scanStorage;

    const bool srcAligned = alignedFor<T>(run.src);
    const bool dstAligned = alignedFor<T>(run.dst);
    const uint8_t* src    = run.src;
    uint8_t* dst          = run.dst;
    size_t remaining      = run.nbElts;
    Sum carry             = 0;
    if (run.firstInHeader) {
        carry = static_cast<Sum>(run.firstValue);
        if (threadIdx.x == 0) {
            storeValue(dst, static_cast<T>(carry), dstAligned);
        }
        dst += sizeof(T);
        --remaining;
    }
    // Legacy runs scan the seed along with the deltas, starting from zero.
    while (remaining != 0) {
        const size_t lane = threadIdx.x;
        const Sum delta   = lane < remaining
                  ? loadValue<T>(src + lane * sizeof(T), srcAligned)
                  : 0;
        Sum prefix, tileTotal;
        Scan(scanStorage).InclusiveSum(delta, prefix, tileTotal);
        if (lane < remaining) {
            storeValue(
                    dst + lane * sizeof(T),
                    static_cast<T>(carry + prefix),
                    dstAligned);
        }
        // All threads must finish with scan storage before the next tile/run.
        __syncthreads();
        if (remaining <= kThreads) {
            break;
        }
        carry += tileTotal;
        remaining -= kThreads;
        src += kThreads * sizeof(T);
        dst += kThreads * sizeof(T);
    }
}

__global__ void decodeDeltaKernel(const DeltaRange* runs, uint32_t count)
{
    for (size_t i = blockIdx.x; i < count; i += gridDim.x) {
        const DeltaRange run = runs[i];
        if (run.nbElts == 0) {
            continue;
        }
        switch (run.eltWidth) {
            case 1:
                decodeDeltaRange<uint8_t>(run);
                break;
            case 2:
                decodeDeltaRange<uint16_t>(run);
                break;
            case 4:
                decodeDeltaRange<uint32_t>(run);
                break;
            case 8:
                decodeDeltaRange<uint64_t>(run);
                break;
        }
    }
}

} // namespace

void launchDeltaRuns(
        const DeltaRange* runs_d,
        uint32_t count,
        cudaStream_t stream)
{
    if (count != 0) {
        ZL_CUDA_CHECK(launchKernel(
                decodeDeltaKernel,
                std::min(count, kMaxGrid),
                kThreads,
                0,
                stream,
                runs_d,
                count));
    }
}

} // namespace openzl::gpu
