// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "contrib/gpu/src/codecs/flatpack/decode_flatpack_binding.hpp"
#include "contrib/gpu/src/common/failure_word.cuh"

namespace openzl::gpu::detail {

constexpr unsigned kFlatpackGroupElts     = sizeof(uint32_t);
constexpr unsigned kFlatpackWarpThreads   = 32;
constexpr uint32_t kFlatpackWarpMaxBlocks = 65535;
// Even when grouping two runs per CTA, keep sparse warps independent.
constexpr uint32_t kFlatpackMinGroupedWarpRuns = 2048;
constexpr unsigned kFlatpackTinyRunsPerBlock   = 2;

constexpr unsigned kFlatpackCtaThreads = 64;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000
constexpr unsigned kFlatpackMinCtas = 26;
#else
constexpr unsigned kFlatpackMinCtas = 1024 / kFlatpackCtaThreads;
#endif

__device__ __forceinline__ FlatpackRange flatpackCtaSlice(FlatpackRange run)
{
    // Slice starts remain whole packed bytes and preserve vector alignment.
    // Keep the original trailer and the readable bytes through that trailer.
    constexpr size_t kAlign = 32;
    const unsigned shift    = 31u - __clz(gridDim.y);
    const size_t rounded =
            ((run.numElts + kAlign * gridDim.y - 1) >> shift) & ~(kAlign - 1);
    const size_t sliceElts = max(rounded, kFlatpackCtaMinElts);
    const size_t startElt  = sliceElts * blockIdx.y;
    if (startElt >= run.numElts) {
        run.numElts = 0;
        return run;
    }
    const size_t startByte = startElt / 8 * run.bitsPerIndex;
    run.packed_d += startByte;
    run.packedBytes -= startByte;
    run.dst_d += startElt;
    run.numElts = min(run.numElts - startElt, sliceElts);
    return run;
}

void launchFlatpackRuns(
        const FlatpackRange* descriptors_d,
        uint32_t numDescriptors,
        dim3 grid,
        cudaStream_t stream,
        FlatpackRoute route,
        FailureOutputs failure);

__device__ __forceinline__ void reportFlatpackFailure(
        const FlatpackRange& run,
        FailureOutputs failure)
{
    if (failure.reports_d != nullptr) {
        reportDecodeFailure(
                failure,
                ZL_ErrorCode_corruption,
                run.frameIndex,
                run.reportRank);
    }
}

struct FlatpackWordOutput {
    uint32_t* words;
    size_t head;
    size_t groups;
};

__device__ __forceinline__ FlatpackWordOutput
flatpackWordOutput(const FlatpackRange& run)
{
    const size_t alignHead =
            -reinterpret_cast<uintptr_t>(run.dst_d) & (kFlatpackGroupElts - 1);
    const size_t head = alignHead < run.numElts ? alignHead : run.numElts;
    return { reinterpret_cast<uint32_t*>(run.dst_d + head),
             head,
             (run.numElts - head) / kFlatpackGroupElts };
}

__device__ __forceinline__ bool hasValidFlatpackTrailer(
        const FlatpackRange& run)
{
    return (run.packed_d[run.packedBytes - 1] >> run.trailerBit) == 1;
}

template <typename Alphabet>
__device__ __forceinline__ uint32_t decodeFlatpackWord(
        Alphabet alphabet,
        uint32_t window,
        unsigned bits,
        uint32_t mask)
{
    uint32_t bytes = 0;
#pragma unroll
    for (unsigned j = 0; j < kFlatpackGroupElts; ++j) {
        const auto index = (window >> (j * bits)) & mask;
        bytes |= uint32_t{ alphabet[index] } << (8 * j);
    }
    return bytes;
}

template <typename Alphabet>
__device__ __forceinline__ uint8_t decodeFlatpackByte(
        const FlatpackRange& run,
        Alphabet alphabet,
        size_t i,
        uint32_t mask)
{
    const size_t bit     = i * run.bitsPerIndex;
    const size_t offset  = bit / 8;
    const unsigned shift = bit % 8;
    uint32_t window      = run.packed_d[offset];
    if (shift + run.bitsPerIndex > 8) {
        // A complete crossing index ends before the trailer marker.
        window |= uint32_t{ run.packed_d[offset + 1] } << 8;
    }
    return static_cast<uint8_t>(alphabet[(window >> shift) & mask]);
}

template <typename Alphabet>
__device__ __forceinline__ uint32_t decodeFlatpackGroup(
        const FlatpackRange& run,
        Alphabet alphabet,
        size_t i,
        uint32_t mask)
{
    constexpr unsigned kWordBytes = sizeof(uint32_t);
    const size_t bit              = i * run.bitsPerIndex;
    const size_t offset           = bit / 8;
    const auto* const src         = run.packed_d + offset;
    const unsigned skew    = reinterpret_cast<uintptr_t>(src) % kWordBytes;
    const unsigned shift   = skew * 8 + bit % 8;
    const bool crossesWord = shift + kFlatpackGroupElts * run.bitsPerIndex > 32;

    // Round to containing words only if the reads fit the stream.
    if (offset >= skew
        && run.packedBytes - (offset - skew)
                >= (crossesWord ? 2 : 1) * kWordBytes) {
        const auto* words = reinterpret_cast<const uint32_t*>(src - skew);
        const uint32_t lo = words[0];
        const uint32_t hi = crossesWord ? words[1] : 0u;
        return decodeFlatpackWord(
                alphabet,
                __funnelshift_r(lo, hi, shift),
                run.bitsPerIndex,
                mask);
    }

    uint32_t bytes = 0;
#pragma unroll
    for (unsigned j = 0; j < kFlatpackGroupElts; ++j) {
        bytes |= uint32_t{ decodeFlatpackByte(run, alphabet, i + j, mask) }
                << (8 * j);
    }
    return bytes;
}

template <unsigned Threads, typename Alphabet>
__device__ __forceinline__ void decodeFlatpackRemainder(
        const FlatpackRange& run,
        const FlatpackWordOutput& output,
        Alphabet alphabet,
        uint32_t mask,
        bool validTrailer,
        size_t firstGroup)
{
    const unsigned lane = threadIdx.x % Threads;
    for (size_t group = firstGroup + lane; group < output.groups;
         group += Threads) {
        const size_t i = output.head + group * kFlatpackGroupElts;
        // CUDA's little-endian store writes the four bytes in order.
        output.words[group] =
                validTrailer ? decodeFlatpackGroup(run, alphabet, i, mask) : 0u;
    }
    const size_t tail = output.head + output.groups * kFlatpackGroupElts;
    if (lane < output.head + (run.numElts - tail)) {
        const size_t i =
                lane < output.head ? lane : tail + (lane - output.head);
        run.dst_d[i] =
                validTrailer ? decodeFlatpackByte(run, alphabet, i, mask) : 0;
    }
}

} // namespace openzl::gpu::detail
