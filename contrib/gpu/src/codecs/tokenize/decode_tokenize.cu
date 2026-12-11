// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/tokenize/decode_tokenize.cuh"

#include <cstddef>
#include <cstdint>

#include "contrib/gpu/src/common/cuda_error.cuh"

namespace openzl::gpu {
namespace {

constexpr uint32_t kWarpSize      = 32;
constexpr uint32_t kThreads       = 128;
constexpr uint32_t kWarpsPerBlock = kThreads / kWarpSize;

// Stored numeric streams can start at any byte offset. Read exactly one
// little-endian index without assuming alignment or padding.
__device__ uint64_t loadIndex(const uint8_t* src, size_t width)
{
    uint64_t index = 0;
    for (size_t byte = 0; byte < width; ++byte) {
        index |= uint64_t{ src[byte] } << (8 * byte);
    }
    return index;
}

__global__ void decodeTokenizeRuns(const TokenizeRange* runs, uint32_t numRuns)
{
    const size_t runIndex =
            size_t{ blockIdx.x } * kWarpsPerBlock + threadIdx.x / kWarpSize;
    if (runIndex >= numRuns) {
        return;
    }

    const TokenizeRange run = runs[runIndex];
    for (size_t i = threadIdx.x % kWarpSize; i < run.nbElts;) {
        const uint64_t index =
                loadIndex(run.indices + i * run.indexWidth, run.indexWidth);
        // Match the CPU decoder: invalid indices select dictionary entry zero.
        const size_t entry       = index < run.alphabetSize ? index : 0;
        const uint8_t* const src = run.alphabet + entry * run.eltWidth;
        uint8_t* const dst       = run.dst + i * run.eltWidth;
        for (size_t byte = 0; byte < run.eltWidth; ++byte) {
            dst[byte] = src[byte];
        }
        if (run.nbElts - i <= kWarpSize) {
            break;
        }
        i += kWarpSize;
    }
}

} // namespace

void launchTokenizeRuns(
        const TokenizeRange* runs_d,
        uint32_t numRuns,
        cudaStream_t stream)
{
    if (numRuns == 0) {
        return;
    }
    const uint32_t blocks = 1 + (numRuns - 1) / kWarpsPerBlock;
    ZL_CUDA_CHECK(launchKernel(
            decodeTokenizeRuns, blocks, kThreads, 0, stream, runs_d, numRuns));
}

KernelLaunchInfo tokenizeDecodeLaunchInfo()
{
    return launchInfoFor(
            reinterpret_cast<const void*>(decodeTokenizeRuns), kThreads);
}

} // namespace openzl::gpu
