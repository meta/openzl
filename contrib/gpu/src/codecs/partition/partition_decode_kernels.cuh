// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "contrib/gpu/src/codecs/partition/partition_decode_device.cuh"
#include "contrib/gpu/src/common/failure_word.cuh"
#include "openzl/codecs/zl_partition.h"
#include "openzl/zl_errors_types.h"

namespace openzl::gpu::partition_detail {

// ---------------------------------------------------------------------------
// Small-run CUDA kernels
// ---------------------------------------------------------------------------

template <typename OutT, int kPresetMode>
__global__
__launch_bounds__(kSmallThreads) void decodePartitionSmallPresetKernel(
        const PartitionRunHeader* __restrict__ headers,
        const uint32_t* __restrict__ slotOffsets,
        uint32_t uniformStride,
        uint32_t numRuns,
        FailureOutputs failure)
{
    const uint32_t lane   = threadIdx.x & (kWarpSize - 1u);
    const uint32_t warpId = threadIdx.x >> 5;
    const uint64_t warpsPerGrid =
            static_cast<uint64_t>(gridDim.x) * kSmallWarpsPerBlock;
    const uint64_t globalWarp =
            static_cast<uint64_t>(blockIdx.x) * kSmallWarpsPerBlock + warpId;

    for (uint64_t r = globalWarp; r < numRuns; r += warpsPerGrid) {
        const uint32_t slot          = slotOffsets != nullptr
                         ? slotOffsets[r]
                         : static_cast<uint32_t>(r) * uniformStride;
        const PartitionRunHeader run = headers[slot];
        uint64_t carryBits           = 0;
        const bool runHasOob = decodeSmallRunLoop<OutT, kPresetMode, true>(
                run, nullptr, nullptr, lane, carryBits);
        reportSmallRunOutcome(run, runHasOob, carryBits, lane, failure);
    }
}

template <typename OutT, bool kMaxBitsLe32>
__global__
__launch_bounds__(kSmallThreads) void decodePartitionSmallCustomKernel(
        const PartitionRunHeader* __restrict__ headers,
        const uint32_t* __restrict__ slotOffsets,
        uint32_t uniformStride,
        uint32_t numRuns,
        FailureOutputs failure)
{
    const uint32_t lane   = threadIdx.x & (kWarpSize - 1u);
    const uint32_t warpId = threadIdx.x >> 5;
    const uint64_t warpsPerGrid =
            static_cast<uint64_t>(gridDim.x) * kSmallWarpsPerBlock;
    const uint64_t globalWarp =
            static_cast<uint64_t>(blockIdx.x) * kSmallWarpsPerBlock + warpId;

    for (uint64_t r = globalWarp; r < numRuns; r += warpsPerGrid) {
        const uint32_t slot                    = slotOffsets != nullptr
                                   ? slotOffsets[r]
                                   : static_cast<uint32_t>(r) * uniformStride;
        const PartitionRunHeader* const runPtr = headers + slot;
        const PartitionRunHeader run           = *runPtr;
        uint64_t carryBits                     = 0;
        bool runHasOob                         = false;
        if (run.preset >= 0) {
            runHasOob = decodeSmallRunLoop<OutT, 3, true>(
                    run, nullptr, nullptr, lane, carryBits);
        } else {
            runHasOob = decodeSmallRunLoop<OutT, -1, kMaxBitsLe32>(
                    run,
                    customBasesPtr<OutT>(runPtr),
                    customBitsPtr<OutT>(runPtr),
                    lane,
                    carryBits);
        }
        reportSmallRunOutcome(run, runHasOob, carryBits, lane, failure);
    }
}

template <typename OutT>
__device__ __forceinline__ void decodeSmallRunMixedTyped(
        const PartitionRunHeader* runPtr,
        const PartitionRunHeader& run,
        uint32_t lane,
        FailureOutputs failure)
{
    uint64_t carryBits = 0;
    bool runHasOob     = false;
    if (run.preset >= 0) {
        runHasOob = decodeSmallRunLoop<OutT, 3, true>(
                run, nullptr, nullptr, lane, carryBits);
    } else if (run.maxBits <= 32u) {
        runHasOob = decodeSmallRunLoop<OutT, -1, true>(
                run,
                customBasesPtr<OutT>(runPtr),
                customBitsPtr<OutT>(runPtr),
                lane,
                carryBits);
    } else {
        runHasOob = decodeSmallRunLoop<OutT, -1, false>(
                run,
                customBasesPtr<OutT>(runPtr),
                customBitsPtr<OutT>(runPtr),
                lane,
                carryBits);
    }
    reportSmallRunOutcome(run, runHasOob, carryBits, lane, failure);
}

static __global__
__launch_bounds__(kSmallThreads) void decodePartitionSmallMixedKernel(
        const PartitionRunHeader* __restrict__ headers,
        const uint32_t* __restrict__ slotOffsets,
        uint32_t uniformStride,
        uint32_t numRuns,
        FailureOutputs failure)
{
    const uint32_t lane   = threadIdx.x & (kWarpSize - 1u);
    const uint32_t warpId = threadIdx.x >> 5;
    const uint64_t warpsPerGrid =
            static_cast<uint64_t>(gridDim.x) * kSmallWarpsPerBlock;
    const uint64_t globalWarp =
            static_cast<uint64_t>(blockIdx.x) * kSmallWarpsPerBlock + warpId;

    for (uint64_t r = globalWarp; r < numRuns; r += warpsPerGrid) {
        const uint32_t slot                    = slotOffsets != nullptr
                                   ? slotOffsets[r]
                                   : static_cast<uint32_t>(r) * uniformStride;
        const PartitionRunHeader* const runPtr = headers + slot;
        const PartitionRunHeader run           = *runPtr;

        switch (run.eltWidth) {
            case 1:
                decodeSmallRunMixedTyped<uint8_t>(runPtr, run, lane, failure);
                break;
            case 2:
                decodeSmallRunMixedTyped<uint16_t>(runPtr, run, lane, failure);
                break;
            case 4:
                decodeSmallRunMixedTyped<uint32_t>(runPtr, run, lane, failure);
                break;
            case 8:
                decodeSmallRunMixedTyped<uint64_t>(runPtr, run, lane, failure);
                break;
            default:
                break;
        }
    }
}

// ---------------------------------------------------------------------------
// Large-run 3-phase CUDA kernels
// ---------------------------------------------------------------------------

template <int kPresetMode>
__device__ __forceinline__ void countWord4(
        uint32_t w,
        int preset,
        uint32_t numParts,
        const uint8_t* __restrict__ sBits,
        uint32_t& localSum,
        uint32_t& localOob)
{
    const uint32_t k0 = w & 0xFFu;
    const uint32_t k1 = (w >> 8) & 0xFFu;
    const uint32_t k2 = (w >> 16) & 0xFFu;
    const uint32_t k3 = w >> 24;
    if (numParts < 256u
        && ((k0 >= numParts) | (k1 >= numParts) | (k2 >= numParts)
            | (k3 >= numParts))) {
        localOob = 1u;
    } else if constexpr (kPresetMode >= 0 && kPresetMode < 3) {
        localSum += presetBitsStatic<kPresetMode>(k0)
                + presetBitsStatic<kPresetMode>(k1)
                + presetBitsStatic<kPresetMode>(k2)
                + presetBitsStatic<kPresetMode>(k3);
    } else if constexpr (kPresetMode == 3) {
        localSum += presetBits(preset, k0) + presetBits(preset, k1)
                + presetBits(preset, k2) + presetBits(preset, k3);
    } else {
        localSum += static_cast<uint32_t>(sBits[k0]) + sBits[k1] + sBits[k2]
                + sBits[k3];
    }
}

template <int kPresetMode>
__device__ __forceinline__ void countWarpSubTile(
        const PartitionRunHeader& run,
        const uint8_t* __restrict__ sBits,
        uint64_t subStart,
        uint64_t subEnd,
        uint32_t lane,
        uint32_t& bkt0,
        uint32_t& bkt1,
        uint32_t& bkt2,
        uint32_t& bkt3,
        uint32_t& outWarpBits)
{
    const uint32_t numParts = run.numPartitions;
    uint32_t laneBits       = 0u;
    uint32_t unusedOob      = 0u;
    bkt0                    = 0u;
    bkt1                    = 0u;
    bkt2                    = 0u;
    bkt3                    = 0u;

    auto handleChunk = [&](uint32_t c, uint32_t& dstBkt) {
        const uint64_t chunkBase =
                subStart + static_cast<uint64_t>(c) * kWarpChunkElts;
        if (chunkBase >= subEnd) {
            return;
        }
        if (chunkBase + kWarpChunkElts <= subEnd) {
            const uint32_t bkt4 = loadWarpBuckets4(
                    run.buckets_d, chunkBase, run.numElts, lane);
            dstBkt = bkt4;
            countWord4<kPresetMode>(
                    bkt4, run.preset, numParts, sBits, laneBits, unusedOob);
        } else {
            for (uint64_t base = chunkBase; base < subEnd; base += kWarpSize) {
                const uint64_t idx = base + lane;
                if (idx < subEnd) {
                    const uint32_t k = run.buckets_d[idx];
                    if (k < numParts) {
                        if constexpr (kPresetMode >= 0 && kPresetMode < 3) {
                            laneBits += presetBitsStatic<kPresetMode>(k);
                        } else if constexpr (kPresetMode == 3) {
                            laneBits += presetBits(run.preset, k);
                        } else {
                            laneBits += sBits[k];
                        }
                    }
                }
            }
        }
    };

    handleChunk(0u, bkt0);
    handleChunk(1u, bkt1);
    handleChunk(2u, bkt2);
    handleChunk(3u, bkt3);

    outWarpBits = warpSumU32(laneBits);
}

/// Phase 1 (large runs): counts total offset bits and detects out-of-range
/// buckets per tile using 16-byte aligned uint4 bucket loads even when
/// buckets_d starts at an odd byte offset (peeling leading 0..15 and trailing
/// 0..15 bytes).
static __global__
__launch_bounds__(kTileThreads) void countPartitionTilesKernel(
        const PartitionRunHeader* __restrict__ headers,
        const LargeRunMeta* __restrict__ largeRuns,
        uint32_t numLarge,
        uint32_t numTiles,
        uint64_t* __restrict__ tileBitOffsets)
{
    __shared__ uint8_t sBits[ZL_PARTITION_MAX_PARTITIONS];
    __shared__ uint32_t sWarpSum[kTileWarpsPerBlock];
    __shared__ uint32_t sWarpOob[kTileWarpsPerBlock];

    const uint32_t lane   = threadIdx.x & (kWarpSize - 1u);
    const uint32_t warpId = threadIdx.x >> 5;

    for (uint64_t t = blockIdx.x; t < numTiles; t += gridDim.x) {
        const uint32_t tile32 = static_cast<uint32_t>(t);
        const uint32_t runIdx =
                findLargeRunForTile(largeRuns, numLarge, tile32);
        const LargeRunMeta meta                = largeRuns[runIdx];
        const PartitionRunHeader* const runPtr = headers + meta.slotOffset;
        const PartitionRunHeader run           = *runPtr;
        const uint32_t numParts                = run.numPartitions;

        if (run.preset < 0) {
            const uint32_t baseBytes = numParts * run.eltWidth;
            const uint8_t* const gBits =
                    reinterpret_cast<const uint8_t*>(runPtr + 1) + baseBytes;
            if (threadIdx.x < numParts) {
                sBits[threadIdx.x] = gBits[threadIdx.x];
            }
            __syncthreads();
        }

        const uint32_t tileInRun = tile32 - meta.firstTile;
        const uint64_t tileStart = static_cast<uint64_t>(tileInRun) * kTileElts;
        const uint64_t tileEnd   = min(tileStart + kTileElts, run.numElts);
        const uint64_t tileLen   = tileEnd - tileStart;
        const uint8_t* const tilePtr = run.buckets_d + tileStart;

        uint32_t localSum = 0u;
        uint32_t localOob = 0u;

        if (tileLen >= 32u) {
            const uint32_t skew = static_cast<uint32_t>(
                    reinterpret_cast<uintptr_t>(tilePtr) & 15u);
            const uint32_t lead    = (16u - skew) & 15u;
            const uint64_t vecElts = (tileLen - lead) >> 4;
            const uint64_t tailPos = lead + (vecElts << 4);
            const auto* const vecPtr =
                    reinterpret_cast<const uint4*>(tilePtr + lead);

            if (run.preset >= 0) {
                const int p = run.preset;
                for (uint64_t i = threadIdx.x; i < vecElts; i += kTileThreads) {
                    const uint4 v = vecPtr[i];
                    countWord4<3>(v.x, p, numParts, sBits, localSum, localOob);
                    countWord4<3>(v.y, p, numParts, sBits, localSum, localOob);
                    countWord4<3>(v.z, p, numParts, sBits, localSum, localOob);
                    countWord4<3>(v.w, p, numParts, sBits, localSum, localOob);
                }
                if (threadIdx.x < lead) {
                    const uint32_t k = tilePtr[threadIdx.x];
                    if (k >= numParts) {
                        localOob = 1u;
                    } else {
                        localSum += presetBits(p, k);
                    }
                }
                if (tailPos + threadIdx.x < tileLen) {
                    const uint32_t k = tilePtr[tailPos + threadIdx.x];
                    if (k >= numParts) {
                        localOob = 1u;
                    } else {
                        localSum += presetBits(p, k);
                    }
                }
            } else {
                for (uint64_t i = threadIdx.x; i < vecElts; i += kTileThreads) {
                    const uint4 v = vecPtr[i];
                    countWord4<-1>(
                            v.x, -1, numParts, sBits, localSum, localOob);
                    countWord4<-1>(
                            v.y, -1, numParts, sBits, localSum, localOob);
                    countWord4<-1>(
                            v.z, -1, numParts, sBits, localSum, localOob);
                    countWord4<-1>(
                            v.w, -1, numParts, sBits, localSum, localOob);
                }
                if (threadIdx.x < lead) {
                    const uint32_t k = tilePtr[threadIdx.x];
                    if (k >= numParts) {
                        localOob = 1u;
                    } else {
                        localSum += sBits[k];
                    }
                }
                if (tailPos + threadIdx.x < tileLen) {
                    const uint32_t k = tilePtr[tailPos + threadIdx.x];
                    if (k >= numParts) {
                        localOob = 1u;
                    } else {
                        localSum += sBits[k];
                    }
                }
            }
        } else if (threadIdx.x < tileLen) {
            const uint32_t k = tilePtr[threadIdx.x];
            if (k >= numParts) {
                localOob = 1u;
            } else if (run.preset >= 0) {
                localSum += presetBits(run.preset, k);
            } else {
                localSum += sBits[k];
            }
        }

        const uint32_t warpBits = warpSumU32(localSum);
        const uint32_t warpOob =
                __any_sync(kWarpMask, localOob != 0u) ? 1u : 0u;
        if (lane == 0u) {
            sWarpSum[warpId] = warpBits;
            sWarpOob[warpId] = warpOob;
        }
        __syncthreads();

        if (warpId == 0u) {
            uint32_t w       = lane < kTileWarpsPerBlock ? sWarpSum[lane] : 0u;
            const uint32_t o = lane < kTileWarpsPerBlock ? sWarpOob[lane] : 0u;
#pragma unroll
            for (uint32_t offset = kTileWarpsPerBlock / 2; offset > 0;
                 offset >>= 1) {
                w += __shfl_down_sync(kWarpMask, w, offset);
            }
            const uint32_t blockOob = __any_sync(kWarpMask, o != 0u) ? 1u : 0u;
            if (lane == 0u) {
                tileBitOffsets[t] = (blockOob != 0u ? kTileOobFlag : 0ull)
                        | static_cast<uint64_t>(w);
            }
        }
        __syncthreads();
    }
}

/// Phase 2 (large runs): scans 4 tiles per thread (1,024 tiles per iteration).
static __global__ __launch_bounds__(kTileThreads) void scanPartitionTilesKernel(
        const PartitionRunHeader* __restrict__ headers,
        const LargeRunMeta* __restrict__ largeRuns,
        uint32_t numLarge,
        uint64_t* __restrict__ tileBitOffsets,
        uint32_t* __restrict__ runFailed,
        FailureOutputs failure)
{
    __shared__ uint64_t sWarpScan[kTileWarpsPerBlock + 1];
    __shared__ uint32_t sWarpOob[kTileWarpsPerBlock];

    const uint32_t lane                = threadIdx.x & (kWarpSize - 1u);
    const uint32_t warpId              = threadIdx.x >> 5;
    constexpr uint32_t kTilesPerThread = 4;
    constexpr uint32_t kTilesPerStep   = kTileThreads * kTilesPerThread;

    for (uint64_t r = blockIdx.x; r < numLarge; r += gridDim.x) {
        const LargeRunMeta meta      = largeRuns[r];
        const PartitionRunHeader run = headers[meta.slotOffset];
        const uint32_t runNumTiles   = meta.endTile - meta.firstTile;
        uint64_t runningBits         = 0ull;
        uint32_t runHasOob           = 0u;

        for (uint64_t base = 0; base < runNumTiles; base += kTilesPerStep) {
            const uint64_t t0 =
                    base + static_cast<uint64_t>(threadIdx.x) * kTilesPerThread;
            uint64_t vals[kTilesPerThread];
            uint32_t localOob = 0u;
            uint64_t localSum = 0ull;
#pragma unroll
            for (uint32_t k = 0; k < kTilesPerThread; ++k) {
                const uint64_t idx = t0 + k;
                if (idx < runNumTiles) {
                    const uint64_t raw = tileBitOffsets[meta.firstTile + idx];
                    if ((raw & kTileOobFlag) != 0ull) {
                        localOob = 1u;
                    }
                    vals[k] = raw & ~kTileOobFlag;
                    localSum += vals[k];
                } else {
                    vals[k] = 0ull;
                }
            }

            const uint64_t wIncl = warpInclusiveScanU64(localSum, lane);
            const uint64_t wExcl = wIncl - localSum;
            const uint32_t wOob =
                    __any_sync(kWarpMask, localOob != 0u) ? 1u : 0u;
            if (lane == kWarpSize - 1u) {
                sWarpScan[warpId] = wIncl;
                sWarpOob[warpId]  = wOob;
            }
            __syncthreads();

            if (warpId == 0u) {
                const uint64_t v =
                        lane < kTileWarpsPerBlock ? sWarpScan[lane] : 0ull;
                const uint32_t o =
                        lane < kTileWarpsPerBlock ? sWarpOob[lane] : 0u;
                uint64_t incl = v;
#pragma unroll
                for (uint32_t delta = 1; delta < kTileWarpsPerBlock;
                     delta <<= 1) {
                    const uint64_t n = __shfl_up_sync(kWarpMask, incl, delta);
                    if (lane >= delta) {
                        incl += n;
                    }
                }
                if (lane < kTileWarpsPerBlock) {
                    sWarpScan[lane] = incl - v;
                }
                if (lane == kTileWarpsPerBlock - 1u) {
                    sWarpScan[kTileWarpsPerBlock] = incl;
                }
                const uint32_t anyOob =
                        __any_sync(kWarpMask, o != 0u) ? 1u : 0u;
                if (lane == 0u) {
                    sWarpOob[0] = anyOob;
                }
            }
            __syncthreads();

            uint64_t cur = runningBits + sWarpScan[warpId] + wExcl;
#pragma unroll
            for (uint32_t k = 0; k < kTilesPerThread; ++k) {
                const uint64_t idx = t0 + k;
                if (idx < runNumTiles) {
                    tileBitOffsets[meta.firstTile + idx] = cur;
                    cur += vals[k];
                }
            }
            runningBits += sWarpScan[kTileWarpsPerBlock];
            runHasOob |= sWarpOob[0];
            __syncthreads();
        }

        if (threadIdx.x == 0u) {
            const uint64_t totalBytes =
                    (runningBits >> 3) + ((runningBits & 7u) != 0u);
            const bool truncated = totalBytes > run.offsetsSize;
            const bool failed    = runHasOob != 0u || truncated;
            runFailed[r]         = failed ? 1u : 0u;
            if (runHasOob != 0u) {
                reportDecodeFailure(
                        failure,
                        ZL_ErrorCode_corruption,
                        run.frameIndex,
                        run.reportRank);
            } else if (truncated) {
                reportDecodeFailure(
                        failure,
                        ZL_ErrorCode_srcSize_tooSmall,
                        run.frameIndex,
                        run.reportRank);
            }
        }
        __syncthreads();
    }
}

template <typename OutT, int kPresetMode, bool kMaxBitsLe32>
__device__ __forceinline__ void decodeWarpSubTile(
        const PartitionRunHeader& run,
        const OutT* __restrict__ sBases,
        const uint8_t* __restrict__ sBits,
        uint64_t subStart,
        uint64_t subEnd,
        uint32_t lane,
        uint32_t bkt0,
        uint32_t bkt1,
        uint32_t bkt2,
        uint32_t bkt3,
        uint64_t carryBits)
{
#pragma unroll 1
    for (uint32_t c = 0; c < kChunksPerWarpTile; ++c) {
        const uint64_t chunkBase =
                subStart + static_cast<uint64_t>(c) * kWarpChunkElts;
        if (chunkBase >= subEnd) {
            return;
        }
        if (chunkBase + kWarpChunkElts <= subEnd) {
            const uint32_t bkt =
                    c == 0u ? bkt0 : (c == 1u ? bkt1 : (c == 2u ? bkt2 : bkt3));
            decodeWarpChunk128<OutT, kPresetMode, kMaxBitsLe32>(
                    run, sBases, sBits, chunkBase, bkt, lane, carryBits);
        } else {
            decodeWarpTail<OutT, kPresetMode, kMaxBitsLe32>(
                    run, sBases, sBits, chunkBase, subEnd, lane, carryBits);
        }
    }
}

template <typename OutT, int kPresetMode>
__global__
__launch_bounds__(kTileThreads) void decodePartitionTilesPresetKernel(
        const PartitionRunHeader* __restrict__ headers,
        const LargeRunMeta* __restrict__ largeRuns,
        uint32_t numLarge,
        uint32_t numTiles,
        const uint64_t* __restrict__ tileBitOffsets,
        const uint32_t* __restrict__ runFailed)
{
    __shared__ uint32_t sWarpBits[kTileWarpsPerBlock];

    const uint32_t lane   = threadIdx.x & (kWarpSize - 1u);
    const uint32_t warpId = threadIdx.x >> 5;

    for (uint64_t t = blockIdx.x; t < numTiles; t += gridDim.x) {
        const uint32_t tile32 = static_cast<uint32_t>(t);
        const uint32_t runIdx =
                findLargeRunForTile(largeRuns, numLarge, tile32);
        if (runFailed[runIdx] != 0u) {
            continue;
        }
        const LargeRunMeta meta      = largeRuns[runIdx];
        const PartitionRunHeader run = headers[meta.slotOffset];
        const uint32_t tileInRun     = tile32 - meta.firstTile;
        const uint64_t tileStart = static_cast<uint64_t>(tileInRun) * kTileElts;
        const uint64_t tileEnd   = min(tileStart + kTileElts, run.numElts);
        const uint64_t subStart =
                tileStart + static_cast<uint64_t>(warpId) * kWarpTileElts;
        const uint64_t subEnd = min(subStart + kWarpTileElts, tileEnd);

        uint32_t bkt0, bkt1, bkt2, bkt3;
        uint32_t warpBits = 0u;
        countWarpSubTile<kPresetMode>(
                run,
                nullptr,
                subStart,
                subEnd,
                lane,
                bkt0,
                bkt1,
                bkt2,
                bkt3,
                warpBits);
        // Ensure all lanes finished reading sWarpBits[warpId] on any prior
        // grid-stride iteration before lane 0 overwrites it.
        __syncwarp(kWarpMask);
        if (lane == 0u) {
            sWarpBits[warpId] = warpBits;
        }
        __syncthreads();

        if (warpId == 0u) {
            const uint32_t w = lane < kTileWarpsPerBlock ? sWarpBits[lane] : 0u;
            uint32_t incl    = w;
#pragma unroll
            for (uint32_t delta = 1; delta < kTileWarpsPerBlock; delta <<= 1) {
                const uint32_t n = __shfl_up_sync(kWarpMask, incl, delta);
                if (lane >= delta) {
                    incl += n;
                }
            }
            if (lane < kTileWarpsPerBlock) {
                sWarpBits[lane] = incl - w;
            }
        }
        __syncthreads();

        if (subStart < subEnd) {
            const uint64_t carryBits = tileBitOffsets[t] + sWarpBits[warpId];
            decodeWarpSubTile<OutT, kPresetMode, true>(
                    run,
                    nullptr,
                    nullptr,
                    subStart,
                    subEnd,
                    lane,
                    bkt0,
                    bkt1,
                    bkt2,
                    bkt3,
                    carryBits);
        }
    }
}

template <typename OutT, bool kMaxBitsLe32>
__global__
__launch_bounds__(kTileThreads) void decodePartitionTilesCustomKernel(
        const PartitionRunHeader* __restrict__ headers,
        const LargeRunMeta* __restrict__ largeRuns,
        uint32_t numLarge,
        uint32_t numTiles,
        const uint64_t* __restrict__ tileBitOffsets,
        const uint32_t* __restrict__ runFailed)
{
    __shared__ OutT sBases[ZL_PARTITION_MAX_PARTITIONS];
    __shared__ uint8_t sBits[ZL_PARTITION_MAX_PARTITIONS];
    __shared__ uint32_t sWarpBits[kTileWarpsPerBlock];

    const uint32_t lane   = threadIdx.x & (kWarpSize - 1u);
    const uint32_t warpId = threadIdx.x >> 5;

    for (uint64_t t = blockIdx.x; t < numTiles; t += gridDim.x) {
        const uint32_t tile32 = static_cast<uint32_t>(t);
        const uint32_t runIdx =
                findLargeRunForTile(largeRuns, numLarge, tile32);
        if (runFailed[runIdx] != 0u) {
            continue;
        }
        const LargeRunMeta meta                = largeRuns[runIdx];
        const PartitionRunHeader* const runPtr = headers + meta.slotOffset;
        const PartitionRunHeader run           = *runPtr;

        if (run.preset < 0) {
            const uint32_t numParts    = run.numPartitions;
            const OutT* const gBases   = customBasesPtr<OutT>(runPtr);
            const uint8_t* const gBits = customBitsPtr<OutT>(runPtr);
            if (threadIdx.x < numParts) {
                sBases[threadIdx.x] = gBases[threadIdx.x];
                sBits[threadIdx.x]  = gBits[threadIdx.x];
            }
            __syncthreads();
        }

        const uint32_t tileInRun = tile32 - meta.firstTile;
        const uint64_t tileStart = static_cast<uint64_t>(tileInRun) * kTileElts;
        const uint64_t tileEnd   = min(tileStart + kTileElts, run.numElts);
        const uint64_t subStart =
                tileStart + static_cast<uint64_t>(warpId) * kWarpTileElts;
        const uint64_t subEnd = min(subStart + kWarpTileElts, tileEnd);

        uint32_t bkt0, bkt1, bkt2, bkt3;
        uint32_t warpBits = 0u;
        if (run.preset >= 0) {
            countWarpSubTile<3>(
                    run,
                    sBits,
                    subStart,
                    subEnd,
                    lane,
                    bkt0,
                    bkt1,
                    bkt2,
                    bkt3,
                    warpBits);
        } else {
            countWarpSubTile<-1>(
                    run,
                    sBits,
                    subStart,
                    subEnd,
                    lane,
                    bkt0,
                    bkt1,
                    bkt2,
                    bkt3,
                    warpBits);
        }
        if (lane == 0u) {
            sWarpBits[warpId] = warpBits;
        }
        __syncthreads();

        if (warpId == 0u) {
            const uint32_t w = lane < kTileWarpsPerBlock ? sWarpBits[lane] : 0u;
            uint32_t incl    = w;
#pragma unroll
            for (uint32_t delta = 1; delta < kTileWarpsPerBlock; delta <<= 1) {
                const uint32_t n = __shfl_up_sync(kWarpMask, incl, delta);
                if (lane >= delta) {
                    incl += n;
                }
            }
            if (lane < kTileWarpsPerBlock) {
                sWarpBits[lane] = incl - w;
            }
        }
        __syncthreads();

        if (subStart < subEnd) {
            const uint64_t carryBits = tileBitOffsets[t] + sWarpBits[warpId];
            if (run.preset >= 0) {
                decodeWarpSubTile<OutT, 3, true>(
                        run,
                        nullptr,
                        nullptr,
                        subStart,
                        subEnd,
                        lane,
                        bkt0,
                        bkt1,
                        bkt2,
                        bkt3,
                        carryBits);
            } else {
                decodeWarpSubTile<OutT, -1, kMaxBitsLe32>(
                        run,
                        sBases,
                        sBits,
                        subStart,
                        subEnd,
                        lane,
                        bkt0,
                        bkt1,
                        bkt2,
                        bkt3,
                        carryBits);
            }
        }
        __syncthreads();
    }
}

template <typename OutT>
__device__ __forceinline__ void dispatchDecodeWarpSubTileMixed(
        const PartitionRunHeader& run,
        const void* sBasesRaw,
        const uint8_t* __restrict__ sBits,
        uint64_t subStart,
        uint64_t subEnd,
        uint32_t lane,
        uint32_t bkt0,
        uint32_t bkt1,
        uint32_t bkt2,
        uint32_t bkt3,
        uint64_t carryBits)
{
    if (run.preset >= 0) {
        decodeWarpSubTile<OutT, 3, true>(
                run,
                nullptr,
                nullptr,
                subStart,
                subEnd,
                lane,
                bkt0,
                bkt1,
                bkt2,
                bkt3,
                carryBits);
    } else if (run.maxBits <= 32u) {
        decodeWarpSubTile<OutT, -1, true>(
                run,
                reinterpret_cast<const OutT*>(sBasesRaw),
                sBits,
                subStart,
                subEnd,
                lane,
                bkt0,
                bkt1,
                bkt2,
                bkt3,
                carryBits);
    } else {
        decodeWarpSubTile<OutT, -1, false>(
                run,
                reinterpret_cast<const OutT*>(sBasesRaw),
                sBits,
                subStart,
                subEnd,
                lane,
                bkt0,
                bkt1,
                bkt2,
                bkt3,
                carryBits);
    }
}

static __global__
__launch_bounds__(kTileThreads) void decodePartitionTilesMixedKernel(
        const PartitionRunHeader* __restrict__ headers,
        const LargeRunMeta* __restrict__ largeRuns,
        uint32_t numLarge,
        uint32_t numTiles,
        const uint64_t* __restrict__ tileBitOffsets,
        const uint32_t* __restrict__ runFailed)
{
    alignas(16) __shared__ uint64_t sBasesRaw[ZL_PARTITION_MAX_PARTITIONS];
    __shared__ uint8_t sBits[ZL_PARTITION_MAX_PARTITIONS];
    __shared__ uint32_t sWarpBits[kTileWarpsPerBlock];

    const uint32_t lane   = threadIdx.x & (kWarpSize - 1u);
    const uint32_t warpId = threadIdx.x >> 5;

    for (uint64_t t = blockIdx.x; t < numTiles; t += gridDim.x) {
        const uint32_t tile32 = static_cast<uint32_t>(t);
        const uint32_t runIdx =
                findLargeRunForTile(largeRuns, numLarge, tile32);
        if (runFailed[runIdx] != 0u) {
            continue;
        }
        const LargeRunMeta meta                = largeRuns[runIdx];
        const PartitionRunHeader* const runPtr = headers + meta.slotOffset;
        const PartitionRunHeader run           = *runPtr;

        if (run.preset < 0) {
            const uint32_t numParts  = run.numPartitions;
            const uint32_t baseBytes = numParts * run.eltWidth;
            const auto* const gBytes =
                    reinterpret_cast<const uint8_t*>(runPtr + 1);
            auto* const sBytes      = reinterpret_cast<uint8_t*>(sBasesRaw);
            const uint32_t baseVecs = baseBytes >> 4;
            const auto* const gVec  = reinterpret_cast<const uint4*>(gBytes);
            auto* const sVec        = reinterpret_cast<uint4*>(sBytes);
            for (uint32_t i = threadIdx.x; i < baseVecs; i += kTileThreads) {
                sVec[i] = gVec[i];
            }
            for (uint32_t i = (baseVecs << 4) + threadIdx.x; i < baseBytes;
                 i += kTileThreads) {
                sBytes[i] = gBytes[i];
            }
            if (threadIdx.x < numParts) {
                sBits[threadIdx.x] = gBytes[baseBytes + threadIdx.x];
            }
            __syncthreads();
        }

        const uint32_t tileInRun = tile32 - meta.firstTile;
        const uint64_t tileStart = static_cast<uint64_t>(tileInRun) * kTileElts;
        const uint64_t tileEnd   = min(tileStart + kTileElts, run.numElts);
        const uint64_t subStart =
                tileStart + static_cast<uint64_t>(warpId) * kWarpTileElts;
        const uint64_t subEnd = min(subStart + kWarpTileElts, tileEnd);

        uint32_t bkt0, bkt1, bkt2, bkt3;
        uint32_t warpBits = 0u;
        if (run.preset >= 0) {
            countWarpSubTile<3>(
                    run,
                    sBits,
                    subStart,
                    subEnd,
                    lane,
                    bkt0,
                    bkt1,
                    bkt2,
                    bkt3,
                    warpBits);
        } else {
            countWarpSubTile<-1>(
                    run,
                    sBits,
                    subStart,
                    subEnd,
                    lane,
                    bkt0,
                    bkt1,
                    bkt2,
                    bkt3,
                    warpBits);
        }
        if (lane == 0u) {
            sWarpBits[warpId] = warpBits;
        }
        __syncthreads();

        if (warpId == 0u) {
            const uint32_t w = lane < kTileWarpsPerBlock ? sWarpBits[lane] : 0u;
            uint32_t incl    = w;
#pragma unroll
            for (uint32_t delta = 1; delta < kTileWarpsPerBlock; delta <<= 1) {
                const uint32_t n = __shfl_up_sync(kWarpMask, incl, delta);
                if (lane >= delta) {
                    incl += n;
                }
            }
            if (lane < kTileWarpsPerBlock) {
                sWarpBits[lane] = incl - w;
            }
        }
        __syncthreads();

        if (subStart < subEnd) {
            const uint64_t carryBits = tileBitOffsets[t] + sWarpBits[warpId];
            switch (run.eltWidth) {
                case 1:
                    dispatchDecodeWarpSubTileMixed<uint8_t>(
                            run,
                            sBasesRaw,
                            sBits,
                            subStart,
                            subEnd,
                            lane,
                            bkt0,
                            bkt1,
                            bkt2,
                            bkt3,
                            carryBits);
                    break;
                case 2:
                    dispatchDecodeWarpSubTileMixed<uint16_t>(
                            run,
                            sBasesRaw,
                            sBits,
                            subStart,
                            subEnd,
                            lane,
                            bkt0,
                            bkt1,
                            bkt2,
                            bkt3,
                            carryBits);
                    break;
                case 4:
                    dispatchDecodeWarpSubTileMixed<uint32_t>(
                            run,
                            sBasesRaw,
                            sBits,
                            subStart,
                            subEnd,
                            lane,
                            bkt0,
                            bkt1,
                            bkt2,
                            bkt3,
                            carryBits);
                    break;
                case 8:
                    dispatchDecodeWarpSubTileMixed<uint64_t>(
                            run,
                            sBasesRaw,
                            sBits,
                            subStart,
                            subEnd,
                            lane,
                            bkt0,
                            bkt1,
                            bkt2,
                            bkt3,
                            carryBits);
                    break;
                default:
                    break;
            }
        }
        __syncthreads();
    }
}

} // namespace openzl::gpu::partition_detail
