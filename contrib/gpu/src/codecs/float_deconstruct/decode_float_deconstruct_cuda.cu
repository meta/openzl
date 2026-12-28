// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/float_deconstruct/decode_float_deconstruct_cuda.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/float_deconstruct/bf16_decode_launch.cuh"
#include "contrib/gpu/src/codecs/float_deconstruct/decode_float_deconstruct_binding.hpp"
#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_bf16.hpp"
#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_device.cuh"
#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_f16.hpp"
#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_f32.hpp"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_launch.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/common/cuda_target.hpp"
#include "openzl/common/errors_internal.h"

namespace openzl::gpu {
namespace {

constexpr int kThreads       = 256;
constexpr int kSmallThreads  = 128;
constexpr int kVec           = 4;
constexpr int kUnroll        = 2;
constexpr unsigned kFullMask = 0xffffffffu;
constexpr size_t kMinTileElts =
        static_cast<size_t>(kThreads) * kVec * kUnroll * 2;
constexpr size_t kMaxTileElts        = kFloatDeconMaxTileElts;
constexpr size_t kTargetTiles        = 512;
constexpr size_t kSmallWarpRunMax    = 512;
constexpr size_t kSmallBlockRunMax   = 4096;
constexpr size_t kJaggedAvgRunCutoff = 8192;
constexpr size_t kJaggedMaxTotalElts = size_t{ 1 } << 30;
constexpr size_t kWarpMinTileElts    = 1024;
constexpr size_t kWarpMaxTileElts    = 4096;
constexpr size_t kWarpTargetTiles    = 8192;

__host__ __device__ __forceinline__ constexpr size_t ceilDiv(size_t n, size_t d)
{
    return n / d + (n % d != 0 ? 1 : 0);
}

size_t saturatingAdd(size_t a, size_t b)
{
    return b > std::numeric_limits<size_t>::max() - a
            ? std::numeric_limits<size_t>::max()
            : a + b;
}

size_t tileEltsForBatch(size_t totalElts)
{
    constexpr size_t kTileAlign = 16;
    const size_t want           = std::min(
            std::max(ceilDiv(totalElts, kTargetTiles), kMinTileElts),
            kMaxTileElts);
    const size_t rem = want % kTileAlign;
    if (rem == 0) {
        return want;
    }
    const size_t pad = kTileAlign - rem;
    return want > kMaxTileElts - pad ? kMaxTileElts : want + pad;
}

void validateTileElts(size_t tileElts)
{
    if (tileElts == 0 || tileElts % kVec != 0) {
        throw std::runtime_error(
                "float_deconstruct: tileElts " + std::to_string(tileElts)
                + " must be a positive multiple of " + std::to_string(kVec));
    }
}

// ----------------------------------------------------------------------------
// BF16 standalone kernels
// ----------------------------------------------------------------------------

struct Bf16KernelSpec {
    using Word                         = uint16_t;
    static constexpr const char* kName = "float_deconstruct.bf16.cuda";
    static constexpr FloatDeconstructLayoutInfo kLayout = kBf16LayoutInfo;
    static constexpr size_t kSignFracBytes              = 1;

    struct Loaded {
        uchar4 exponent;
        uchar4 signFrac;
    };

    __device__ __forceinline__ static bool vecAligned(
            const uint8_t* exponent,
            const uint8_t* signFrac,
            const uint16_t* dst)
    {
        const uintptr_t inputs = reinterpret_cast<uintptr_t>(exponent)
                | reinterpret_cast<uintptr_t>(signFrac);
        return inputs % 4 == 0
                && reinterpret_cast<uintptr_t>(dst) % sizeof(ushort4) == 0;
    }

    __device__ __forceinline__ static Loaded
    loadVec(const uint8_t* exponent, const uint8_t* signFrac, size_t v)
    {
        return { *reinterpret_cast<const uchar4*>(exponent + v * kVec),
                 *reinterpret_cast<const uchar4*>(signFrac + v * kVec) };
    }

    __device__ __forceinline__ static void
    storeVec(uint16_t* dst, size_t v, const Loaded& in)
    {
        *reinterpret_cast<ushort4*>(dst + v * kVec) =
                decodeBf16Vec4(in.exponent, in.signFrac);
    }

    __device__ __forceinline__ static uint16_t
    decodeScalar(const uint8_t* exponent, const uint8_t* signFrac, size_t i)
    {
        return decodeBf16Elt(exponent[i], signFrac[i]);
    }
};

template <typename Spec>
__device__ __forceinline__ void decodeTileVec(
        const uint8_t* exponent,
        const uint8_t* signFrac,
        typename Spec::Word* dst,
        size_t count,
        size_t start,
        size_t stride)
{
    assert(Spec::vecAligned(exponent, signFrac, dst));
    const size_t nVec = count / kVec;
    size_t v          = start;
    for (; v + static_cast<size_t>(kUnroll - 1) * stride < nVec;
         v += static_cast<size_t>(kUnroll) * stride) {
        typename Spec::Loaded in[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            in[u] = Spec::loadVec(
                    exponent, signFrac, v + static_cast<size_t>(u) * stride);
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            Spec::storeVec(dst, v + static_cast<size_t>(u) * stride, in[u]);
        }
    }
    for (; v < nVec; v += stride) {
        Spec::storeVec(dst, v, Spec::loadVec(exponent, signFrac, v));
    }
    for (size_t i = nVec * kVec + start; i < count; i += stride) {
        dst[i] = Spec::decodeScalar(exponent, signFrac, i);
    }
}

template <typename Spec>
__device__ __forceinline__ void decodeTileScalar(
        const uint8_t* exponent,
        const uint8_t* signFrac,
        typename Spec::Word* dst,
        size_t count,
        size_t start,
        size_t stride)
{
    for (size_t i = start; i < count; i += stride) {
        dst[i] = Spec::decodeScalar(exponent, signFrac, i);
    }
}

template <typename Spec>
__device__ __forceinline__ void decodeTile(
        const uint8_t* exponent,
        const uint8_t* signFrac,
        typename Spec::Word* dst,
        size_t count)
{
    if (Spec::vecAligned(exponent, signFrac, dst)) {
        decodeTileVec<Spec>(
                exponent, signFrac, dst, count, threadIdx.x, blockDim.x);
    } else {
        decodeTileScalar<Spec>(
                exponent, signFrac, dst, count, threadIdx.x, blockDim.x);
    }
}

template <typename Spec>
__global__ void decodeSingleRunKernel(
        FloatDeconRunDesc run,
        size_t tileElts,
        uint32_t totalTiles)
{
    for (size_t tile = blockIdx.x; tile < totalTiles; tile += gridDim.x) {
        const size_t startElt = tile * tileElts;
        const size_t rem      = run.nbElts - startElt;
        const size_t count    = rem < tileElts ? rem : tileElts;
        decodeTile<Spec>(
                run.exponent_d + startElt,
                run.signFrac_d + startElt * Spec::kSignFracBytes,
                static_cast<typename Spec::Word*>(run.dst_d) + startElt,
                count);
    }
}

__device__ __forceinline__ uint32_t findRunOfTile(
        const FloatDeconRunDesc* __restrict__ runs,
        uint32_t numRuns,
        size_t tile,
        uint32_t hint)
{
    uint32_t lo = hint;
    if (runs[lo].tileEnd <= tile) {
        ++lo;
        if (lo < numRuns && runs[lo].tileEnd <= tile) {
            uint32_t hi = numRuns - 1;
            while (lo < hi) {
                const uint32_t mid = lo + (hi - lo) / 2;
                if (runs[mid].tileEnd <= tile) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
        }
    }
    return lo;
}

template <typename Spec>
__global__ void decodeBatchedRunsKernel(
        const FloatDeconRunDesc* __restrict__ runs,
        uint32_t numRuns,
        size_t tileElts,
        uint32_t totalTiles)
{
    __shared__ uint32_t sRunIdx[2];
    uint32_t prevRun = 0;
    unsigned slot    = 0;
    for (size_t tile = blockIdx.x; tile < totalTiles; tile += gridDim.x) {
        if (threadIdx.x == 0) {
            prevRun       = findRunOfTile(runs, numRuns, tile, prevRun);
            sRunIdx[slot] = prevRun;
        }
        __syncthreads();
        const uint32_t runIdx = sRunIdx[slot];
        slot ^= 1u;

        const FloatDeconRunDesc& run = runs[runIdx];
        const uint32_t prevTiles = runIdx == 0 ? 0u : runs[runIdx - 1].tileEnd;
        const size_t startElt    = (tile - prevTiles) * tileElts;
        const size_t rem         = run.nbElts - startElt;
        const size_t count       = rem < tileElts ? rem : tileElts;
        decodeTile<Spec>(
                run.exponent_d + startElt,
                run.signFrac_d + startElt * Spec::kSignFracBytes,
                static_cast<typename Spec::Word*>(run.dst_d) + startElt,
                count);
    }
}

template <typename Spec>
cudaError_t launchSingleRun(
        const FloatDeconRunDesc& run,
        size_t tileElts,
        uint32_t totalTiles,
        cudaStream_t stream)
{
    const auto kernel   = decodeSingleRunKernel<Spec>;
    const uint32_t grid = static_cast<uint32_t>(std::min<size_t>(
            totalTiles,
            fillGpuGrid(reinterpret_cast<const void*>(kernel), kThreads)));
    return launchKernel(
            kernel, grid, kThreads, 0, stream, run, tileElts, totalTiles);
}

template <typename Spec>
cudaError_t launchBatchedRuns(
        const FloatDeconRunDesc* runs_d,
        uint32_t numRuns,
        size_t tileElts,
        uint32_t totalTiles,
        cudaStream_t stream)
{
    const auto kernel   = decodeBatchedRunsKernel<Spec>;
    const uint32_t grid = static_cast<uint32_t>(std::min<size_t>(
            totalTiles,
            fillGpuGrid(reinterpret_cast<const void*>(kernel), kThreads)));
    return launchKernel(
            kernel,
            grid,
            kThreads,
            0,
            stream,
            runs_d,
            numRuns,
            tileElts,
            totalTiles);
}

// ----------------------------------------------------------------------------
// Realignment helpers for skewed vector loads (F16 and F32)
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint4 realignU4(uint4 lo, uint4 hi, unsigned skew)
{
    const unsigned shift = (skew & 3u) * 8u;
    const auto slide     = [shift](uint4 w, uint32_t next) {
        return make_uint4(
                __funnelshift_r(w.x, w.y, shift),
                __funnelshift_r(w.y, w.z, shift),
                __funnelshift_r(w.z, w.w, shift),
                __funnelshift_r(w.w, next, shift));
    };
    switch (skew >> 2) {
        case 0:
            return slide(lo, hi.x);
        case 1:
            return slide(make_uint4(lo.y, lo.z, lo.w, hi.x), hi.y);
        case 2:
            return slide(make_uint4(lo.z, lo.w, hi.x, hi.y), hi.z);
        default:
            return slide(make_uint4(lo.w, hi.x, hi.y, hi.z), hi.w);
    }
}

__device__ __forceinline__ uint2 realignU2(uint2 lo, uint2 hi, unsigned skew)
{
    const unsigned shift = (skew & 3u) * 8u;
    if (skew < 4u) {
        return make_uint2(
                __funnelshift_r(lo.x, lo.y, shift),
                __funnelshift_r(lo.y, hi.x, shift));
    }
    return make_uint2(
            __funnelshift_r(lo.y, hi.x, shift),
            __funnelshift_r(hi.x, hi.y, shift));
}

// ----------------------------------------------------------------------------
// F16 & F32 vector decode operations (separate aligned and skewed entry points
// keep register pressure low on the aligned path)
// ----------------------------------------------------------------------------

struct F16AlignedOp {
    using Word                         = uint16_t;
    static constexpr const char* kName = "float_deconstruct.f16.cuda";
    static constexpr FloatDeconstructLayoutInfo kLayout = kF16LayoutInfo;
    static constexpr size_t kSignFracBytes              = kF16SignFracBytes;
    static constexpr size_t kEltBytes                   = sizeof(uint16_t);
    static constexpr size_t kStepElts                   = 8;
    static constexpr int kStepUnroll                    = 2;

    static bool isAligned(const FloatDeconRunDesc& r)
    {
        return ((reinterpret_cast<uintptr_t>(r.exponent_d) & 7u) == 0u)
                && (((reinterpret_cast<uintptr_t>(r.signFrac_d)
                      | reinterpret_cast<uintptr_t>(r.dst_d))
                     & 15u)
                    == 0u);
    }

    __device__ __forceinline__ static void decode(
            const uint8_t* __restrict__ exponent,
            const uint8_t* __restrict__ signFrac,
            void* __restrict__ dstVoid,
            size_t count,
            size_t tid,
            size_t stride)
    {
        auto* const dst          = static_cast<uint16_t*>(dstVoid);
        const uint2* const expU2 = reinterpret_cast<const uint2*>(exponent);
        const uint4* const sfU4  = reinterpret_cast<const uint4*>(signFrac);
        uint4* const dstU4       = reinterpret_cast<uint4*>(dst);
        const size_t nVec        = count / kStepElts;
        size_t v                 = tid;
        for (; v + static_cast<size_t>(kStepUnroll - 1) * stride < nVec;
             v += static_cast<size_t>(kStepUnroll) * stride) {
            uint2 e[kStepUnroll];
            uint4 s[kStepUnroll];
#pragma unroll
            for (int u = 0; u < kStepUnroll; ++u) {
                const size_t idx = v + static_cast<size_t>(u) * stride;
                e[u]             = expU2[idx];
                s[u]             = sfU4[idx];
            }
#pragma unroll
            for (int u = 0; u < kStepUnroll; ++u) {
                const size_t idx = v + static_cast<size_t>(u) * stride;
                dstU4[idx]       = decodeF16Vec8(e[u], s[u]);
            }
        }
        for (; v < nVec; v += stride) {
            dstU4[v] = decodeF16Vec8(expU2[v], sfU4[v]);
        }
        for (size_t i = nVec * kStepElts + tid; i < count; i += stride) {
            dst[i] = decodeF16Elt(
                    exponent[i], readF16SignFrac(signFrac + i * 2));
        }
    }
};

struct F16SkewedOp {
    static constexpr size_t kSignFracBytes = kF16SignFracBytes;
    static constexpr size_t kEltBytes      = sizeof(uint16_t);
    static constexpr size_t kStepElts      = 8;

    __device__ __forceinline__ static void decode(
            const uint8_t* __restrict__ exponent,
            const uint8_t* __restrict__ signFrac,
            void* __restrict__ dstVoid,
            size_t count,
            size_t tid,
            size_t stride)
    {
        auto* const dst = static_cast<uint16_t*>(dstVoid);
        const unsigned dstMod =
                static_cast<unsigned>(reinterpret_cast<uintptr_t>(dst) & 15u);
        size_t head = dstMod == 0u ? 0u : (16u - dstMod) / 2u;
        if (count < head + kStepElts) {
            for (size_t i = tid; i < count; i += stride) {
                dst[i] = decodeF16Elt(
                        exponent[i], readF16SignFrac(signFrac + i * 2));
            }
            return;
        }
        const unsigned expSkew = static_cast<unsigned>(
                reinterpret_cast<uintptr_t>(exponent + head) & 7u);
        const unsigned sfSkew = static_cast<unsigned>(
                reinterpret_cast<uintptr_t>(signFrac + head * 2) & 15u);
        // Advancing head by one full vector preserves 16-byte dst alignment
        // and input skews while keeping aligned-down loads inside the streams.
        if ((expSkew != 0u && head < expSkew)
            || (sfSkew != 0u && head * 2 < sfSkew)) {
            head += kStepElts;
        }
        // Reserve enough tail elements so lookahead aligned loads never read
        // past either input buffer when no trailing padding exists.
        const size_t expTail   = expSkew == 0u
                  ? 0u
                  : (expSkew < 4u ? (4u - expSkew) : (8u - expSkew));
        const size_t sfTail    = sfSkew == 0u
                   ? 0u
                   : ceilDiv(sfSkew < 4u ? (4u - sfSkew) : (16u - sfSkew), 2u);
        const size_t tailGuard = expTail > sfTail ? expTail : sfTail;
        if (count <= head + tailGuard
            || (count - head - tailGuard) < kStepElts) {
            for (size_t i = tid; i < count; i += stride) {
                dst[i] = decodeF16Elt(
                        exponent[i], readF16SignFrac(signFrac + i * 2));
            }
            return;
        }

        const size_t nVec    = (count - head - tailGuard) / kStepElts;
        const size_t bodyEnd = head + nVec * kStepElts;
        uint4* const dstU4   = reinterpret_cast<uint4*>(dst + head);
        const uint2* const expU2 =
                reinterpret_cast<const uint2*>(exponent + head - expSkew);
        const uint4* const sfU4 =
                reinterpret_cast<const uint4*>(signFrac + head * 2 - sfSkew);

        for (size_t v = tid; v < nVec; v += stride) {
            const uint2 eLo = expU2[v];
            uint2 eHi{};
            if (expSkew != 0u) {
                if (expSkew < 4u) {
                    eHi.x = *reinterpret_cast<const uint32_t*>(expU2 + v + 1);
                } else {
                    eHi = expU2[v + 1];
                }
            }
            const uint4 sLo = sfU4[v];
            uint4 sHi{};
            if (sfSkew != 0u) {
                if (sfSkew < 4u) {
                    sHi.x = *reinterpret_cast<const uint32_t*>(sfU4 + v + 1);
                } else {
                    sHi = sfU4[v + 1];
                }
            }
            const uint2 e = expSkew == 0u ? eLo : realignU2(eLo, eHi, expSkew);
            const uint4 s = sfSkew == 0u ? sLo : realignU4(sLo, sHi, sfSkew);
            dstU4[v]      = decodeF16Vec8(e, s);
        }

        const size_t bodyElts  = bodyEnd - head;
        const size_t totalEdge = count - bodyElts;
        for (size_t idx = tid; idx < totalEdge; idx += stride) {
            const size_t i = idx < head ? idx : idx + bodyElts;
            dst[i]         = decodeF16Elt(
                    exponent[i], readF16SignFrac(signFrac + i * 2));
        }
    }
};

struct F32AlignedOp {
    using Word                         = uint32_t;
    static constexpr const char* kName = "float_deconstruct.f32.cuda";
    static constexpr FloatDeconstructLayoutInfo kLayout = kF32LayoutInfo;
    static constexpr size_t kSignFracBytes              = kF32SignFracBytes;
    static constexpr size_t kEltBytes                   = sizeof(uint32_t);
    static constexpr size_t kStepElts                   = 4;
    static constexpr int kStepUnroll                    = 4;

    static bool isAligned(const FloatDeconRunDesc& r)
    {
        return (((reinterpret_cast<uintptr_t>(r.exponent_d)
                  | reinterpret_cast<uintptr_t>(r.signFrac_d))
                 & 3u)
                == 0u)
                && ((reinterpret_cast<uintptr_t>(r.dst_d) & 15u) == 0u);
    }

    __device__ __forceinline__ static void decode(
            const uint8_t* __restrict__ exponent,
            const uint8_t* __restrict__ signFrac,
            void* __restrict__ dstVoid,
            size_t count,
            size_t tid,
            size_t stride)
    {
        auto* const dst = static_cast<uint32_t*>(dstVoid);
        const uint32_t* const expU32 =
                reinterpret_cast<const uint32_t*>(exponent);
        const uint32_t* const sfU32 =
                reinterpret_cast<const uint32_t*>(signFrac);
        uint4* const dstU4 = reinterpret_cast<uint4*>(dst);
        const size_t nVec  = count / kStepElts;
        size_t v           = tid;
        for (; v + static_cast<size_t>(kStepUnroll - 1) * stride < nVec;
             v += static_cast<size_t>(kStepUnroll) * stride) {
            uint32_t e[kStepUnroll];
            uint32_t s0[kStepUnroll];
            uint32_t s1[kStepUnroll];
            uint32_t s2[kStepUnroll];
#pragma unroll
            for (int u = 0; u < kStepUnroll; ++u) {
                const size_t idx = v + static_cast<size_t>(u) * stride;
                e[u]             = expU32[idx];
                s0[u]            = sfU32[idx * 3 + 0];
                s1[u]            = sfU32[idx * 3 + 1];
                s2[u]            = sfU32[idx * 3 + 2];
            }
#pragma unroll
            for (int u = 0; u < kStepUnroll; ++u) {
                const size_t idx = v + static_cast<size_t>(u) * stride;
                dstU4[idx]       = decodeF32Vec4(e[u], s0[u], s1[u], s2[u]);
            }
        }
        for (; v < nVec; v += stride) {
            dstU4[v] = decodeF32Vec4(
                    expU32[v],
                    sfU32[v * 3 + 0],
                    sfU32[v * 3 + 1],
                    sfU32[v * 3 + 2]);
        }
        for (size_t i = nVec * kStepElts + tid; i < count; i += stride) {
            dst[i] = decodeF32Elt(
                    exponent[i], readF32SignFrac(signFrac + i * 3));
        }
    }
};

struct F32SkewedOp {
    static constexpr size_t kSignFracBytes = kF32SignFracBytes;
    static constexpr size_t kEltBytes      = sizeof(uint32_t);
    static constexpr size_t kStepElts      = 4;
    static constexpr int kStepUnroll       = 2;

    __device__ __forceinline__ static void decode(
            const uint8_t* __restrict__ exponent,
            const uint8_t* __restrict__ signFrac,
            void* __restrict__ dstVoid,
            size_t count,
            size_t tid,
            size_t stride)
    {
        auto* const dst = static_cast<uint32_t*>(dstVoid);
        const unsigned dstMod =
                static_cast<unsigned>(reinterpret_cast<uintptr_t>(dst) & 15u);
        size_t head = dstMod == 0u ? 0u : (16u - dstMod) / 4u;
        if (count < head + kStepElts) {
            for (size_t i = tid; i < count; i += stride) {
                dst[i] = decodeF32Elt(
                        exponent[i], readF32SignFrac(signFrac + i * 3));
            }
            return;
        }
        const unsigned expSkew = static_cast<unsigned>(
                reinterpret_cast<uintptr_t>(exponent + head) & 3u);
        const unsigned sfSkew = static_cast<unsigned>(
                reinterpret_cast<uintptr_t>(signFrac + head * 3) & 3u);
        if ((expSkew != 0u && head < expSkew)
            || (sfSkew != 0u && head * 3 < sfSkew)) {
            head += kStepElts;
        }
        const size_t expTail   = expSkew == 0u ? 0u : (4u - expSkew);
        const size_t sfTail    = sfSkew == 0u ? 0u : ceilDiv(4u - sfSkew, 3u);
        const size_t tailGuard = expTail > sfTail ? expTail : sfTail;
        if (count <= head + tailGuard
            || (count - head - tailGuard) < kStepElts) {
            for (size_t i = tid; i < count; i += stride) {
                dst[i] = decodeF32Elt(
                        exponent[i], readF32SignFrac(signFrac + i * 3));
            }
            return;
        }

        const size_t nVec    = (count - head - tailGuard) / kStepElts;
        const size_t bodyEnd = head + nVec * kStepElts;
        uint4* const dstU4   = reinterpret_cast<uint4*>(dst + head);
        const uint32_t* const expU32 =
                reinterpret_cast<const uint32_t*>(exponent + head - expSkew);
        const uint32_t* const sfU32 =
                reinterpret_cast<const uint32_t*>(signFrac + head * 3 - sfSkew);
        const unsigned eSh = expSkew * 8u;
        const unsigned sSh = sfSkew * 8u;

        size_t v = tid;
        for (; v + static_cast<size_t>(kStepUnroll - 1) * stride < nVec;
             v += static_cast<size_t>(kStepUnroll) * stride) {
            uint32_t e0[kStepUnroll];
            uint32_t e1[kStepUnroll];
            uint32_t a0[kStepUnroll];
            uint32_t a1[kStepUnroll];
            uint32_t a2[kStepUnroll];
            uint32_t a3[kStepUnroll];
#pragma unroll
            for (int u = 0; u < kStepUnroll; ++u) {
                const size_t idx = v + static_cast<size_t>(u) * stride;
                e0[u]            = expU32[idx];
                e1[u]            = expSkew != 0u ? expU32[idx + 1] : 0u;
                const size_t si  = idx * 3;
                a0[u]            = sfU32[si + 0];
                a1[u]            = sfU32[si + 1];
                a2[u]            = sfU32[si + 2];
                a3[u]            = sfSkew != 0u ? sfU32[si + 3] : 0u;
            }
#pragma unroll
            for (int u = 0; u < kStepUnroll; ++u) {
                const size_t idx  = v + static_cast<size_t>(u) * stride;
                const uint32_t e  = expSkew == 0u
                         ? e0[u]
                         : __funnelshift_r(e0[u], e1[u], eSh);
                const uint32_t s0 = sfSkew == 0u
                        ? a0[u]
                        : __funnelshift_r(a0[u], a1[u], sSh);
                const uint32_t s1 = sfSkew == 0u
                        ? a1[u]
                        : __funnelshift_r(a1[u], a2[u], sSh);
                const uint32_t s2 = sfSkew == 0u
                        ? a2[u]
                        : __funnelshift_r(a2[u], a3[u], sSh);
                dstU4[idx]        = decodeF32Vec4(e, s0, s1, s2);
            }
        }
        for (; v < nVec; v += stride) {
            const uint32_t e0 = expU32[v];
            const uint32_t e1 = expSkew != 0u ? expU32[v + 1] : 0u;
            const size_t si   = v * 3;
            const uint32_t a0 = sfU32[si + 0];
            const uint32_t a1 = sfU32[si + 1];
            const uint32_t a2 = sfU32[si + 2];
            const uint32_t a3 = sfSkew != 0u ? sfU32[si + 3] : 0u;
            const uint32_t e =
                    expSkew == 0u ? e0 : __funnelshift_r(e0, e1, eSh);
            const uint32_t s0 =
                    sfSkew == 0u ? a0 : __funnelshift_r(a0, a1, sSh);
            const uint32_t s1 =
                    sfSkew == 0u ? a1 : __funnelshift_r(a1, a2, sSh);
            const uint32_t s2 =
                    sfSkew == 0u ? a2 : __funnelshift_r(a2, a3, sSh);
            dstU4[v] = decodeF32Vec4(e, s0, s1, s2);
        }

        const size_t bodyElts  = bodyEnd - head;
        const size_t totalEdge = count - bodyElts;
        for (size_t idx = tid; idx < totalEdge; idx += stride) {
            const size_t i = idx < head ? idx : idx + bodyElts;
            dst[i]         = decodeF32Elt(
                    exponent[i], readF32SignFrac(signFrac + i * 3));
        }
    }
};

// ----------------------------------------------------------------------------
// Scheduling kernels for F16 and F32
// ----------------------------------------------------------------------------

// Flat single-run kernel: peels head and tail once across the entire run.
template <typename Op>
__global__ __launch_bounds__(kThreads) void decodeFlatSingleRunKernel(
        FloatDeconRunDesc run)
{
    const size_t tid =
            static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    Op::decode(
            run.exponent_d, run.signFrac_d, run.dst_d, run.nbElts, tid, stride);
}

// Direct small-run kernel: assigns kGroupThreads (32 or 128) threads per run
// with no binary search and no block barrier.
template <typename Op, unsigned kGroupThreads>
__global__ __launch_bounds__(kSmallThreads) void decodeSmallRunsGroupKernel(
        const FloatDeconRunDesc* __restrict__ runs,
        uint32_t numRuns)
{
    constexpr unsigned kGroupsPerBlk = kSmallThreads / kGroupThreads;
    const unsigned localTid          = threadIdx.x & (kGroupThreads - 1u);
    const unsigned groupInBlk        = threadIdx.x / kGroupThreads;
    const size_t groupId =
            static_cast<size_t>(blockIdx.x) * kGroupsPerBlk + groupInBlk;
    const size_t totalGroups = static_cast<size_t>(gridDim.x) * kGroupsPerBlk;
    for (size_t i = groupId; i < numRuns; i += totalGroups) {
        const FloatDeconRunDesc& run = runs[i];
        Op::decode(
                run.exponent_d,
                run.signFrac_d,
                run.dst_d,
                run.nbElts,
                localTid,
                kGroupThreads);
    }
}

// Block-tiled kernel for large multi-run batches: keeps all 8 warps reading
// contiguous cache lines and uses alternating shared slots for one barrier per
// tile.
template <typename Op>
__global__ __launch_bounds__(kThreads) void decodeBlockTiledRunsKernel(
        const FloatDeconRunDesc* __restrict__ runs,
        uint32_t numRuns,
        size_t tileElts,
        uint32_t totalTiles)
{
    __shared__ uint32_t sRunIdx[2];
    uint32_t prevRun = 0;
    unsigned slot    = 0;
    for (size_t tile = blockIdx.x; tile < totalTiles; tile += gridDim.x) {
        if (threadIdx.x == 0) {
            prevRun       = findRunOfTile(runs, numRuns, tile, prevRun);
            sRunIdx[slot] = prevRun;
        }
        __syncthreads();
        const uint32_t runIdx = sRunIdx[slot];
        slot ^= 1u;

        const FloatDeconRunDesc& run = runs[runIdx];
        const uint32_t prevTiles = runIdx == 0 ? 0u : runs[runIdx - 1].tileEnd;
        const size_t startElt    = (tile - prevTiles) * tileElts;
        const size_t rem         = run.nbElts - startElt;
        const size_t count       = rem < tileElts ? rem : tileElts;
        Op::decode(
                run.exponent_d + startElt,
                run.signFrac_d + startElt * Op::kSignFracBytes,
                static_cast<uint8_t*>(run.dst_d) + startElt * Op::kEltBytes,
                count,
                threadIdx.x,
                blockDim.x);
    }
}

// Warp-tiled kernel for jagged batches containing many small runs alongside
// large runs: avoids stalling full blocks on tiny runs and uses no block
// barriers.
template <typename Op>
__global__ __launch_bounds__(kThreads) void decodeWarpTiledRunsKernel(
        const FloatDeconRunDesc* __restrict__ runs,
        uint32_t numRuns,
        size_t tileElts,
        uint32_t totalTiles)
{
    const unsigned lane      = threadIdx.x & 31u;
    const unsigned warpInBlk = threadIdx.x >> 5;
    const unsigned warpsPerB = blockDim.x >> 5;
    const size_t globalWarp =
            static_cast<size_t>(blockIdx.x) * warpsPerB + warpInBlk;
    const size_t totalWarps = static_cast<size_t>(gridDim.x) * warpsPerB;

    uint32_t prevRun = 0;
    for (size_t tile = globalWarp; tile < totalTiles; tile += totalWarps) {
        if (lane == 0u) {
            prevRun = findRunOfTile(runs, numRuns, tile, prevRun);
        }
        const uint32_t runIdx        = __shfl_sync(kFullMask, prevRun, 0);
        const FloatDeconRunDesc& run = runs[runIdx];
        const uint32_t prevTiles = runIdx == 0 ? 0u : runs[runIdx - 1].tileEnd;
        const size_t startElt    = (tile - prevTiles) * tileElts;
        const size_t rem         = run.nbElts - startElt;
        const size_t count       = rem < tileElts ? rem : tileElts;
        Op::decode(
                run.exponent_d + startElt,
                run.signFrac_d + startElt * Op::kSignFracBytes,
                static_cast<uint8_t*>(run.dst_d) + startElt * Op::kEltBytes,
                count,
                lane,
                32);
    }
}

// ----------------------------------------------------------------------------
// DecodeKernel hooks (shared across BF16, F32, F16)
// ----------------------------------------------------------------------------

template <typename Spec>
bool acceptsRun(const CodecRunInfo& run)
{
    return isFloatDeconstructRun(run, Spec::kLayout);
}

template <typename Spec>
ZL_Report measureRuns(
        poly::span<const CodecRunInfo> runs,
        ShardMeasure& measure)
{
    // A DecodeKernel entry gets no operation context to report into.
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (runs.size() > std::numeric_limits<uint32_t>::max()) {
        ZL_ERR(temporaryLibraryLimitation,
               "%s: too many runs for one launch",
               Spec::kName);
    }
    size_t minTilesAtMax = 0;
    for (const CodecRunInfo& run : runs) {
        ZL_ERR_IF_LT(run.inputs.size(), 2, logicError);
        const size_t tiles = ceilDiv(run.inputs[1].shape.numElts, kMaxTileElts);
        if (tiles > std::numeric_limits<uint32_t>::max() - minTilesAtMax) {
            ZL_ERR(temporaryLibraryLimitation,
                   "%s: the runs have more tiles than one launch indexes",
                   Spec::kName);
        }
        minTilesAtMax += tiles;
    }
    measure                        = {};
    measure.scratch.numDescriptors = runs.size();
    measure.values[0]              = minTilesAtMax;
    return ZL_returnSuccess();
}

template <typename Spec>
ZL_Report chooseLaunch(
        poly::span<const ShardMeasure> shards,
        BatchChoices& choices)
{
    // A DecodeKernel entry gets no operation context to report into.
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t totalRuns  = 0;
    size_t totalTiles = 0;
    for (const ShardMeasure& shard : shards) {
        if (shard.scratch.numDescriptors
            > std::numeric_limits<uint32_t>::max() - totalRuns) {
            ZL_ERR(allocation,
                   "%s: the shards have more runs than one launch indexes",
                   Spec::kName);
        }
        totalRuns += shard.scratch.numDescriptors;
        if (shard.values[0]
            > std::numeric_limits<uint32_t>::max() - totalTiles) {
            ZL_ERR(allocation,
                   "%s: the shards have more tiles than one launch indexes",
                   Spec::kName);
        }
        totalTiles += shard.values[0];
    }
    choices                = {};
    choices.descriptorSize = sizeof(FloatDeconRunDesc);
    choices.alignment      = alignof(FloatDeconRunDesc);
    return ZL_returnSuccess();
}

void writeDesc(
        poly::span<std::byte> descriptors_h,
        size_t index,
        const FloatDeconRunDesc& desc)
{
    const auto* const src           = reinterpret_cast<const std::byte*>(&desc);
    const poly::span<std::byte> dst = descriptors_h.subspan(
            index * sizeof(FloatDeconRunDesc), sizeof(FloatDeconRunDesc));
    std::copy_n(src, sizeof(FloatDeconRunDesc), dst.data());
}

FloatDeconRunDesc readDesc(
        poly::span<const std::byte> descriptors_h,
        size_t index)
{
    FloatDeconRunDesc desc{};
    const poly::span<const std::byte> src = descriptors_h.subspan(
            index * sizeof(FloatDeconRunDesc), sizeof(FloatDeconRunDesc));
    std::copy_n(
            src.data(),
            sizeof(FloatDeconRunDesc),
            reinterpret_cast<std::byte*>(&desc));
    return desc;
}

template <typename Spec>
ZL_Report describeRuns(
        const BatchChoices&,
        poly::span<const BoundCodecRun> runs,
        poly::span<std::byte> descriptors_h)
{
    // A DecodeKernel entry gets no operation context to report into.
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_GT(
            runs.size(),
            std::numeric_limits<uint32_t>::max(),
            allocation,
            "%s: too many runs for one launch",
            Spec::kName);
    const size_t expectedBytes = runs.size() * sizeof(FloatDeconRunDesc);
    ZL_ERR_IF_NE(
            descriptors_h.size(),
            expectedBytes,
            logicError,
            "%s: descriptor buffer size %zu does not match %zu runs",
            Spec::kName,
            descriptors_h.size(),
            runs.size());
    for (size_t i = 0; i < runs.size(); ++i) {
        const std::optional<FloatDeconstructStreams> streams =
                floatDeconstructStreamsOf(runs[i], Spec::kLayout);
        ZL_ERR_IF(
                !streams.has_value()
                        || reinterpret_cast<uintptr_t>(streams->dst_d)
                                        % alignof(typename Spec::Word)
                                != 0,
                parameter_invalid,
                "%s: a run has a null or misaligned address",
                Spec::kName);
        const FloatDeconRunDesc desc{
            .exponent_d = streams->exponent_d,
            .signFrac_d = streams->signFrac_d,
            .dst_d      = streams->dst_d,
            .nbElts     = streams->nbElts,
            .tileEnd    = 0,
        };
        writeDesc(descriptors_h, i, desc);
    }
    return ZL_returnSuccess();
}

bool buildActiveRunsWithTileEnds(
        poly::span<const std::byte> descriptors_h,
        size_t numRuns,
        size_t activeCount,
        size_t tileElts,
        std::vector<FloatDeconRunDesc>& activeRuns,
        size_t& totalTiles)
{
    activeRuns.clear();
    activeRuns.reserve(activeCount);
    totalTiles = 0;
    for (size_t i = 0; i < numRuns; ++i) {
        FloatDeconRunDesc desc = readDesc(descriptors_h, i);
        if (desc.nbElts == 0) {
            continue;
        }
        const size_t tiles = ceilDiv(desc.nbElts, tileElts);
        if (tiles > std::numeric_limits<uint32_t>::max() - totalTiles) {
            return false;
        }
        totalTiles += tiles;
        desc.tileEnd = static_cast<uint32_t>(totalTiles);
        activeRuns.push_back(desc);
    }
    return true;
}

void buildBf16ActiveRuns(
        const Bf16DeconElementRange* ranges_h,
        uint32_t numRanges,
        size_t tileElts,
        std::vector<FloatDeconRunDesc>& active,
        size_t& totalTiles)
{
    active.clear();
    active.reserve(numRanges);
    totalTiles = 0;
    for (uint32_t i = 0; i < numRanges; ++i) {
        const Bf16DeconElementRange& r = ranges_h[i];
        if (r.nbElts == 0) {
            continue;
        }
        const size_t tiles = ceilDiv(r.nbElts, tileElts);
        if (tiles > std::numeric_limits<uint32_t>::max() - totalTiles) {
            throw std::runtime_error(
                    "bf16 decode: tile count exceeds uint32_t limit");
        }
        totalTiles += tiles;
        active.push_back(
                FloatDeconRunDesc{
                        .exponent_d = r.exponent,
                        .signFrac_d = r.signFrac,
                        .dst_d      = r.dst,
                        .nbElts     = r.nbElts,
                        .tileEnd    = static_cast<uint32_t>(totalTiles),
                });
    }
}

template <typename Spec>
ZL_Report launchBf16Descriptors(
        const BatchChoices& choices,
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        size_t scratchBytes,
        FailureOutputs failure,
        void* stream)
{
    // A DecodeKernel entry gets no operation context to report into.
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (!hasValidFailureOutputs(failure)) {
        ZL_ERR(parameter_invalid,
               "%s: invalid device failure outputs for launch",
               Spec::kName);
    }
    if (choices.descriptorSize != sizeof(FloatDeconRunDesc)
        || descriptors_h.size() % sizeof(FloatDeconRunDesc) != 0) {
        ZL_ERR(logicError,
               "%s: descriptor buffer size %zu is not a multiple of "
               "descriptor size %zu",
               Spec::kName,
               descriptors_h.size(),
               choices.descriptorSize);
    }
    if (descriptors_h.empty()) {
        return ZL_returnSuccess();
    }
    const size_t numRuns = descriptors_h.size() / sizeof(FloatDeconRunDesc);
    ZL_ERR_IF_GT(
            numRuns,
            std::numeric_limits<uint32_t>::max(),
            allocation,
            "%s: too many runs for one launch",
            Spec::kName);

    auto* const cudaStream = static_cast<cudaStream_t>(stream);
    try {
        size_t totalElts       = 0;
        size_t activeCount     = 0;
        size_t lastActiveIndex = 0;
        for (size_t i = 0; i < numRuns; ++i) {
            const FloatDeconRunDesc desc = readDesc(descriptors_h, i);
            if (desc.nbElts > 0) {
                totalElts = saturatingAdd(totalElts, desc.nbElts);
                ++activeCount;
                lastActiveIndex = i;
            }
        }
        if (activeCount == 0) {
            return ZL_returnSuccess();
        }

        const size_t tileElts = tileEltsForBatch(totalElts);
        if (activeCount == 1) {
            const FloatDeconRunDesc desc =
                    readDesc(descriptors_h, lastActiveIndex);
            const size_t tiles = ceilDiv(desc.nbElts, tileElts);
            ZL_ERR_IF_GT(
                    tiles,
                    std::numeric_limits<uint32_t>::max(),
                    logicError,
                    "%s: run exceeds 32-bit tile index",
                    Spec::kName);
            const cudaError_t err = launchSingleRun<Spec>(
                    desc, tileElts, static_cast<uint32_t>(tiles), cudaStream);
            if (err != cudaSuccess) {
                ZL_ERR(transform_executionFailure,
                       "%s: %s",
                       Spec::kName,
                       cudaGetErrorString(err));
            }
            return ZL_returnSuccess();
        }

        const size_t uploadBytes = activeCount * sizeof(FloatDeconRunDesc);
        if (scratch_d == nullptr || scratchBytes < uploadBytes
            || reinterpret_cast<uintptr_t>(scratch_d)
                            % alignof(FloatDeconRunDesc)
                    != 0) {
            ZL_ERR(logicError,
                   "%s: scratch is misaligned or has %zu bytes for %zu bytes "
                   "of descriptors",
                   Spec::kName,
                   scratchBytes,
                   uploadBytes);
        }

        std::vector<FloatDeconRunDesc> activeRuns;
        size_t totalTiles = 0;
        ZL_ERR_IF_NOT(
                buildActiveRunsWithTileEnds(
                        descriptors_h,
                        numRuns,
                        activeCount,
                        tileElts,
                        activeRuns,
                        totalTiles),
                logicError,
                "%s: batch exceeds 32-bit tile index",
                Spec::kName);

        auto* const runs_d        = static_cast<FloatDeconRunDesc*>(scratch_d);
        const cudaError_t copyErr = cudaMemcpyAsync(
                runs_d,
                activeRuns.data(),
                uploadBytes,
                cudaMemcpyHostToDevice,
                cudaStream);
        if (copyErr != cudaSuccess) {
            ZL_ERR(transform_executionFailure,
                   "%s: %s",
                   Spec::kName,
                   cudaGetErrorString(copyErr));
        }
        const cudaError_t launchErr = launchBatchedRuns<Spec>(
                runs_d,
                static_cast<uint32_t>(activeRuns.size()),
                tileElts,
                static_cast<uint32_t>(totalTiles),
                cudaStream);
        if (launchErr != cudaSuccess) {
            ZL_ERR(transform_executionFailure,
                   "%s: %s",
                   Spec::kName,
                   cudaGetErrorString(launchErr));
        }
        return ZL_returnSuccess();
    } catch (const std::bad_alloc&) {
        ZL_ERR(allocation, "%s: allocation failed", Spec::kName);
    } catch (const std::exception& e) {
        ZL_ERR(transform_executionFailure, "%s: %s", Spec::kName, e.what());
    } catch (...) {
        ZL_ERR(transform_executionFailure,
               "%s: unknown exception",
               Spec::kName);
    }
}

template <typename Op>
cudaError_t launchFlatSingle(const FloatDeconRunDesc& run, cudaStream_t stream)
{
    const auto kernel = decodeFlatSingleRunKernel<Op>;
    const uint32_t maxGrid =
            fillGpuGrid(reinterpret_cast<const void*>(kernel), kThreads);
    const size_t need   = ceilDiv(run.nbElts, 2048);
    const uint32_t grid = static_cast<uint32_t>(
            std::max<size_t>(1, std::min<size_t>(maxGrid, need)));
    return launchKernel(kernel, grid, kThreads, 0, stream, run);
}

template <typename Op, unsigned kGroupThreads>
cudaError_t launchSmallRunsGroup(
        const FloatDeconRunDesc* runs_d,
        uint32_t numRuns,
        cudaStream_t stream)
{
    constexpr unsigned kGroupsPerBlk = kSmallThreads / kGroupThreads;
    const auto kernel = decodeSmallRunsGroupKernel<Op, kGroupThreads>;
    const uint32_t maxGrid =
            fillGpuGrid(reinterpret_cast<const void*>(kernel), kSmallThreads);
    const size_t need   = ceilDiv(numRuns, kGroupsPerBlk);
    const uint32_t grid = static_cast<uint32_t>(
            std::max<size_t>(1, std::min<size_t>(maxGrid, need)));
    return launchKernel(
            kernel, grid, kSmallThreads, 0, stream, runs_d, numRuns);
}

template <typename Op>
cudaError_t launchBlockTiled(
        const FloatDeconRunDesc* runs_d,
        uint32_t numRuns,
        size_t tileElts,
        uint32_t totalTiles,
        cudaStream_t stream)
{
    const auto kernel   = decodeBlockTiledRunsKernel<Op>;
    const uint32_t grid = static_cast<uint32_t>(std::min<size_t>(
            totalTiles,
            fillGpuGrid(reinterpret_cast<const void*>(kernel), kThreads)));
    return launchKernel(
            kernel,
            grid,
            kThreads,
            0,
            stream,
            runs_d,
            numRuns,
            tileElts,
            totalTiles);
}

template <typename Op>
cudaError_t launchWarpTiled(
        const FloatDeconRunDesc* runs_d,
        uint32_t numRuns,
        size_t tileElts,
        uint32_t totalTiles,
        cudaStream_t stream)
{
    constexpr unsigned kWarpsPerBlk = kThreads / 32;
    const auto kernel               = decodeWarpTiledRunsKernel<Op>;
    const uint32_t maxGrid =
            fillGpuGrid(reinterpret_cast<const void*>(kernel), kThreads);
    const size_t need   = ceilDiv(totalTiles, kWarpsPerBlk);
    const uint32_t grid = static_cast<uint32_t>(
            std::max<size_t>(1, std::min<size_t>(maxGrid, need)));
    return launchKernel(
            kernel,
            grid,
            kThreads,
            0,
            stream,
            runs_d,
            numRuns,
            tileElts,
            totalTiles);
}

template <typename AlignedOp, typename SkewedOp>
ZL_Report launchOptimizedDescriptors(
        const BatchChoices& choices,
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        size_t scratchBytes,
        FailureOutputs failure,
        void* stream)
{
    // A DecodeKernel entry gets no operation context to report into.
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (!hasValidFailureOutputs(failure)) {
        ZL_ERR(parameter_invalid,
               "%s: invalid device failure outputs for launch",
               AlignedOp::kName);
    }
    if (choices.descriptorSize != sizeof(FloatDeconRunDesc)
        || descriptors_h.size() % sizeof(FloatDeconRunDesc) != 0) {
        ZL_ERR(logicError,
               "%s: descriptor buffer size %zu is not a multiple of "
               "descriptor size %zu",
               AlignedOp::kName,
               descriptors_h.size(),
               choices.descriptorSize);
    }
    if (descriptors_h.empty()) {
        return ZL_returnSuccess();
    }
    const size_t numRuns = descriptors_h.size() / sizeof(FloatDeconRunDesc);
    ZL_ERR_IF_GT(
            numRuns,
            std::numeric_limits<uint32_t>::max(),
            allocation,
            "%s: too many runs for one launch",
            AlignedOp::kName);

    auto* const cudaStream = static_cast<cudaStream_t>(stream);
    try {
        size_t totalElts       = 0;
        size_t maxRunElts      = 0;
        size_t activeCount     = 0;
        size_t lastActiveIndex = 0;
        bool allAligned        = true;
        for (size_t i = 0; i < numRuns; ++i) {
            const FloatDeconRunDesc desc = readDesc(descriptors_h, i);
            if (desc.nbElts > 0) {
                totalElts  = saturatingAdd(totalElts, desc.nbElts);
                maxRunElts = std::max(maxRunElts, desc.nbElts);
                allAligned = allAligned && AlignedOp::isAligned(desc);
                ++activeCount;
                lastActiveIndex = i;
            }
        }
        if (activeCount == 0) {
            return ZL_returnSuccess();
        }

        if (activeCount == 1) {
            const FloatDeconRunDesc desc =
                    readDesc(descriptors_h, lastActiveIndex);
            const cudaError_t err = allAligned
                    ? launchFlatSingle<AlignedOp>(desc, cudaStream)
                    : launchFlatSingle<SkewedOp>(desc, cudaStream);
            if (err != cudaSuccess) {
                ZL_ERR(transform_executionFailure,
                       "%s: %s",
                       AlignedOp::kName,
                       cudaGetErrorString(err));
            }
            return ZL_returnSuccess();
        }

        const size_t uploadBytes = activeCount * sizeof(FloatDeconRunDesc);
        if (scratch_d == nullptr || scratchBytes < uploadBytes
            || reinterpret_cast<uintptr_t>(scratch_d)
                            % alignof(FloatDeconRunDesc)
                    != 0) {
            ZL_ERR(logicError,
                   "%s: scratch is misaligned or has %zu bytes for %zu bytes "
                   "of descriptors",
                   AlignedOp::kName,
                   scratchBytes,
                   uploadBytes);
        }

        auto* const runs_d = static_cast<FloatDeconRunDesc*>(scratch_d);
        if (maxRunElts <= kSmallBlockRunMax) {
            // Copy into local pageable storage so cudaMemcpyAsync finishes its
            // host read before launch() returns even if descriptors_h is pinned
            // host memory that the caller immediately reuses.
            std::vector<FloatDeconRunDesc> activeRuns;
            activeRuns.reserve(activeCount);
            for (size_t i = 0; i < numRuns; ++i) {
                const FloatDeconRunDesc desc = readDesc(descriptors_h, i);
                if (desc.nbElts > 0) {
                    activeRuns.push_back(desc);
                }
            }
            const cudaError_t copyErr = cudaMemcpyAsync(
                    runs_d,
                    activeRuns.data(),
                    uploadBytes,
                    cudaMemcpyHostToDevice,
                    cudaStream);
            if (copyErr != cudaSuccess) {
                ZL_ERR(transform_executionFailure,
                       "%s: %s",
                       AlignedOp::kName,
                       cudaGetErrorString(copyErr));
            }
            const uint32_t nr = static_cast<uint32_t>(activeCount);
            cudaError_t launchErr;
            if (maxRunElts <= kSmallWarpRunMax) {
                launchErr = allAligned ? launchSmallRunsGroup<AlignedOp, 32>(
                                                 runs_d, nr, cudaStream)
                                       : launchSmallRunsGroup<SkewedOp, 32>(
                                                 runs_d, nr, cudaStream);
            } else {
                launchErr = allAligned ? launchSmallRunsGroup<AlignedOp, 128>(
                                                 runs_d, nr, cudaStream)
                                       : launchSmallRunsGroup<SkewedOp, 128>(
                                                 runs_d, nr, cudaStream);
            }
            if (launchErr != cudaSuccess) {
                ZL_ERR(transform_executionFailure,
                       "%s: %s",
                       AlignedOp::kName,
                       cudaGetErrorString(launchErr));
            }
            return ZL_returnSuccess();
        }

        const bool useWarpTiled = totalElts <= kJaggedMaxTotalElts
                && (totalElts / activeCount) < kJaggedAvgRunCutoff;
        const size_t tileElts = useWarpTiled
                ? ceilDiv(std::min(
                                  std::max(
                                          ceilDiv(totalElts, kWarpTargetTiles),
                                          kWarpMinTileElts),
                                  kWarpMaxTileElts),
                          16)
                        * 16
                : tileEltsForBatch(totalElts);

        std::vector<FloatDeconRunDesc> activeRuns;
        size_t totalTiles = 0;
        ZL_ERR_IF_NOT(
                buildActiveRunsWithTileEnds(
                        descriptors_h,
                        numRuns,
                        activeCount,
                        tileElts,
                        activeRuns,
                        totalTiles),
                logicError,
                "%s: batch exceeds 32-bit tile index",
                AlignedOp::kName);

        const cudaError_t copyErr = cudaMemcpyAsync(
                runs_d,
                activeRuns.data(),
                uploadBytes,
                cudaMemcpyHostToDevice,
                cudaStream);
        if (copyErr != cudaSuccess) {
            ZL_ERR(transform_executionFailure,
                   "%s: %s",
                   AlignedOp::kName,
                   cudaGetErrorString(copyErr));
        }
        const uint32_t nr = static_cast<uint32_t>(activeRuns.size());
        const uint32_t nt = static_cast<uint32_t>(totalTiles);
        cudaError_t launchErr;
        if (useWarpTiled) {
            launchErr = allAligned
                    ? launchWarpTiled<AlignedOp>(
                              runs_d, nr, tileElts, nt, cudaStream)
                    : launchWarpTiled<SkewedOp>(
                              runs_d, nr, tileElts, nt, cudaStream);
        } else {
            launchErr = allAligned
                    ? launchBlockTiled<AlignedOp>(
                              runs_d, nr, tileElts, nt, cudaStream)
                    : launchBlockTiled<SkewedOp>(
                              runs_d, nr, tileElts, nt, cudaStream);
        }
        if (launchErr != cudaSuccess) {
            ZL_ERR(transform_executionFailure,
                   "%s: %s",
                   AlignedOp::kName,
                   cudaGetErrorString(launchErr));
        }
        return ZL_returnSuccess();
    } catch (const std::bad_alloc&) {
        ZL_ERR(allocation, "%s: allocation failed", AlignedOp::kName);
    } catch (const std::exception& e) {
        ZL_ERR(transform_executionFailure,
               "%s: %s",
               AlignedOp::kName,
               e.what());
    } catch (...) {
        ZL_ERR(transform_executionFailure,
               "%s: unknown exception",
               AlignedOp::kName);
    }
}

constexpr DecodeKernel makeBf16DecodeKernel()
{
    return {
        .name     = Bf16KernelSpec::kName,
        .accepts  = acceptsRun<Bf16KernelSpec>,
        .measure  = measureRuns<Bf16KernelSpec>,
        .choose   = chooseLaunch<Bf16KernelSpec>,
        .describe = describeRuns<Bf16KernelSpec>,
        .launch   = launchBf16Descriptors<Bf16KernelSpec>,
    };
}

template <typename AlignedOp, typename SkewedOp>
constexpr DecodeKernel makeOptimizedDecodeKernel()
{
    return {
        .name     = AlignedOp::kName,
        .accepts  = acceptsRun<AlignedOp>,
        .measure  = measureRuns<AlignedOp>,
        .choose   = chooseLaunch<AlignedOp>,
        .describe = describeRuns<AlignedOp>,
        .launch   = launchOptimizedDescriptors<AlignedOp, SkewedOp>,
    };
}

} // namespace

poly::span<const DecodeKernel> floatDeconstructCudaKernels(
        const CudaTarget& target)
{
    (void)target;
    static constexpr DecodeKernel kKernels[] = {
        makeBf16DecodeKernel(),
        makeOptimizedDecodeKernel<F32AlignedOp, F32SkewedOp>(),
        makeOptimizedDecodeKernel<F16AlignedOp, F16SkewedOp>(),
    };
    return kKernels;
}

Bf16DecodePlan::Bf16DecodePlan(
        const Bf16DeconElementRange* ranges_h,
        uint32_t numRanges,
        size_t tileElts)
        : tileElts_(tileElts)
{
    validateTileElts(tileElts);
    if (numRanges == 0) {
        return;
    }
    std::vector<FloatDeconRunDesc> active;
    size_t totalTiles = 0;
    buildBf16ActiveRuns(ranges_h, numRanges, tileElts, active, totalTiles);
    if (active.empty()) {
        return;
    }
    numRuns_    = static_cast<uint32_t>(active.size());
    totalTiles_ = static_cast<uint32_t>(totalTiles);
    if (numRuns_ == 1) {
        singleRun_ = active[0];
        return;
    }
    runs_d_ = deviceAlloc<FloatDeconRunDesc>(numRuns_);
    ZL_CUDA_CHECK(cudaMemcpy(
            runs_d_.get(),
            active.data(),
            static_cast<size_t>(numRuns_) * sizeof(FloatDeconRunDesc),
            cudaMemcpyHostToDevice));
    // Synchronize the legacy default stream so immediate launches on a
    // cudaStreamNonBlocking stream observe completed descriptor DMA.
    ZL_CUDA_CHECK(cudaStreamSynchronize(nullptr));
}

void Bf16DecodePlan::launch(cudaStream_t stream) const
{
    if (totalTiles_ == 0) {
        return;
    }
    if (numRuns_ == 1) {
        ZL_CUDA_CHECK(
                launchSingleRun<Bf16KernelSpec>(
                        singleRun_, tileElts_, totalTiles_, stream));
        return;
    }
    ZL_CUDA_CHECK(
            launchBatchedRuns<Bf16KernelSpec>(
                    runs_d_.get(), numRuns_, tileElts_, totalTiles_, stream));
}

KernelLaunchInfo Bf16DecodePlan::launchInfo() const
{
    if (numRuns_ == 1) {
        return launchInfoFor(
                reinterpret_cast<const void*>(
                        decodeSingleRunKernel<Bf16KernelSpec>),
                kThreads);
    }
    return bf16DeconDecodeLaunchInfo();
}

void bf16DeconDecode(
        const Bf16DeconElementRange* ranges_h,
        uint32_t numRanges,
        size_t tileElts,
        cudaStream_t stream)
{
    validateTileElts(tileElts);
    if (numRanges == 0) {
        return;
    }
    std::vector<FloatDeconRunDesc> active;
    size_t totalTiles = 0;
    buildBf16ActiveRuns(ranges_h, numRanges, tileElts, active, totalTiles);
    if (active.empty()) {
        return;
    }
    if (active.size() == 1) {
        ZL_CUDA_CHECK(
                launchSingleRun<Bf16KernelSpec>(
                        active[0],
                        tileElts,
                        static_cast<uint32_t>(totalTiles),
                        stream));
        return;
    }
    StreamScratch<FloatDeconRunDesc> runs_d(active.size(), stream);
    ZL_CUDA_CHECK(cudaMemcpyAsync(
            runs_d.get(),
            active.data(),
            active.size() * sizeof(FloatDeconRunDesc),
            cudaMemcpyHostToDevice,
            stream));
    ZL_CUDA_CHECK(
            launchBatchedRuns<Bf16KernelSpec>(
                    runs_d.get(),
                    static_cast<uint32_t>(active.size()),
                    tileElts,
                    static_cast<uint32_t>(totalTiles),
                    stream));
}

KernelLaunchInfo bf16DeconDecodeLaunchInfo()
{
    return launchInfoFor(
            reinterpret_cast<const void*>(
                    decodeBatchedRunsKernel<Bf16KernelSpec>),
            kThreads);
}

} // namespace openzl::gpu
