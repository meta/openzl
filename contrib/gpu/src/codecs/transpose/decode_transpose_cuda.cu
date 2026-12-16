// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/transpose/decode_transpose_cuda.hpp"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/transpose/transpose_codec.hpp"
#include "contrib/gpu/src/common/cuda_kernel.cuh"
#include "contrib/gpu/src/common/elementwise_kernel.cuh"

namespace openzl::gpu {
namespace {

/// Bytes 4v to 4v + 3 of @p src, whose slice holds @p n bytes. Reads only
/// aligned words that overlap the slice; the first word can start before
/// @p src, and an aligned word never crosses a page.
__device__ __forceinline__ uint32_t
transposeWord(const uint8_t* src, size_t v, size_t n)
{
    const uint8_t* const p = src + 4 * v;
    const unsigned shift   = reinterpret_cast<uintptr_t>(p) % 4;
    const auto* const w    = reinterpret_cast<const uint32_t*>(p - shift);
    if (shift == 0) {
        return w[0];
    }
    if (4 * v + 8 - shift <= n) {
        return __funnelshift_r(w[0], w[1], 8 * shift);
    }
    return p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16
            | (uint32_t)p[3] << 24;
}

/// Bytes 2i and 2i + 1 of the result hold byte i of @p a and @p b.
__device__ __forceinline__ uint2 transpose2(uint32_t a, uint32_t b)
{
    return make_uint2(__byte_perm(a, b, 0x5140), __byte_perm(a, b, 0x7362));
}

/// Word i of the result holds byte i of @p a, @p b, @p c, and @p d.
__device__ __forceinline__ uint4
transpose4(uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
    const uint2 ab = transpose2(a, b);
    const uint2 cd = transpose2(c, d);
    return make_uint4(
            __byte_perm(ab.x, cd.x, 0x5410),
            __byte_perm(ab.x, cd.x, 0x7632),
            __byte_perm(ab.y, cd.y, 0x5410),
            __byte_perm(ab.y, cd.y, 0x7632));
}

__device__ __forceinline__ void transposeElt(
        const TransposeSplitRange& r,
        size_t i)
{
    // Constant indexes keep the range in registers. A runtime index into
    // r.src_d puts the whole range in local memory, and the vector step then
    // reads its pointers from there.
#pragma unroll
    for (uint32_t k = 0; k < TransposeSplitRange::kMaxWidth; ++k) {
        if (k < r.width) {
            r.dst_d[i * r.width + k] = r.src_d[k][i];
        }
    }
}

/**
 * The vector step takes 4 elements of 2 or 4 inputs: one word from each
 * input, and one 8-byte or 16-byte store. Inputs can start at any byte, as
 * stored streams of a frame do. Other widths decode element by element.
 */
struct TransposeSplitCudaKernel
        : TransposeSplitCodec,
          ElementwiseKernel<TransposeSplitCudaKernel, TransposeSplitCodec>,
          CudaKernel<TransposeSplitCudaKernel> {
    using Range = TransposeSplitCodec::Range;

    static constexpr const char* kName    = "transpose_split.cuda";
    static constexpr int kVec             = 4;
    static constexpr int kUnroll          = 2;
    static constexpr size_t kMaxSliceElts = kDefaultMaxSliceElts;

    struct Loaded {
        uint32_t w[4];
    };

    __device__ static bool vecAligned(const Range& r)
    {
        const auto dst = reinterpret_cast<uintptr_t>(r.dst_d);
        return (r.width == 2 && dst % 8 == 0)
                || (r.width == 4 && dst % 16 == 0);
    }

    __device__ static Loaded load(const Range& r, size_t v)
    {
        Loaded in;
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) {
            if (k < r.width) {
                in.w[k] = transposeWord(r.src_d[k], v, r.nbElts);
            }
        }
        return in;
    }

    __device__ static void store(const Range& r, size_t v, const Loaded& in)
    {
        if (r.width == 2) {
            *reinterpret_cast<uint2*>(r.dst_d + 8 * v) =
                    transpose2(in.w[0], in.w[1]);
            return;
        }
        *reinterpret_cast<uint4*>(r.dst_d + 16 * v) =
                transpose4(in.w[0], in.w[1], in.w[2], in.w[3]);
    }

    __device__ static void decodeElt(const Range& r, size_t i)
    {
        transposeElt(r, i);
    }
};

/**
 * 8 inputs, as for 64-bit values. The vector step takes 4 elements: one word
 * from each input, and two 16-byte stores. This kernel is separate so that
 * its 8 words in flight do not cost the 4-input step registers.
 */
struct TransposeSplit8CudaKernel
        : TransposeSplitCodec,
          ElementwiseKernel<TransposeSplit8CudaKernel, TransposeSplitCodec>,
          CudaKernel<TransposeSplit8CudaKernel> {
    using Range = TransposeSplitCodec::Range;

    static constexpr const char* kName    = "transpose_split.8.cuda";
    static constexpr int kVec             = 4;
    static constexpr int kUnroll          = 2;
    static constexpr size_t kMaxSliceElts = kDefaultMaxSliceElts;

    static bool accepts(const CodecRunInfo& run)
    {
        return TransposeSplitCodec::accepts(run) && run.inputs.size() == 8;
    }

    struct Loaded {
        uint32_t w[8];
    };

    __device__ static bool vecAligned(const Range& r)
    {
        return reinterpret_cast<uintptr_t>(r.dst_d) % 16 == 0;
    }

    __device__ static Loaded load(const Range& r, size_t v)
    {
        Loaded in;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            in.w[k] = transposeWord(r.src_d[k], v, r.nbElts);
        }
        return in;
    }

    // Bytes 0 to 3 of each element from inputs 0 to 3, bytes 4 to 7 from
    // inputs 4 to 7.
    __device__ static void store(const Range& r, size_t v, const Loaded& in)
    {
        const uint4 lo  = transpose4(in.w[0], in.w[1], in.w[2], in.w[3]);
        const uint4 hi  = transpose4(in.w[4], in.w[5], in.w[6], in.w[7]);
        auto* const out = reinterpret_cast<uint4*>(r.dst_d + 32 * v);
        out[0]          = make_uint4(lo.x, hi.x, lo.y, hi.y);
        out[1]          = make_uint4(lo.z, hi.z, lo.w, hi.w);
    }

    __device__ static void decodeElt(const Range& r, size_t i)
    {
        transposeElt(r, i);
    }
};

} // namespace

poly::span<const DecodeKernel> transposeSplitCudaKernels()
{
    // Binding takes the first kernel that accepts a run.
    static constexpr DecodeKernel kKernels[] = {
        TransposeSplit8CudaKernel::decodeKernel(),
        TransposeSplitCudaKernel::decodeKernel(),
    };
    return kKernels;
}

} // namespace openzl::gpu
