// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/tokenize/decode_tokenize_cuda.hpp"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/tokenize/tokenize_codec.hpp"
#include "contrib/gpu/src/common/cuda_kernel.cuh"
#include "contrib/gpu/src/common/elementwise_kernel.cuh"
#include "contrib/gpu/src/common/width_access.cuh"

namespace openzl::gpu {
namespace {

/**
 * The vector step covers 1-byte indices with values of 2 or 4 bytes: one word
 * of 4 indices, and one 8-byte or 16-byte store. Other widths decode element
 * by element. A struct element whose width is not 1, 2, 4, or 8 bytes, or
 * whose output is not aligned to its width, copies byte by byte. Planning
 * rejects indices into an empty alphabet, so alphabet[0] exists.
 */
template <typename Layout>
struct TokenizeCudaKernel
        : TokenizeCodec<Layout>,
          ElementwiseKernel<TokenizeCudaKernel<Layout>, TokenizeCodec<Layout>>,
          CudaKernel<TokenizeCudaKernel<Layout>> {
    using Range = TokenizeRange;

    static constexpr const char* kName    = Layout::kType == ZL_Type_numeric
               ? "tokenize_numeric.cuda"
               : "tokenize_fixed.cuda";
    static constexpr int kVec             = 4;
    static constexpr int kUnroll          = 2;
    static constexpr size_t kMaxSliceElts = kDefaultMaxSliceElts;

    using Loaded = uint32_t;

    __device__ static bool vecAligned(const Range& r)
    {
        const auto alphabet = reinterpret_cast<uintptr_t>(r.alphabet_d);
        const auto dst      = reinterpret_cast<uintptr_t>(r.dst_d);
        return r.idxWidth == 1
                && reinterpret_cast<uintptr_t>(r.indices_d) % 4 == 0
                && ((r.eltWidth == 4 && alphabet % 4 == 0 && dst % 16 == 0)
                    || (r.eltWidth == 2 && alphabet % 2 == 0 && dst % 8 == 0));
    }

    __device__ static Loaded load(const Range& r, size_t v)
    {
        return *reinterpret_cast<const uint32_t*>(r.indices_d + 4 * v);
    }

    /// The alphabet value of @p idx, with the type of an aligned value of
    /// the run's width.
    template <typename Value>
    __device__ static Value valueOf(const Range& r, uint32_t idx)
    {
        return reinterpret_cast<const Value*>(
                r.alphabet_d)[idx < r.alphabetSize ? idx : 0];
    }

    __device__ static void store(const Range& r, size_t v, const Loaded& idx)
    {
        if (r.eltWidth == 4) {
            *reinterpret_cast<uint4*>(r.dst_d + 16 * v) = make_uint4(
                    valueOf<uint32_t>(r, idx & 0xFF),
                    valueOf<uint32_t>(r, (idx >> 8) & 0xFF),
                    valueOf<uint32_t>(r, (idx >> 16) & 0xFF),
                    valueOf<uint32_t>(r, idx >> 24));
            return;
        }
        *reinterpret_cast<uint2*>(r.dst_d + 8 * v) = make_uint2(
                valueOf<uint16_t>(r, idx & 0xFF)
                        | (uint32_t)valueOf<uint16_t>(r, (idx >> 8) & 0xFF)
                                << 16,
                valueOf<uint16_t>(r, (idx >> 16) & 0xFF)
                        | (uint32_t)valueOf<uint16_t>(r, idx >> 24) << 16);
    }

    __device__ static void decodeElt(const Range& r, size_t i)
    {
        const uint64_t idx =
                loadWidth(r.indices_d + i * r.idxWidth, r.idxWidth);
        const uint8_t* const src =
                r.alphabet_d + (idx < r.alphabetSize ? idx : 0) * r.eltWidth;
        uint8_t* const dst = r.dst_d + i * r.eltWidth;
        if (r.eltWidth <= 8 && (r.eltWidth & (r.eltWidth - 1)) == 0
            && (reinterpret_cast<uintptr_t>(dst) & (r.eltWidth - 1)) == 0) {
            storeWidth(dst, r.eltWidth, loadWidth(src, r.eltWidth));
            return;
        }
        for (uint32_t b = 0; b < r.eltWidth; ++b) {
            dst[b] = src[b];
        }
    }
};

} // namespace

poly::span<const DecodeKernel> tokenizeNumericCudaKernels()
{
    static constexpr DecodeKernel kKernels[] = {
        TokenizeCudaKernel<TokenizeNumericLayout>::decodeKernel(),
    };
    return kKernels;
}

poly::span<const DecodeKernel> tokenizeFixedCudaKernels()
{
    static constexpr DecodeKernel kKernels[] = {
        TokenizeCudaKernel<TokenizeFixedLayout>::decodeKernel(),
    };
    return kKernels;
}

} // namespace openzl::gpu
