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
 * The vector step covers 4-byte values with 1-byte indices: one word of 4
 * indices and one 16-byte store. Other widths decode element by element.
 * Planning rejects indices into an empty alphabet, so alphabet[0] exists.
 */
struct TokenizeNumericCudaKernel
        : TokenizeNumericCodec,
          ElementwiseKernel<TokenizeNumericCudaKernel, TokenizeNumericCodec>,
          CudaKernel<TokenizeNumericCudaKernel> {
    using Range = TokenizeNumericCodec::Range;

    static constexpr const char* kName    = "tokenize_numeric.cuda";
    static constexpr int kVec             = 4;
    static constexpr int kUnroll          = 2;
    static constexpr size_t kMaxSliceElts = kDefaultMaxSliceElts;

    using Loaded = uint32_t;

    __device__ static bool vecAligned(const Range& r)
    {
        return r.eltWidth == 4 && r.idxWidth == 1
                && reinterpret_cast<uintptr_t>(r.indices_d) % 4 == 0
                && reinterpret_cast<uintptr_t>(r.alphabet_d) % 4 == 0
                && reinterpret_cast<uintptr_t>(r.dst_d) % 16 == 0;
    }

    __device__ static Loaded load(const Range& r, size_t v)
    {
        return *reinterpret_cast<const uint32_t*>(r.indices_d + 4 * v);
    }

    __device__ static uint32_t value4(const Range& r, uint32_t idx)
    {
        return reinterpret_cast<const uint32_t*>(
                r.alphabet_d)[idx < r.alphabetSize ? idx : 0];
    }

    __device__ static void store(const Range& r, size_t v, const Loaded& idx)
    {
        const uint4 out = make_uint4(
                value4(r, idx & 0xFF),
                value4(r, (idx >> 8) & 0xFF),
                value4(r, (idx >> 16) & 0xFF),
                value4(r, idx >> 24));
        *reinterpret_cast<uint4*>(r.dst_d + 16 * v) = out;
    }

    __device__ static void decodeElt(const Range& r, size_t i)
    {
        const uint64_t idx =
                loadWidth(r.indices_d + i * r.idxWidth, r.idxWidth);
        const uint64_t j = idx < r.alphabetSize ? idx : 0;
        storeWidth(
                r.dst_d + i * r.eltWidth,
                r.eltWidth,
                loadWidth(r.alphabet_d + j * r.eltWidth, r.eltWidth));
    }
};

} // namespace

poly::span<const DecodeKernel> tokenizeNumericCudaKernels()
{
    static constexpr DecodeKernel kKernels[] = {
        TokenizeNumericCudaKernel::decodeKernel(),
    };
    return kKernels;
}

} // namespace openzl::gpu
