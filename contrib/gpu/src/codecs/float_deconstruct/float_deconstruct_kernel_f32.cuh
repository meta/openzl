// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_kernel.cuh"

namespace openzl::gpu {

// Each f32 element is one exponent byte and 3 signFrac bytes. A 4-byte-aligned
// signFrac stays 4-byte aligned at every group of 4 elements, which is 12
// bytes.
template <>
struct FloatDeconstructCudaStep<Float32> {
    using Range = FloatDeconstructCodec<Float32>::Range;

    static constexpr const char* kName = "float_deconstruct.f32.cuda";
    // uchar4 and 3 words in, uint4 out.
    static constexpr int kVec             = 4;
    static constexpr int kUnroll          = 2;
    static constexpr size_t kMaxSliceElts = kDefaultMaxSliceElts;

    // 4 exponents, and the 12 signFrac bytes of the same 4 elements as 3
    // little-endian words.
    struct Loaded {
        uchar4 exponent;
        uint32_t signFrac[3];
    };

    __device__ static Loaded load(const Range& r, size_t v)
    {
        const uint32_t* const words = reinterpret_cast<const uint32_t*>(
                r.signFrac + v * kVec * kF32SignFracBytes);
        return { *reinterpret_cast<const uchar4*>(r.exponent + v * kVec),
                 { words[0], words[1], words[2] } };
    }

    // Splits the 3 signFrac words into 4 values of 24 bits.
    __device__ static void store(const Range& r, size_t v, const Loaded& in)
    {
        const uint32_t* const w = in.signFrac;
        uint4 out;
        out.x = decodeF32Elt(in.exponent.x, w[0] & 0xFFFFFFu);
        out.y = decodeF32Elt(
                in.exponent.y, (w[0] >> 24) | ((w[1] & 0xFFFFu) << 8));
        out.z = decodeF32Elt(
                in.exponent.z, (w[1] >> 16) | ((w[2] & 0xFFu) << 16));
        out.w = decodeF32Elt(in.exponent.w, w[2] >> 8);
        *reinterpret_cast<uint4*>(r.dst + v * kVec) = out;
    }
};

} // namespace openzl::gpu
