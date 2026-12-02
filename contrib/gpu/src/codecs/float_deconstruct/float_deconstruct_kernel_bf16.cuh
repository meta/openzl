// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_kernel.cuh"

namespace openzl::gpu {

// Each bf16 element is one exponent byte and one signFrac byte.
template <>
struct FloatDeconstructCudaStep<BFloat16> {
    using Range = FloatDeconstructCodec<BFloat16>::Range;

    static constexpr const char* kName = "float_deconstruct.bf16.cuda";
    // uchar4 from each input, ushort4 out.
    static constexpr int kVec             = 4;
    static constexpr int kUnroll          = 2;
    static constexpr size_t kMaxSliceElts = kDefaultMaxSliceElts;

    struct Loaded {
        uchar4 exponent;
        uchar4 signFrac;
    };

    __device__ static Loaded load(const Range& r, size_t v)
    {
        return { *reinterpret_cast<const uchar4*>(r.exponent + v * kVec),
                 *reinterpret_cast<const uchar4*>(r.signFrac + v * kVec) };
    }

    __device__ static void store(const Range& r, size_t v, const Loaded& in)
    {
        ushort4 out;
        out.x = decodeBf16Elt(in.exponent.x, in.signFrac.x);
        out.y = decodeBf16Elt(in.exponent.y, in.signFrac.y);
        out.z = decodeBf16Elt(in.exponent.z, in.signFrac.z);
        out.w = decodeBf16Elt(in.exponent.w, in.signFrac.w);
        *reinterpret_cast<ushort4*>(r.dst + v * kVec) = out;
    }
};

} // namespace openzl::gpu
