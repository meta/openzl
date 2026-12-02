// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_codec.hpp"
#include "contrib/gpu/src/common/cuda_kernel.cuh"
#include "contrib/gpu/src/common/elementwise_kernel.cuh"

namespace openzl::gpu {

/**
 * The parts of a CUDA float_deconstruct kernel that change with the element
 * type @p Elt: the kernel's name, its vector step (kVec, kUnroll, Loaded, load,
 * store), and its slice size. Specialized in
 * float_deconstruct_kernel_<type>.cuh.
 */
template <typename Elt>
struct FloatDeconstructCudaStep;

/**
 * The CUDA float_deconstruct kernel for elements of @p Elt.
 *
 * - FloatDeconstructCodec: the binding and the element range.
 * - FloatDeconstructCudaStep: the vector step of @p Elt.
 * - ElementwiseKernel: the slices, their descriptors, and the device loop.
 * - CudaKernel: the DecodeKernel entry and the error mapping.
 *
 * A device lists FloatDeconstructKernel<Elt>::decodeKernel(). Tests and
 * benchmarks call decode() or Plan directly.
 */
template <typename Elt>
struct FloatDeconstructKernel : FloatDeconstructCodec<Elt>,
                                FloatDeconstructCudaStep<Elt>,
                                ElementwiseKernel<
                                        FloatDeconstructKernel<Elt>,
                                        FloatDeconstructCodec<Elt>>,
                                CudaKernel<FloatDeconstructKernel<Elt>> {
    using Range  = typename FloatDeconstructCodec<Elt>::Range;
    using Layout = typename FloatDeconstructCodec<Elt>::Layout;

    // A vector step loads 4-byte words from both inputs and stores kVec
    // elements at once.
    __device__ static bool vecAligned(const Range& r)
    {
        constexpr size_t kStoreBytes = FloatDeconstructCudaStep<Elt>::kVec
                * sizeof(typename Elt::Bits);
        const uintptr_t inputs = reinterpret_cast<uintptr_t>(r.exponent)
                | reinterpret_cast<uintptr_t>(r.signFrac);
        return inputs % 4 == 0
                && reinterpret_cast<uintptr_t>(r.dst) % kStoreBytes == 0;
    }

    __device__ static void decodeElt(const Range& r, size_t i)
    {
        r.dst[i] = Layout::decodeElt(
                r.exponent[i], r.signFrac + i * Layout::kSignFracBytes);
    }
};

} // namespace openzl::gpu
