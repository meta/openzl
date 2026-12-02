// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/float_deconstruct/decode_float_deconstruct_cuda.hpp"

#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_kernel_bf16.cuh"
#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_kernel_f32.cuh"

namespace openzl::gpu {

poly::span<const DecodeKernel> floatDeconstructCudaKernels()
{
    static constexpr DecodeKernel kKernels[] = {
        FloatDeconstructKernel<BFloat16>::decodeKernel(),
        FloatDeconstructKernel<Float32>::decodeKernel(),
    };
    return kKernels;
}

} // namespace openzl::gpu
