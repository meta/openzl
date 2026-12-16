// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/device/cuda_kernel_table.hpp"

#include "contrib/gpu/src/codecs/delta/decode_delta_int_cuda.hpp"
#include "contrib/gpu/src/codecs/float_deconstruct/decode_float_deconstruct_cuda.hpp"
#include "contrib/gpu/src/codecs/tokenize/decode_tokenize_cuda.hpp"
#include "contrib/gpu/src/codecs/transpose/decode_transpose_cuda.hpp"
#include "openzl/common/wire_format.h"

namespace openzl::gpu {
namespace {

void setKernels(
        std::vector<DecodeKernel>& list,
        poly::span<const DecodeKernel> kernels)
{
    list.assign(kernels.begin(), kernels.end());
}

} // namespace

DecodeKernelTable cudaKernelTable()
{
    DecodeKernelTable table{};
    setKernels(
            table[ZL_StandardTransformID_float_deconstruct],
            floatDeconstructCudaKernels());
    setKernels(
            table[ZL_StandardTransformID_transpose_split],
            transposeSplitCudaKernels());
    setKernels(table[ZL_StandardTransformID_delta_int], deltaIntCudaKernels());
    setKernels(
            table[ZL_StandardTransformID_tokenize_numeric],
            tokenizeNumericCudaKernels());
    setKernels(
            table[ZL_StandardTransformID_tokenize_fixed],
            tokenizeFixedCudaKernels());
    return table;
}

} // namespace openzl::gpu
