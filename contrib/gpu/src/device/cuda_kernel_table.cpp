// Copyright (c) Meta Platforms, Inc. and affiliates.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#include "contrib/gpu/src/device/cuda_kernel_table.hpp"

#include "contrib/gpu/src/checksum/cuda_checksum.hpp"
#include "contrib/gpu/src/codecs/bitunpack/decode_bitunpack_cuda.hpp"
#include "contrib/gpu/src/codecs/divide_by/decode_divide_by_cuda.hpp"
#include "contrib/gpu/src/codecs/float_deconstruct/decode_float_deconstruct_cuda.hpp"
#include "contrib/gpu/src/codecs/split_n/decode_split_n_cuda.hpp"
#include "contrib/gpu/src/codecs/tokenize/decode_tokenize_cuda.hpp"
#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_cuda.hpp"
#include "contrib/gpu/src/codecs/zigzag/decode_zigzag_cuda.hpp"
#include "contrib/gpu/src/codecs/zstd/decode_zstd_cuda.hpp"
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

DeviceKernelTable cudaKernelTable(
        const CudaDeviceOptions& options,
        bool transposeSplitWideStores)
{
    DeviceKernelTable kernels{};
    kernels[UtilityKernel::compressedChecksum] =
            cudaChecksumKernel(ZL_ErrorCode_compressedChecksumWrong);
    kernels[UtilityKernel::contentChecksum] =
            cudaChecksumKernel(ZL_ErrorCode_contentChecksumWrong);
    DecodeKernelTable& table = kernels.decode;
    setKernels(
            table[ZL_StandardTransformID_float_deconstruct],
            floatDeconstructCudaKernels());
    setKernels(
            table[ZL_StandardTransformID_transpose_split],
            transposeSplitCudaKernels(transposeSplitWideStores));
    setKernels(table[ZL_StandardTransformID_zigzag], zigzagCudaKernels());
    setKernels(table[ZL_StandardTransformID_divide_by], divideByCudaKernels());
    setKernels(table[ZL_StandardTransformID_bitunpack], bitunpackCudaKernels());
    setKernels(table[ZL_StandardTransformID_splitn], splitNCudaKernels());
    setKernels(
            table[ZL_StandardTransformID_splitn_struct], splitNCudaKernels());
    setKernels(table[ZL_StandardTransformID_splitn_num], splitNCudaKernels());
    setKernels(
            table[ZL_StandardTransformID_tokenize_fixed],
            tokenizeCudaKernels());
    setKernels(
            table[ZL_StandardTransformID_tokenize_numeric],
            tokenizeCudaKernels());
    setKernels(
            table[ZL_StandardTransformID_zstd],
            zstdCudaKernels(options.zstdMatchResolution));
    return kernels;
}

} // namespace openzl::gpu
