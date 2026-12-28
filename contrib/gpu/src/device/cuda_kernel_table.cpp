// Copyright (c) Meta Platforms, Inc. and affiliates.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#include "contrib/gpu/src/device/cuda_kernel_table.hpp"

#include "contrib/gpu/src/checksum/cuda_checksum.hpp"
#include "contrib/gpu/src/codecs/bitunpack/decode_bitunpack_cuda.hpp"
#include "contrib/gpu/src/codecs/divide_by/decode_divide_by_cuda.hpp"
#include "contrib/gpu/src/codecs/float_deconstruct/decode_float_deconstruct_cuda.hpp"
#include "contrib/gpu/src/codecs/tokenize/decode_tokenize_cuda.hpp"
#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_cuda.hpp"
#include "contrib/gpu/src/codecs/zigzag/decode_zigzag_cuda.hpp"
#include "contrib/gpu/src/codecs/zstd/decode_zstd_cuda.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/cuda_target.hpp"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/zl_errors_types.h"

namespace openzl::gpu {
namespace {

using CudaKernelSelector =
        poly::span<const DecodeKernel> (*)(const CudaTarget&);

struct CudaCodecRegistration {
    ZL_StandardTransformID id;
    CudaKernelSelector select;
};

constexpr CudaCodecRegistration kCudaCodecs[] = {
    { ZL_StandardTransformID_float_deconstruct, floatDeconstructCudaKernels },
    { ZL_StandardTransformID_transpose_split, transposeSplitCudaKernels },
    { ZL_StandardTransformID_zigzag, zigzagCudaKernels },
    { ZL_StandardTransformID_divide_by, divideByCudaKernels },
    { ZL_StandardTransformID_bitunpack, bitunpackCudaKernels },
    { ZL_StandardTransformID_tokenize_fixed, tokenizeFixedCudaKernels },
    { ZL_StandardTransformID_tokenize_numeric, tokenizeNumericCudaKernels },
    { ZL_StandardTransformID_zstd, zstdCudaKernels },
};

} // namespace

DeviceKernelTable cudaKernelTable(const CudaTarget& target)
{
    DeviceKernelTable kernels{};
    kernels[UtilityKernel::compressedChecksum] =
            cudaChecksumKernel(ZL_ErrorCode_compressedChecksumWrong);
    kernels[UtilityKernel::contentChecksum] =
            cudaChecksumKernel(ZL_ErrorCode_contentChecksumWrong);
    DecodeKernelTable& table = kernels.decode;
    for (const CudaCodecRegistration& codec : kCudaCodecs) {
        table[codec.id] = codec.select(target);
    }
    return kernels;
}

} // namespace openzl::gpu
