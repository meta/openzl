// Copyright (c) Meta Platforms, Inc. and affiliates.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#include "contrib/gpu/src/device/cuda_kernel_table.hpp"

#include <vector>

#include "contrib/gpu/src/checksum/cuda_checksum.hpp"
#include "contrib/gpu/src/codecs/bitunpack/decode_bitunpack_cuda.hpp"
#include "contrib/gpu/src/codecs/divide_by/decode_divide_by_cuda.hpp"
#include "contrib/gpu/src/codecs/float_deconstruct/decode_float_deconstruct_cuda.hpp"
#include "contrib/gpu/src/codecs/tokenize/decode_tokenize_cuda.hpp"
#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split_cuda.hpp"
#include "contrib/gpu/src/codecs/zigzag/decode_zigzag_cuda.hpp"
#include "contrib/gpu/src/codecs/zstd/decode_zstd_cuda.hpp"
#include "contrib/gpu/src/codecs/zstd/zstd_frame.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/cuda_target.hpp"
#include "contrib/gpu/src/device/cuda_device.hpp"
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
    { ZL_StandardTransformID_tokenize_fixed, tokenizeCudaKernels },
    { ZL_StandardTransformID_tokenize_numeric, tokenizeCudaKernels },
    { ZL_StandardTransformID_zstd, zstdCudaKernels },
};

void setKernels(
        std::vector<DecodeKernel>& list,
        poly::span<const DecodeKernel> kernels)
{
    list.assign(kernels.begin(), kernels.end());
}

} // namespace

DeviceKernelTable cudaKernelTable(
        const CudaDeviceOptions& options,
        const CudaTarget& target)
{
    DeviceKernelTable kernels{};
    kernels[UtilityKernel::compressedChecksum] =
            cudaChecksumKernel(ZL_ErrorCode_compressedChecksumWrong);
    kernels[UtilityKernel::contentChecksum] =
            cudaChecksumKernel(ZL_ErrorCode_contentChecksumWrong);
    DecodeKernelTable& table = kernels.decode;
    for (const CudaCodecRegistration& codec : kCudaCodecs) {
        setKernels(table[codec.id], codec.select(target));
    }
    if (options.zstdMatchResolution != ZstdMatchResolution::pointerJump) {
        setKernels(
                table[ZL_StandardTransformID_zstd],
                zstdCudaKernels(options.zstdMatchResolution));
    }
    return kernels;
}

} // namespace openzl::gpu
