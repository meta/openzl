// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/delta/decode_delta_cuda.hpp"

#include "contrib/gpu/src/codecs/delta/decode_delta_binding.hpp"
#include "openzl/common/errors_internal.h"

namespace openzl::gpu {
namespace {

ZL_Report scratchSizeOfRuns(poly::span<const CodecRunInfo>, ScratchSize&)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR(temporaryLibraryLimitation, "CUDA delta_int is not implemented");
}

ZL_Report decodeRuns(poly::span<const BoundCodecRun>, void*, size_t, void*)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR(temporaryLibraryLimitation, "CUDA delta_int is not implemented");
}

} // namespace

poly::span<const DecodeKernel> deltaCudaKernels()
{
    static constexpr DecodeKernel kKernels[] = {
        { "delta_int.cuda", isDeltaRun, scratchSizeOfRuns, decodeRuns },
    };
    return kKernels;
}

} // namespace openzl::gpu
