// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/tokenize/decode_tokenize_cuda.hpp"

#include "openzl/common/errors_internal.h"

namespace openzl::gpu {
namespace {

// These callbacks are not in the CUDA kernel table yet. The unit tests
// select them directly and reach the unimplemented decode operation.
bool acceptsRun(const CodecRunInfo&)
{
    return true;
}

ZL_Report scratchSizeOfRuns(poly::span<const CodecRunInfo>, ScratchSize& size)
{
    size = {};
    return ZL_returnSuccess();
}

ZL_Report decodeRuns(poly::span<const BoundCodecRun>, void*, size_t, void*)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR(temporaryLibraryLimitation,
           "CUDA tokenize decode is not implemented");
}

} // namespace

poly::span<const DecodeKernel> tokenizeCudaKernels()
{
    static constexpr DecodeKernel kKernels[] = {
        { "tokenize.cuda", acceptsRun, scratchSizeOfRuns, decodeRuns },
    };
    return kKernels;
}

} // namespace openzl::gpu
