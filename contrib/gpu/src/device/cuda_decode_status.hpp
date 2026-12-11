// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime_api.h>

namespace openzl::gpu {

cudaError_t initializeCudaDecodeStatuses(
        uint32_t* frameStatuses_d,
        const uint32_t* frameStatuses_h,
        size_t frameCount,
        uint64_t* failure_d,
        uint64_t planningFailure,
        cudaStream_t stream);

} // namespace openzl::gpu
