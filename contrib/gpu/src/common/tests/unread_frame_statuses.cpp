// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/common/tests/unread_frame_statuses.h"

#include <map>
#include <mutex>

#include <cuda_runtime_api.h>

#include "contrib/gpu/src/common/cuda_error.cuh"

namespace openzl::gpu::testkit {

FailureOutputs withUnreadFrameStatuses(uint64_t* word_d)
{
    // One array for each device. The arrays outlive every test, so they are
    // never freed: a free during process exit can run after the CUDA runtime
    // shuts down.
    static std::mutex mutex;
    static std::map<int, uint32_t*> arrays;
    int device = 0;
    ZL_CUDA_CHECK(cudaGetDevice(&device));
    uint32_t* statuses_d = nullptr;
    {
        const std::lock_guard<std::mutex> lock{ mutex };
        uint32_t*& array_d = arrays[device];
        if (array_d == nullptr) {
            void* allocated_d = nullptr;
            ZL_CUDA_CHECK(cudaMalloc(
                    &allocated_d, kMaxUnreadFrames * sizeof(uint32_t)));
            array_d = static_cast<uint32_t*>(allocated_d);
        }
        statuses_d = array_d;
    }
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    ZL_CUDA_CHECK(
            cudaMemset(statuses_d, 0, kMaxUnreadFrames * sizeof(uint32_t)));
    ZL_CUDA_CHECK(cudaDeviceSynchronize());
    return { .word_d = word_d, .frameStatuses_d = statuses_d };
}

} // namespace openzl::gpu::testkit
