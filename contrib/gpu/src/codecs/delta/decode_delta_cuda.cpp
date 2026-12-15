// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/delta/decode_delta_cuda.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/delta/decode_delta.cuh"
#include "contrib/gpu/src/codecs/delta/decode_delta_binding.hpp"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "openzl/common/errors_internal.h"

namespace openzl::gpu {
namespace {

constexpr const char* kName = "delta_int.cuda";
constexpr size_t kMaxRuns   = std::min(
        size_t{ UINT32_MAX },
        std::numeric_limits<size_t>::max() / sizeof(DeltaRange));
static_assert(std::is_trivially_copyable_v<DeltaRange>);

const CodecRunInfo& runInfo(const CodecRunInfo& run)
{
    return run;
}

const CodecRunInfo& runInfo(const BoundCodecRun& run)
{
    return run.info;
}

template <typename Run>
ZL_Report countDescriptors(poly::span<const Run> runs, uint32_t& count)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_GT(runs.size(), kMaxRuns, allocation);
    count = 0;
    for (const auto& run : runs) {
        const auto output = runInfo(run).outputs;
        ZL_ERR_IF_NE(output.size(), 1, parameter_invalid);
        count += output.front().shape.numElts != 0;
    }
    return ZL_returnSuccess();
}

struct FreePinned {
    void operator()(std::byte* data) const noexcept
    {
        (void)cudaFreeHost(data);
    }
};

// Fence the descriptor copy so its pinned source can be recycled without
// waiting for the decode kernel.
struct PinnedUpload {
    explicit PinnedUpload(int deviceId) : device(deviceId) {}

    ~PinnedUpload()
    {
        if (copyDone != nullptr) {
            (void)cudaEventDestroy(copyDone);
        }
    }

    bool reusable() const noexcept
    {
        return !leased.load(std::memory_order_acquire) && !untrackedCopy
                && (!copyPending || cudaEventQuery(copyDone) == cudaSuccess);
    }

    void reserve(size_t bytes)
    {
        if (bytes > capacity) {
            std::byte* data = nullptr;
            ZL_CUDA_CHECK(cudaMallocHost(&data, bytes));
            host.reset(data);
            capacity = bytes;
        }
    }

    const int device;
    std::unique_ptr<std::byte, FreePinned> host;
    size_t capacity      = 0;
    cudaEvent_t copyDone = nullptr;
    bool copyPending     = false;
    bool untrackedCopy   = false;
    std::atomic<bool> leased{ false };
};

struct ReturnUpload {
    void operator()(PinnedUpload* upload) const noexcept
    {
        upload->leased.store(false, std::memory_order_release);
    }
};

using UploadLease = std::unique_ptr<PinnedUpload, ReturnUpload>;

class UploadPool {
   public:
    ~UploadPool()
    {
        for (auto& buffer : buffers_) {
            if (!buffer->reusable()) {
                // Do not unpin a source that might still be read at shutdown.
                (void)buffer.release();
            }
        }
    }

    UploadLease acquire(size_t bytes)
    {
        int device;
        ZL_CUDA_CHECK(cudaGetDevice(&device));
        UploadLease lease;
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            PinnedUpload* fit   = nullptr;
            PinnedUpload* spare = nullptr;
            for (const auto& buffer : buffers_) {
                if (buffer->device != device || !buffer->reusable()) {
                    continue;
                }
                if (buffer->capacity >= bytes) {
                    if (fit == nullptr || buffer->capacity < fit->capacity) {
                        fit = buffer.get();
                    }
                } else if (
                        spare == nullptr
                        || buffer->capacity > spare->capacity) {
                    spare = buffer.get();
                }
            }
            if (fit == nullptr) {
                fit = spare;
            }
            if (fit == nullptr) {
                buffers_.push_back(std::make_unique<PinnedUpload>(device));
                fit = buffers_.back().get();
            }
            fit->leased.store(true, std::memory_order_relaxed);
            fit->copyPending = false;
            lease.reset(fit);
        }
        lease->reserve(bytes);
        return lease;
    }

   private:
    std::mutex mutex_;
    std::vector<std::unique_ptr<PinnedUpload>> buffers_;
};

cudaGraph_t capturedGraph(cudaStream_t stream)
{
    if (stream == nullptr || stream == cudaStreamLegacy) {
        return nullptr;
    }
    cudaStreamCaptureStatus status;
    cudaGraph_t graph = nullptr;
    ZL_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph));
    return status == cudaStreamCaptureStatusActive ? graph : nullptr;
}

void CUDART_CB deleteCapturedUpload(void* ptr)
{
    delete[] static_cast<std::byte*>(ptr);
}

void captureUpload(
        std::unique_ptr<std::byte[]> upload,
        void* scratch_d,
        size_t bytes,
        cudaStream_t stream,
        cudaGraph_t graph)
{
    // Capture records a copy rather than submitting one. A graph user object
    // retains its bytes across replays without pinning memory during capture.
    const auto* const src_h = upload.get();
    cudaUserObject_t owner;
    ZL_CUDA_CHECK(cudaUserObjectCreate(
            &owner,
            upload.get(),
            deleteCapturedUpload,
            1,
            cudaUserObjectNoDestructorSync));
    upload.release();
    const auto retained =
            cudaGraphRetainUserObject(graph, owner, 1, cudaGraphUserObjectMove);
    if (retained != cudaSuccess) {
        (void)cudaUserObjectRelease(owner, 1);
        ZL_CUDA_CHECK(retained);
    }
    ZL_CUDA_CHECK(cudaMemcpyAsync(
            scratch_d, src_h, bytes, cudaMemcpyHostToDevice, stream));
}

void enqueueUpload(
        UploadLease upload,
        void* scratch_d,
        size_t bytes,
        cudaStream_t stream)
{
    if (upload->copyDone == nullptr) {
        ZL_CUDA_CHECK(cudaEventCreateWithFlags(
                &upload->copyDone, cudaEventDisableTiming));
    }
    const auto copied = cudaMemcpyAsync(
            scratch_d,
            upload->host.get(),
            bytes,
            cudaMemcpyHostToDevice,
            stream);
    const auto recorded = cudaEventRecord(upload->copyDone, stream);
    upload->copyPending = recorded == cudaSuccess;
    // If a copy could be in flight without a fence, do not reuse its source.
    upload->untrackedCopy = recorded != cudaSuccess;
    ZL_CUDA_CHECK(copied);
    ZL_CUDA_CHECK(recorded);
}

ZL_Report scratchSizeOfRuns(
        poly::span<const CodecRunInfo> runs,
        ScratchSize& size)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    uint32_t count = 0;
    ZL_ERR_IF_ERR(countDescriptors(runs, count));
    size = { count * sizeof(DeltaRange), alignof(DeltaRange) };
    return ZL_returnSuccess();
}

ZL_Report decodeRuns(
        poly::span<const BoundCodecRun> runs,
        void* scratch_d,
        size_t scratchBytes,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    uint32_t count = 0;
    ZL_ERR_IF_ERR(countDescriptors(runs, count));
    if (count == 0) {
        for (const auto& run : runs) {
            ZL_ERR_IF(
                    !asDeltaRange(run),
                    parameter_invalid,
                    "%s: invalid empty run",
                    kName);
        }
        return ZL_returnSuccess();
    }
    const size_t bytes = count * sizeof(DeltaRange);
    ZL_ERR_IF_LT(
            scratchBytes,
            bytes,
            parameter_invalid,
            "%s: insufficient scratch",
            kName);
    ZL_ERR_IF(
            scratch_d == nullptr
                    || reinterpret_cast<uintptr_t>(scratch_d)
                                    % alignof(DeltaRange)
                            != 0,
            parameter_invalid,
            "%s: invalid scratch address",
            kName);
    try {
        const auto cudaStream = static_cast<cudaStream_t>(stream);
        const auto graph      = capturedGraph(cudaStream);
        UploadLease upload;
        std::unique_ptr<std::byte[]> captured;
        if (graph == nullptr) {
            static UploadPool pool;
            upload = pool.acquire(bytes);
        } else {
            captured.reset(new std::byte[bytes]);
        }
        auto* host = upload ? upload->host.get() : captured.get();
        for (const auto& run : runs) {
            const auto range = asDeltaRange(run);
            ZL_ERR_IF(
                    !range, parameter_invalid, "%s: invalid bound run", kName);
            if (range->nbElts != 0) {
                std::memcpy(host, &*range, sizeof(DeltaRange));
                host += sizeof(DeltaRange);
            }
        }
        if (upload) {
            enqueueUpload(std::move(upload), scratch_d, bytes, cudaStream);
        } else {
            captureUpload(
                    std::move(captured), scratch_d, bytes, cudaStream, graph);
        }
        launchDeltaRuns(
                static_cast<const DeltaRange*>(scratch_d), count, cudaStream);
    } catch (const std::bad_alloc&) {
        ZL_ERR(allocation, "%s: descriptor allocation failed", kName);
    } catch (const std::exception& e) {
        ZL_ERR(transform_executionFailure, "%s: %s", kName, e.what());
    }
    return ZL_returnSuccess();
}

} // namespace

poly::span<const DecodeKernel> deltaCudaKernels()
{
    static constexpr DecodeKernel kKernels[] = {
        { kName, isDeltaRun, scratchSizeOfRuns, decodeRuns },
    };
    return kKernels;
}

} // namespace openzl::gpu
