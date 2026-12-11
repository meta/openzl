// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/tokenize/decode_tokenize_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <utility>
#include <vector>

#include "contrib/gpu/src/codecs/tokenize/decode_tokenize.cuh"
#include "contrib/gpu/src/codecs/tokenize/decode_tokenize_binding.hpp"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "openzl/common/errors_internal.h"

namespace openzl::gpu {
namespace {

constexpr const char* kName = "tokenize.cuda";
constexpr size_t kMaxRuns   = std::min(
        size_t{ std::numeric_limits<uint32_t>::max() },
        std::numeric_limits<size_t>::max() / sizeof(TokenizeRange));

using HostRanges = std::vector<TokenizeRange>;

void CUDART_CB deleteHostRanges(void* ptr)
{
    delete static_cast<HostRanges*>(ptr);
}

// The descriptor source must outlive the copy, including on a runtime that
// reads pageable memory asynchronously. A captured copy can read it at
// every graph launch, so in that case the graph owns the host storage.
void uploadRanges(
        std::unique_ptr<HostRanges> ranges,
        void* scratch_d,
        cudaStream_t stream)
{
    const TokenizeRange* const src_h = ranges->data();
    const size_t bytes               = ranges->size() * sizeof(TokenizeRange);
    cudaStreamCaptureStatus capture  = cudaStreamCaptureStatusNone;
    cudaGraph_t graph                = nullptr;
    if (stream != nullptr && stream != cudaStreamLegacy) {
        ZL_CUDA_CHECK(
                cudaStreamGetCaptureInfo(stream, &capture, nullptr, &graph));
    }
    if (capture == cudaStreamCaptureStatusActive) {
        cudaUserObject_t owner;
        ZL_CUDA_CHECK(cudaUserObjectCreate(
                &owner,
                ranges.get(),
                deleteHostRanges,
                1,
                cudaUserObjectNoDestructorSync));
        ranges.release();
        const cudaError_t status = cudaGraphRetainUserObject(
                graph, owner, 1, cudaGraphUserObjectMove);
        if (status != cudaSuccess) {
            (void)cudaUserObjectRelease(owner, 1);
            ZL_CUDA_CHECK(status);
        }
    }
    ZL_CUDA_CHECK(cudaMemcpyAsync(
            scratch_d, src_h, bytes, cudaMemcpyHostToDevice, stream));
    if (ranges) {
        HostRanges* const owner = ranges.release();
        const cudaError_t status =
                cudaLaunchHostFunc(stream, deleteHostRanges, owner);
        if (status != cudaSuccess) {
            // The copy was already enqueued; keep its source alive on error.
            (void)cudaStreamSynchronize(stream);
            deleteHostRanges(owner);
            ZL_CUDA_CHECK(status);
        }
    }
}

ZL_Report scratchSizeOfRuns(
        poly::span<const CodecRunInfo> runs,
        ScratchSize& size)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_GT(runs.size(), kMaxRuns, allocation);
    size = { runs.size() * sizeof(TokenizeRange), alignof(TokenizeRange) };
    return ZL_returnSuccess();
}

ZL_Report decodeRuns(
        poly::span<const BoundCodecRun> runs,
        void* scratch_d,
        size_t scratchBytes,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_GT(runs.size(), kMaxRuns, allocation);
    try {
        auto ranges           = std::make_unique<HostRanges>();
        const size_t capacity = scratchBytes / sizeof(TokenizeRange);
        ranges->reserve(std::min(runs.size(), capacity));
        for (const BoundCodecRun& run : runs) {
            const auto range = asTokenizeRange(run);
            ZL_ERR_IF(
                    !range.has_value(),
                    parameter_invalid,
                    "%s: invalid bound run",
                    kName);
            if (range->nbElts == 0) {
                continue;
            }
            ZL_ERR_IF(
                    ranges->size() == capacity,
                    parameter_invalid,
                    "%s: insufficient scratch for run descriptors",
                    kName);
            ranges->push_back(*range);
        }
        if (ranges->empty()) {
            return ZL_returnSuccess();
        }
        ZL_ERR_IF(
                scratch_d == nullptr
                        || reinterpret_cast<uintptr_t>(scratch_d)
                                        % alignof(TokenizeRange)
                                != 0,
                parameter_invalid,
                "%s: invalid scratch address",
                kName);
        const auto cudaStream = static_cast<cudaStream_t>(stream);
        const auto numRanges  = static_cast<uint32_t>(ranges->size());
        uploadRanges(std::move(ranges), scratch_d, cudaStream);
        launchTokenizeRuns(
                static_cast<const TokenizeRange*>(scratch_d),
                numRanges,
                cudaStream);
    } catch (const std::bad_alloc&) {
        ZL_ERR(allocation, "%s: allocation failed", kName);
    } catch (const std::exception& e) {
        ZL_ERR(transform_executionFailure, "%s: %s", kName, e.what());
    }
    return ZL_returnSuccess();
}

} // namespace

poly::span<const DecodeKernel> tokenizeCudaKernels()
{
    static constexpr DecodeKernel kKernels[] = {
        { kName, isTokenizeRun, scratchSizeOfRuns, decodeRuns },
    };
    return kKernels;
}

} // namespace openzl::gpu
