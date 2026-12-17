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
#include <cstring>
#include <exception>
#include <limits>
#include <new>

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

ZL_Report measureRuns(
        poly::span<const CodecRunInfo> runs,
        ShardMeasure& measure)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_GT(runs.size(), kMaxRuns, temporaryLibraryLimitation);
    measure = {};
    for (const CodecRunInfo& run : runs) {
        measure.scratch.numDescriptors += (run.inputs[1].shape.numElts != 0);
    }
    return ZL_returnSuccess();
}

ZL_Report chooseLaunch(
        poly::span<const ShardMeasure> shards,
        BatchChoices& choices)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t numRanges = 0;
    for (const auto& shard : shards) {
        ZL_ERR_IF_GT(shard.scratch.numDescriptors, kMaxRuns - numRanges, allocation);
        numRanges += shard.scratch.numDescriptors;
    }
    choices = { .descriptorSize = sizeof(TokenizeRange),
                .alignment      = alignof(TokenizeRange) };
    return ZL_returnSuccess();
}

ZL_Report describeRuns(
        const BatchChoices&,
        poly::span<const BoundCodecRun> runs,
        poly::span<std::byte> descriptors_h)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    size_t offset = 0;
    for (const BoundCodecRun& run : runs) {
        const auto range = asTokenizeRange(run);
        ZL_ERR_IF(!range, parameter_invalid, "%s: invalid bound run", kName);
        if (range->nbElts == 0) {
            continue;
        }
        ZL_ERR_IF_LT(
                descriptors_h.size() - offset,
                sizeof(TokenizeRange),
                logicError,
                "%s: too many described runs",
                kName);
        std::memcpy(descriptors_h.data() + offset, &*range, sizeof(TokenizeRange));
        offset += sizeof(TokenizeRange);
    }
    ZL_ERR_IF_NE(
            offset, descriptors_h.size(), logicError, "%s: missing runs", kName);
    return ZL_returnSuccess();
}

ZL_Report launchRuns(
        const BatchChoices&,
        poly::span<const std::byte> descriptors_h,
        void* scratch_d,
        size_t scratchBytes,
        FailureOutputs /* failure */,
        void* stream)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    if (descriptors_h.empty()) {
        return ZL_returnSuccess();
    }
    const size_t numRanges = descriptors_h.size() / sizeof(TokenizeRange);
    ZL_ERR_IF_GT(numRanges, kMaxRuns, allocation);
    ZL_ERR_IF(
            descriptors_h.size() % sizeof(TokenizeRange) != 0
                    || descriptors_h.size() > scratchBytes || scratch_d == nullptr
                    || reinterpret_cast<uintptr_t>(scratch_d)
                                    % alignof(TokenizeRange)
                            != 0,
            parameter_invalid,
            "%s: invalid descriptor scratch",
            kName);
    try {
        const auto cudaStream = static_cast<cudaStream_t>(stream);
        ZL_CUDA_CHECK(cudaMemcpyAsync(
                scratch_d,
                descriptors_h.data(),
                descriptors_h.size(),
                cudaMemcpyHostToDevice,
                cudaStream));
        // Any index, including an out-of-range index, selects a dictionary
        // entry under the CPU decoder's rules; there is no failure to report.
        launchTokenizeRuns(
                static_cast<const TokenizeRange*>(scratch_d),
                static_cast<uint32_t>(numRanges),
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
        { .name     = kName,
          .accepts  = isTokenizeRun,
          .measure  = measureRuns,
          .choose   = chooseLaunch,
          .describe = describeRuns,
          .launch   = launchRuns },
    };
    return kKernels;
}

} // namespace openzl::gpu
