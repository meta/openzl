// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "contrib/gpu/src/decompress/gpu_decompress.h"
#include "openzl/zl_errors.h"

namespace openzl::gpu::testkit {

/**
 * Copies @p frame to device memory, decodes it with ZL_CUDA_decompress into
 * a device buffer of @p dstCapacity bytes, and returns the decoded bytes.
 * Sets @p code to the error code, and returns nothing on an error.
 *
 * Each function in this file passes a failure word that holds 0, a device
 * frame status array, and a host CPU fallback array (`cpuFallback_h`), and
 * reads the word and the host array after the decode, as a caller does. If
 * a frame needs the CPU, the decode fails with that frame's code. Else, if the
 * word is set by a broken frame or a kernel report, the decode fails with the
 * code in the word.
 */
std::string decompressOnGpu(
        const std::string& frame,
        size_t dstCapacity,
        ZL_ErrorCode& code);

/// As decompressOnGpu, but decodes with ZL_GPU_DCtx_decompress, @p dctx, and
/// @p stream.
std::string decompressOnGpuWithDCtx(
        ZL_GPU_DCtx* dctx,
        void* stream,
        const std::string& frame,
        size_t dstCapacity,
        ZL_ErrorCode& code);

/// As decompressOnGpu, but decodes @p frame from pageable host memory with
/// ZL_CUDA_decompress and one frame that has only a host copy.
std::string decompressHostFrameOnGpu(
        const std::string& frame,
        size_t dstCapacity,
        ZL_ErrorCode& code);

/**
 * Copies each of @p frames to device memory, decodes them all with one
 * ZL_CUDA_decompress call, frame i into a device buffer of
 * @p dstCapacities[i] bytes, and returns the decoded bytes of each frame.
 * Sets @p code to the error code, and returns nothing on an error.
 */
std::vector<std::string> decompressFramesOnGpu(
        const std::vector<std::string>& frames,
        const std::vector<size_t>& dstCapacities,
        ZL_ErrorCode& code);

/// As decompressFramesOnGpu, but decodes @p frames from host memory, pageable
/// or pinned, where they are. Each frame has only a host copy.
std::vector<std::string> decompressHostFramesOnGpu(
        const std::vector<std::string_view>& frames,
        const std::vector<size_t>& dstCapacities,
        ZL_ErrorCode& code);

} // namespace openzl::gpu::testkit
