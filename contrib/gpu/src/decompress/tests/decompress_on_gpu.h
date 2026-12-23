// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>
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
 * Each function above BatchReport that copies a frame to device memory appends
 * the frame's jump table, also for a frame of one chunk, so planning reads
 * only the bytes that the decoder gathers. A frame whose headers the writer
 * cannot walk, and that core's CPU decoder rejects, goes without a table and
 * with its host copy too. A frame that core rejects but whose headers the
 * writer walks, such as a frame with corrupt stream data, gets its table and
 * only a device copy. For any other frame, a failure to write the table
 * throws.
 *
 * Each decode function above BatchReport passes a failure word that holds 0,
 * a device frame status array, and a host CPU fallback array
 * (`cpuFallback_h`), and reads the word and the host array after the decode,
 * as a caller does. If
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

/// What one decompression call reports, read after the stream completes.
struct BatchReport {
    ZL_Report result;
    /// The failure word after the call.
    uint64_t failure = 0;
    /// The frame status array after the call.
    std::vector<uint32_t> frameStatuses;
    /// The host CPU fallback array after the call (pre-filled with ~0u).
    std::vector<uint32_t> cpuFallback;
    /// The whole buffer of each frame.
    std::vector<std::string> buffers;
};

/**
 * Decodes @p frames from host memory with one ZL_CUDA_decompress call, frame
 * i into a device buffer of @p dstCapacities[i] bytes that holds 0 before the
 * call. It passes a pre-filled host CPU fallback array, and returns the
 * result, the word, the statuses, the CPU fallback array, and the buffers as
 * the call left them.
 */
BatchReport decompressHostFrames(
        const std::vector<std::string>& frames,
        const std::vector<size_t>& dstCapacities);

/// Whether core's CPU decoder rejects @p frame.
bool coreRejects(const std::string& frame);

/**
 * @p frame with one byte set to 0: the byte nearest to the end, before the
 * last byte, whose change makes core's CPU decoder reject the frame. With
 * checksums, core rejects every change, so @p frame must have none for the
 * change to reach a codec. Returns @p frame unchanged if no byte qualifies.
 */
std::string corruptFrame(const std::string& frame);

} // namespace openzl::gpu::testkit
