// Copyright (c) Meta Platforms, Inc. and affiliates.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#pragma once

#include <memory>

#include "contrib/gpu/src/codecs/zstd/zstd_frame.hpp"
#include "contrib/gpu/src/common/result.hpp"
#include "contrib/gpu/src/device/device.hpp"

namespace openzl::gpu {

/** Settings fixed when a CUDA device handle is created. */
struct CudaDeviceOptions {
    /**
     * How the zstd block pipeline copies matches. The default,
     * ZstdMatchResolution::pointerJump, resolves the matches of each frame of
     * at least kZstdPointerJumpMinBytes content bytes by pointer jumping,
     * which lowers the latency of a call with large zstd frames, and adds
     * about 4 bytes of scratch per content byte of these frames. Smaller
     * frames execute serially. ZstdMatchResolution::serial executes every
     * frame serially, with the least scratch and memory traffic.
     */
    ZstdMatchResolution zstdMatchResolution = ZstdMatchResolution::pointerJump;
};

/**
 * Creates an immutable device bound to CUDA device @p ordinal.
 *
 * Queries hardware compute capability and CUDA runtime version for @p ordinal
 * once during setup and selects the device's immutable kernel table from those
 * facts. Never calls @c cudaSetDevice and never loads kernel images during
 * setup. Destruction does not access the CUDA runtime.
 *
 * On every operation, the caller must have CUDA device @p ordinal current on
 * the calling thread and pass streams belonging to @p ordinal.
 *
 * All devices of the process share one private memory pool for each CUDA
 * device. The first allocation on a CUDA device creates its pool, and the
 * process never destroys it. A pool keeps the memory of freed blocks for later
 * allocations of every device, so its reserved memory does not shrink until
 * the process exits. Destroying a device does not wait for queued work: work
 * that is queued before a free can still use the freed block. The devices do
 * not use or change the default memory pool of the process. An allocation and
 * its free also work on a stream that is being captured into a graph, even
 * when the allocation creates the pool.
 *
 * The CUDA runtime and driver must be version 12.8 or newer.
 *
 * @returns The device, @c parameter_invalid if @p ordinal is not a valid CUDA
 * device ordinal, @c allocation if host allocation fails, or @c GENERIC if
 * querying CUDA device attributes or runtime version fails.
 */
Result<std::unique_ptr<Device>> makeCudaDevice(
        int ordinal,
        const CudaDeviceOptions& options = {});

/**
 * Convenience helper for tests and callers that want an immutable device for
 * the calling thread's current CUDA device at creation time.
 *
 * Queries @c cudaGetDevice once and delegates to @c makeCudaDevice.
 *
 * @returns The device, or nullptr on error.
 */
std::unique_ptr<Device> makeCurrentCudaDevice(
        const CudaDeviceOptions& options = {});

} // namespace openzl::gpu
