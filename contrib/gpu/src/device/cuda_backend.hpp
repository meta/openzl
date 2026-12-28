// Copyright (c) Meta Platforms, Inc. and affiliates.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#pragma once

#include <memory>

#include "contrib/gpu/src/common/result.hpp"
#include "contrib/gpu/src/device/backend.hpp"

namespace openzl::gpu {

/**
 * Creates a stateless CUDA @c Backend that pairs the CUDA platform with
 * OpenZL's CUDA jump-table gather, decode-status, and batch-launch services.
 *
 * Creation and destruction do not access the CUDA runtime. Operations never
 * change the current CUDA device.
 *
 * @returns The backend, or nullptr if allocation fails.
 */
std::unique_ptr<Backend> makeCudaBackend();

/**
 * Creates an immutable CUDA @c Device bound to physical CUDA device @p ordinal.
 *
 * Queries compute capability and CUDA runtime version once for @p ordinal
 * without calling @c cudaSetDevice and without querying kernel images, then
 * selects the device's immutable @c DeviceKernelTable. Setup fails with an
 * error if identification or a required query fails; it never falls back
 * silently to a baseline table. Destruction does not access the CUDA runtime.
 *
 * Setup inspects each CUDA query's return code directly and never consumes a
 * caller's pre-existing pending CUDA error. An unrelated recoverable pending
 * CUDA error on the calling thread remains in the CUDA error slot and does not
 * cause setup of a valid ordinal to fail. Invalid ordinals return
 * @c parameter_invalid even when a caller error is pending. If a CUDA query
 * fails on a clean thread, setup clears its own CUDA error before returning.
 *
 * All CUDA devices of the process share one private stream-ordered memory pool
 * per CUDA device ordinal (never destroyed until process exit). The CUDA
 * runtime and driver must be version 12.8 or newer.
 *
 * @returns The immutable @c Device, @c parameter_invalid for an invalid
 * ordinal, @c allocation on OOM, or @c GENERIC if CUDA capability probing
 * fails.
 */
Result<std::unique_ptr<Device>> makeCudaDevice(int ordinal);

} // namespace openzl::gpu
