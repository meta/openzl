// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <memory>

#include "contrib/gpu/src/device/device.hpp"

namespace openzl::gpu {

/**
 * Creates a device that runs on the CUDA device that is current on the calling
 * thread when each operation starts.
 *
 * The caller makes the right device current and passes streams that belong to
 * it. Creation and destruction do not access the CUDA runtime. Operations
 * never change the current device.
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
 * @returns The device, or nullptr if allocation fails.
 */
std::unique_ptr<Device> makeCurrentCudaDevice();

} // namespace openzl::gpu
