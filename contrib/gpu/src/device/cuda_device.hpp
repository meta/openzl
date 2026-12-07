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
 * it. Creation does not access the CUDA runtime, and neither does the
 * destruction of a device that never allocated. Operations never change the
 * current device.
 *
 * Each device owns one private memory pool for each CUDA device that it
 * allocates on, and creates the pool at its first allocation there. A pool
 * keeps the memory of freed blocks for later allocations of the same device.
 * Destroying the device does not wait for queued work: work that is queued
 * before a free can still use the freed block, and each pool returns its
 * memory to the driver after the frees of its blocks complete. The devices do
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
