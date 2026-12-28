// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <memory>

#include "contrib/gpu/src/device/platform.hpp"

namespace openzl::gpu {

/**
 * Creates a format-free CUDA @c Platform that validates streams against a
 * device's fixed CUDA ordinal and the calling thread's current device.
 *
 * Creation and destruction do not access the CUDA runtime. Operations never
 * change the current CUDA device.
 *
 * All CUDA platforms of the process share one private stream-ordered memory
 * pool per CUDA device ordinal (never destroyed until process exit).
 *
 * @returns The platform, or nullptr if allocation fails.
 */
std::unique_ptr<Platform> makeCudaPlatform();

} // namespace openzl::gpu
