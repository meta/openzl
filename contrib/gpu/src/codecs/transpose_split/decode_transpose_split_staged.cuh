// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include "contrib/gpu/src/codecs/transpose_split/decode_transpose_split.cuh"

namespace openzl::gpu::detail {

inline constexpr uintptr_t kTransposeStageAlignment = 16;

void launchStagedTransposeSplit(
        const TransposeSplitLaunch& launch,
        TransposeSplitDescriptors descriptors,
        cudaStream_t stream);

} // namespace openzl::gpu::detail
