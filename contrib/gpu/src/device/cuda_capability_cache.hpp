// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <mutex>
#include <optional>
#include <unordered_map>

namespace openzl::gpu::detail {

/// Caches one feature decision per CUDA ordinal. Failed probes are retried.
class CudaCapabilityCache {
   public:
    template <typename Query>
    bool supports(int ordinal, Query query)
    {
        const std::lock_guard lock(mutex_);
        const auto cached = support_.find(ordinal);
        if (cached != support_.end()) {
            return cached->second;
        }
        const std::optional<bool> supported = query(ordinal);
        if (supported.has_value()) {
            support_.emplace(ordinal, *supported);
        }
        return supported.value_or(false);
    }

   private:
    std::mutex mutex_;
    std::unordered_map<int, bool> support_;
};

} // namespace openzl::gpu::detail
