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

/// Caches one decision per CUDA ordinal; failed probes use the default and
/// retry.
template <typename Value>
class CudaCapabilityCache {
   public:
    template <typename Query>
    Value get(int ordinal, Query query)
    {
        const std::lock_guard lock(mutex_);
        const auto cached = values_.find(ordinal);
        if (cached != values_.end()) {
            return cached->second;
        }
        const std::optional<Value> value = query(ordinal);
        if (value.has_value()) {
            values_.emplace(ordinal, *value);
        }
        return value.value_or(Value{});
    }

   private:
    std::mutex mutex_;
    std::unordered_map<int, Value> values_;
};

} // namespace openzl::gpu::detail
