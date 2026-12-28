// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/device/platform.hpp"

#include "openzl/zl_errors.h"

namespace openzl::gpu {

ZL_Report Platform::bindStream(
        DeviceId,
        void*,
        std::optional<ExecutionContextId>& context)
{
    context = std::nullopt;
    return ZL_returnSuccess();
}

ZL_Report
Platform::fork(void* native, size_t count, std::vector<void*>& branches)
{
    branches.assign(count, native);
    return ZL_returnSuccess();
}

ZL_Report Platform::join(void*, poly::span<void* const>) noexcept
{
    return ZL_returnSuccess();
}

} // namespace openzl::gpu
