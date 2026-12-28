// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include "openzl/cpp/poly/Span.hpp"
#include "openzl/zl_errors.h"

namespace openzl::gpu {

/** One device-to-device copy of @c size bytes from @c src_d to @c dst_d. */
struct DeviceToDeviceCopy {
    std::byte* dst_d;
    const std::byte* src_d;
    size_t size;
};

/** One host-to-device copy of @c src_h.size() bytes to @c dst_d. */
struct HostToDeviceCopy {
    std::byte* dst_d;
    poly::span<const std::byte> src_h;
};

/**
 * Identifies one physical execution device within a @c Platform, or an unbound
 * host/portable location when @c ordinal is empty. Never invents ordinal 0.
 *
 * Physical device identity is distinct from kernel-table identity: two bound
 * physical devices with equal capabilities carry different ordinals even when
 * they share one immutable kernel table.
 */
struct DeviceId {
    std::optional<int> ordinal;

    bool isBound() const noexcept
    {
        return ordinal.has_value();
    }

    bool operator==(const DeviceId& other) const noexcept
    {
        return ordinal == other.ordinal;
    }

    bool operator!=(const DeviceId& other) const noexcept
    {
        return !(*this == other);
    }
};

/**
 * Format-free accelerator platform operations: stream validation, memory
 * copies, stream-ordered allocations, and stream fork/join.
 *
 * A @c Platform carries no OpenZL codec, jump-table, or failure-report types.
 * A platform must be thread-safe: several contexts on different threads can
 * share one backend and its platform at the same time.
 */
class Platform {
   public:
    Platform(const Platform&)            = delete;
    Platform& operator=(const Platform&) = delete;
    Platform(Platform&&)                 = delete;
    Platform& operator=(Platform&&)      = delete;
    virtual ~Platform()                  = default;

    /**
     * Validates @p native against @p target and the calling thread's current
     * device. @p native may be null for the runtime's default stream. The
     * default accepts every stream.
     */
    virtual ZL_Report bindStream(DeviceId target, void* native);

    virtual ZL_Report
    allocate(size_t size, size_t alignment, void* native, void*& ptr_d) = 0;

    virtual void deallocate(void* ptr_d, void* native) noexcept = 0;

    virtual ZL_Report copyDeviceToDevice(
            poly::span<const DeviceToDeviceCopy> copies,
            void* native) = 0;

    virtual ZL_Report copyHostToDevice(
            poly::span<const HostToDeviceCopy> copies,
            void* native) = 0;

    /**
     * Concurrent stream fork and join. The default serializes every branch
     * onto @p native and joins without waiting. @c join must not throw and
     * skips any branch equal to @p native.
     */
    virtual ZL_Report
    fork(void* native, size_t count, std::vector<void*>& branches);

    virtual ZL_Report join(
            void* native,
            poly::span<void* const> branches) noexcept;

   protected:
    Platform() = default;
};

} // namespace openzl::gpu
