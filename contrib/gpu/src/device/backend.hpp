// Copyright (c) Meta Platforms, Inc. and affiliates.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/jump_table_format.hpp"
#include "contrib/gpu/src/common/result.hpp"
#include "contrib/gpu/src/device/platform.hpp"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/zl_errors.h"

namespace openzl::gpu {

/**
 * The result of @c Stream::gatherJumpTables: the slots and gathered bytes in
 * host memory, and the storage that keeps them alive.
 */
struct GatheredJumpTables {
    /// Owns the backing buffer; @c slots_h and @c data_h point into it.
    std::shared_ptr<std::byte[]> storage_h;
    /// One slot for each frame, in frame order.
    poly::span<const jump_table::GatherSlot> slots_h;
    /// The gathered bytes, at each frame's base.
    poly::span<const std::byte> data_h;
};

class Backend;
class Device;

/**
 * A native stream bound for one call to one immutable @c Device, and the
 * operations that host code enqueues on it.
 *
 * Only a @c Device creates a stream, so a stream cannot reach another device or
 * another backend. A stream owns neither its device nor its native handle, and
 * it lives for one call. Forks preserve the device and execution context.
 *
 * Each operation checks argument preconditions before forwarding format-free
 * operations to the device's @c Platform and OpenZL decode operations to
 * @c Backend hooks.
 */
class Stream {
   public:
    /// The immutable device that owns this stream's backend and kernel table.
    const Device& device() const noexcept
    {
        return *device_;
    }

    /// Physical device identity of the owning @c Device.
    DeviceId deviceId() const noexcept;

    /// The runtime's native stream handle, or NULL for the default stream.
    void* native() const noexcept
    {
        return native_;
    }

    /// Opaque execution-context identity captured at @c Device::bindStream
    /// (preserved by @c Stream::fork; empty on @c Device::unboundStream or when
    /// the platform reports none).
    const std::optional<ExecutionContextId>& executionContext() const noexcept
    {
        return executionContext_;
    }

    /**
     * Enqueues a batch decode with @p kernel on this stream and returns
     * without waiting for the device. Empty @p descriptors_h is a no-op.
     *
     * @p kernel comes from the kernel table used to plan the decode.
     * @p scratch_d must hold @p scratchBytes bytes laid out per
     * @c BatchChoices, and @p failure holds the failure word and the frame
     * status array, as @c DecodeKernel::launch describes. @p descriptors_h may
     * be reused after this call returns; all device buffers must remain valid
     * until the stream completes.
     *
     * @returns Success, @c parameter_invalid if @p failure does not meet
     * @c hasValidFailureOutputs, or a kernel error (synchronization is
     * required before freeing device buffers). Converts
     * @c temporaryLibraryLimitation to @c transform_executionFailure.
     */
    ZL_Report launchBatch(
            const DecodeKernel& kernel,
            const BatchChoices& choices,
            poly::span<const std::byte> descriptors_h,
            void* scratch_d,
            size_t scratchBytes,
            FailureOutputs failure) const;

    /**
     * Allocates @p size bytes of device memory in stream order, aligned to
     * @p alignment, which must be a power of two. Sets @p ptr_d to NULL for a
     * size of 0.
     */
    ZL_Report allocate(size_t size, size_t alignment, void*& ptr_d) const;

    /**
     * Frees a block that @c allocate returned on this device, in stream order.
     * Does nothing for NULL. Never throws. If the runtime rejects the free
     * (for example during an incompatible capture), the block may remain
     * allocated in the device's pool.
     */
    void deallocate(void* ptr_d) const noexcept;

    /**
     * Enqueues device-to-device copies on this stream and returns without
     * waiting. Empty copies are skipped.
     */
    ZL_Report copyDeviceToDevice(
            poly::span<const DeviceToDeviceCopy> copies) const;

    /**
     * Enqueues host-to-device copies on this stream and returns without
     * waiting. Empty copies are skipped.
     */
    ZL_Report copyHostToDevice(poly::span<const HostToDeviceCopy> copies) const;

    /**
     * Reports whether this device can run @c gatherJumpTables.
     *
     * @returns 1 if it can, 0 if not, or an error if the query failed.
     */
    ZL_Report canGatherJumpTables() const;

    /**
     * Runs one jump-table gather of @p frames on this stream and waits for it
     * to finish. @p dataSize is the byte size of the gathered data buffer.
     *
     * @returns Success, @c parameter_invalid if a frame or range lies outside
     * its bounds or if @p frames is empty with nonzero @p dataSize or nonempty
     * @p ranges, @c temporaryLibraryLimitation if the backend does not support
     * gathering, @c allocation if staging memory cannot be allocated, or an
     * error if the runtime fails. On error @p gathered is unchanged.
     */
    ZL_Report gatherJumpTables(
            jump_table::GatherMode mode,
            poly::span<const jump_table::GatherFrame> frames,
            poly::span<const jump_table::GatherRange> ranges,
            uint64_t dataSize,
            GatheredJumpTables& gathered) const;

    /**
     * Enqueues the setup of @p failure for a call of @p numFrames frames, on
     * this stream, before any decode kernel runs.
     */
    ZL_Report initializeDecodeStatuses(
            const FailureOutputs& failure,
            poly::span<const uint32_t> frameStatuses_h,
            size_t numFrames,
            uint64_t planningFailure = 0) const;

    /**
     * Enqueues the completion of @p failure after the decode kernels of a call
     * of @p numFrames frames, on this stream.
     */
    ZL_Report finishDecodeStatuses(
            const FailureOutputs& failure,
            size_t numFrames) const;

    /**
     * Sets @p branches to @p count streams on the same device and execution
     * context, whose work starts after work enqueued on this stream so far.
     *
     * @returns Success, @c parameter_invalid if @p count exceeds
     * @c std::vector<Stream>::max_size(), or a platform error. On error
     * @p branches is unchanged and no branch exists.
     * @throws std::bad_alloc if an allocation fails before any branch exists.
     */
    ZL_Report fork(size_t count, std::vector<Stream>& branches) const;

    /**
     * Makes work enqueued on this stream wait for each of @p branches, and
     * ends the branches. Every branch must belong to the same @c Device as
     * this stream; foreign branches are not joined and cause
     * @c parameter_invalid. Never throws.
     */
    ZL_Report join(poly::span<const Stream> branches) const noexcept;

   private:
    friend class Device;

    Stream(const Device& device,
           void* native,
           std::optional<ExecutionContextId> executionContext =
                   std::nullopt) noexcept
            : device_{ &device },
              native_{ native },
              executionContext_{ executionContext }
    {
    }

    const Device* device_;
    void* native_;
    std::optional<ExecutionContextId> executionContext_;
};

/**
 * Stateless internal OpenZL decode services paired with one format-free
 * @c Platform.
 *
 * A @c Backend holds no selected GPU, no active stream, no dispatch cache, and
 * no per-decode mutable state. An immutable @c Device owns one @c Backend
 * alongside its fixed @c DeviceId and immutable @c DeviceKernelTable.
 */
class Backend {
   public:
    Backend(const Backend&)            = delete;
    Backend& operator=(const Backend&) = delete;
    Backend(Backend&&)                 = delete;
    Backend& operator=(Backend&&)      = delete;
    virtual ~Backend()                 = default;

   protected:
    explicit Backend(std::unique_ptr<Platform> platform) noexcept;

    /// Default forwards directly to @c launchBatchWith.
    virtual ZL_Report doLaunchBatch(
            const DecodeKernel& kernel,
            const BatchChoices& choices,
            poly::span<const std::byte> descriptors_h,
            void* scratch_d,
            size_t scratchBytes,
            FailureOutputs failure,
            void* native);

    /// Default reports 0 (jump-table gather unsupported).
    virtual ZL_Report doCanGatherJumpTables() const;

    /// Default returns @c temporaryLibraryLimitation.
    virtual ZL_Report doGatherJumpTables(
            jump_table::GatherMode mode,
            poly::span<const jump_table::GatherFrame> frames,
            poly::span<const jump_table::GatherRange> ranges,
            uint64_t dataSize,
            GatheredJumpTables& gathered,
            void* native);

    virtual ZL_Report doInitializeDecodeStatuses(
            const FailureOutputs& failure,
            poly::span<const uint32_t> frameStatuses_h,
            uint64_t planningFailure,
            void* native,
            size_t numFrames) = 0;

    virtual ZL_Report doFinishDecodeStatuses(
            const FailureOutputs& failure,
            void* native,
            size_t numFrames) = 0;

   private:
    friend class Device;
    friend class Stream;

    std::unique_ptr<Platform> platform_;
};

/**
 * Immutable execution target pairing one @c Backend with one fixed @c DeviceId
 * and its immutable @c DeviceKernelTable selected at setup time.
 *
 * A @c Device is non-copyable and non-movable so its address stays stable for
 * borrowing @c DCtx instances. It is thread-safe and shareable across multiple
 * contexts targeting the same physical device. Callers pass a stream per
 * operation through @c bindStream.
 */
class Device final {
   public:
    Device(std::unique_ptr<Backend> backend,
           DeviceId id,
           DeviceKernelTable kernels) noexcept;

    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
    Device(Device&&)                 = delete;
    Device& operator=(Device&&)      = delete;
    ~Device()                        = default;

    /// Immutable physical device identity resolved at setup time.
    DeviceId id() const noexcept
    {
        return id_;
    }

    /// Immutable kernel table selected at setup time.
    const DeviceKernelTable& kernelTable() const noexcept
    {
        return kernels_;
    }

    /**
     * Validates @p native against this device's @c DeviceId and the calling
     * thread's active execution context, and returns a per-call @c Stream.
     *
     * @param native Native stream handle, or NULL for the default stream.
     * @returns The bound @c Stream, @c parameter_invalid if @p native or the
     * active GPU/context does not match this device, or a platform error.
     */
    Result<Stream> bindStream(void* native) const;

    /**
     * Explicit unbound stream using this device's immutable identity and kernel
     * table without platform stream validation. Intended only for host and
     * unbound testing paths; never invents ordinal 0.
     */
    Stream unboundStream() const noexcept
    {
        return Stream{ *this, nullptr };
    }

   private:
    friend class Stream;

    std::unique_ptr<Backend> backend_;
    const DeviceId id_;
    const DeviceKernelTable kernels_;
};

} // namespace openzl::gpu
