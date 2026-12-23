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
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/zl_errors.h"

namespace openzl::gpu {

/** One device-to-host copy of @c dst_h.size() bytes starting at @c src_d. */
struct DeviceToHostCopy {
    poly::span<std::byte> dst_h;
    const std::byte* src_d;
};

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

/** The gathered jump tables of a batch of frames, in host memory. */
struct GatheredJumpTables {
    /// Owns the memory of @c slots_h and @c data_h.
    std::shared_ptr<const std::byte[]> storage_h;
    /// One slot per frame of the gather, in the same order.
    poly::span<const jump_table::GatherSlot> slots_h;
    /// The gathered bytes, at each frame's base.
    poly::span<const std::byte> data_h;
};

class Device;

/**
 * A native stream of one device's runtime, such as a CUDA stream, and the
 * operations that host code enqueues on it.
 *
 * Only a @c Device creates a stream, so a stream cannot reach a device of
 * another runtime or another GPU. A stream owns neither its device nor its
 * native handle, and it lives for one call.
 *
 * Each operation checks what every runtime relies on, such as non-null copy
 * addresses, before it calls the device's runtime.
 */
class Stream {
   public:
    Device& device() const noexcept
    {
        return *device_;
    }

    /// The runtime's native stream handle, or NULL for the default stream.
    void* native() const noexcept
    {
        return native_;
    }

    /// The immutable kernel table selected when this stream was bound.
    const DeviceKernelTable& kernelTable() const noexcept
    {
        return *kernels_;
    }

    /**
     * Copies every region to host memory and waits for the copies to finish.
     *
     * Empty regions are skipped. When this returns, no copy is still running,
     * even on error, so the caller may free every destination.
     *
     * @returns Success, @c parameter_invalid if a non-empty region has a null
     * address, or an error if the runtime fails.
     */
    ZL_Report copyToHostAndSynchronize(
            poly::span<const DeviceToHostCopy> copies) const;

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
     * @c temporaryLibraryLimitation to
     * @c transform_executionFailure.
     */
    ZL_Report launchBatch(
            const DecodeKernel& kernel,
            const BatchChoices& choices,
            poly::span<const std::byte> descriptors_h,
            void* scratch_d,
            size_t scratchBytes,
            FailureOutputs failure) const;

    /**
     * Allocates @p size bytes of device memory in the order of this stream.
     *
     * Work enqueued on this stream after this call can use the memory. A size
     * of 0 stores NULL in @p ptr_d.
     *
     * @param alignment Power of two that the address must be a multiple of.
     * @param ptr_d Receives the address on success, and is unchanged on error.
     * @returns Success, @c parameter_invalid if @p alignment is not a power of
     * two, @c allocation if the runtime cannot allocate the memory with this
     * alignment, or @c temporaryLibraryLimitation if the runtime cannot
     * allocate at all, so the caller must provide the memory.
     */
    ZL_Report allocate(size_t size, size_t alignment, void*& ptr_d) const;

    /**
     * Frees @p ptr_d after the work enqueued on this stream so far finishes.
     *
     * @p ptr_d must come from @c allocate on a stream of the same device, or
     * be NULL. The runtime orders the free only after work on this stream, so
     * any use of @p ptr_d on another stream must be ordered before this call.
     * Errors are ignored, because the caller cannot act on them.
     */
    void deallocate(void* ptr_d) const noexcept;

    /**
     * Enqueues every copy, and returns without waiting for the device.
     *
     * Copies of 0 bytes are skipped. Regions must not overlap.
     *
     * @returns Success, @c parameter_invalid if a copy of more than 0 bytes
     * has a null address, or an error if the runtime fails, after which
     * earlier copies may still be running.
     */
    ZL_Report copyDeviceToDevice(
            poly::span<const DeviceToDeviceCopy> copies) const;

    /**
     * Enqueues every copy and does not wait for them. A runtime can still wait
     * for earlier work on this stream while it stages a copy from pageable
     * host memory.
     *
     * Empty copies are skipped. Each source must stay valid until its copy
     * completes, such as when the work on this stream completes. A runtime can
     * finish a copy from pageable host memory before it returns.
     *
     * @returns Success, @c parameter_invalid if a non-empty copy has a null
     * address, or an error if the runtime fails, after which earlier copies
     * may still be running.
     */
    ZL_Report copyHostToDevice(poly::span<const HostToDeviceCopy> copies) const;

    /**
     * Whether the runtime of this stream can gather jump tables.
     *
     * @returns 1 if it can, 0 if it cannot, or the runtime's error if it
     * cannot tell.
     */
    ZL_Report canGatherJumpTables() const;

    /**
     * Copies bytes of each of @p frames into host memory, in one round trip,
     * at the frame's base of the gathered data. @p mode says what it copies
     * (see @c jump_table::GatherMode): the jump table and the headers that
     * its chunk directory locates, or the frame's ranges of @p ranges. In a
     * gather of heads, a frame whose bytes do not fit in its capacity gets
     * @c jump_table::GatherStatus::Overflow and the capacity that it needs.
     *
     * @param frames In host memory. Each frame must stay valid until this
     * function returns. The frames' capacities must not overlap, because the
     * frames gather at the same time.
     * @param ranges @c jump_table::GatherMode::Ranges: the ranges of the
     * frames, in host memory. Empty for @c jump_table::GatherMode::Heads.
     * @param dataSize Bytes of gathered data. Each frame's base plus capacity
     * must not exceed it. A runtime can limit it: the CUDA runtime stages a
     * gather in at most 4 GiB of pinned host memory.
     * @param gathered Receives one slot per frame on success.
     * @returns Success, @c parameter_invalid if the mode is unknown, if a
     * frame of more than 0 bytes has no address, if a frame's capacity lies
     * outside @p dataSize, if there are more than @c UINT32_MAX frames, if a
     * gather of heads has ranges, or in @c jump_table::GatherMode::Ranges if
     * a frame's ranges lie outside @p ranges or outside the frame, or do not
     * fit in its capacity,
     * @c temporaryLibraryLimitation if the runtime cannot gather,
     * @c allocation if the runtime cannot get host memory for the result, or
     * an error if the runtime fails, also on a stream that captures work,
     * because the gather must wait. On success no work that it enqueued is
     * still running. On an error after the launch, the runtime may not be
     * able to wait (for example, while another thread captures CUDA work in
     * global mode), so the frames must stay valid until the work on this
     * stream completes.
     * @throws std::bad_alloc if an allocation fails.
     */
    ZL_Report gatherJumpTables(
            jump_table::GatherMode mode,
            poly::span<const jump_table::GatherFrame> frames,
            poly::span<const jump_table::GatherRange> ranges,
            uint64_t dataSize,
            GatheredJumpTables& gathered) const;

    /**
     * Writes the planning outcome of each frame to the frame status array of
     * @p failure in stream order: @p numFrames entries, 0 for a planned frame
     * or the code that rejected the frame. If @p planningFailure is not 0,
     * also sets the failure word to it in stream order, only if the word
     * holds 0. If @p failure has report state (@c FailureOutputs::reports_d,
     * @c reportsWordsOf(numFrames) words), it clears that state instead of
     * setting the word, and @c finishDecodeStatuses writes the word and the
     * statuses of the planned frames at the end of the call.
     *
     * An empty @p frameStatuses_h means that every frame planned. Otherwise
     * the span has one entry per frame. @p failure must meet
     * @c hasValidStatusOutputs, and its buffers must stay valid until the
     * work on this stream completes, also after an error. The host span can be
     * reused when this call returns. With no frames, it enqueues nothing.
     * More than @c UINT32_MAX frames return @c parameter_invalid.
     */
    ZL_Report initializeDecodeStatuses(
            const FailureOutputs& failure,
            poly::span<const uint32_t> frameStatuses_h,
            size_t numFrames,
            uint64_t planningFailure) const;

    /**
     * Writes the frame statuses and the failure word of @p failure, for
     * @p numFrames frames, from its report state in stream order, as the last
     * step of a call (see @c common/failure_report.hpp). Without report
     * state, or with no frames, it enqueues nothing. @p failure must meet
     * @c hasValidStatusOutputs. More than @c UINT32_MAX frames return
     * @c parameter_invalid.
     */
    ZL_Report finishDecodeStatuses(
            const FailureOutputs& failure,
            size_t numFrames) const;

    /**
     * Sets @p branches to @p count streams of this device, whose work starts
     * after the work enqueued on this stream so far.
     *
     * Work on different branches can run at the same time. A runtime without
     * concurrent streams makes every branch this stream, so the work runs in
     * order. Call @c join with the same branches before work on this stream
     * needs their results; @c join ends the branches.
     *
     * @returns Success, @c parameter_invalid if @p count is more streams than
     * a vector can hold, or an error if the runtime fails. After an error,
     * @p branches is unchanged and no branch exists.
     * @throws std::bad_alloc if an allocation fails, before any branch exists.
     */
    ZL_Report fork(size_t count, std::vector<Stream>& branches) const;

    /**
     * Makes work enqueued on this stream from now on wait for the work
     * enqueued on each of @p branches so far, and ends the branches.
     *
     * Call it after every @c fork, even after an error on a branch or while an
     * exception unwinds, so that no branch work outlives the frees that follow
     * on this stream. It never throws, so it is safe on every path.
     *
     * @returns Success, or the first error of the runtime. Every branch ends,
     * even on error. If the runtime cannot make this stream wait for a branch,
     * the host waits for that branch, so its work still finishes before the
     * frees that follow.
     */
    ZL_Report join(poly::span<const Stream> branches) const noexcept;

   private:
    friend class Device;

    Stream(Device& device,
           void* native,
           const DeviceKernelTable& kernels) noexcept
            : device_{ &device }, native_{ native }, kernels_{ &kernels }
    {
    }

    Device* device_;
    void* native_;
    const DeviceKernelTable* kernels_;
};

/**
 * The device-runtime operations that the host decode code needs.
 *
 * The host code calls no device runtime directly. Each runtime implements the
 * protected @c do* methods and passes its kernel table to the constructor, so
 * supporting another runtime does not change the host code. Host code enqueues
 * work through a @c Stream of the device.
 *
 * A device must be thread-safe: several GPU decompression contexts on
 * different threads can use one device at the same time. A runtime must not
 * keep mutable state, or must synchronize it.
 */
class Device {
   public:
    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
    Device(Device&&)                 = delete;
    Device& operator=(Device&&)      = delete;
    virtual ~Device()                = default;

    /// The default stream with the device's baseline kernel table.
    Stream defaultStream() noexcept
    {
        return Stream{ *this, nullptr, kernels_ };
    }

    /**
     * Wraps @p native in @p stream and binds its kernel table for planning.
     *
     * @param native The runtime's native stream handle, or NULL for the
     * default stream.
     * @param stream Receives the stream on success, and is unchanged on error.
     * @returns Success, @c parameter_invalid if the runtime reports that
     * @p native is invalid or belongs to another device, or a runtime error if
     * stream validation fails.
     */
    ZL_Report wrapStream(void* native, std::optional<Stream>& stream);

    /// The baseline table for planning without a bound stream.
    const DeviceKernelTable& kernelTable() const noexcept
    {
        return kernels_;
    }

    /**
     * Selects the first accepting kernel in the baseline table for each run
     * and groups runs by kernel. Plans for a bound stream use its table
     * instead.
     *
     * Reads no device memory. Returned kernel pointers remain valid for the
     * lifetime of this @c Device.
     *
     * @param shards Receives the shards on success; unchanged on error.
     * @returns Success, or @c temporaryLibraryLimitation if no kernel accepts a
     * run so the caller can fall back to CPU decoding.
     * @throws std::bad_alloc on host allocation failure.
     */
    ZL_Report chooseDecodeShards(
            poly::span<const CodecRunInfo> runs,
            std::vector<DecodeShard>& shards) const;

    /**
     * This device's utility kernel of @p kind, or null if the device does not
     * have it. The pointer remains valid for the lifetime of this @c Device.
     */
    const DecodeKernel* utilityKernel(UtilityKernel kind) const;

   protected:
    /// @p kernels lists this runtime's kernels for each codec and its utility
    /// kernels. It does not change after construction.
    explicit Device(DeviceKernelTable kernels) noexcept;

    /**
     * Checks that @p native, a non-null native stream, belongs to this device.
     * The default accepts every stream, for runtimes that cannot tell.
     */
    virtual ZL_Report doCheckStream(void* native);

    /**
     * Validates @p native and optionally selects an immutable kernel table
     * that will outlive the wrapped stream and any plans built from it.
     * @p kernels starts as the baseline table; @p native may be null.
     * The default keeps that table and checks non-null streams.
     */
    virtual ZL_Report doBindStream(
            void* native,
            const DeviceKernelTable*& kernels);

    // The runtime's operations. The public method of the same name, on
    // @c Stream or on this class, checks the arguments and then calls it.
    virtual ZL_Report doCopyToHostAndSynchronize(
            poly::span<const DeviceToHostCopy> copies,
            void* native) = 0;
    virtual ZL_Report
    doAllocate(size_t size, size_t alignment, void* native, void*& ptr_d) = 0;
    virtual void doDeallocate(void* ptr_d, void* native) noexcept         = 0;
    virtual ZL_Report doCopyDeviceToDevice(
            poly::span<const DeviceToDeviceCopy> copies,
            void* native) = 0;
    virtual ZL_Report doCopyHostToDevice(
            poly::span<const HostToDeviceCopy> copies,
            void* native) = 0;
    // A runtime that gathers jump tables overrides both. The default cannot
    // gather.
    virtual ZL_Report doCanGatherJumpTables() const;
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

    // Concurrent streams. The default has none: every branch is the parent's
    // native stream, and joining does nothing. @c doJoin must not throw, and
    // it skips a branch whose native stream is @p native.
    virtual ZL_Report
    doFork(void* native, size_t count, std::vector<void*>& branches);
    virtual ZL_Report doJoin(
            void* native,
            poly::span<const Stream> branches) noexcept;

    // Runs the kernel. A runtime can override it to add work around each
    // batch.
    virtual ZL_Report doLaunchBatch(
            const DecodeKernel& kernel,
            const BatchChoices& choices,
            poly::span<const std::byte> descriptors_h,
            void* scratch_d,
            size_t scratchBytes,
            FailureOutputs failure,
            void* native);

   private:
    friend class Stream;

    DeviceKernelTable kernels_;
};

} // namespace openzl::gpu
