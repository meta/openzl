// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

// The CUDA runtime side of a kernel: it builds the kernel's DecodeKernel entry
// and turns what the kernel's planning and launch hooks throw into a ZL_Report,
// so that no exception leaves the decode.
//
// A kernel inherits CudaKernel<Kernel> and provides one hook for each entry of
// a DecodeKernel:
//
//   static constexpr const char* kName;
//   static bool accepts(const CodecRunInfo& run);
//   static ShardMeasure measureRuns(poly::span<const CodecRunInfo> runs);
//   static BatchChoices chooseLaunch(poly::span<const ShardMeasure> shards);
//   static void describeRuns(const BatchChoices& choices,
//                            poly::span<const BoundCodecRun> runs,
//                            poly::span<std::byte> descriptors_h);
//   static void launchDescriptors(const BatchChoices& choices,
//                                 poly::span<const std::byte> descriptors_h,
//                                 void* scratch_d, size_t scratchBytes,
//                                 FailureOutputs failure, cudaStream_t stream);
//
// launchDescriptors gets the failure outputs of the call, as
// DecodeKernel::launch describes them. CudaKernel checks them first.
//
// accepts goes into the DecodeKernel entry as it is, so it must not throw.
// Every other hook may throw. measureRuns and chooseLaunch throw
// std::length_error for runs that one launch cannot index: from measureRuns,
// the entry returns temporaryLibraryLimitation, so the planning task rejects
// its frames, the decoder plans each frame alone, and the caller decodes on
// the CPU only a frame that still does not fit; from chooseLaunch it returns
// allocation.
// describeRuns throws std::invalid_argument for a run that it cannot decode,
// such as one with a null address, and std::logic_error for a bug, such as runs
// that do not match their measure.
//
// An execution shape such as ElementwiseKernel provides the hooks after
// accepts.

#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <cuda_runtime_api.h>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/common/errors_internal.h"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

namespace cuda_kernel_detail {

template <typename Kernel, typename = void>
struct HasRuntimeHooks : std::false_type {};
template <typename Kernel>
struct HasRuntimeHooks<
        Kernel,
        std::void_t<
                decltype(Kernel::kName),
                decltype(Kernel::accepts(std::declval<const CodecRunInfo&>())),
                decltype(Kernel::measureRuns(
                        std::declval<poly::span<const CodecRunInfo>>())),
                decltype(Kernel::chooseLaunch(
                        std::declval<poly::span<const ShardMeasure>>())),
                decltype(Kernel::describeRuns(
                        std::declval<const BatchChoices&>(),
                        std::declval<poly::span<const BoundCodecRun>>(),
                        std::declval<poly::span<std::byte>>())),
                decltype(Kernel::launchDescriptors(
                        std::declval<const BatchChoices&>(),
                        std::declval<poly::span<const std::byte>>(),
                        std::declval<void*>(),
                        size_t{},
                        std::declval<FailureOutputs>(),
                        std::declval<cudaStream_t>()))>> : std::true_type {};

} // namespace cuda_kernel_detail

template <typename Kernel>
struct CudaKernel {
    /// The entry that a CUDA device lists in its kernel table.
    static constexpr DecodeKernel decodeKernel()
    {
        static_assert(
                cuda_kernel_detail::HasRuntimeHooks<Kernel>::value,
                "CudaKernel: Kernel needs kName, accepts, measureRuns, "
                "chooseLaunch, describeRuns, and launchDescriptors, for "
                "example from an execution shape such as ElementwiseKernel");
        return { .name     = Kernel::kName,
                 .accepts  = Kernel::accepts,
                 .measure  = reportMeasure,
                 .choose   = reportChoose,
                 .describe = reportDescribe,
                 .launch   = reportLaunch };
    }

   private:
    /**
     * Calls @p call, a hook that plans. Every run passed accepts, so a hook
     * that plans throws only for a bug, a failed allocation, or runs that one
     * launch cannot index (@c std::length_error).
     *
     * @param numItems The runs or descriptors that the hook gets, which
     * kernels count in 32 bits, or 0 if it gets neither.
     * @param tooLarge The code to return for more than @c UINT32_MAX items and
     * for @c std::length_error.
     */
    template <typename Call>
    static ZL_Report
    reportPlanning(size_t numItems, ZL_ErrorCode tooLarge, const Call& call)
    {
        // A DecodeKernel entry gets no operation context to report into.
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        if (numItems > std::numeric_limits<uint32_t>::max()) {
            return ZL_REPORT_ERROR_CODE(
                    tooLarge,
                    "%s: too many runs for one launch",
                    Kernel::kName);
        }
        try {
            call();
        } catch (const std::bad_alloc&) {
            ZL_ERR(allocation, "%s: allocation failed", Kernel::kName);
        } catch (const std::length_error& e) {
            return ZL_REPORT_ERROR_CODE(
                    tooLarge, "%s: %s", Kernel::kName, e.what());
        } catch (const std::exception& e) {
            ZL_ERR(logicError, "%s: %s", Kernel::kName, e.what());
        }
        return ZL_returnSuccess();
    }

    template <typename Call>
    static ZL_Report reportExecution(size_t numItems, const Call& call)
    {
        // A DecodeKernel entry gets no operation context to report into.
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        ZL_ERR_IF_GT(
                numItems, std::numeric_limits<uint32_t>::max(), allocation);
        try {
            call();
        } catch (const std::bad_alloc&) {
            ZL_ERR(allocation, "%s: allocation failed", Kernel::kName);
        } catch (const std::invalid_argument& e) {
            ZL_ERR(parameter_invalid, "%s: %s", Kernel::kName, e.what());
        } catch (const std::logic_error& e) {
            ZL_ERR(logicError, "%s: %s", Kernel::kName, e.what());
        } catch (const std::exception& e) {
            ZL_ERR(transform_executionFailure,
                   "%s: %s",
                   Kernel::kName,
                   e.what());
        }
        return ZL_returnSuccess();
    }

    static ZL_Report reportMeasure(
            poly::span<const CodecRunInfo> runs,
            ShardMeasure& measure)
    {
        // The runs of one planning task are too many for one launch: the
        // decoder plans each of their frames alone, and sends a frame that
        // still does not fit to the CPU.
        return reportPlanning(
                runs.size(), ZL_ErrorCode_temporaryLibraryLimitation, [&] {
                    measure = Kernel::measureRuns(runs);
                });
    }

    static ZL_Report reportChoose(
            poly::span<const ShardMeasure> shards,
            BatchChoices& choices)
    {
        // The shards of every planning task together are too many for one
        // launch. Planning has ended, so the call fails.
        return reportPlanning(0, ZL_ErrorCode_allocation, [&] {
            choices = Kernel::chooseLaunch(shards);
        });
    }

    static ZL_Report reportDescribe(
            const BatchChoices& choices,
            poly::span<const BoundCodecRun> runs,
            poly::span<std::byte> descriptors_h)
    {
        return reportExecution(runs.size(), [&] {
            Kernel::describeRuns(choices, runs, descriptors_h);
        });
    }

    /// A launch gets at least one descriptor, so @c descriptorSize is
    /// positive.
    static ZL_Report reportLaunch(
            const BatchChoices& choices,
            poly::span<const std::byte> descriptors_h,
            void* scratch_d,
            size_t scratchBytes,
            FailureOutputs failure,
            void* stream)
    {
        if (!hasValidFailureOutputs(failure)) {
            // A DecodeKernel entry gets no operation context to report into.
            ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
            ZL_ERR(parameter_invalid,
                   "%s: invalid device failure outputs for launch",
                   Kernel::kName);
        }
        return reportExecution(
                descriptors_h.size() / choices.descriptorSize, [&] {
                    Kernel::launchDescriptors(
                            choices,
                            descriptors_h,
                            scratch_d,
                            scratchBytes,
                            failure,
                            static_cast<cudaStream_t>(stream));
                });
    }
};

} // namespace openzl::gpu
