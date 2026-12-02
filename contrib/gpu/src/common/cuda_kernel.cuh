// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

// The CUDA runtime side of a kernel: it builds the kernel's DecodeKernel entry
// and turns what the kernel throws into a ZL_Report, so that no exception
// leaves the decode.
//
// A kernel inherits CudaKernel<Kernel> and provides one hook for each entry of
// a DecodeKernel:
//
//   static constexpr const char* kName;
//   static bool accepts(const CodecRunInfo& run);
//   static BatchMeasure measureRuns(poly::span<const CodecRunInfo> runs);
//   static BatchChoices chooseLaunch(poly::span<const BatchMeasure> parts);
//   // Optional.
//   static PartScratch countRuns(const BatchChoices& choices,
//                                poly::span<const CodecRunInfo> runs);
//   static void describeRuns(const BatchChoices& choices,
//                            poly::span<const BoundCodecRun> runs,
//                            poly::span<std::byte> descriptors_h);
//   static void launchDescriptors(const BatchChoices& choices,
//                                 poly::span<const std::byte> descriptors_h,
//                                 void* scratch_d, size_t scratchBytes,
//                                 cudaStream_t stream);
//
// Every hook may throw. describeRuns throws std::invalid_argument for a run
// that it cannot decode, such as one with a null address, and
// std::logic_error for a bug, such as runs that do not match their count.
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
                        std::declval<poly::span<const BatchMeasure>>())),
                decltype(Kernel::describeRuns(
                        std::declval<const BatchChoices&>(),
                        std::declval<poly::span<const BoundCodecRun>>(),
                        std::declval<poly::span<std::byte>>())),
                decltype(Kernel::launchDescriptors(
                        std::declval<const BatchChoices&>(),
                        std::declval<poly::span<const std::byte>>(),
                        std::declval<void*>(),
                        size_t{},
                        std::declval<cudaStream_t>()))>> : std::true_type {};

template <typename Kernel, typename = void>
struct HasCountHook : std::false_type {};
template <typename Kernel>
struct HasCountHook<
        Kernel,
        std::void_t<decltype(Kernel::countRuns(
                std::declval<const BatchChoices&>(),
                std::declval<poly::span<const CodecRunInfo>>()))>>
        : std::true_type {};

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
                 .count    = countEntry(),
                 .describe = reportDescribe,
                 .launch   = reportLaunch };
    }

   private:
    /**
     * Calls @p call, a hook that plans. Every run passed accepts, so a hook
     * that plans throws only for a bug or a failed allocation.
     *
     * @param numItems The runs or descriptors that the hook gets, which
     * kernels count in 32 bits, or 0 if it gets neither.
     */
    template <typename Call>
    static ZL_Report reportPlanning(size_t numItems, const Call& call)
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        ZL_ERR_IF_GT(
                numItems, std::numeric_limits<uint32_t>::max(), allocation);
        try {
            call();
        } catch (const std::bad_alloc&) {
            ZL_ERR(allocation, "%s: allocation failed", Kernel::kName);
        } catch (const std::exception& e) {
            ZL_ERR(logicError, "%s: %s", Kernel::kName, e.what());
        }
        return ZL_returnSuccess();
    }

    /// Calls @p call, a hook that gets addresses, as @c reportPlanning does.
    template <typename Call>
    static ZL_Report reportExecution(size_t numItems, const Call& call)
    {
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
            BatchMeasure& measure)
    {
        return reportPlanning(
                runs.size(), [&] { measure = Kernel::measureRuns(runs); });
    }

    static ZL_Report reportChoose(
            poly::span<const BatchMeasure> parts,
            BatchChoices& choices)
    {
        return reportPlanning(
                0, [&] { choices = Kernel::chooseLaunch(parts); });
    }

    static ZL_Report reportCount(
            const BatchChoices& choices,
            poly::span<const CodecRunInfo> runs,
            PartScratch& scratch)
    {
        return reportPlanning(runs.size(), [&] {
            scratch = Kernel::countRuns(choices, runs);
        });
    }

    static constexpr decltype(DecodeKernel::count) countEntry()
    {
        if constexpr (cuda_kernel_detail::HasCountHook<Kernel>::value) {
            return reportCount;
        } else {
            return nullptr;
        }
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
            void* stream)
    {
        return reportExecution(
                descriptors_h.size() / choices.descriptorSize, [&] {
                    Kernel::launchDescriptors(
                            choices,
                            descriptors_h,
                            scratch_d,
                            scratchBytes,
                            static_cast<cudaStream_t>(stream));
                });
    }
};

} // namespace openzl::gpu
