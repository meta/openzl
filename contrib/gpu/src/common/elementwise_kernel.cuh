// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

// The execution shape of element-wise kernels, where each output element
// depends only on the input elements at the same index. The host splits the
// element ranges of each shard into equal slices, and one block decodes each
// slice. Each planning task sizes the slices of its own shard from the
// elements of that shard.
//
// A kernel inherits ElementwiseKernel<Kernel, Codec>. The codec provides:
//
//   using Range = ...;  // device pointers, Element, dst_d, `size_t nbElts`,
//                       // and `Range peel(size_t n)` (see slice_plan.cuh)
//   static size_t numElts(const CodecRunInfo& run);
//   static std::optional<Range> asRange(const BoundCodecRun& run);
//
// The kernel provides:
//
//   static constexpr const char* kName;   // for error messages
//   static constexpr int kVec;            // elements in one vector step
//   static constexpr int kUnroll;         // vector steps loaded before a store
//   static constexpr size_t kMaxSliceElts;  // a positive multiple of kVec,
//                                           // often kDefaultMaxSliceElts
//   using Loaded = ...;                   // the loads of one vector step
//   __device__ static bool vecAligned(const Range& r);
//   __device__ static Loaded load(const Range& r, size_t v);  // elements
//                                         // [v * kVec, (v + 1) * kVec)
//   __device__ static void store(const Range& r, size_t v, const Loaded& in);
//   __device__ static void decodeElt(const Range& r, size_t i);
//
// The public entry points check this contract with static_assert. Each kernel
// gets its own __global__ function, fully specialized at compile time.

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_launch.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "contrib/gpu/src/common/slice_plan.cuh"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

namespace elementwise_kernel_detail {

// Vectorized decode of one slice: the threads [start, start+stride, ...)
// cover it, Kernel::kVec elements per step. The main loop loads kUnroll steps
// before it stores any of them, so several loads from each stream are in
// flight at once. A remainder loop and an element tail finish the slice.
template <typename Kernel, typename Range>
__device__ __forceinline__ void
decodeVec(const Range& r, size_t start, size_t stride)
{
    // Misaligned vector loads and stores are UB on CUDA.
    assert(Kernel::vecAligned(r));
    constexpr int kUnroll = Kernel::kUnroll;
    const size_t nVec     = r.nbElts / Kernel::kVec;
    size_t v              = start;
    for (; v + (size_t)(kUnroll - 1) * stride < nVec;
         v += (size_t)kUnroll * stride) {
        typename Kernel::Loaded in[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            in[u] = Kernel::load(r, v + (size_t)u * stride);
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            Kernel::store(r, v + (size_t)u * stride, in[u]);
        }
    }
    for (; v < nVec; v += stride) {
        Kernel::store(r, v, Kernel::load(r, v));
    }
    for (size_t i = nVec * Kernel::kVec + start; i < r.nbElts; i += stride) {
        Kernel::decodeElt(r, i);
    }
}

// Element-by-element decode of one slice, for addresses that decodeVec
// cannot use. Consecutive threads touch consecutive elements.
template <typename Kernel, typename Range>
__device__ __forceinline__ void
decodeElts(const Range& r, size_t start, size_t stride)
{
    for (size_t i = start; i < r.nbElts; i += stride) {
        Kernel::decodeElt(r, i);
    }
}

// One block owns a slice and grid-strides over the slice array, so equal
// slices balance the work across ranges of any size.
template <typename Kernel, typename Range>
__global__ void decodeSlicesKernel(
        const Range* __restrict__ slices,
        uint32_t numSlices)
{
    for (uint32_t i = blockIdx.x; i < numSlices; i += gridDim.x) {
        // Every thread of the block reads the same slice, so the whole block
        // takes the same branch. A local copy of the slice makes aligned
        // slices up to 24% slower on a B200, so the block reads it in place.
        const Range& slice = slices[i];
        if (Kernel::vecAligned(slice)) {
            decodeVec<Kernel>(slice, threadIdx.x, blockDim.x);
        } else {
            decodeElts<Kernel>(slice, threadIdx.x, blockDim.x);
        }
    }
}

template <typename Range, typename = void>
struct IsElementRange : std::false_type {};
template <typename Range>
struct IsElementRange<
        Range,
        std::void_t<
                typename Range::Element,
                decltype(std::declval<Range&>().dst_d),
                decltype(std::declval<Range&>().nbElts),
                decltype(std::declval<Range&>().peel(size_t{}))>>
        : std::true_type {};

template <typename Codec, typename = void>
struct HasCodecHooks : std::false_type {};
template <typename Codec>
struct HasCodecHooks<
        Codec,
        std::void_t<
                decltype(Codec::numElts(std::declval<const CodecRunInfo&>())),
                decltype(Codec::asRange(std::declval<const BoundCodecRun&>()))>>
        : std::true_type {};

template <typename Kernel, typename = void>
struct HasVectorStep : std::false_type {};
template <typename Kernel>
struct HasVectorStep<
        Kernel,
        std::void_t<
                typename Kernel::Loaded,
                decltype(Kernel::kName),
                decltype(Kernel::kVec),
                decltype(Kernel::kUnroll),
                decltype(Kernel::kMaxSliceElts)>> : std::true_type {};

template <typename Kernel, typename Range, typename = void>
struct HasDeviceHooks : std::false_type {};
template <typename Kernel, typename Range>
struct HasDeviceHooks<
        Kernel,
        Range,
        std::void_t<
                decltype(Kernel::vecAligned(std::declval<const Range&>())),
                decltype(Kernel::load(std::declval<const Range&>(), size_t{})),
                decltype(Kernel::store(
                        std::declval<const Range&>(),
                        size_t{},
                        std::declval<const typename Kernel::Loaded&>())),
                decltype(Kernel::decodeElt(
                        std::declval<const Range&>(),
                        size_t{}))>> : std::true_type {};

} // namespace elementwise_kernel_detail

/// Slice size for a kernel without its own measurement, in elements. From the
/// bf16 benchmark's granularity sweep, throughput keeps improving down to
/// ~4Ki-element slices; 16Ki stays within a few percent of that peak on every
/// shape while producing 4x fewer slices.
constexpr size_t kDefaultMaxSliceElts = 16384;

template <typename Kernel, typename Codec>
struct ElementwiseKernel {
    using Range = typename Codec::Range;

    static constexpr int kThreads = 256;

    /**
     * A prepared decode. Construction splits every range into slices on the
     * host and stages the slice descriptors on the device once; launch() then
     * runs one kernel over them, so repeated launches skip the split and the
     * upload.
     *
     * @throws std::runtime_error if @p maxSliceElts is not a positive multiple
     * of Kernel::kVec.
     */
    class Plan {
       public:
        Plan(const Range* ranges_h,
             uint32_t numRanges,
             size_t maxSliceElts = Kernel::kMaxSliceElts)
                : plan_(ranges_h, numRanges, maxSliceElts, Kernel::kVec)
        {
            checkContract();
        }

        /// Launches on @p stream. *this owns the device slice descriptors and
        /// must stay alive until the stream work completes.
        void launch(cudaStream_t stream) const
        {
            if (plan_.numSlices() != 0) {
                launchSlices(plan_.deviceSlices(), plan_.numSlices(), stream);
            }
        }

        uint32_t numSlices() const
        {
            return plan_.numSlices();
        }

       private:
        SlicePlan<Range> plan_;
    };

    /**
     * Splits @p ranges_h into slices, stages the slice descriptors on
     * @p stream in stream-ordered memory, and launches the decode. Returns
     * without waiting for the device.
     *
     * @throws std::runtime_error if @p maxSliceElts is invalid or a CUDA call
     * fails.
     */
    static void decode(
            const Range* ranges_h,
            uint32_t numRanges,
            size_t maxSliceElts,
            cudaStream_t stream)
    {
        const std::vector<Range> slices_h =
                slicesOf(ranges_h, numRanges, maxSliceElts);
        if (slices_h.empty()) {
            return;
        }
        StreamScratch<Range> slices_d(slices_h.size(), stream);
        upload(slices_h.data(),
               static_cast<uint32_t>(slices_h.size()),
               slices_d.get(),
               stream);
    }

    /// Occupancy and launch metadata of the decode kernel.
    static KernelLaunchInfo launchInfo()
    {
        return launchInfoFor((const void*)kernelFunction(), kThreads);
    }

    // Merged-launch hooks for the runtime mixin. Each throws on error. The
    // descriptors are the slices.
    //
    // The scratch layout is fixed before any pass over a whole batch, so each
    // shard sizes its own slices from its own elements: measureRuns counts
    // them, and describeRuns recomputes the same size from the same runs.

    /**
     * Sets the descriptors of @p runs to one per slice, at the slice size for
     * the elements of @p runs.
     *
     * @throws std::length_error if the runs have more than @c UINT32_MAX
     * slices, which one launch cannot index. The planning task then rejects
     * its frames, the decoder plans each frame alone, and the caller decodes
     * on the CPU only a frame that still does not fit.
     */
    static ShardMeasure measureRuns(poly::span<const CodecRunInfo> runs)
    {
        size_t totalElts = 0;
        for (const CodecRunInfo& run : runs) {
            totalElts += Codec::numElts(run);
        }
        const size_t sliceElts = sliceEltsFor(totalElts);
        size_t numSlices       = 0;
        for (const CodecRunInfo& run : runs) {
            const size_t slices = sliceCount(Codec::numElts(run), sliceElts);
            if (slices > std::numeric_limits<uint32_t>::max() - numSlices) {
                throw std::length_error(
                        "the runs have more slices than one launch indexes");
            }
            numSlices += slices;
        }
        ShardMeasure measure;
        measure.scratch.numDescriptors = numSlices;
        return measure;
    }

    /**
     * Sets the descriptor layout of the slices.
     *
     * @throws std::length_error if the shards have more than @c UINT32_MAX
     * slices together, which one launch cannot index.
     */
    static BatchChoices chooseLaunch(poly::span<const ShardMeasure> shards)
    {
        size_t numSlices = 0;
        for (const ShardMeasure& shard : shards) {
            if (shard.scratch.numDescriptors
                > std::numeric_limits<uint32_t>::max() - numSlices) {
                throw std::length_error(
                        "the shards have more slices than one launch indexes");
            }
            numSlices += shard.scratch.numDescriptors;
        }
        BatchChoices choices;
        choices.descriptorSize = sizeof(Range);
        choices.alignment      = alignof(Range);
        return choices;
    }

    /**
     * Writes the slices of @p runs to @p descriptors_h, at the slice size that
     * @c measureRuns chose for the same runs.
     *
     * @throws std::invalid_argument if a run has a null address, or a
     * destination that is not aligned for one element.
     * @throws std::logic_error if the runs have more or fewer slices than
     * @c measureRuns counted.
     */
    static void describeRuns(
            const BatchChoices&,
            poly::span<const BoundCodecRun> runs,
            poly::span<std::byte> descriptors_h)
    {
        size_t totalElts = 0;
        for (const BoundCodecRun& run : runs) {
            totalElts += Codec::numElts(run.info);
        }
        const size_t sliceElts = sliceEltsFor(totalElts);
        size_t offset          = 0;
        for (const BoundCodecRun& run : runs) {
            for (Range rest = rangeOf(run); rest.nbElts > 0;) {
                if (descriptors_h.size() - offset < sizeof(Range)) {
                    throw std::logic_error(
                            "the runs have more slices than measured");
                }
                const Range slice = rest.peel(sliceElts);
                std::memcpy(
                        descriptors_h.data() + offset, &slice, sizeof(slice));
                offset += sizeof(slice);
            }
        }
        if (offset != descriptors_h.size()) {
            throw std::logic_error("the runs have fewer slices than measured");
        }
    }

    /**
     * Copies the slices to the start of @p scratch_d and enqueues their
     * decode. Every input of an element-wise decode is valid, so the decode
     * never reports a failure, and the kernel does not get the failure
     * outputs.
     *
     * @throws std::logic_error if @p scratch_d does not hold the slices.
     */
    static void launchDescriptors(
            const BatchChoices&,
            poly::span<const std::byte> descriptors_h,
            void* scratch_d,
            size_t scratchBytes,
            FailureOutputs /* failure */,
            cudaStream_t stream)
    {
        if (scratch_d == nullptr || scratchBytes < descriptors_h.size()) {
            throw std::logic_error(
                    "the scratch has " + std::to_string(scratchBytes)
                    + " bytes for " + std::to_string(descriptors_h.size())
                    + " bytes of slices");
        }
        // CudaKernel checks that the slices fit in 32 bits.
        upload(descriptors_h.data(),
               static_cast<uint32_t>(descriptors_h.size() / sizeof(Range)),
               static_cast<Range*>(scratch_d),
               stream);
    }

   private:
    // A smaller slice than two unrolled steps per thread leaves each block
    // too little work for its launch. kMaxSliceElts still caps the slice.
    static size_t sliceEltsFor(size_t totalElts)
    {
        return sliceEltsForBatch(
                totalElts,
                (size_t)kThreads * Kernel::kVec * Kernel::kUnroll * 2,
                Kernel::kMaxSliceElts,
                (size_t)Kernel::kVec);
    }

    // Turns a missing or misspelled hook into one readable error.
    static constexpr void checkContract()
    {
        using namespace elementwise_kernel_detail;
        static_assert(
                IsElementRange<Range>::value,
                "ElementwiseKernel: Codec::Range needs Element, dst_d, nbElts, "
                "and peel(size_t)");
        static_assert(
                HasCodecHooks<Codec>::value,
                "ElementwiseKernel: Codec needs numElts(const CodecRunInfo&) "
                "and asRange(const BoundCodecRun&)");
        static_assert(
                HasVectorStep<Kernel>::value,
                "ElementwiseKernel: Kernel needs kName, kVec, kUnroll, "
                "kMaxSliceElts, and Loaded");
        static_assert(
                HasDeviceHooks<Kernel, Range>::value,
                "ElementwiseKernel: Kernel needs vecAligned, load, store, and "
                "decodeElt for Codec::Range");
        static_assert(
                Kernel::kMaxSliceElts > 0
                        && Kernel::kMaxSliceElts % Kernel::kVec == 0,
                "ElementwiseKernel: kMaxSliceElts must be a positive multiple "
                "of kVec");
    }

    static auto kernelFunction()
    {
        checkContract();
        return elementwise_kernel_detail::decodeSlicesKernel<Kernel, Range>;
    }

    static void validateMaxSliceElts(size_t maxSliceElts)
    {
        if (maxSliceElts == 0 || maxSliceElts % Kernel::kVec != 0) {
            throw std::runtime_error(
                    std::string(Kernel::kName) + ": maxSliceElts "
                    + std::to_string(maxSliceElts)
                    + " must be a positive multiple of "
                    + std::to_string(Kernel::kVec));
        }
    }

    static std::vector<Range>
    slicesOf(const Range* ranges_h, uint32_t numRanges, size_t maxSliceElts)
    {
        if (numRanges == 0) {
            return {};
        }
        validateMaxSliceElts(maxSliceElts);
        return splitIntoSlices(ranges_h, numRanges, maxSliceElts);
    }

    // The layout aligns every destination for whole elements, so a
    // misaligned destination is a caller's bug.
    static Range rangeOf(const BoundCodecRun& run)
    {
        const std::optional<Range> range = Codec::asRange(run);
        if (!range.has_value()
            || reinterpret_cast<uintptr_t>(range->dst_d)
                            % alignof(typename Range::Element)
                    != 0) {
            throw std::invalid_argument(
                    "a run has a null or misaligned address");
        }
        return *range;
    }

    static void upload(
            const void* slices_h,
            uint32_t numSlices,
            Range* slices_d,
            cudaStream_t stream)
    {
        ZL_CUDA_CHECK(cudaMemcpyAsync(
                slices_d,
                slices_h,
                size_t{ numSlices } * sizeof(Range),
                cudaMemcpyHostToDevice,
                stream));
        launchSlices(slices_d, numSlices, stream);
    }

    static void
    launchSlices(const Range* slices_d, uint32_t numSlices, cudaStream_t stream)
    {
        const auto kernel   = kernelFunction();
        const uint32_t grid = (uint32_t)std::min<size_t>(
                numSlices, fillGpuGrid((const void*)kernel, kThreads));
        ZL_CUDA_CHECK(launchKernel(
                kernel, grid, kThreads, 0, stream, slices_d, numSlices));
    }
};

} // namespace openzl::gpu
