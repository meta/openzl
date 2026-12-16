// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

// The execution shape of scan kernels, where output element i of a run is the
// sum of the run's values 0 to i, an inclusive prefix sum. The host splits
// each run into tiles of kThreads * Kernel::kItems values, and one block
// decodes each tile in one pass:
//
// 1. The block takes the next tile from an atomic counter, so tiles start in
//    index order.
// 2. It loads kItems rows of kThreads values, and scans them in registers with
//    warp shuffles and one exchange through shared memory. That gives each
//    value plus its predecessors inside the tile, and the tile's total.
// 3. The tiles of a run chain their totals with a decoupled look-back
//    (look_back.cuh), which gives the sum of every earlier tile of the run. A
//    run of one tile skips this step, so many small runs decode with one
//    block each and no waiting.
// 4. It stores each sum plus the earlier tiles' sum.
//
// The sums wrap around modulo 2^(8 * sizeof(Kernel::Sum)).
//
// A kernel inherits ScanKernel<Kernel, Codec>. The codec provides:
//
//   using Range = ...;  // `size_t nbElts` (values left) and
//                       // `Range peel(size_t n)` (see slice_plan.cuh)
//   static size_t numElts(const CodecRunInfo& run);  // the run's values
//   static std::optional<Range> asRange(const BoundCodecRun& run);
//
// The kernel provides:
//
//   static constexpr const char* kName;  // for error messages
//   static constexpr int kItems;         // rows of values in a tile
//   using Sum = ...;                     // uint32_t or uint64_t
//   __device__ static Sum load(const Range& r, size_t i);   // value i of r
//   __device__ static void store(const Range& r, size_t i, Sum sum);

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <cuda_runtime.h>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_launch.cuh"
#include "contrib/gpu/src/common/look_back.cuh"
#include "contrib/gpu/src/common/warp_ops.cuh"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

/// One tile of a scan run: a slice of the run's range.
template <typename Range>
struct ScanTile {
    Range range;
    /// Tiles of the run before this one. The run's first tile is the tile
    /// this many descriptors before this one.
    uint32_t indexInRun;
    /// 1 if this tile is the run's last.
    uint32_t lastInRun;
};

/// The look-back state of the tiles of a batch, in scratch.
template <typename Sum>
struct ScanTileStates {
    Sum* aggregates_d;
    Sum* inclusives_d;
    uint32_t* flags_d;
    uint32_t* counter_d;
};

namespace scan_kernel_detail {

constexpr int kThreads = 256;
constexpr int kWarps   = kThreads / 32;

/// The look-back operations on a sum.
template <typename Sum>
struct SumOps {
    using T = Sum;

    static __device__ __forceinline__ T identity()
    {
        return 0;
    }

    // Clang's CUDA headers declare __ldcg for unsigned long long but not for
    // unsigned long, which is uint64_t on Linux.
    static __device__ __forceinline__ T load(const T* p)
    {
        if constexpr (sizeof(T) == sizeof(unsigned long long)) {
            return (T)__ldcg(reinterpret_cast<const unsigned long long*>(p));
        } else {
            return __ldcg(p);
        }
    }

    static __device__ __forceinline__ void store(T* p, const T& v)
    {
        *p = v;
    }

    template <typename Shfl>
    static __device__ __forceinline__ T shfl(const T& v, Shfl&& f)
    {
        return f(v);
    }

    static __device__ __forceinline__ T combine(const T& first, const T& then)
    {
        return first + then;
    }
};

template <typename Kernel, typename Range>
__global__ void __launch_bounds__(kThreads) scanTilesKernel(
        const ScanTile<Range>* __restrict__ tiles,
        ScanTileStates<typename Kernel::Sum> st)
{
    using Sum            = typename Kernel::Sum;
    constexpr int kItems = Kernel::kItems;
    const int lane       = (int)threadIdx.x & 31;
    const int warp       = (int)threadIdx.x >> 5;
    __shared__ uint32_t sTile;
    __shared__ Sum sWarpTotals[kItems][kWarps];
    __shared__ Sum sCarry;
    if (threadIdx.x == 0) {
        sTile = atomicAdd(st.counter_d, 1u);
    }
    __syncthreads();
    const uint32_t tile     = sTile;
    const ScanTile<Range> t = tiles[tile];
    const size_t n          = t.range.nbElts;

    // Every condition on row k depends only on n, so the whole block takes
    // the same branch, and the warp shuffles see every lane.
    Sum v[kItems];
#pragma unroll
    for (int k = 0; k < kItems; ++k) {
        const size_t i = (size_t)k * kThreads + threadIdx.x;
        v[k]           = i < n ? Kernel::load(t.range, i) : Sum{ 0 };
    }
#pragma unroll
    for (int k = 0; k < kItems; ++k) {
        if ((size_t)k * kThreads < n) {
            v[k] = WarpOps<32>::inclusiveSum(v[k], lane);
            if (lane == 31) {
                sWarpTotals[k][warp] = v[k];
            }
        }
    }
    __syncthreads();
    Sum tileSum = 0;
#pragma unroll
    for (int k = 0; k < kItems; ++k) {
        if ((size_t)k * kThreads < n) {
            Sum before = 0;
            Sum row    = 0;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                const Sum s = sWarpTotals[k][w];
                before += w < warp ? s : Sum{ 0 };
                row += s;
            }
            v[k] += tileSum + before;
            tileSum += row;
        }
    }

    if (warp == 0) {
        Sum prefix = 0;
        if (t.indexInRun != 0 || !t.lastInRun) {
            prefix = chainTile<SumOps<Sum>>(
                    st.flags_d,
                    st.aggregates_d,
                    st.inclusives_d,
                    tile - t.indexInRun,
                    tile,
                    lane,
                    tileSum);
        }
        if (lane == 0) {
            sCarry = prefix;
        }
    }
    __syncthreads();
    const Sum carry = sCarry;
#pragma unroll
    for (int k = 0; k < kItems; ++k) {
        const size_t i = (size_t)k * kThreads + threadIdx.x;
        if (i < n) {
            Kernel::store(t.range, i, carry + v[k]);
        }
    }
}

} // namespace scan_kernel_detail

template <typename Kernel, typename Codec>
struct ScanKernel {
    using Range = typename Codec::Range;
    using Tile  = ScanTile<Range>;

    static constexpr int kThreads = scan_kernel_detail::kThreads;
    /// The most tiles that one launch takes: one block for each tile.
    static constexpr size_t kMaxTiles = INT_MAX;

    // Merged-launch hooks for the runtime mixin. Each throws on error. The
    // descriptors are the tiles.

    /**
     * One descriptor and the look-back state for each tile of @p runs.
     *
     * @throws std::length_error if the runs have more tiles than one launch
     * takes.
     */
    static ShardMeasure measureRuns(poly::span<const CodecRunInfo> runs)
    {
        checkContract();
        size_t tiles = 0;
        for (const CodecRunInfo& run : runs) {
            const size_t runTiles = tilesOf(Codec::numElts(run));
            if (runTiles > kMaxTiles - tiles) {
                throw std::length_error(
                        "the runs have more tiles than one launch takes");
            }
            tiles += runTiles;
        }
        ShardMeasure measure;
        measure.scratch = { .numDescriptors = tiles,
                            .extraBytes     = stateBytes(tiles) };
        return measure;
    }

    /**
     * Sets the descriptor layout of the tiles.
     *
     * @throws std::length_error if the shards have more tiles together than
     * one launch takes.
     */
    static BatchChoices chooseLaunch(poly::span<const ShardMeasure> shards)
    {
        size_t tiles = 0;
        for (const ShardMeasure& shard : shards) {
            if (shard.scratch.numDescriptors > kMaxTiles - tiles) {
                throw std::length_error(
                        "the shards have more tiles than one launch takes");
            }
            tiles += shard.scratch.numDescriptors;
        }
        return { .descriptorSize = sizeof(Tile),
                 .alignment      = std::max(
                         alignof(Tile), alignof(typename Kernel::Sum)) };
    }

    /**
     * Writes the tiles of @p runs to @p descriptors_h.
     *
     * @throws std::invalid_argument if a run has a null address, or a
     * destination that the codec cannot store to.
     * @throws std::logic_error if the runs have more or fewer tiles than
     * @c measureRuns counted.
     */
    static void describeRuns(
            const BatchChoices&,
            poly::span<const BoundCodecRun> runs,
            poly::span<std::byte> descriptors_h)
    {
        size_t offset = 0;
        for (const BoundCodecRun& run : runs) {
            const std::optional<Range> range = Codec::asRange(run);
            if (!range.has_value()) {
                throw std::invalid_argument(
                        "a run has a null or misaligned address");
            }
            Range rest         = *range;
            const size_t tiles = tilesOf(rest.nbElts);
            for (size_t k = 0; k < tiles; ++k) {
                if (descriptors_h.size() - offset < sizeof(Tile)) {
                    throw std::logic_error(
                            "the runs have more tiles than counted");
                }
                const Tile tile{ .range      = rest.peel(tileElts()),
                                 .indexInRun = (uint32_t)k,
                                 .lastInRun  = k + 1 == tiles ? 1u : 0u };
                std::memcpy(descriptors_h.data() + offset, &tile, sizeof(tile));
                offset += sizeof(tile);
            }
        }
        if (offset != descriptors_h.size()) {
            throw std::logic_error("the runs have fewer tiles than counted");
        }
    }

    /**
     * Copies the tiles to the start of @p scratch_d, clears the look-back
     * flags and the tile counter in the same copy, and launches the scan.
     *
     * @throws std::logic_error if @p scratch_d does not hold the tiles and
     * their look-back state, and std::runtime_error if a CUDA call fails.
     */
    static void launchDescriptors(
            const BatchChoices& choices,
            poly::span<const std::byte> descriptors_h,
            void* scratch_d,
            size_t scratchBytes,
            FailureOutputs /* failure */,
            cudaStream_t stream)
    {
        using Sum             = typename Kernel::Sum;
        const size_t numTiles = descriptors_h.size() / sizeof(Tile);
        const Layout layout = layoutOf(choices, descriptors_h.size(), numTiles);
        if (scratch_d == nullptr || scratchBytes < layout.end) {
            throw std::logic_error(
                    "the scratch has " + std::to_string(scratchBytes)
                    + " bytes, needs " + std::to_string(layout.end));
        }
        if (numTiles > kMaxTiles) {
            throw std::logic_error("a launch takes at most 2^31 - 1 tiles");
        }
        std::vector<std::byte> staged_h(layout.sumsAt, std::byte{ 0 });
        std::memcpy(
                staged_h.data(), descriptors_h.data(), descriptors_h.size());
        auto* const base_d = static_cast<std::byte*>(scratch_d);
        ZL_CUDA_CHECK(cudaMemcpyAsync(
                base_d,
                staged_h.data(),
                staged_h.size(),
                cudaMemcpyHostToDevice,
                stream));
        const ScanTileStates<Sum> st{
            .aggregates_d = reinterpret_cast<Sum*>(base_d + layout.sumsAt),
            .inclusives_d =
                    reinterpret_cast<Sum*>(base_d + layout.sumsAt) + numTiles,
            .flags_d   = reinterpret_cast<uint32_t*>(base_d + layout.flagsAt),
            .counter_d = reinterpret_cast<uint32_t*>(base_d + layout.flagsAt)
                    + numTiles,
        };
        ZL_CUDA_CHECK(launchKernel(
                scan_kernel_detail::scanTilesKernel<Kernel, Range>,
                dim3((uint32_t)numTiles),
                dim3(kThreads),
                0,
                stream,
                reinterpret_cast<const Tile*>(base_d),
                st));
    }

   private:
    // Turns a missing or misspelled hook into one readable error. Kernel is
    // complete only inside member functions.
    static constexpr void checkContract()
    {
        using Sum = typename Kernel::Sum;
        static_assert(
                std::is_same_v<Sum, uint32_t> || std::is_same_v<Sum, uint64_t>,
                "ScanKernel: Kernel::Sum must be uint32_t or uint64_t");
        static_assert(
                Kernel::kItems > 0,
                "ScanKernel: Kernel::kItems must be positive");
    }

    static constexpr size_t tileElts()
    {
        return (size_t)kThreads * Kernel::kItems;
    }

    static size_t tilesOf(size_t numElts)
    {
        return numElts / tileElts() + (numElts % tileElts() != 0 ? 1 : 0);
    }

    /**
     * The look-back state that one shard with @p tiles tiles takes. The flags
     * and the counter come first, so that one copy clears them with the
     * descriptors, then up to one Sum of padding, then the sums. The shards
     * add up to at least what layoutOf() places for the batch.
     */
    static size_t stateBytes(size_t tiles)
    {
        using Sum = typename Kernel::Sum;
        return tiles * (sizeof(uint32_t) + 2 * sizeof(Sum)) + sizeof(uint32_t)
                + sizeof(Sum);
    }

    /// Byte offsets of the look-back state in the scratch of a batch.
    struct Layout {
        size_t flagsAt;
        size_t sumsAt;
        size_t end;
    };

    static Layout layoutOf(
            const BatchChoices& choices,
            size_t descriptorBytes,
            size_t numTiles)
    {
        using Sum            = typename Kernel::Sum;
        const size_t flagsAt = extraScratchOffset(choices, descriptorBytes);
        size_t sumsAt        = flagsAt + (numTiles + 1) * sizeof(uint32_t);
        sumsAt += (0 - sumsAt) & (alignof(Sum) - 1);
        return { .flagsAt = flagsAt,
                 .sumsAt  = sumsAt,
                 .end     = sumsAt + 2 * numTiles * sizeof(Sum) };
    }
};

} // namespace openzl::gpu
