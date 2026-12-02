// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstdint>

#include <cuda_runtime.h>

// Warp primitives of the GPU kernels, by warp width. A kernel that is a
// template on the width and calls only these needs a WarpOps<64>, and no
// change to its call sites, on a GPU with 64-lane wavefronts.

namespace openzl::gpu {

/// Warp primitives for warps of @p kWarp lanes. Every function except the
/// group functions must be called by all lanes of the warp.
template <int kWarp>
struct WarpOps;

/// NVIDIA warps: 32 lanes, with a 32-bit lane mask.
template <>
struct WarpOps<32> {
    using Mask                  = uint32_t;
    static constexpr int kSize  = 32;
    static constexpr Mask kFull = 0xffffffffu;

    __device__ __forceinline__ static Mask ballot(bool p)
    {
        return __ballot_sync(kFull, p);
    }

    __device__ __forceinline__ static bool all(bool p)
    {
        return __all_sync(kFull, p);
    }

    __device__ __forceinline__ static bool any(bool p)
    {
        return __any_sync(kFull, p);
    }

    /// The value of @p v on lane @p src.
    template <typename T>
    __device__ __forceinline__ static T shfl(T v, int src)
    {
        return __shfl_sync(kFull, v, src);
    }

    /// The value of @p v on the lane @p delta below, or the own value on the
    /// lowest @p delta lanes.
    template <typename T>
    __device__ __forceinline__ static T shflUp(T v, unsigned delta)
    {
        return __shfl_up_sync(kFull, v, delta);
    }

    /// The sum of @p v over lanes 0 to @p lane, the caller's lane.
    template <typename T>
    __device__ __forceinline__ static T inclusiveSum(T v, int lane)
    {
#pragma unroll
        for (unsigned d = 1; d < kSize; d <<= 1) {
            const T below = shflUp(v, d);
            v += lane >= (int)d ? below : T{ 0 };
        }
        return v;
    }

    __device__ __forceinline__ static void sync()
    {
        __syncwarp();
    }

    /// One plus the index of the lowest set bit of @p m, or 0 if @p m is 0.
    __device__ __forceinline__ static int ffs(Mask m)
    {
        return __ffs(m);
    }

    __device__ __forceinline__ static int popc(Mask m)
    {
        return __popc(m);
    }

    /// The bitwise OR of @p v over all lanes.
    __device__ __forceinline__ static Mask orReduce(Mask v)
    {
        return __reduce_or_sync(kFull, v);
    }

    /// The lanes from 0 to @p lane, inclusive.
    __device__ __forceinline__ static Mask lanesUpTo(int lane)
    {
        return kFull >> (kSize - 1 - lane);
    }

    /// The @p size lanes that start at lane @p first; @p size is below 32.
    __device__ __forceinline__ static Mask laneGroup(int first, int size)
    {
        return ((Mask{ 1 } << size) - 1) << first;
    }

    /// Synchronizes the lanes of @p group. Only the lanes of @p group call
    /// it. 64-lane AMD wavefronts cannot synchronize part of a wavefront.
    __device__ __forceinline__ static void groupSync(Mask group)
    {
        __syncwarp(group);
    }

    /// Whether @p p holds on every lane of @p group. Only the lanes of
    /// @p group call it.
    __device__ __forceinline__ static bool groupAll(Mask group, bool p)
    {
        return __all_sync(group, p);
    }
};

} // namespace openzl::gpu
