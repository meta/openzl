// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

// Decoupled look-back, which chains the tiles of one run in a single pass:
// each block publishes its tile's value as soon as it has it, then combines
// the values of the earlier tiles of its run, and publishes the combined
// value. A block waits only for tiles that started before its own, so the
// blocks must take their tiles in index order, for example from an atomic
// counter.
//
// A tile's flag is 0 until the tile publishes, kFlagAggregate when it holds
// the tile's own value, and kFlagInclusive when it holds the combined value
// of the tiles from the run's first tile up to it. The flags start at 0.
//
// The look-back operations of a value type, Ops, provide:
//
//   using T = ...;
//   static T identity();
//   static T load(const T* p);        // must read past the L1 cache
//   static void store(T* p, const T& v);
//   static T shfl(const T& v, Shfl&& f);  // applies the warp shuffle f
//   static T combine(const T& first, const T& then);

#include <cstdint>

#include <cuda_runtime.h>

namespace openzl::gpu {

constexpr uint32_t kFlagAggregate = 1;
constexpr uint32_t kFlagInclusive = 2;

__device__ __forceinline__ void publishFlag(uint32_t* flag, uint32_t value)
{
    __threadfence();
    *reinterpret_cast<volatile uint32_t*>(flag) = value;
}

__device__ __forceinline__ uint32_t waitFlag(const uint32_t* flag)
{
    uint32_t v;
    do {
        v = *reinterpret_cast<const volatile uint32_t*>(flag);
    } while (v == 0);
    return v;
}

/**
 * The combined values of the tiles before @p tile, in tile order, from
 * @p first, the run's first tile. Called by one whole warp.
 */
template <typename Ops>
__device__ typename Ops::T lookBack(
        const uint32_t* flags,
        const typename Ops::T* aggregates,
        const typename Ops::T* inclusives,
        uint32_t first,
        uint32_t tile,
        int lane)
{
    constexpr int kWarp     = 32;
    constexpr unsigned kAll = 0xffffffffu;
    using T                 = typename Ops::T;
    T acc                   = Ops::identity();
    int64_t start           = (int64_t)tile - 1;
    for (;;) {
        const int64_t idx = start - lane;
        const bool in     = idx >= (int64_t)first;
        const uint32_t f  = in ? waitFlag(flags + idx) : kFlagInclusive;
        __threadfence();
        T v = Ops::identity();
        if (in) {
            v = Ops::load(
                    f == kFlagInclusive ? inclusives + idx : aggregates + idx);
        }
        const unsigned inclusive = __ballot_sync(kAll, f == kFlagInclusive);
        if (inclusive != 0 && lane > __ffs(inclusive) - 1) {
            v = Ops::identity();
        }
        // Lane l holds tile start - l, so higher lanes come first.
#pragma unroll
        for (int d = 1; d < kWarp; d <<= 1) {
            const T o = Ops::shfl(
                    v, [&](auto x) { return __shfl_down_sync(kAll, x, d); });
            if (lane + d < kWarp) {
                v = Ops::combine(o, v);
            }
        }
        const T window =
                Ops::shfl(v, [&](auto x) { return __shfl_sync(kAll, x, 0); });
        acc = Ops::combine(window, acc);
        if (inclusive != 0) {
            return acc;
        }
        start -= kWarp;
    }
}

/**
 * Publishes @p value of tile @p tile, looks back at the tiles from @p first,
 * the run's first tile, and publishes the tile's inclusive value.
 * @returns the combined value of the tiles before it. Called by one whole
 * warp.
 */
template <typename Ops>
__device__ typename Ops::T chainTile(
        uint32_t* flags,
        typename Ops::T* aggregates,
        typename Ops::T* inclusives,
        uint32_t first,
        uint32_t tile,
        int lane,
        const typename Ops::T& value)
{
    if (tile == first) {
        if (lane == 0) {
            Ops::store(inclusives + tile, value);
            publishFlag(flags + tile, kFlagInclusive);
        }
        return Ops::identity();
    }
    if (lane == 0) {
        Ops::store(aggregates + tile, value);
        publishFlag(flags + tile, kFlagAggregate);
    }
    const typename Ops::T prefix =
            lookBack<Ops>(flags, aggregates, inclusives, first, tile, lane);
    if (lane == 0) {
        Ops::store(inclusives + tile, Ops::combine(prefix, value));
        publishFlag(flags + tile, kFlagInclusive);
    }
    return prefix;
}

} // namespace openzl::gpu
