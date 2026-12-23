// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace openzl::gpu::split_n {

constexpr unsigned kWarpSize      = 32;
constexpr unsigned kWarpsPerBlock = 4;
constexpr unsigned kThreads       = kWarpsPerBlock * kWarpSize;
constexpr unsigned kTinyLanes     = 8;
constexpr size_t kInlineCapacity  = 8;

struct CopySlice {
    const uint8_t* src_d;
    uint8_t* dst_d;
    uint32_t bytes;
};

struct CopyGroup {
    // Store the lengths separately so each slice does not need pointer padding.
    const uint8_t* sources_d[kWarpsPerBlock];
    uint8_t* destinations_d[kWarpsPerBlock];
    uint16_t sizes[kWarpsPerBlock];
    // Zero tags slot 0 as a tile for all threads of the block.
    uint16_t warpCopies;

    void set(unsigned slot, CopySlice copy)
    {
        sources_d[slot]      = copy.src_d;
        destinations_d[slot] = copy.dst_d;
        sizes[slot]          = static_cast<uint16_t>(copy.bytes);
    }

    __device__ __forceinline__ CopySlice get(unsigned slot) const
    {
        return { sources_d[slot], destinations_d[slot], sizes[slot] };
    }
};

template <typename Work>
struct InlineBatch {
    Work work[kInlineCapacity];
};

__device__ __forceinline__ uint4 alignPacket(uint4 lo, uint4 hi, unsigned skew)
{
    const unsigned shift = (skew % 4) * 8;
    switch (skew / 4) {
        case 0:
            return make_uint4(
                    __funnelshift_r(lo.x, lo.y, shift),
                    __funnelshift_r(lo.y, lo.z, shift),
                    __funnelshift_r(lo.z, lo.w, shift),
                    __funnelshift_r(lo.w, hi.x, shift));
        case 1:
            return make_uint4(
                    __funnelshift_r(lo.y, lo.z, shift),
                    __funnelshift_r(lo.z, lo.w, shift),
                    __funnelshift_r(lo.w, hi.x, shift),
                    __funnelshift_r(hi.x, hi.y, shift));
        case 2:
            return make_uint4(
                    __funnelshift_r(lo.z, lo.w, shift),
                    __funnelshift_r(lo.w, hi.x, shift),
                    __funnelshift_r(hi.x, hi.y, shift),
                    __funnelshift_r(hi.y, hi.z, shift));
        default:
            return make_uint4(
                    __funnelshift_r(lo.w, hi.x, shift),
                    __funnelshift_r(hi.x, hi.y, shift),
                    __funnelshift_r(hi.y, hi.z, shift),
                    __funnelshift_r(hi.z, hi.w, shift));
    }
}

template <unsigned Lanes>
__device__ __forceinline__ void copySlice(CopySlice copy, unsigned lane)
{
    constexpr unsigned kPacket = sizeof(uint4);
    const auto* src            = copy.src_d;
    auto* dst                  = copy.dst_d;
    unsigned bytes             = copy.bytes;
    if (bytes >= kPacket) {
        unsigned head =
                static_cast<unsigned>(0 - reinterpret_cast<uintptr_t>(dst))
                % kPacket;
        const unsigned skew =
                (static_cast<unsigned>(reinterpret_cast<uintptr_t>(src)) + head)
                % kPacket;
        if (skew == 0) {
            // The prefix can be wider than a subgroup even when the
            // source and destination have matching byte offsets.
#pragma unroll
            for (unsigned offset = 0; offset < kPacket; offset += Lanes) {
                const unsigned i = offset + lane;
                if (i < head) {
                    dst[i] = src[i];
                }
            }
            const unsigned packets = (bytes - head) / kPacket;
            const auto* in         = reinterpret_cast<const uint4*>(src + head);
            auto* out              = reinterpret_cast<uint4*>(dst + head);
            for (unsigned p = lane; p < packets; p += Lanes) {
                out[p] = in[p];
            }
            const unsigned done = head + packets * kPacket;
            src += done;
            dst += done;
            bytes -= done;
        } else {
            if (head < skew) {
                head += kPacket; // Keep the first aligned source load in
                                 // bounds.
            }
            const unsigned extra = kPacket - skew;
            if (bytes >= head + kPacket + extra) {
                const unsigned packets = (bytes - head - extra) / kPacket;
                const auto* in =
                        reinterpret_cast<const uint4*>(src + (head - skew));
                auto* out = reinterpret_cast<uint4*>(dst + head);
                // The two aligned loads are contained in this copy, even for
                // a one-byte skew at the last vector of an exact-size input.
                for (unsigned p = lane; p < packets; p += Lanes) {
                    out[p] = alignPacket(in[p], in[p + 1], skew);
                }
                const unsigned done = head + packets * kPacket;
                // Assign lanes across both edges in one pass, skipping the
                // vectorized body exactly at the head/tail boundary.
                const unsigned edges = head + (bytes - done);
                for (unsigned edge = lane; edge < edges; edge += Lanes) {
                    const unsigned i = edge + (edge < head ? 0 : done - head);
                    dst[i]           = src[i];
                }
                return;
            }
        }
    }
    for (unsigned i = lane; i < bytes; i += Lanes) {
        dst[i] = src[i];
    }
}

__device__ __forceinline__ void runCopy(const CopySlice& tile)
{
    copySlice<kThreads>(tile, threadIdx.x);
}

__device__ __forceinline__ void runCopy(const CopyGroup& group)
{
    const unsigned warp = threadIdx.x / kWarpSize;
    if (group.warpCopies == 0) {
        runCopy(group.get(0));
    } else if (warp < group.warpCopies) {
        copySlice<kWarpSize>(group.get(warp), threadIdx.x % kWarpSize);
    }
}

__device__ __forceinline__ void runTinyCopies(const CopyGroup& group)
{
    const unsigned slot = (threadIdx.x / kTinyLanes) % kWarpsPerBlock;
    if (slot < group.warpCopies) {
        copySlice<kTinyLanes>(group.get(slot), threadIdx.x % kTinyLanes);
    }
}

template <typename Work, unsigned Lanes = kWarpSize>
__global__ void splitNDecodeUploaded(const Work* work, size_t count)
{
    constexpr unsigned kGroups = kWarpSize / Lanes;
    const unsigned group       = threadIdx.x / (kWarpsPerBlock * Lanes);
    for (size_t i = blockIdx.x * kGroups + group; i < count;
         i += gridDim.x * kGroups) {
        if constexpr (Lanes == kTinyLanes) {
            runTinyCopies(work[i]);
        } else {
            static_assert(Lanes == kWarpSize);
            runCopy(work[i]);
        }
    }
}

template <typename Work>
__global__ void splitNDecodeInline(InlineBatch<Work> batch)
{
    runCopy(batch.work[blockIdx.x]);
}

} // namespace openzl::gpu::split_n
