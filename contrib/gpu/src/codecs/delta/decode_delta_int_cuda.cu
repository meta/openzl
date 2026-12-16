// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/delta/decode_delta_int_cuda.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/delta/delta_int_codec.hpp"
#include "contrib/gpu/src/common/cuda_kernel.cuh"
#include "contrib/gpu/src/common/scan_kernel.cuh"
#include "contrib/gpu/src/common/width_access.cuh"

namespace openzl::gpu {
namespace {

constexpr const char* deltaIntKernelName(size_t width)
{
    switch (width) {
        case 1:
            return "delta_int.u8.cuda";
        case 2:
            return "delta_int.u16.cuda";
        case 4:
            return "delta_int.u32.cuda";
        default:
            return "delta_int.u64.cuda";
    }
}

/**
 * A scan over the first value and the deltas. Elements of 4 bytes or fewer
 * add in 32 bits, which wrap around modulo 2^(8 * sizeof(Int)) once stored, as
 * in core.
 */
template <typename Int>
struct DeltaIntCudaKernel
        : DeltaIntCodec<Int>,
          ScanKernel<DeltaIntCudaKernel<Int>, DeltaIntCodec<Int>>,
          CudaKernel<DeltaIntCudaKernel<Int>> {
    using Range = typename DeltaIntCodec<Int>::Range;
    using Sum   = std::conditional_t<sizeof(Int) == 8, uint64_t, uint32_t>;

    static constexpr const char* kName = deltaIntKernelName(sizeof(Int));
    // 16 rows keep 16 loads of each thread in flight. 64-bit sums take two
    // registers each, so their tiles have 8 rows.
    static constexpr int kItems = sizeof(Int) == 8 ? 8 : 16;

    /// Value 0 of the run is the first value, and value j is delta j - 1.
    __device__ static Sum load(const Range& r, size_t i)
    {
        const size_t j = r.begin + i;
        if (j == 0) {
            return r.first;
        }
        return (Int)loadWidth(r.deltas_d + (j - 1) * sizeof(Int), sizeof(Int));
    }

    __device__ static void store(const Range& r, size_t i, Sum sum)
    {
        r.dst_d[r.begin + i] = (Int)sum;
    }
};

} // namespace

poly::span<const DecodeKernel> deltaIntCudaKernels()
{
    static constexpr DecodeKernel kKernels[] = {
        DeltaIntCudaKernel<uint8_t>::decodeKernel(),
        DeltaIntCudaKernel<uint16_t>::decodeKernel(),
        DeltaIntCudaKernel<uint32_t>::decodeKernel(),
        DeltaIntCudaKernel<uint64_t>::decodeKernel(),
    };
    return kKernels;
}

} // namespace openzl::gpu
