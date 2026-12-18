// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

// Shared per-run descriptor and tile limit for the CUDA float_deconstruct
// kernels, plus the direct bf16 range launcher for standalone tests and
// benchmarks.

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_bf16.hpp"
#include "contrib/gpu/src/common/cuda_launch.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"

namespace openzl::gpu {

/// Maximum tile size in elements for CUDA float_deconstruct launches.
constexpr size_t kFloatDeconMaxTileElts = 16384;

/// One descriptor per bound float_deconstruct run (no host-side slicing).
struct FloatDeconRunDesc {
    const uint8_t* exponent_d;
    const uint8_t* signFrac_d;
    void* dst_d;
    size_t nbElts;
    uint32_t tileEnd;
};

/**
 * Prepared bf16 decode over host-side @c Bf16DeconElementRange descriptors.
 * Keeps a single non-empty range by value and stages multi-range descriptors in
 * device memory once (synchronized before construction returns) so repeated
 * @c launch() calls pay no descriptor upload on any stream.
 */
class Bf16DecodePlan {
   public:
    Bf16DecodePlan(
            const Bf16DeconElementRange* ranges_h,
            uint32_t numRanges,
            size_t tileElts = kFloatDeconMaxTileElts);

    Bf16DecodePlan(const Bf16DecodePlan&)            = delete;
    Bf16DecodePlan& operator=(const Bf16DecodePlan&) = delete;
    Bf16DecodePlan(Bf16DecodePlan&&)                 = delete;
    Bf16DecodePlan& operator=(Bf16DecodePlan&&)      = delete;

    /// Launches the decode on @p stream. *this must stay alive until
    /// completion.
    void launch(cudaStream_t stream) const;

    /// Occupancy and launch metadata for the kernel that @c launch() selects.
    KernelLaunchInfo launchInfo() const;

    uint32_t numTiles() const
    {
        return totalTiles_;
    }

   private:
    DevicePtr<FloatDeconRunDesc> runs_d_;
    FloatDeconRunDesc singleRun_{};
    uint32_t numRuns_    = 0;
    uint32_t totalTiles_ = 0;
    size_t tileElts_     = kFloatDeconMaxTileElts;
};

/**
 * One-shot bf16 decode over @p ranges_h on @p stream using stream-ordered
 * scratch for multi-range batches.
 */
void bf16DeconDecode(
        const Bf16DeconElementRange* ranges_h,
        uint32_t numRanges,
        size_t tileElts,
        cudaStream_t stream);

/// Occupancy and launch metadata of the multi-range bf16 decode kernel.
KernelLaunchInfo bf16DeconDecodeLaunchInfo();

} // namespace openzl::gpu
