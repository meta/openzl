// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>

#include <cstdint>

#include "contrib/gpu/src/common/codec_decode_planning.hpp"

namespace openzl::gpu {

/**
 * Plans the decode of one standard transform, the same on every device.
 *
 * A device decodes the transform's runs with its kernels (@c DecodeKernel).
 */
struct DecodeCodecPlanner {
    /// Oldest frame format version that this planner supports, inclusive.
    uint32_t minFormatVersion = 0;
    /// Plans the outputs of one run.
    CodecDecodePlanningFn* planOutputs = nullptr;
    /// The most bytes at the start of each stored input that the planner reads
    /// from @c StreamPlanningInput::planningPrefix_h, or 0. A shorter input
    /// gives fewer bytes.
    size_t planningPrefixBytes = 0;
    /// The most bytes at the end of each stored input that the planner reads
    /// from @c StreamPlanningInput::planningSuffix_h, or 0.
    size_t planningSuffixBytes = 0;
};

/**
 * Finds the planner of a wire transform.
 *
 * @param transform Exact transform namespace and ID decoded from the node.
 * @param formatVersion Frame format version used for compatibility lookup.
 * @returns The planner, or nullptr when the GPU decoder does not support the
 * transform at @p formatVersion.
 */
const DecodeCodecPlanner* findDecodeCodecPlanner(
        PublicTransformInfo transform,
        uint32_t formatVersion);

} // namespace openzl::gpu
