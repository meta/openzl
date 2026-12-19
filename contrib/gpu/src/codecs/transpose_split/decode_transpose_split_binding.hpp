// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"

namespace openzl::gpu {

/// One independently decodable run. Payload buffers need not be aligned.
struct TransposeSplitRange {
    /// Device array of eltWidth device pointers, one per byte in wire order.
    const uint8_t* const* planes_d;
    uint8_t* dst_d;
    size_t numElts;
    size_t eltWidth;
};

/// Checks the wire metadata, stream shapes, and capacities before binding.
bool isTransposeSplitRun(const CodecRunInfo& run);

/**
 * Validates bound counts and addresses and describes the run. Returns nullopt
 * for an invalid run. Empty runs may have null payload addresses.
 *
 * On success, planes_d is unset. For a nonempty run, stage an array of
 * eltWidth pointers (static_cast<const uint8_t*>(run.inputs[i].data_d) in
 * input order), then set planes_d to its device address before uploading
 * this descriptor. A batch may pack all its pointer arrays into one device
 * allocation and point each descriptor at its own slice.
 */
std::optional<TransposeSplitRange> asTransposeSplitRange(
        const BoundCodecRun& run);

} // namespace openzl::gpu
