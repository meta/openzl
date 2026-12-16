// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

// transpose_split code that every kernel shares. Free of CUDA headers.

#include <cstddef>
#include <cstdint>
#include <optional>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/common/assertion.h"
#include "openzl/common/wire_format.h"

namespace openzl::gpu {

/// The arrays of one transpose_split run or slice. Byte k of output element
/// i is byte i of input k.
struct TransposeSplitRange {
    /// The most inputs that the kernels take; core takes any count.
    static constexpr size_t kMaxWidth = 8;

    using Element = uint8_t;

    const uint8_t* src_d[kMaxWidth];
    uint8_t* dst_d;
    uint32_t width;
    size_t nbElts;

    TransposeSplitRange peel(size_t n)
    {
        n                         = n < nbElts ? n : nbElts;
        TransposeSplitRange slice = *this;
        slice.nbElts              = n;
        for (uint32_t k = 0; k < width; ++k) {
            src_d[k] += n;
        }
        dst_d += n * width;
        nbElts -= n;
        return slice;
    }
};

struct TransposeSplitCodec {
    using Range = TransposeSplitRange;

    /// Whether @p run is a transpose_split run of at most kMaxWidth serial
    /// inputs of one length, as core's DI_transpose_split requires, whose
    /// storage holds every element.
    static bool accepts(const CodecRunInfo& run)
    {
        if (run.transform.trt != trt_standard
            || run.transform.trid != ZL_StandardTransformID_transpose_split
            || run.inputs.empty() || run.inputs.size() > Range::kMaxWidth
            || run.outputs.size() != 1) {
            return false;
        }
        const size_t n     = run.inputs[0].shape.numElts;
        const size_t width = run.inputs.size();
        for (const auto& in : run.inputs) {
            if (in.shape.type != ZL_Type_serial || in.shape.eltWidth != 1
                || in.shape.numElts != n || in.availableStorage.dataBytes < n) {
                return false;
            }
        }
        const OutputStreamInfo& out = run.outputs[0];
        return out.shape.type == ZL_Type_struct && out.shape.eltWidth == width
                && out.shape.numElts == n && n <= SIZE_MAX / width
                && out.storageSize.dataBytes >= n * width;
    }

    /// The range of @p run, which accepts() took, or nothing if the run has
    /// elements and a null address. An empty run can have null addresses.
    static std::optional<Range> asRange(const BoundCodecRun& run)
    {
        ZL_ASSERT_GE(run.inputs.size(), 1);
        ZL_ASSERT_LE(run.inputs.size(), Range::kMaxWidth);
        ZL_ASSERT_EQ(run.outputs.size(), 1);
        Range r{};
        r.width  = static_cast<uint32_t>(run.inputs.size());
        r.nbElts = numElts(run.info);
        r.dst_d  = static_cast<uint8_t*>(run.outputs[0].data_d);
        for (uint32_t k = 0; k < r.width; ++k) {
            r.src_d[k] = static_cast<const uint8_t*>(run.inputs[k].data_d);
            if (r.src_d[k] == nullptr && r.nbElts != 0) {
                return std::nullopt;
            }
        }
        if (r.dst_d == nullptr && r.nbElts != 0) {
            return std::nullopt;
        }
        return r;
    }

    static size_t numElts(const CodecRunInfo& run)
    {
        ZL_ASSERT_GE(run.inputs.size(), 1);
        return run.inputs[0].shape.numElts;
    }
};

} // namespace openzl::gpu
