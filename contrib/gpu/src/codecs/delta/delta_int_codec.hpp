// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

// delta_int code that every kernel shares. Free of CUDA headers.

#include <cstddef>
#include <cstdint>
#include <optional>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/common/wire_format.h"
#include "openzl/shared/mem.h"
#include "openzl/shared/overflow.h"
#include "openzl/shared/utils.h"

namespace openzl::gpu {

/// From this format version on, the codec header holds the first value, and
/// the input holds only the deltas.
constexpr uint32_t kDeltaFirstInHeaderVersion = 13;

/// What the codec header of a delta_int run says about its output.
struct DeltaIntHeader {
    /// The deltas plus one, or 0 for an empty header.
    size_t numInts;
    uint64_t first;
};

/// Parses the codec header of a delta_int run with @p numDeltas inputs of
/// @p eltWidth bytes, as core's DI_delta_int does from format 13 on: the first
/// value in eltWidth bytes, or nothing for a run with no values. An empty
/// header requires zero deltas. Returns nothing for a header that core
/// rejects.
inline std::optional<DeltaIntHeader> parseDeltaIntHeader(
        poly::span<const std::byte> header_h,
        size_t eltWidth,
        size_t numDeltas)
{
    if (!ZL_isLegalIntegerWidth(eltWidth)) {
        return std::nullopt;
    }
    if (header_h.empty()) {
        if (numDeltas != 0) {
            return std::nullopt;
        }
        return DeltaIntHeader{ .numInts = 0, .first = 0 };
    }
    if (header_h.size() != eltWidth || numDeltas == SIZE_MAX) {
        return std::nullopt;
    }
    return DeltaIntHeader{
        .numInts = numDeltas + 1,
        .first   = ZL_readLE64_N(header_h.data(), eltWidth),
    };
}

/// The values of one delta_int run or tile. Value 0 of the run is the first
/// value from the header, and value j is delta j - 1. Output j is the sum of
/// values 0 to j, modulo 2^(8 * sizeof(Int)).
template <typename Int>
struct DeltaIntRange {
    /// The run's deltas. A stored input can start at any byte.
    const uint8_t* deltas_d;
    /// The run's outputs, which peel() does not advance.
    Int* dst_d;
    Int first;
    /// The run's index of this range's first value.
    size_t begin;
    /// Values left in this range.
    size_t nbElts;

    DeltaIntRange peel(size_t n)
    {
        n                   = n < nbElts ? n : nbElts;
        DeltaIntRange slice = *this;
        slice.nbElts        = n;
        begin += n;
        nbElts -= n;
        return slice;
    }
};

template <typename Int>
struct DeltaIntCodec {
    using Range = DeltaIntRange<Int>;

    /// Whether core decodes @p run as delta_int of @p Int elements in format
    /// 13 or later, with storage that holds every element.
    static bool accepts(const CodecRunInfo& run)
    {
        if (run.transform.trt != trt_standard
            || run.transform.trid != ZL_StandardTransformID_delta_int
            || run.frameFormatVersion < kDeltaFirstInHeaderVersion
            || run.inputs.size() != 1 || run.outputs.size() != 1) {
            return false;
        }
        const InputStreamInfo& in             = run.inputs[0];
        const OutputStreamInfo& out           = run.outputs[0];
        const std::optional<DeltaIntHeader> h = parseDeltaIntHeader(
                run.codecHeader_h, in.shape.eltWidth, in.shape.numElts);
        return h.has_value() && in.shape.type == ZL_Type_numeric
                && in.shape.eltWidth == sizeof(Int)
                && fits(in.shape.numElts,
                        sizeof(Int),
                        in.availableStorage.dataBytes)
                && out.shape.type == ZL_Type_numeric
                && out.shape.eltWidth == sizeof(Int)
                && out.shape.numElts == h->numInts
                && fits(h->numInts, sizeof(Int), out.storageSize.dataBytes);
    }

    /// The range of @p run, which accepts() took, or nothing if the run has
    /// outputs and a null or unaligned dst_d, or deltas and a null deltas_d.
    static std::optional<Range> asRange(const BoundCodecRun& run)
    {
        const StreamShape& in                 = run.info.inputs[0].shape;
        const std::optional<DeltaIntHeader> h = parseDeltaIntHeader(
                run.info.codecHeader_h, in.eltWidth, in.numElts);
        const Range r{
            .deltas_d = static_cast<const uint8_t*>(run.inputs[0].data_d),
            .dst_d    = static_cast<Int*>(run.outputs[0].data_d),
            .first    = h.has_value() ? (Int)h->first : Int{ 0 },
            .begin    = 0,
            .nbElts   = numElts(run.info),
        };
        if (!h.has_value()
            || (r.nbElts != 0
                && (r.dst_d == nullptr
                    || reinterpret_cast<uintptr_t>(r.dst_d) % sizeof(Int) != 0))
            || (in.numElts != 0 && r.deltas_d == nullptr)) {
            return std::nullopt;
        }
        return r;
    }

    /// The run's outputs, which are its values.
    static size_t numElts(const CodecRunInfo& run)
    {
        return run.outputs[0].shape.numElts;
    }

   private:
    static bool fits(size_t numElts, size_t eltWidth, size_t bytes)
    {
        size_t need = 0;
        return !ZL_overflowMulST(numElts, eltWidth, &need) && bytes >= need;
    }
};

} // namespace openzl::gpu
