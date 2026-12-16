// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

// tokenize_numeric code that every kernel shares. Free of CUDA headers.

#include <cstddef>
#include <cstdint>
#include <optional>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/common/assertion.h"
#include "openzl/common/wire_format.h"
#include "openzl/shared/overflow.h"

namespace openzl::gpu {

/// The arrays of one tokenize_numeric run or slice. Output element i is
/// alphabet_d[indices_d[i]], or alphabet_d[0] for an index past the alphabet,
/// as core decodes it.
struct TokenizeRange {
    /// Stores are eltWidth bytes wide. asRange() checks dst_d alignment.
    using Element = uint8_t;

    const uint8_t* alphabet_d;
    const uint8_t* indices_d;
    uint8_t* dst_d;
    uint64_t alphabetSize;
    uint32_t eltWidth; // 1, 2, 4, or 8 bytes
    uint32_t idxWidth; // 1, 2, 4, or 8 bytes
    size_t nbElts;

    TokenizeRange peel(size_t n)
    {
        n                   = n < nbElts ? n : nbElts;
        TokenizeRange slice = *this;
        slice.nbElts        = n;
        indices_d += n * idxWidth;
        dst_d += n * eltWidth;
        nbElts -= n;
        return slice;
    }
};

struct TokenizeNumericCodec {
    using Range = TokenizeRange;

    /// Inputs in decoder argument order.
    static constexpr size_t kAlphabet = 0;
    static constexpr size_t kIndices  = 1;

    static bool isWidth(size_t w)
    {
        return w == 1 || w == 2 || w == 4 || w == 8;
    }

    /// Whether @p bytes hold @p numElts elements of @p eltWidth bytes.
    static bool fits(size_t numElts, size_t eltWidth, size_t bytes)
    {
        size_t need = 0;
        return !ZL_overflowMulST(numElts, eltWidth, &need) && bytes >= need;
    }

    static bool holds(const InputStreamInfo& in)
    {
        return fits(
                in.shape.numElts,
                in.shape.eltWidth,
                in.availableStorage.dataBytes);
    }

    /// Whether core decodes @p run as tokenize_numeric, with widths of 1, 2,
    /// 4, or 8 bytes and storage that holds every element.
    static bool accepts(const CodecRunInfo& run)
    {
        if (run.transform.trt != trt_standard
            || run.transform.trid != ZL_StandardTransformID_tokenize_numeric
            || run.inputs.size() != 2 || run.outputs.size() != 1) {
            return false;
        }
        const StreamShape& alphabet = run.inputs[kAlphabet].shape;
        const StreamShape& indices  = run.inputs[kIndices].shape;
        const OutputStreamInfo& out = run.outputs[0];
        return alphabet.type == ZL_Type_numeric && isWidth(alphabet.eltWidth)
                && indices.type == ZL_Type_numeric && isWidth(indices.eltWidth)
                && (alphabet.numElts != 0 || indices.numElts == 0)
                && holds(run.inputs[kAlphabet]) && holds(run.inputs[kIndices])
                && out.shape.type == ZL_Type_numeric
                && out.shape.eltWidth == alphabet.eltWidth
                && out.shape.numElts == indices.numElts
                && fits(indices.numElts,
                        alphabet.eltWidth,
                        out.storageSize.dataBytes);
    }

    /// The range of @p run, which accepts() took, or nothing if the run has
    /// elements and a null address or a dst_d not aligned to eltWidth.
    static std::optional<Range> asRange(const BoundCodecRun& run)
    {
        ZL_ASSERT_EQ(run.info.inputs.size(), 2);
        ZL_ASSERT_EQ(run.inputs.size(), 2);
        ZL_ASSERT_EQ(run.outputs.size(), 1);
        const StreamShape& alphabet = run.info.inputs[kAlphabet].shape;
        const StreamShape& indices  = run.info.inputs[kIndices].shape;
        Range r{
            .alphabet_d =
                    static_cast<const uint8_t*>(run.inputs[kAlphabet].data_d),
            .indices_d =
                    static_cast<const uint8_t*>(run.inputs[kIndices].data_d),
            .dst_d        = static_cast<uint8_t*>(run.outputs[0].data_d),
            .alphabetSize = alphabet.numElts,
            .eltWidth     = (uint32_t)alphabet.eltWidth,
            .idxWidth     = (uint32_t)indices.eltWidth,
            .nbElts       = indices.numElts,
        };
        if (r.nbElts != 0
            && (r.indices_d == nullptr || r.dst_d == nullptr
                || r.alphabet_d == nullptr
                || reinterpret_cast<uintptr_t>(r.dst_d) % r.eltWidth != 0)) {
            return std::nullopt;
        }
        return r;
    }

    static size_t numElts(const CodecRunInfo& run)
    {
        ZL_ASSERT_EQ(run.inputs.size(), 2);
        return run.inputs[kIndices].shape.numElts;
    }
};

} // namespace openzl::gpu
