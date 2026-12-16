// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

// tokenize_numeric and tokenize_fixed code that every kernel shares. Free of
// CUDA headers.

#include <cstddef>
#include <cstdint>
#include <optional>

#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/common/assertion.h"
#include "openzl/common/wire_format.h"
#include "openzl/shared/overflow.h"

namespace openzl::gpu {

/// The arrays of one tokenize run or slice. Output element i is
/// alphabet_d[indices_d[i]], or alphabet_d[0] for an index past the alphabet,
/// as core decodes it.
struct TokenizeRange {
    /// A numeric run's asRange() checks that dst_d is aligned to eltWidth. A
    /// struct output can start at any byte, so the kernel copies a struct
    /// element that is not aligned, or whose width is not 1, 2, 4, or 8
    /// bytes, byte by byte.
    using Element = uint8_t;

    const uint8_t* alphabet_d;
    const uint8_t* indices_d;
    uint8_t* dst_d;
    uint64_t alphabetSize;
    uint32_t eltWidth; // 1, 2, 4, or 8 bytes for numbers; any for structs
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

/// Whether @p w is the width of a number: 1, 2, 4, or 8 bytes.
constexpr bool isTokenizeNumberWidth(size_t w)
{
    return w == 1 || w == 2 || w == 4 || w == 8;
}

/// tokenize_numeric: a numeric alphabet and output.
struct TokenizeNumericLayout {
    static constexpr ZL_StandardTransformID kTransform =
            ZL_StandardTransformID_tokenize_numeric;
    static constexpr ZL_Type kType = ZL_Type_numeric;

    static constexpr bool isEltWidth(size_t w)
    {
        return isTokenizeNumberWidth(w);
    }
};

/// tokenize_fixed: a struct alphabet and output of any element width, as
/// field_lz's tokens use.
struct TokenizeFixedLayout {
    static constexpr ZL_StandardTransformID kTransform =
            ZL_StandardTransformID_tokenize_fixed;
    static constexpr ZL_Type kType = ZL_Type_struct;

    static constexpr bool isEltWidth(size_t w)
    {
        return w != 0 && w <= UINT32_MAX;
    }
};

/// The tokenize codec of @p Layout. Both transforms share core's DI_tokenize.
template <typename Layout>
struct TokenizeCodec {
    using Range = TokenizeRange;

    /// Inputs in decoder argument order.
    static constexpr size_t kAlphabet = 0;
    static constexpr size_t kIndices  = 1;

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

    /// Whether core decodes @p run as the layout's transform, with numeric
    /// indices of 1, 2, 4, or 8 bytes and storage that holds every element.
    static bool accepts(const CodecRunInfo& run)
    {
        if (run.transform.trt != trt_standard
            || run.transform.trid != Layout::kTransform
            || run.inputs.size() != 2 || run.outputs.size() != 1) {
            return false;
        }
        const StreamShape& alphabet = run.inputs[kAlphabet].shape;
        const StreamShape& indices  = run.inputs[kIndices].shape;
        const OutputStreamInfo& out = run.outputs[0];
        return alphabet.type == Layout::kType
                && Layout::isEltWidth(alphabet.eltWidth)
                && indices.type == ZL_Type_numeric
                && isTokenizeNumberWidth(indices.eltWidth)
                && (alphabet.numElts != 0 || indices.numElts == 0)
                && holds(run.inputs[kAlphabet]) && holds(run.inputs[kIndices])
                && out.shape.type == Layout::kType
                && out.shape.eltWidth == alphabet.eltWidth
                && out.shape.numElts == indices.numElts
                && fits(indices.numElts,
                        alphabet.eltWidth,
                        out.storageSize.dataBytes);
    }

    /// The range of @p run, which accepts() took, or nothing if the run has
    /// elements and a null address, or a numeric dst_d that is not aligned to
    /// eltWidth.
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
                || (Layout::kType == ZL_Type_numeric
                    && reinterpret_cast<uintptr_t>(r.dst_d) % r.eltWidth
                            != 0))) {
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

using TokenizeNumericCodec = TokenizeCodec<TokenizeNumericLayout>;
using TokenizeFixedCodec   = TokenizeCodec<TokenizeFixedLayout>;

} // namespace openzl::gpu
