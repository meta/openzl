// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

// The float_deconstruct code that every kernel of the codec shares, on every
// runtime: the element layouts, the element range, and the binding. Free of
// CUDA headers.

#include <cstddef>
#include <cstdint>
#include <optional>

#include "contrib/gpu/src/codecs/float_deconstruct/decode_float_deconstruct_binding.hpp"
#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_bf16.hpp"
#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_element_range.hpp"
#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_f32.hpp"
#include "contrib/gpu/src/common/element_types.hpp"

namespace openzl::gpu {

/**
 * The float_deconstruct facts of the element type @p Elt: its header value,
 * the bytes of its sign and fraction, and its element decode. Specialized for
 * each element type that the codec supports.
 */
template <typename Elt>
struct FloatDeconstructLayout;

template <>
struct FloatDeconstructLayout<BFloat16> {
    static constexpr FLTDECON_ElementType_e kElementType =
            FLTDECON_ElementType_bfloat16;
    static constexpr size_t kSignFracBytes = 1;

    ZL_GPU_HOST_DEVICE_INLINE static uint16_t decodeElt(
            uint8_t exponent,
            const uint8_t* signFrac)
    {
        return decodeBf16Elt(exponent, signFrac[0]);
    }
};

template <>
struct FloatDeconstructLayout<Float32> {
    static constexpr FLTDECON_ElementType_e kElementType =
            FLTDECON_ElementType_float32;
    static constexpr size_t kSignFracBytes = kF32SignFracBytes;

    ZL_GPU_HOST_DEVICE_INLINE static uint32_t decodeElt(
            uint8_t exponent,
            const uint8_t* signFrac)
    {
        return decodeF32Elt(exponent, readF32SignFrac(signFrac));
    }
};

/** The parts of float_deconstruct that do not depend on a runtime. */
template <typename Elt>
struct FloatDeconstructCodec {
    using Layout = FloatDeconstructLayout<Elt>;
    using Range  = FloatDeconElementRangeOf<
             typename Elt::Bits,
             FloatDeconstructLayout<Elt>::kSignFracBytes>;

    /**
     * Whether @p run is a float_deconstruct run of @p Elt, with consistent
     * shapes and enough storage. Binding calls it before memory exists.
     */
    static bool accepts(const CodecRunInfo& run)
    {
        return isFloatDeconstructRun(run, kLayoutInfo);
    }

    /**
     * The element range of @p run, or no value if @p run fails @c accepts or
     * has elements and a null address.
     */
    static std::optional<Range> asRange(const BoundCodecRun& run)
    {
        const std::optional<FloatDeconstructStreams> streams =
                floatDeconstructStreamsOf(run, kLayoutInfo);
        if (!streams.has_value()) {
            return std::nullopt;
        }
        return Range{
            .exponent = streams->exponent_d,
            .signFrac = streams->signFrac_d,
            .dst      = static_cast<typename Elt::Bits*>(streams->dst_d),
            .nbElts   = streams->nbElts,
        };
    }

    /// The elements of @p run, which @c accepts checked.
    static size_t numElts(const CodecRunInfo& run)
    {
        return run.inputs[1].shape.numElts;
    }

   private:
    static constexpr FloatDeconstructLayoutInfo kLayoutInfo = {
        .type          = Layout::kElementType,
        .signFracWidth = Layout::kSignFracBytes,
        .eltWidth      = sizeof(typename Elt::Bits),
    };
};

} // namespace openzl::gpu
