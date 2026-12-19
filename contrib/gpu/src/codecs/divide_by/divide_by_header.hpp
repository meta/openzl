// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

#include "contrib/gpu/src/codecs/divide_by/divide_by.hpp"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/shared/varint.h"

namespace openzl::gpu {

/**
 * Parses and validates the varint divisor from a divide_by codec header for
 * @p eltWidth bytes.
 *
 * Matches core's DI_divide_by_int: rejects an empty header, decodes one varint
 * with ZL_varintDecode (ignoring trailing header bytes as core does so GPU
 * never reports corruption on frames that core decodes), and requires
 * 1 <= divisor <= divideByMaxValueForWidth(eltWidth).
 */
inline bool parseDivideByDivisor(
        poly::span<const std::byte> codecHeader_h,
        size_t eltWidth,
        uint64_t& divisor)
{
    const uint64_t maxDivisor = divideByMaxValueForWidth(eltWidth);
    if (maxDivisor == 0 || codecHeader_h.empty()) {
        return false;
    }
    const auto* ptr = reinterpret_cast<const uint8_t*>(codecHeader_h.data());
    const uint8_t* const end             = ptr + codecHeader_h.size();
    const ZL_RESULT_OF(uint64_t) decoded = ZL_varintDecode(&ptr, end);
    if (ZL_RES_isError(decoded)) {
        return false;
    }
    const uint64_t value = ZL_RES_value(decoded);
    if (value == 0 || value > maxDivisor) {
        return false;
    }
    divisor = value;
    return true;
}

} // namespace openzl::gpu
