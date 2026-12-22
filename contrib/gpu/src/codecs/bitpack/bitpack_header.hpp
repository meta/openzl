// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

#include "openzl/codecs/bitpack/decode_bitpack_binding.h"
#include "openzl/common/errors_internal.h"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/shared/overflow.h"
#include "openzl/zl_data.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_opaque_types.h"

namespace openzl::gpu {

/**
 * Parses a bitpack codec header for a packed input of @p packedSize bytes and
 * verifies core's exact-fill and output byte-size invariants.
 *
 * Matches core's @c DI_bitpack_typed: returns @c header_unknown for header
 * sizes outside `[1, 2]` or a @c ZL_Type_serial output whose header declares
 * `eltWidth != 1`, @c integerOverflow if `packedSize * 8` or
 * `numElts * eltWidth` overflows `size_t`, and @c corruption for invalid bit
 * counts, excess omitted elements, or packed bytes not filled by `numElts`.
 */
inline ZL_Report parseBitpackHeader(
        poly::span<const std::byte> header_h,
        size_t packedSize,
        ZL_Type outputType,
        ZL_BitpackHeader& parsed,
        size_t& outputBytes,
        ZL_OperationContext* opCtx = nullptr)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(opCtx);
    ZL_ERR_IF_LT(header_h.size(), 1, header_unknown, "Empty bitpack header");
    ZL_ERR_IF_GT(
            header_h.size(), 2, header_unknown, "Bitpack header too large");
    // ZL_BitpackHeader_parse multiplies packedSize by 8 before dividing.
    ZL_ERR_IF_GT(packedSize, SIZE_MAX / 8, integerOverflow);

    ZL_BitpackHeader header{};
    ZL_ERR_IF_ERR(ZL_BitpackHeader_parse(
            &header, header_h.data(), header_h.size(), packedSize));
    if (outputType == ZL_Type_serial) {
        ZL_ERR_IF_NE(
                header.eltWidth,
                1,
                header_unknown,
                "Serialized bitpack output must have width 1");
    }

    // Core verifies after decode that the decoded elements consume packedSize.
    // Because packedSize <= SIZE_MAX / 8 and numElts <= packedSize * 8 /
    // nbBits, numElts * nbBits + 7 cannot overflow size_t.
    const size_t consumed = (header.numElts * header.nbBits + 7u) / 8u;
    ZL_ERR_IF_NE(
            consumed,
            packedSize,
            corruption,
            "Packed bytes do not match bitpack header");

    size_t bytes = 0;
    ZL_ERR_IF(
            ZL_overflowMulST(header.numElts, header.eltWidth, &bytes),
            integerOverflow);
    parsed      = header;
    outputBytes = bytes;
    return ZL_returnSuccess();
}

} // namespace openzl::gpu
