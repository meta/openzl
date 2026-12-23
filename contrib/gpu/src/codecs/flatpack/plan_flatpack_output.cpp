// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/flatpack/plan_flatpack_output.hpp"

#include <cstddef>
#include <optional>

#include "contrib/gpu/src/codecs/flatpack/flatpack_format.hpp"
#include "openzl/codecs/flatpack/common_flatpack.h"
#include "openzl/common/errors_internal.h"
#include "openzl/shared/bits.h"
#include "openzl/shared/overflow.h"

namespace openzl::gpu {

ZL_Report planFlatpackOutputs(
        const CodecDecodePlanningContext& codec,
        poly::span<const StreamPlanningInput> inputs_h,
        poly::span<CodecDecodeOutputPlan> outputs_h,
        ZL_OperationContext* opCtx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(opCtx);
    ZL_ERR_IF(!detail::isFlatpackTransform(codec.transform), invalidTransform);
    ZL_ERR_IF_LT(
            codec.frameFormatVersion,
            kFlatpackMinFormatVersion,
            invalidTransform);
    ZL_ERR_IF_NE(inputs_h.size(), 2, corruption);
    ZL_ERR_IF_NE(outputs_h.size(), 1, corruption);
    ZL_ERR_IF(!codec.codecHeader_h.empty(), corruption);
    for (const auto& input : inputs_h) {
        ZL_ERR_IF(
                !detail::hasFlatpackSerialStorage(
                        input.shape, input.availableStorage),
                corruption);
    }

    const size_t alphabetSize = inputs_h[0].shape.numElts;
    const size_t packedBytes  = inputs_h[1].shape.numElts;
    const auto suffix_h       = inputs_h[1].planningSuffix_h;
    const ZS_FlatPackSize alphabet{ alphabetSize };
    ZL_ERR_IF(ZS_FlatPack_isError(alphabet), corruption, "Alphabet too large");
    ZL_ERR_IF_GT(suffix_h.size(), kFlatpackPlanningSuffixBytes, corruption);
    ZL_ERR_IF_GT(suffix_h.size(), packedBytes, corruption);

    // The CPU decoder produces nothing if either stream is empty. A
    // singleton, in contrast to an empty alphabet, uses one bit per index.
    size_t numElts = 0;
    if (alphabetSize != 0 && packedBytes != 0) {
        const size_t bitsPerIndex = ZS_FlatPack_nbBits(alphabet);
        size_t fullBits;
        ZL_ERR_IF(
                ZL_overflowMulST(packedBytes - 1, 8, &fullBits),
                integerOverflow);
        // The last byte contains zero to seven index bits followed by a
        // one-bit marker and zero fill. Adding up to seven bits cannot wrap.
        if (suffix_h.empty()) {
            const size_t minCount =
                    fullBits / bitsPerIndex + (fullBits % bitsPerIndex != 0);
            const size_t maxCount = (fullBits + 7) / bitsPerIndex;
            ZL_ERR_IF_NE(
                    minCount,
                    maxCount,
                    temporaryLibraryLimitation,
                    "Flatpack count requires the packed stream's trailer byte");
            numElts = minCount;
        } else {
            const auto lastByte = std::to_integer<unsigned>(suffix_h.front());
            ZL_ERR_IF_EQ(
                    lastByte, 0, corruption, "Flatpack trailer has no marker");
            const size_t indexBits =
                    fullBits + static_cast<size_t>(ZL_highbit32(lastByte));
            ZL_ERR_IF_NE(
                    indexBits % bitsPerIndex,
                    0,
                    corruption,
                    "Partial flatpack index");
            numElts = indexBits / bitsPerIndex;
        }
    }

    outputs_h.front() = {
        .shape       = { ZL_Type_serial, numElts, 1 },
        .storageSize = { numElts, 0 },
        .alias       = std::nullopt,
    };
    return ZL_returnValue(1);
}

} // namespace openzl::gpu
