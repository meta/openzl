// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/zstd/plan_zstd_output.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>

#include "openzl/codecs/zstd/decode_zstd_binding.h"
#include "openzl/common/errors_internal.h"
#include "openzl/cpp/poly/Span.hpp"

namespace openzl::gpu {

size_t zstdPlanningBytes()
{
    return DI_ZSTD_INPUT_PREFIX_MAX;
}

ZL_Report planZstdOutputs(
        const CodecDecodePlanningContext& codec,
        poly::span<const StreamPlanningInput> inputs,
        poly::span<CodecDecodeOutputPlan> outputs,
        ZL_OperationContext* opCtx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(opCtx);
    ZL_ERR_IF_NE(inputs.size(), 1, corruption);
    ZL_ERR_IF_NE(outputs.size(), 1, corruption);
    const StreamPlanningInput& input = inputs.front();
    ZL_ERR_IF_NE(input.shape.type, ZL_Type_serial, corruption);
    ZL_ERR_IF_NE(input.shape.eltWidth, 1, corruption);

    // Only a stored input has its first bytes on the host.
    size_t const staged = std::min<size_t>(
            DI_ZSTD_INPUT_PREFIX_MAX, input.availableStorage.dataBytes);
    ZL_ERR_IF_LT(
            input.planningPrefix_h.size(),
            staged,
            temporaryLibraryLimitation,
            "GPU zstd decoding needs an input stored in the frame");

    // The core helper computes src + size in C, where a NULL src is undefined
    // even for size 0, so empty planning bytes pass a valid address.
    static constexpr std::byte kEmpty{};
    const std::byte* const planningBytes = input.planningPrefix_h.empty()
            ? &kEmpty
            : input.planningPrefix_h.data();
    ZL_TRY_LET_CONST(
            DI_ZstdInputInfo,
            info,
            DI_zstd_readInputInfo(
                    planningBytes,
                    input.planningPrefix_h.size(),
                    codec.frameFormatVersion,
                    opCtx));
    // Core decodes without a dictionary unless the node names one, which the
    // decode planner rejects, and zstd then fails on this frame.
    ZL_ERR_IF_NE(info.dictID, 0, corruption, "zstd frame needs a dictionary");
    // The regenerated stream is serial, which allows only width 1.
    ZL_ERR_IF_NE(info.dstEltWidth, 1, corruption);
    ZL_ERR_IF_GT(
            info.dstSize, std::numeric_limits<size_t>::max(), integerOverflow);
    size_t const dstSize = static_cast<size_t>(info.dstSize);

    outputs.front() = {
        .shape = {
                .type     = ZL_Type_serial,
                .numElts  = dstSize,
                .eltWidth = 1,
        },
        .storageSize = {
                .dataBytes          = dstSize,
                .stringLengthsBytes = 0,
        },
        .alias = std::nullopt,
    };
    return ZL_returnValue(1);
}

} // namespace openzl::gpu
