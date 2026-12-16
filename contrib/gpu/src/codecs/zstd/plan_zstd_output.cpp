// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/zstd/plan_zstd_output.hpp"

#ifndef ZSTD_STATIC_LINKING_ONLY
#    define ZSTD_STATIC_LINKING_ONLY
#endif
#include <zstd.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

#include "openzl/common/errors_internal.h"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/shared/varint.h"

namespace openzl::gpu {

size_t zstdPlanningBytes()
{
    return kZstdInputPrefixMax;
}

ZL_Report readZstdInputInfo(
        poly::span<const std::byte> src_h,
        uint32_t formatVersion,
        ZstdInputInfo& out,
        ZL_OperationContext* opCtx)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(opCtx);
    ZL_ERR_IF(
            !src_h.empty() && src_h.data() == nullptr,
            parameter_invalid,
            "Null zstd input");
    // Pass a valid address when src_h is empty to avoid NULL + 0 pointer
    // arithmetic while letting ZL_varintDecode report the same error code as
    // core's zstd decoder (ZL_ErrorCode_GENERIC).
    static constexpr uint8_t kEmpty = 0;
    const uint8_t* ptr              = src_h.empty()
                         ? &kEmpty
                         : reinterpret_cast<const uint8_t*>(src_h.data());
    const uint8_t* const start      = ptr;
    const uint8_t* const end        = ptr + src_h.size();

    ZL_TRY_LET_CONST(uint64_t, dstEltWidth, ZL_varintDecode(&ptr, end));
    ZL_ERR_IF_EQ(dstEltWidth, 0, corruption);
    ZL_ERR_IF_GT(
            dstEltWidth,
            static_cast<uint64_t>(std::numeric_limits<size_t>::max()),
            corruption);
    const size_t frameOffset = static_cast<size_t>(ptr - start);

    const ZSTD_format_e format =
            formatVersion >= 9 ? ZSTD_f_zstd1_magicless : ZSTD_f_zstd1;
    ZSTD_frameHeader frameHeader{};
    const size_t ret = ZSTD_getFrameHeader_advanced(
            &frameHeader, ptr, src_h.size() - frameOffset, format);
    ZL_ERR_IF(
            ZSTD_isError(ret),
            corruption,
            "Unable to read zstd frame header: %s",
            ZSTD_getErrorName(ret));
    ZL_ERR_IF_NE(ret, 0, srcSize_tooSmall, "Incomplete frame header");
    ZL_ERR_IF_EQ(
            frameHeader.frameContentSize,
            ZSTD_CONTENTSIZE_ERROR,
            corruption,
            "content size is error (reject to be safe)");
    ZL_ERR_IF_EQ(
            frameHeader.frameContentSize,
            ZSTD_CONTENTSIZE_UNKNOWN,
            corruption,
            "content size not present");
    ZL_ERR_IF_NE(
            frameHeader.frameContentSize % dstEltWidth,
            0,
            corruption,
            "content size not multiple of element width");

    out = ZstdInputInfo{
        .dstEltWidth = static_cast<size_t>(dstEltWidth),
        .dstSize     = frameHeader.frameContentSize,
        .frameOffset = frameOffset,
        .dictID      = frameHeader.dictID,
        .magicless   = format == ZSTD_f_zstd1_magicless,
    };
    return ZL_returnSuccess();
}

bool isSkippableZstdFrame(poly::span<const std::byte> frame_h, bool magicless)
{
    // libzstd: ZSTD_MAGIC_SKIPPABLE_START and ZSTD_MAGIC_SKIPPABLE_MASK.
    constexpr uint32_t kSkippableStart = 0x184D2A50;
    constexpr uint32_t kSkippableMask  = 0xFFFFFFF0;
    if (magicless || frame_h.size() < 4) {
        return false;
    }
    const auto* const bytes = reinterpret_cast<const uint8_t*>(frame_h.data());
    const uint32_t magic    = uint32_t{ bytes[0] } | uint32_t{ bytes[1] } << 8
            | uint32_t{ bytes[2] } << 16 | uint32_t{ bytes[3] } << 24;
    return (magic & kSkippableMask) == kSkippableStart;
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
    ZL_ERR_IF_LT(
            input.availableStorage.dataBytes, input.shape.numElts, corruption);

    // Only a stored input has its first bytes on the host.
    const size_t staged =
            std::min<size_t>(kZstdInputPrefixMax, input.shape.numElts);
    ZL_ERR_IF_LT(
            input.planningPrefix_h.size(),
            staged,
            temporaryLibraryLimitation,
            "GPU zstd decoding needs an input stored in the frame");

    ZstdInputInfo info{};
    ZL_ERR_IF_ERR(readZstdInputInfo(
            input.planningPrefix_h, codec.frameFormatVersion, info, opCtx));

    // Check skippable frames before dictID because libzstd exposes the low
    // nibble of skippable magic numbers (0x184D2A51..0x184D2A5F) in dictID.
    ZL_ERR_IF(
            isSkippableZstdFrame(
                    input.planningPrefix_h.subspan(info.frameOffset),
                    info.magicless),
            temporaryLibraryLimitation,
            "GPU zstd decoding does not support skippable frames");
    // Core decodes without a dictionary unless the node names one, which the
    // decode planner rejects, and zstd then fails on this frame.
    ZL_ERR_IF_NE(info.dictID, 0, corruption, "zstd frame needs a dictionary");
    // The regenerated stream is serial, which allows only width 1.
    ZL_ERR_IF_NE(info.dstEltWidth, 1, corruption);
    ZL_ERR_IF_GT(
            info.dstSize, std::numeric_limits<size_t>::max(), integerOverflow);
    const size_t dstSize = static_cast<size_t>(info.dstSize);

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
