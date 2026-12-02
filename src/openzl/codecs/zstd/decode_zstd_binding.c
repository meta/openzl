// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "openzl/codecs/zstd/decode_zstd_binding.h"
#include "openzl/common/debug.h"
#include "openzl/decompress/dictx.h"
#include "openzl/shared/varint.h"

#ifndef ZSTD_STATIC_LINKING_ONLY
#    define ZSTD_STATIC_LINKING_ONLY // ZSTD_getFrameHeader_advanced
#endif
#include <zstd.h> // ZSTD_createDCtx, ZSTD_freeDCtx

void* DIZSTD_createDCtx(void)
{
    return ZSTD_createDCtx();
}
void DIZSTD_freeDCtx(void* state)
{
    ZSTD_freeDCtx(state);
}
size_t DIZSTD_sizeofDCtx(const void* state)
{
    return state == NULL ? 0 : ZSTD_sizeof_DCtx((const ZSTD_DCtx*)state);
}

ZL_RESULT_OF(DI_ZstdInputInfo)
DI_zstd_readInputInfo(
        const void* src,
        size_t srcSize,
        uint32_t formatVersion,
        ZL_OperationContext* opCtx)
{
    ZL_RESULT_DECLARE_SCOPE(DI_ZstdInputInfo, opCtx);
    uint8_t const* ptr       = (uint8_t const*)src;
    uint8_t const* const end = ptr + srcSize;

    ZL_TRY_LET(uint64_t, dstEltWidth, ZL_varintDecode(&ptr, end));
    ZL_ERR_IF_EQ(dstEltWidth, 0, corruption);
    size_t const frameOffset = (size_t)(ptr - (uint8_t const*)src);

    // See encode_zstd_binding.c for the magicless format.
    ZSTD_format_e const format =
            formatVersion >= 9 ? ZSTD_f_zstd1_magicless : ZSTD_f_zstd1;
    ZSTD_frameHeader frameHeader;
    size_t const ret = ZSTD_getFrameHeader_advanced(
            &frameHeader, ptr, srcSize - frameOffset, format);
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

    DI_ZstdInputInfo const info = {
        .dstEltWidth = (size_t)dstEltWidth,
        .dstSize     = frameHeader.frameContentSize,
        .frameOffset = frameOffset,
        .dictID      = frameHeader.dictID,
        .magicless   = format == ZSTD_f_zstd1_magicless,
    };
    return ZL_RESULT_WRAP_VALUE(DI_ZstdInputInfo, info);
}

ZL_Report DI_zstd(ZL_Decoder* dictx, ZL_Input const* ins[])
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(dictx);
    ZL_ASSERT_NN(dictx);
    ZL_ASSERT_NN(ins);
    ZL_Input const* const in = ins[0];
    ZL_ASSERT_NN(in);
    ZL_ASSERT_EQ(ZL_Input_type(in), ZL_Type_serial);
    ZL_ASSERT_EQ(ZL_Input_eltWidth(in), 1);

    ZL_TRY_LET_CONST(
            DI_ZstdInputInfo,
            info,
            DI_zstd_readInputInfo(
                    ZL_Input_ptr(in),
                    ZL_Input_numElts(in),
                    DI_getFrameFormatVersion(dictx),
                    ZL_GET_OPERATION_CONTEXT(dictx)));
    uint8_t const* const src =
            (uint8_t const*)ZL_Input_ptr(in) + info.frameOffset;
    size_t const srcSize     = ZL_Input_numElts(in) - info.frameOffset;
    size_t const dstEltWidth = info.dstEltWidth;
    uint64_t const dstSize   = info.dstSize;
    size_t const dstNbElts   = dstSize / dstEltWidth;

    ZL_Output* const out =
            ZL_Decoder_create1OutStream(dictx, dstNbElts, dstEltWidth);
    ZL_ERR_IF_NULL(out, allocation);

    ZSTD_DCtx* const dctx = ZL_Decoder_getState(dictx);
    ZL_ERR_IF_NULL(
            dctx,
            allocation,
            "Zstandard decompression state allocation failed");
    ZL_ERR_IF(
            ZSTD_isError(
                    ZSTD_DCtx_reset(dctx, ZSTD_reset_session_and_parameters)),
            logicError);
    if (DI_getFrameFormatVersion(dictx) >= 9) {
        // See encoder_zstd.c for details
        if (ZSTD_isError(ZSTD_DCtx_setParameter(
                    dctx, ZSTD_d_format, ZSTD_f_zstd1_magicless))) {
            ZL_ERR(logicError, "Zstd unable to set parameter!");
        }
    }
    const ZSTD_DDict* ddict =
            (const ZSTD_DDict*)ZL_Decoder_getMaterializedDict(dictx);
    size_t const dSize = ZSTD_decompress_usingDDict(
            dctx, ZL_Output_ptr(out), dstSize, src, srcSize, ddict);
    ZL_ERR_IF(
            ZSTD_isError(dSize),
            corruption,
            "Zstd decompression failed: %s",
            ZSTD_getErrorName(dSize));
    ZL_ERR_IF_NE(dSize, dstSize, corruption, "bad destination size");

    ZL_ERR_IF_ERR(ZL_Output_commit(out, dstNbElts));

    return ZL_returnValue(1);
}
