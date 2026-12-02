// Copyright (c) Meta Platforms, Inc. and affiliates.
#ifndef ZSTRONG_TRANSFORMS_ZSTD_DECODE_ZSTD_BINDING_H
#define ZSTRONG_TRANSFORMS_ZSTD_DECODE_ZSTD_BINDING_H

#include "openzl/codecs/common/graph_pipe.h"
#include "openzl/codecs/entropy/graph_entropy.h"
#include "openzl/shared/portability.h"
#include "openzl/zl_dtransform.h"

ZL_BEGIN_C_DECLS

ZL_Report DI_zstd(ZL_Decoder* dictx, const ZL_Input* ins[]);

/// Bytes at the start of a zstd input that hold the element width and the
/// zstd frame header: a varint of up to 10 bytes, then a frame header of up to
/// 18 bytes (ZSTD_FRAMEHEADERSIZE_MAX).
#define DI_ZSTD_INPUT_PREFIX_MAX 28

/// What the zstd decoder reads from the start of its input.
typedef struct {
    /// Width of each decompressed element.
    size_t dstEltWidth;
    /// Decompressed size in bytes.
    uint64_t dstSize;
    /// Bytes before the zstd frame.
    size_t frameOffset;
    /// Dictionary ID that the frame header names, or 0.
    unsigned dictID;
    /// Whether the frame omits the zstd magic number (ZSTD_f_zstd1_magicless).
    bool magicless;
} DI_ZstdInputInfo;

ZL_RESULT_DECLARE_TYPE(DI_ZstdInputInfo);

/**
 * Reads the element width and the zstd frame header at the start of a zstd
 * input, and checks them as the zstd decoder does.
 *
 * Reads at most DI_ZSTD_INPUT_PREFIX_MAX bytes, so a caller that holds only
 * the start of the input can pass that.
 *
 * @param srcSize Bytes readable at @p src.
 * @param formatVersion Format version of the frame, which decides whether the
 * zstd frame has a magic number.
 * @param opCtx Operation context for error details, or NULL.
 */
ZL_RESULT_OF(DI_ZstdInputInfo)
DI_zstd_readInputInfo(
        const void* src,
        size_t srcSize,
        uint32_t formatVersion,
        ZL_OperationContext* opCtx);

/* state management */
void* DIZSTD_createDCtx(void);
void DIZSTD_freeDCtx(void* state);
size_t DIZSTD_sizeofDCtx(const void* state);

#define DI_ZSTD(id)                                  \
    {                                                \
        .transform_f            = DI_zstd,           \
        .name                   = "zstd",            \
        .trStateMgr.stateAlloc  = DIZSTD_createDCtx, \
        .trStateMgr.stateFree   = DIZSTD_freeDCtx,   \
        .trStateMgr.stateSizeof = DIZSTD_sizeofDCtx, \
    }

#define DI_ZSTD_FIXED(id)                                     \
    {                                                         \
        .transform_f            = DI_zstd,                    \
        .name                   = "zstd_for_fixedSizeFields", \
        .trStateMgr.stateAlloc  = DIZSTD_createDCtx,          \
        .trStateMgr.stateFree   = DIZSTD_freeDCtx,            \
        .trStateMgr.stateSizeof = DIZSTD_sizeofDCtx,          \
    }

ZL_END_C_DECLS

#endif // ZSTRONG_TRANSFORMS_ZSTD_DECODE_ZSTD_BINDING_H
