// Copyright (c) Meta Platforms, Inc. and affiliates.
#ifndef ZSTRONG_TRANSFORMS_ZSTD_DECODE_ZSTD_BINDING_H
#define ZSTRONG_TRANSFORMS_ZSTD_DECODE_ZSTD_BINDING_H

#include <stddef.h>

#include "openzl/codecs/common/graph_pipe.h"
#include "openzl/codecs/entropy/graph_entropy.h"
#include "openzl/shared/portability.h"
#include "openzl/zl_dtransform.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_opaque_types.h"

ZL_BEGIN_C_DECLS

ZL_Report DI_zstd(ZL_Decoder* dictx, const ZL_Input* ins[]);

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
