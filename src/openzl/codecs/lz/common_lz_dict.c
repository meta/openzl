// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "openzl/codecs/lz/common_lz_dict.h"

#include <string.h>

#include "openzl/shared/mem.h"
#include "openzl/zl_errors.h"

size_t ZL_LzDictContent_packedSize(size_t historySize)
{
    return ZL_LZ_DICT_CONTENT_HEADER_SIZE + historySize;
}

size_t ZL_LzDictContent_pack(
        void* dst,
        size_t dstCapacity,
        const void* history,
        size_t historySize)
{
    size_t const packedSize = ZL_LzDictContent_packedSize(historySize);
    if (dstCapacity < packedSize) {
        return 0;
    }
    uint8_t* const p = (uint8_t*)dst;
    ZL_writeLE32(p, ZL_LZ_DICT_CONTENT_VERSION);
    if (historySize > 0) {
        ZL_memcpy(p + ZL_LZ_DICT_CONTENT_HEADER_SIZE, history, historySize);
    }
    return packedSize;
}

bool ZL_LzDictContent_parse(const void* src, size_t srcSize, ZL_LzDict* out)
{
    if (srcSize < ZL_LZ_DICT_CONTENT_HEADER_SIZE) {
        return false;
    }
    const uint8_t* const p = (const uint8_t*)src;
    if (ZL_readLE32(p) != ZL_LZ_DICT_CONTENT_VERSION) {
        return false;
    }
    out->history     = p + ZL_LZ_DICT_CONTENT_HEADER_SIZE;
    out->historySize = srcSize - ZL_LZ_DICT_CONTENT_HEADER_SIZE;
    return true;
}

ZL_RESULT_OF(ZL_VoidPtr)
ZL_Lz_materializeDict(ZL_Materializer* matCtx, const void* src, size_t srcSize)
{
    ZL_RESULT_DECLARE_SCOPE(ZL_VoidPtr, matCtx);
    ZL_LzDict parsed;
    ZL_ERR_IF_NOT(
            ZL_LzDictContent_parse(src, srcSize, &parsed),
            dict_materialization,
            "Failed to parse LZ dict content");

    // The source buffer does not outlive materialization, so copy the history.
    ZL_LzDict* const dict = (ZL_LzDict*)ZL_Materializer_allocate(
            matCtx, sizeof(ZL_LzDict) + parsed.historySize);
    ZL_ERR_IF_NULL(dict, allocation);
    uint8_t* const history = (uint8_t*)(dict + 1);
    if (parsed.historySize > 0) {
        ZL_memcpy(history, parsed.history, parsed.historySize);
    }
    dict->history     = history;
    dict->historySize = parsed.historySize;
    return ZL_RESULT_WRAP_VALUE(ZL_VoidPtr, (ZL_VoidPtr)dict);
}

const ZL_MaterializerDesc ZL_Lz_dictMaterializer = {
    .materializeFn   = ZL_Lz_materializeDict,
    .dematerializeFn = ZL_NOOP_DEMATERIALIZE,
};
