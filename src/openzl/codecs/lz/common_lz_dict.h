// Copyright (c) Meta Platforms, Inc. and affiliates.

#ifndef ZSTRONG_CODECS_LZ_COMMON_LZ_DICT_H
#define ZSTRONG_CODECS_LZ_COMMON_LZ_DICT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "openzl/shared/portability.h"
#include "openzl/zl_materializer.h"

ZL_BEGIN_C_DECLS

/**
 * Serialized dict content format for LZ dictionaries. It is stored as the
 * "dict content" inside the generic ZL_Dict wire format, and is only
 * interpreted by the LZ materializer.
 *
 * Binary layout (little-endian):
 *   [4 bytes] version (uint32 LE)
 *   [N bytes] history: bytes logically preceding the input of every LZ call
 */

#define ZL_LZ_DICT_CONTENT_VERSION 1
#define ZL_LZ_DICT_CONTENT_HEADER_SIZE 4

/// The materialized LZ dictionary.
typedef struct {
    const uint8_t* history;
    size_t historySize;
} ZL_LzDict;

size_t ZL_LzDictContent_packedSize(size_t historySize);

/**
 * Packs an LZ dict content envelope.
 * @returns packed size on success, 0 on failure (insufficient capacity).
 */
size_t ZL_LzDictContent_pack(
        void* dst,
        size_t dstCapacity,
        const void* history,
        size_t historySize);

/**
 * Parses an LZ dict content envelope. @p out references @p src.
 * @returns true on success, false if @p src is not valid LZ dict content.
 */
bool ZL_LzDictContent_parse(const void* src, size_t srcSize, ZL_LzDict* out);

/// Materializes a ZL_LzDict. Used for both compression and decompression.
ZL_RESULT_OF(ZL_VoidPtr)
ZL_Lz_materializeDict(ZL_Materializer* matCtx, const void* src, size_t srcSize);

/// Materializer desc wrapping ZL_Lz_materializeDict.
extern const ZL_MaterializerDesc ZL_Lz_dictMaterializer;

ZL_END_C_DECLS

#endif // ZSTRONG_CODECS_LZ_COMMON_LZ_DICT_H
