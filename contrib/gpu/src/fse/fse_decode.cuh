// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

// FSE decoding tables, the GPU counterpart of the decoder side of OpenZL's
// fse/fse.h. The validation follows libzstd 1.5.7
// (`lib/common/entropy_common.c`), so the GPU rejects every distribution
// that libzstd rejects.

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "contrib/gpu/src/common/bits.cuh"
#include "contrib/gpu/src/fse/bitstream.cuh"

namespace openzl::gpu::fse {

/// The largest table log that readNCount accepts, libzstd's
/// FSE_TABLELOG_ABSOLUTE_MAX.
constexpr int kFseTableLogAbsoluteMax = 15;

/// One FSE decoding-table cell: next-state base, state bits, and symbol.
struct FseCell {
    uint16_t nextState;
    uint8_t nbBits;
    uint8_t symbol;
};

/**
 * Decodes an FSE normalized distribution at [src, src + srcSize), like
 * libzstd's FSE_readNCount.
 *
 * @param norm receives counts for symbols 0..maxSymbolValue; the rest are 0.
 * @returns the bytes consumed, or 0 on corruption.
 */
__device__ inline size_t readNCount(
        const uint8_t* src,
        size_t srcSize,
        int16_t* norm,
        int maxSymbolValue,
        int maxTableLog,
        int* lastSymbolOut,
        int* tableLogOut)
{
    for (int s = 0; s <= maxSymbolValue; ++s) {
        norm[s] = 0;
    }
    ForwardBitReader br{ src, srcSize, 0 };
    const int tableLog = (int)br.read(4) + 5;
    if (tableLog > kFseTableLogAbsoluteMax || tableLog > maxTableLog) {
        return 0;
    }
    int remaining    = (1 << tableLog) + 1;
    int threshold    = 1 << tableLog;
    int nbBits       = tableLog + 1;
    int charnum      = 0;
    const int maxSV1 = maxSymbolValue + 1;
    bool previous0   = false;
    for (;;) {
        if (previous0) {
            for (;;) {
                const uint32_t r = br.read(2);
                charnum += (int)r;
                if (r != 3) {
                    break;
                }
                if (charnum >= maxSV1 + 3) {
                    break; // runaway repeat flags; rejected below
                }
            }
            if (charnum >= maxSV1) {
                break;
            }
        }
        const int max    = (2 * threshold - 1) - remaining;
        const uint32_t v = br.peek(nbBits);
        int count;
        if ((int)(v & (threshold - 1)) < max) {
            count = (int)(v & (threshold - 1));
            br.bitPos += nbBits - 1;
        } else {
            count = (int)(v & (2 * threshold - 1));
            if (count >= threshold) {
                count -= max;
            }
            br.bitPos += nbBits;
        }
        --count;
        if (count >= 0) {
            remaining -= count;
        } else {
            remaining += count;
        }
        norm[charnum++] = (int16_t)count;
        previous0       = (count == 0);
        if (remaining < threshold) {
            if (remaining <= 1) {
                break;
            }
            nbBits    = highbit32((uint32_t)remaining) + 1;
            threshold = 1 << (nbBits - 1);
        }
        if (charnum >= maxSV1) {
            break;
        }
    }
    if (remaining != 1 || charnum > maxSV1) {
        return 0;
    }
    const size_t bytes = (br.bitPos + 7) >> 3;
    if (bytes > srcSize) {
        return 0;
    }
    *lastSymbolOut = charnum - 1;
    *tableLogOut   = tableLog;
    return bytes;
}

/**
 * Spreads the symbols of the normalized distribution @p norm over the
 * 2^tableLog cells of a decoding table, like libzstd's FSE_buildDTable: each
 * symbol with count -1 takes one cell from the top, and the other symbols
 * step through the remaining cells. Calls @p put(cell, symbol) once for each
 * cell, and sets @p symbolNext[s] to the first next-state value of symbol s.
 * Runs on one thread. @p symbolNext needs lastSymbol + 1 entries.
 */
template <typename Put>
__device__ __forceinline__ void spreadFseSymbols(
        const int16_t* norm,
        int lastSymbol,
        int tableLog,
        uint16_t* symbolNext,
        Put&& put)
{
    // Each loop reads a count once: @p put stores through a pointer that may
    // alias @p norm, so the compiler would reload the count for every cell.
    const uint32_t tableSize = 1u << tableLog;
    uint32_t highThreshold   = tableSize - 1;
    for (int s = 0; s <= lastSymbol; ++s) {
        const int count = norm[s];
        if (count == -1) {
            put(highThreshold--, s);
            symbolNext[s] = 1;
        } else {
            symbolNext[s] = (uint16_t)count;
        }
    }
    const uint32_t step = (tableSize >> 1) + (tableSize >> 3) + 3;
    const uint32_t mask = tableSize - 1;
    uint32_t position   = 0;
    for (int s = 0; s <= lastSymbol; ++s) {
        const int count = norm[s];
        for (int i = 0; i < count; ++i) {
            put(position, s);
            do {
                position = (position + step) & mask;
            } while (position > highThreshold);
        }
    }
}

/**
 * Builds an FSE decoding table from a normalized distribution, like libzstd's
 * ZSTD_buildFSETable. Runs on one thread. @p symbolNext needs
 * lastSymbol + 1 entries.
 */
__device__ inline void buildFseTable(
        FseCell* table,
        const int16_t* norm,
        int lastSymbol,
        int tableLog,
        uint16_t* symbolNext)
{
    spreadFseSymbols(
            norm, lastSymbol, tableLog, symbolNext, [table](uint32_t u, int s) {
                table[u].symbol = (uint8_t)s;
            });
    const uint32_t tableSize = 1u << tableLog;
    // A valid distribution fills every cell; readNCount guarantees the sum.
    for (uint32_t u = 0; u < tableSize; ++u) {
        const uint32_t symbol    = table[u].symbol;
        const uint32_t nextState = symbolNext[symbol]++;
        const int nbBits         = tableLog - highbit32(nextState);
        table[u].nbBits          = (uint8_t)nbBits;
        table[u].nextState = (uint16_t)((nextState << nbBits) - tableSize);
    }
}

/// A one-cell table that always decodes @p symbol (RLE mode).
__device__ inline void buildRleTable(FseCell* table, int symbol)
{
    table[0] = FseCell{ 0, 0, (uint8_t)symbol };
}

} // namespace openzl::gpu::fse
