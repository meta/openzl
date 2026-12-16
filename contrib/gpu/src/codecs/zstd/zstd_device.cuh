// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "contrib/gpu/src/fse/fse_decode.cuh"

// Device-side zstd decoding primitives: format limits, sequence codes, and
// the predefined FSE tables. The bit readers and the FSE and Huffman tables
// are in contrib/gpu/src/fse. The validation follows libzstd 1.5.7
// (`lib/decompress/zstd_decompress_block.c`), so the GPU rejects every frame
// that libzstd rejects, except that the GPU skips content checksums. On a few
// malformed frames that libzstd accepts, the GPU is stricter; it never writes
// outside the frame's destination or reads outside its source.

namespace openzl::gpu::zstd {

// Format limits.
constexpr uint32_t kBlockSizeMax      = 128 * 1024;
constexpr int kMaxLLTableLog          = 9;
constexpr int kMaxMLTableLog          = 9;
constexpr int kMaxOFTableLog          = 8;
constexpr int kMaxLLSymbol            = 35;
constexpr int kMaxMLSymbol            = 52;
constexpr int kMaxOFSymbol            = 31;
constexpr int kMinLiteralsFor4Streams = 6;
constexpr uint32_t kMagicNumber       = 0xFD2FB528u;
constexpr uint32_t kSkippableMask     = 0xFFFFFFF0u;
constexpr uint32_t kSkippableMagic    = 0x184D2A50u;
constexpr int kWindowLogMax           = 31;
constexpr int kWindowLogAbsoluteMin   = 10;

/// Baseline and extra-bit count of each symbol of a sequence code.
enum class SeqKind { literalLength, matchLength, offset, raw };

// Literal and match length codes (spec "Literals length codes" and "Match
// length codes"): the baseline in bits 0-23, the extra bit count in bits
// 24-31.
__constant__ const uint32_t kLLCode[36] = {
    0x00000000, 0x00000001, 0x00000002, 0x00000003, 0x00000004, 0x00000005,
    0x00000006, 0x00000007, 0x00000008, 0x00000009, 0x0000000A, 0x0000000B,
    0x0000000C, 0x0000000D, 0x0000000E, 0x0000000F, 0x01000010, 0x01000012,
    0x01000014, 0x01000016, 0x02000018, 0x0200001C, 0x03000020, 0x03000028,
    0x04000030, 0x06000040, 0x07000080, 0x08000100, 0x09000200, 0x0A000400,
    0x0B000800, 0x0C001000, 0x0D002000, 0x0E004000, 0x0F008000, 0x10010000,
};
__constant__ const uint32_t kMLCode[53] = {
    0x00000003, 0x00000004, 0x00000005, 0x00000006, 0x00000007, 0x00000008,
    0x00000009, 0x0000000A, 0x0000000B, 0x0000000C, 0x0000000D, 0x0000000E,
    0x0000000F, 0x00000010, 0x00000011, 0x00000012, 0x00000013, 0x00000014,
    0x00000015, 0x00000016, 0x00000017, 0x00000018, 0x00000019, 0x0000001A,
    0x0000001B, 0x0000001C, 0x0000001D, 0x0000001E, 0x0000001F, 0x00000020,
    0x00000021, 0x00000022, 0x01000023, 0x01000025, 0x01000027, 0x01000029,
    0x0200002B, 0x0200002F, 0x03000033, 0x0300003B, 0x04000043, 0x04000053,
    0x05000063, 0x07000083, 0x08000103, 0x09000203, 0x0A000403, 0x0B000803,
    0x0C001003, 0x0D002003, 0x0E004003, 0x0F008003, 0x10010003,
};
// Default distributions (spec "Default Distributions").
__constant__ const int16_t kLLDefault[36] = { 4, 3, 2, 2, 2, 2,  2,  2,  2,
                                              2, 2, 2, 2, 1, 1,  1,  2,  2,
                                              2, 2, 2, 2, 2, 2,  2,  3,  2,
                                              1, 1, 1, 1, 1, -1, -1, -1, -1 };
__constant__ const int16_t kMLDefault[53] = {
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1,  1,  1,  1,  1,  1,  1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  1,  1,  1,  1,  1,  1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1
};
__constant__ const int16_t kOFDefault[29] = { 1, 1, 1, 1, 1,  1,  2,  2,  2, 1,
                                              1, 1, 1, 1, 1,  1,  1,  1,  1, 1,
                                              1, 1, 1, 1, -1, -1, -1, -1, -1 };

/// Last symbol and table log of a predefined distribution.
struct DefaultDistribution {
    int lastSymbol;
    int tableLog;
};

/// Copies the predefined distribution of @p kind into @p norm (spec "Default
/// Distributions").
__device__ inline DefaultDistribution loadDefaultDistribution(
        SeqKind kind,
        int16_t* norm)
{
    const int16_t* src;
    DefaultDistribution d;
    switch (kind) {
        case SeqKind::literalLength:
            src = kLLDefault;
            d   = { 35, 6 };
            break;
        case SeqKind::matchLength:
            src = kMLDefault;
            d   = { 52, 6 };
            break;
        default:
            src = kOFDefault;
            d   = { 28, 5 };
            break;
    }
    for (int s = 0; s <= d.lastSymbol; ++s) {
        norm[s] = src[s];
    }
    return d;
}

/// Builds the predefined table of @p kind.
__device__ inline void buildDefaultTable(
        fse::FseCell* table,
        SeqKind kind,
        int16_t* norm,
        uint16_t* symbolNext)
{
    const DefaultDistribution d = loadDefaultDistribution(kind, norm);
    fse::buildFseTable(table, norm, d.lastSymbol, d.tableLog, symbolNext);
}

/**
 * Builds an FSE decoding table with 16-bit cells, like buildFseTable. A cell
 * holds the symbol in bits 0-5 and, in bits 6-15, the value x from which
 * libzstd's ZSTD_buildFSETable derives the next state: nbBits = tableLog -
 * highbit(x), and nextState = (x << nbBits) - tableSize. The table log must
 * be 9 or less, so that x fits in 10 bits.
 */
__device__ inline void buildFseTableX(
        uint16_t* table,
        const int16_t* norm,
        int lastSymbol,
        int tableLog,
        uint16_t* symbolNext)
{
    fse::spreadFseSymbols(
            norm, lastSymbol, tableLog, symbolNext, [table](uint32_t u, int s) {
                table[u] = (uint16_t)s;
            });
    const uint32_t tableSize = 1u << tableLog;
    for (uint32_t u = 0; u < tableSize; ++u) {
        const uint32_t symbol = table[u];
        const uint32_t x      = symbolNext[symbol]++;
        table[u]              = (uint16_t)((x << 6) | symbol);
    }
}

/// The predefined table of @p kind with 16-bit cells (see buildFseTableX).
/// @returns the table log.
__device__ inline int buildDefaultTableX(
        uint16_t* table,
        SeqKind kind,
        int16_t* norm,
        uint16_t* symbolNext)
{
    const DefaultDistribution d = loadDefaultDistribution(kind, norm);
    buildFseTableX(table, norm, d.lastSymbol, d.tableLog, symbolNext);
    return d.tableLog;
}

} // namespace openzl::gpu::zstd
