// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

// Huffman decoding tables and streams, the GPU counterpart of the decoder
// side of OpenZL's fse/huf.h. The validation follows libzstd 1.5.7
// (`lib/common/entropy_common.c`, `lib/decompress/huf_decompress.c`), so the
// GPU rejects every Huffman table and stream that libzstd rejects.

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "contrib/gpu/src/common/bits.cuh"
#include "contrib/gpu/src/common/mem.cuh"
#include "contrib/gpu/src/common/warp_ops.cuh"
#include "contrib/gpu/src/fse/bitstream.cuh"
#include "contrib/gpu/src/fse/fse_decode.cuh"

namespace openzl::gpu::fse {

constexpr int kMaxHufTableLog = 12; // libzstd accepts 12; the spec says 11
constexpr int kMaxHufWeightTableLog = 6;

/// Largest Huffman table log of the direct lookup table. A larger table
/// decodes through HufCanonical instead.
constexpr int kHufFastTableLog = 11;

/// Mirrors libzstd 1.5.7 / OpenZL FSE_DECOMPRESS_WKSP_SIZE_U32(tableLog,
/// maxSymbol), which FSE_decompress_wksp_body compares against
/// HUF_READ_STATS_WORKSPACE_SIZE_U32 = FSE_DECOMPRESS_WKSP_SIZE_U32(6, 11).
__device__ constexpr size_t fseDecompressWkspU32(int tableLog, int maxSymbol)
{
    const size_t dtableU32 = 1 + (size_t{ 1 } << tableLog);
    const size_t buildBytes =
            sizeof(int16_t) * static_cast<size_t>(maxSymbol + 1)
            + (size_t{ 1 } << tableLog) + 8;
    const size_t buildU32 =
            (buildBytes + sizeof(uint32_t) - 1) / sizeof(uint32_t);
    return dtableU32 + 1 + buildU32 + 256 / 2 + 1;
}

/// Temporary storage to decode FSE-compressed Huffman weights.
struct HufWeightScratch {
    int16_t norm[256];
    uint16_t symbolNext[256];
    FseCell weightTable[1 << kMaxHufWeightTableLog];
};

/// Temporary storage to decode one Huffman tree description.
struct HufBuildScratch {
    HufWeightScratch w;
    uint8_t weights[256];
    uint16_t symbolStart[256];
};

/**
 * Decodes FSE-compressed Huffman weights, like libzstd's
 * FSE_decompress_wksp_body with two interleaved states.
 *
 * @returns the number of weights decoded, or -1 on corruption.
 */
__device__ inline int decodeFseWeights(
        const uint8_t* src,
        size_t srcSize,
        const uint8_t* lo,
        const uint8_t* hi,
        HufWeightScratch& s,
        uint8_t* weights)
{
    int lastSymbol;
    int tableLog;
    const size_t hSize = readNCount(
            src,
            srcSize,
            s.norm,
            255,
            kMaxHufWeightTableLog,
            &lastSymbol,
            &tableLog);
    if (hSize == 0) {
        return -1;
    }
    // Match libzstd 1.5.7 HUF_readStats_wksp: FSE_decompress_wksp_body
    // rejects a weight distribution whose workspace exceeds
    // HUF_READ_STATS_WORKSPACE_SIZE_U32 (tableLog 6: lastSymbol > 11;
    // tableLog 5: lastSymbol > 91).
    if (fseDecompressWkspU32(tableLog, lastSymbol)
        > fseDecompressWkspU32(kMaxHufWeightTableLog, kMaxHufTableLog - 1)) {
        return -1;
    }
    buildFseTable(s.weightTable, s.norm, lastSymbol, tableLog, s.symbolNext);
    BackwardBitReader br;
    if (!br.init(src + hSize, srcSize - hSize, lo, hi)) {
        return -1;
    }
    uint32_t state1 = (uint32_t)br.read(tableLog);
    uint32_t state2 = (uint32_t)br.read(tableLog);
    br.refill();
    if (br.overflowed()) {
        return -1;
    }
    constexpr int kMaxWeights = 255;
    int n                     = 0;
    for (;;) {
        if (n > kMaxWeights - 2) {
            return -1;
        }
        {
            const FseCell c = s.weightTable[state1];
            weights[n++]    = c.symbol;
            state1          = c.nextState + (uint32_t)br.read(c.nbBits);
        }
        br.refill();
        if (br.overflowed()) {
            weights[n++] = s.weightTable[state2].symbol;
            break;
        }
        if (n > kMaxWeights - 2) {
            return -1;
        }
        {
            const FseCell c = s.weightTable[state2];
            weights[n++]    = c.symbol;
            state2          = c.nextState + (uint32_t)br.read(c.nbBits);
        }
        br.refill();
        if (br.overflowed()) {
            weights[n++] = s.weightTable[state1].symbol;
            break;
        }
    }
    return n;
}

/// Result of reading a Huffman tree description.
struct HufTreeInfo {
    uint32_t headerSize; // 0 on corruption
    int nbSymbols;
    int tableLog;
};

/**
 * Reads a Huffman tree description into @p weights (one thread), like
 * libzstd's HUF_readStats. @p s is the FSE scratch for compressed weights.
 */
__device__ inline HufTreeInfo readHufTree(
        const uint8_t* src,
        size_t srcSize,
        const uint8_t* lo,
        const uint8_t* hi,
        HufWeightScratch& s,
        uint8_t* weights)
{
    HufTreeInfo bad{ 0, 0, 0 };
    if (srcSize < 1) {
        return bad;
    }
    const uint32_t headerByte = loadByte(src);
    size_t iSize;
    int oSize;
    if (headerByte >= 128) {
        oSize = (int)headerByte - 127;
        iSize = (size_t)(oSize + 1) / 2;
        if (iSize + 1 > srcSize) {
            return bad;
        }
        for (int n = 0; n < oSize; n += 2) {
            const uint32_t b = loadByte(src + 1 + n / 2);
            weights[n]       = (uint8_t)(b >> 4);
            weights[n + 1]   = (uint8_t)(b & 15);
        }
    } else {
        iSize = headerByte;
        if (iSize + 1 > srcSize) {
            return bad;
        }
        oSize = decodeFseWeights(src + 1, iSize, lo, hi, s, weights);
        if (oSize < 0) {
            return bad;
        }
    }
    uint32_t rankStats[kMaxHufTableLog + 1] = {};
    uint32_t weightTotal                    = 0;
    for (int n = 0; n < oSize; ++n) {
        const uint32_t w = weights[n];
        if (w > (uint32_t)kMaxHufTableLog) {
            return bad;
        }
        rankStats[w]++;
        weightTotal += (1u << w) >> 1;
    }
    if (weightTotal == 0) {
        return bad;
    }
    const int tableLog = highbit32(weightTotal) + 1;
    if (tableLog > kMaxHufTableLog) {
        return bad;
    }
    const uint32_t total = 1u << tableLog;
    const uint32_t rest  = total - weightTotal;
    if ((1u << highbit32(rest)) != rest) {
        return bad;
    }
    const uint32_t lastWeight = (uint32_t)highbit32(rest) + 1;
    weights[oSize]            = (uint8_t)lastWeight;
    rankStats[lastWeight]++;
    if (rankStats[1] < 2 || (rankStats[1] & 1)) {
        return bad;
    }
    return HufTreeInfo{ (uint32_t)(iSize + 1), oSize + 1, tableLog };
}

__device__ inline HufTreeInfo readHufTree(
        const uint8_t* src,
        size_t srcSize,
        const uint8_t* lo,
        const uint8_t* hi,
        HufBuildScratch& s)
{
    return readHufTree(src, srcSize, lo, hi, s.w, s.weights);
}

/// Bytes of the Huffman decoding table storage.
constexpr size_t kHufTableBytes = sizeof(uint16_t) << kHufFastTableLog;

/**
 * Canonical decode data of a Huffman table with log 12 (libzstd accepts it;
 * the spec and the reference encoder stop at 11). It replaces the direct
 * table in the same storage.
 */
struct HufCanonical {
    uint16_t rankStart[kMaxHufTableLog + 2]; // first code position of a weight
    uint16_t rankFirst[kMaxHufTableLog + 2]; // first index in `symbols`
    uint8_t symbols[256];                    // by weight, then by value
};
static_assert(sizeof(HufCanonical) <= kHufTableBytes, "HufCanonical too large");

/**
 * Sets @p symbolStart[n] to the first direct-table cell of each symbol n with
 * a nonzero weight, like libzstd's HUF_readDTableX1: weight w spans 2^(w-1)
 * cells, and codes go to symbols in order of increasing weight, then
 * increasing symbol (spec "Conversion from weights to Huffman prefix codes").
 * Runs on one thread.
 */
__device__ inline void hufSymbolStarts(
        const uint8_t* weights,
        int nbSymbols,
        int tableLog,
        uint16_t* symbolStart)
{
    uint32_t rankStart[kMaxHufTableLog + 2] = {};
    for (int n = 0; n < nbSymbols; ++n) {
        rankStart[weights[n]]++;
    }
    uint32_t next = 0;
    for (int w = 1; w <= tableLog; ++w) {
        const uint32_t count = rankStart[w];
        rankStart[w]         = next;
        next += count << (w - 1);
    }
    // Without a branch, so that the compiler keeps this loop predicated in
    // every kernel. A weight-0 symbol gets an unused start, which
    // fillHufTable skips, and adds 0 to rankStart[0].
    for (int n = 0; n < nbSymbols; ++n) {
        const uint32_t w = weights[n];
        symbolStart[n]   = (uint16_t)rankStart[w];
        rankStart[w] += (1u << w) >> 1;
    }
}

/**
 * Fills the direct-table cells of symbols @p first, @p first + @p stride, and
 * so on, with `symbol | nbBits << 8`, from the starts of hufSymbolStarts.
 */
__device__ __forceinline__ void fillHufTable(
        uint16_t* table,
        const uint8_t* weights,
        const uint16_t* symbolStart,
        int nbSymbols,
        int tableLog,
        int first,
        int stride)
{
    for (int n = first; n < nbSymbols; n += stride) {
        const uint32_t w = weights[n];
        if (w == 0) {
            continue;
        }
        const uint32_t start  = symbolStart[n];
        const uint32_t len    = 1u << (w - 1);
        const uint16_t nbBits = (uint16_t)(tableLog + 1 - (int)w);
        const uint16_t entry  = (uint16_t)(n | (nbBits << 8));
        for (uint32_t i = 0; i < len; ++i) {
            table[start + i] = entry;
        }
    }
}

/**
 * Fills the direct Huffman table (table log up to kHufFastTableLog) from
 * @p weights with the four lanes of a group, like buildHufTableWarp.
 * @p gl is the lane index in the group, and @p gmask the group's lanes.
 */
template <int kWarp>
__device__ inline void buildHufTableGroup(
        uint16_t* table,
        const uint8_t* weights,
        uint16_t* symbolStart,
        int nbSymbols,
        int tableLog,
        int gl,
        typename WarpOps<kWarp>::Mask gmask)
{
    using W = WarpOps<kWarp>;
    if (gl == 0) {
        hufSymbolStarts(weights, nbSymbols, tableLog, symbolStart);
    }
    W::groupSync(gmask);
    fillHufTable(table, weights, symbolStart, nbSymbols, tableLog, gl, 4);
    W::groupSync(gmask);
}

/**
 * Builds the canonical decode data of a table log of 12 (HufCanonical) from
 * @p weights on one thread.
 */
__device__ inline void
buildHufCanonical(HufCanonical& c, const uint8_t* weights, int nbSymbols)
{
    uint32_t count[kMaxHufTableLog + 2] = {};
    for (int n = 0; n < nbSymbols; ++n) {
        count[weights[n]]++;
    }
    uint32_t pos   = 0;
    uint32_t index = 0;
    for (int w = 1; w <= kMaxHufTableLog + 1; ++w) {
        c.rankStart[w] = (uint16_t)pos;
        c.rankFirst[w] = (uint16_t)index;
        if (w <= kMaxHufTableLog) {
            pos += count[w] << (w - 1);
            index += count[w];
        }
    }
    uint32_t fill[kMaxHufTableLog + 2];
    for (int w = 1; w <= kMaxHufTableLog; ++w) {
        fill[w] = c.rankFirst[w];
    }
    for (int n = 0; n < nbSymbols; ++n) {
        const uint32_t w = weights[n];
        if (w != 0) {
            c.symbols[fill[w]++] = (uint8_t)n;
        }
    }
}

/**
 * Fills the Huffman decoding storage from @p s.weights with the threads of
 * one warp. For a table log up to kHufFastTableLog, each entry of the direct
 * table is `symbol | nbBits << 8`, indexed by the next table-log bits of the
 * stream. A larger table log builds HufCanonical instead.
 */
template <int kWarp>
__device__ inline void buildHufTableWarp(
        uint16_t* table,
        HufBuildScratch& s,
        int nbSymbols,
        int tableLog,
        int lane)
{
    using W = WarpOps<kWarp>;
    if (tableLog > kHufFastTableLog) {
        if (lane == 0) {
            buildHufCanonical(
                    *reinterpret_cast<HufCanonical*>(table),
                    s.weights,
                    nbSymbols);
        }
        W::sync();
        return;
    }
    if (lane == 0) {
        hufSymbolStarts(s.weights, nbSymbols, tableLog, s.symbolStart);
    }
    W::sync();
    fillHufTable(
            table, s.weights, s.symbolStart, nbSymbols, tableLog, lane, kWarp);
    W::sync();
}

/// Direct-table symbol lookup.
struct HufFastLookup {
    const uint16_t* table;
    uint32_t tableLog;

    __device__ __forceinline__ uint32_t decode(SeqBitReader& br) const
    {
        const uint32_t e = table[br.peek(tableLog)];
        br.skip(e >> 8);
        return e & 0xFF;
    }
};

/**
 * Decodes the symbol whose code starts the next @p tableLog bits @p v of
 * @p br, from the canonical data @p c, and skips the code.
 */
__device__ __forceinline__ uint32_t decodeCanonical(
        const HufCanonical& c,
        uint32_t v,
        uint32_t tableLog,
        SeqBitReader& br)
{
    uint32_t w = 1;
    while (w < tableLog && v >= c.rankStart[w + 1]) {
        ++w;
    }
    const uint32_t idx = c.rankFirst[w] + ((v - c.rankStart[w]) >> (w - 1));
    br.skip(tableLog + 1 - w);
    return c.symbols[idx & 255];
}

/// Canonical lookup for a table log of 12.
struct HufCanonicalLookup {
    const HufCanonical* c;

    __device__ __forceinline__ uint32_t decode(SeqBitReader& br) const
    {
        return decodeCanonical(
                *c, br.peek(kMaxHufTableLog), kMaxHufTableLog, br);
    }
};

/**
 * Decodes one Huffman stream at [src, src + size) into @p n bytes at @p out.
 * Writes aligned stores of @p kStoreBytes (4 or 16) bytes where it can.
 *
 * @returns false unless the stream is exactly consumed.
 */
template <int kStoreBytes = 4, typename Lookup>
__device__ inline bool decodeHufStreamWith(
        const Lookup& lookup,
        const uint8_t* src,
        size_t size,
        const uint8_t* lo,
        const uint8_t* hi,
        uint8_t* out,
        size_t n)
{
    SeqBitReader br;
    if (!br.init(src, size, lo, hi)) {
        return false;
    }
    static_assert(kStoreBytes == 4 || kStoreBytes == 16);
    size_t i = 0;
    for (; i < n
         && (reinterpret_cast<uintptr_t>(out + i) & (kStoreBytes - 1)) != 0;
         ++i) {
        out[i] = (uint8_t)lookup.decode(br);
        br.refill();
    }
    // A refill leaves at least 57 bits unless the stream start is near, and
    // four symbols take at most 48 bits.
    for (; i + kStoreBytes <= n; i += kStoreBytes) {
        uint32_t words[kStoreBytes / 4];
#pragma unroll
        for (int q = 0; q < kStoreBytes / 4; ++q) {
            const uint32_t s0 = lookup.decode(br);
            const uint32_t s1 = lookup.decode(br);
            const uint32_t s2 = lookup.decode(br);
            const uint32_t s3 = lookup.decode(br);
            br.refill();
            words[q] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
        if constexpr (kStoreBytes == 16) {
            *reinterpret_cast<uint4*>(out + i) =
                    make_uint4(words[0], words[1], words[2], words[3]);
        } else {
            *reinterpret_cast<uint32_t*>(out + i) = words[0];
        }
    }
    for (; i < n; ++i) {
        out[i] = (uint8_t)lookup.decode(br);
        br.refill();
    }
    return br.exactlyConsumed();
}

__device__ inline bool decodeHufStream(
        const uint8_t* src,
        size_t size,
        const uint8_t* lo,
        const uint8_t* hi,
        const uint16_t* table,
        int tableLog,
        uint8_t* out,
        size_t n)
{
    if (tableLog > kHufFastTableLog) {
        return decodeHufStreamWith(
                HufCanonicalLookup{
                        reinterpret_cast<const HufCanonical*>(table) },
                src,
                size,
                lo,
                hi,
                out,
                n);
    }
    return decodeHufStreamWith(
            HufFastLookup{ table, (uint32_t)tableLog },
            src,
            size,
            lo,
            hi,
            out,
            n);
}

/**
 * Stream @p i of a four-stream Huffman block, as findHuf4XStream locates it.
 * Offsets count from the start of the block and of its output.
 */
template <typename Size>
struct Huf4XStream {
    uint32_t srcOffset;
    uint32_t srcSize;
    Size dstOffset;
    Size dstSize;
};

/**
 * Locates stream @p i (0 to 3) of a four-stream Huffman block of @p srcSize
 * bytes at @p src that decodes to @p dstSize symbols, in libzstd's
 * HUF_decompress4X layout: a 6-byte jump table with the sizes of the first
 * three streams, then four streams that decode to segments of
 * (dstSize + 3) / 4 symbols, the last one shorter.
 *
 * Lanes that decode different streams call it with their own @p i, so it
 * selects the sizes instead of indexing an array by @p i, which would put
 * the array in local memory.
 *
 * @returns false if the jump table does not fit the block.
 */
template <typename Size>
__device__ __forceinline__ bool findHuf4XStream(
        const uint8_t* src,
        uint32_t srcSize,
        Size dstSize,
        uint32_t i,
        Huf4XStream<Size>& stream)
{
    if (srcSize < 10) {
        return false;
    }
    const uint32_t l1   = loadLE16(src);
    const uint32_t l2   = loadLE16(src + 2);
    const uint32_t l3   = loadLE16(src + 4);
    const uint32_t used = l1 + l2 + l3 + 6;
    const Size segment  = (dstSize + 3) / 4;
    if (used > srcSize || 3 * segment > dstSize) {
        return false;
    }
    stream.srcOffset =
            6 + (i > 0 ? l1 : 0) + (i > 1 ? l2 : 0) + (i > 2 ? l3 : 0);
    stream.srcSize   = i == 0 ? l1 : i == 1 ? l2 : i == 2 ? l3 : srcSize - used;
    stream.dstOffset = i * segment;
    stream.dstSize   = i < 3 ? segment : dstSize - 3 * segment;
    return true;
}

} // namespace openzl::gpu::fse
