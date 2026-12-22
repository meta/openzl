// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/zstd/zstd_decode_kernels.cuh"

#include <algorithm>
#include <cstddef>
#include <new>

#include <cuda/atomic>

#include "contrib/gpu/src/codecs/zstd/zstd_device.cuh"
#include "contrib/gpu/src/codecs/zstd/zstd_huf_sync.cuh"
#include "contrib/gpu/src/common/cuda_launch.cuh"
#include "contrib/gpu/src/common/failure_word.cuh"
#include "contrib/gpu/src/common/warp_ops.cuh"
#include "contrib/gpu/src/fse/bitstream.cuh"
#include "contrib/gpu/src/fse/fse_decode.cuh"
#include "contrib/gpu/src/fse/huf_decode.cuh"

namespace openzl::gpu::zstd {
namespace {

using fse::buildFseTable;
using fse::buildHufCanonical;
using fse::buildHufTableWarp;
using fse::buildRleTable;
using fse::decodeHufStream;
using fse::findHuf4XStream;
using fse::FseCell;
using fse::Huf4XStream;
using fse::HufBuildScratch;
using fse::HufCanonical;
using fse::HufTreeInfo;
using fse::HufWeightScratch;
using fse::kHufFastTableLog;
using fse::kHufTableBytes;
using fse::readHufTree;
using fse::readNCount;
using fse::SeqBitReader;

constexpr int kWarpSize      = 32;
constexpr int kWarpsPerBlock = 1;

/// One decoded sequence, with its offset resolved.
struct alignas(16) SeqEntry {
    uint32_t litLen;
    uint32_t matchLen;
    uint32_t offset;
    uint32_t pad;
};

/// Sequences that lane 0 decodes before the warp executes them.
constexpr int kSeqChunk = 128;

/// Shared memory of one warp. The tables persist across the blocks of a
/// frame, because treeless literals and repeat-mode sequences reuse them.
struct WarpScratch {
    // Table-build scratch and the decoded sequences are never live together.
    union {
        SeqEntry seq[kSeqChunk];
        HufBuildScratch huf;
        struct {
            int16_t norm[kMaxMLSymbol + 1];
            uint16_t symbolNext[kMaxMLSymbol + 1];
        } fse;
    } tmp;
    uint16_t hufTable[kHufTableBytes / sizeof(uint16_t)];
    FseCell llTable[1 << kMaxLLTableLog];
    FseCell ofTable[1 << kMaxOFTableLog];
    FseCell mlTable[1 << kMaxMLTableLog];
};

/// Decoding state of one frame. Every lane holds an identical copy.
struct FrameState {
    const uint8_t* src; // frame start
    const uint8_t* srcEnd;
    uint8_t* dst;
    uint8_t* dstEnd;
    uint32_t blockSizeMax;
    int hufTableLog;   // 0 until a Huffman tree is decoded
    bool hasSeqTables; // set by the first block with sequences
    int llLog;
    int ofLog;
    int mlLog;
    uint32_t rep[3];
};

/// Literals section of a compressed block.
struct Literals {
    uint32_t type; // 0 raw, 1 RLE, 2 compressed, 3 treeless
    uint32_t size;
    uint32_t headerSize;
    uint32_t sectionSize;
    uint32_t compressedSize;
    bool singleStream;
};

enum : uint32_t {
    kLitRaw        = 0,
    kLitRle        = 1,
    kLitCompressed = 2,
    kLitTreeless   = 3
};
enum : uint32_t {
    kModePredefined = 0,
    kModeRle        = 1,
    kModeCompressed = 2,
    kModeRepeat     = 3
};

/// Smallest copy that uses aligned words instead of bytes.
constexpr uint32_t kWordCopyMin = 128;

/// Bytes from @p p to the next 4-byte aligned address.
__device__ __forceinline__ uint32_t alignHead4(const void* p)
{
    return (uint32_t)((4 - (reinterpret_cast<uintptr_t>(p) & 3)) & 3);
}

/// Aligned reads for a word copy: word k of the source is
/// `__funnelshift_r(sw[k], sw[k + 1], shift)`, with no second read when
/// @c shift is 0.
struct WordSource {
    const uint32_t* sw;
    uint32_t shift;
};

__device__ __forceinline__ WordSource wordSource(const uint8_t* s)
{
    const uintptr_t sa = reinterpret_cast<uintptr_t>(s);
    return { reinterpret_cast<const uint32_t*>(sa & ~uintptr_t{ 3 }),
             (uint32_t)(sa & 3) * 8 };
}

/// @returns how many of the first @p wanted words of @p ws read only memory
/// below @p hi.
__device__ __forceinline__ uint32_t
readableWords(const WordSource& ws, uint32_t wanted, const uint8_t* hi)
{
    // A shifted word also reads the next aligned word.
    const int64_t readable =
            (int64_t)((hi - reinterpret_cast<const uint8_t*>(ws.sw)) / 4)
            - (ws.shift != 0);
    return (uint32_t)(readable < 0 ? 0
                                   : (readable < (int64_t)wanted ? readable
                                                                 : wanted));
}

template <int kWarp>
/// Copies @p n bytes byte by byte with all lanes, when @p dst <= @p src or
/// the ranges are disjoint.
__device__ void
warpCopyBytes(uint8_t* dst, const uint8_t* src, uint32_t n, int lane)
{
    using W = WarpOps<kWarp>;
    for (uint32_t base = 0; base < n; base += kWarp) {
        const uint32_t i = base + lane;
        uint8_t b        = 0;
        if (i < n) {
            b = src[i];
        }
        W::sync();
        if (i < n) {
            dst[i] = b;
        }
    }
    W::sync();
}

/**
 * Copies @p n bytes with all lanes when @p dst <= @p src or the ranges are
 * disjoint. [@p lo, @p hi) holds the source and bounds the memory that the
 * copy reads around it: the word path reads whole aligned words, up to 3
 * bytes outside the source, but never outside [@p lo, @p hi).
 */
template <int kWarp>
__device__ void warpCopyForward(
        uint8_t* dst,
        const uint8_t* src,
        uint32_t n,
        int lane,
        const uint8_t* lo,
        const uint8_t* hi)
{
    using W = WarpOps<kWarp>;
    // A short copy can end at the buffer boundary. Check its length before
    // adding the alignment offset to the source pointer.
    if (n < kWordCopyMin) {
        warpCopyBytes<kWarp>(dst, src, n, lane);
        return;
    }
    uint32_t head = alignHead4(dst);
    WordSource ws = wordSource(src + head);
    // The first aligned word starts below lo. Four more head bytes keep the
    // destination aligned and move it above lo, because src >= lo.
    if (reinterpret_cast<const uint8_t*>(ws.sw) < lo) {
        head += 4;
        ws = wordSource(src + head);
    }
    const uint32_t words = readableWords(ws, (n - head) / 4, hi);
    // With a short gap between src and dst, one lane can overwrite
    // another lane's head byte. Read the entire head before writing it.
    if (head != 0) {
        warpCopyBytes<kWarp>(dst, src, head, lane);
    }
    uint32_t* const dw         = reinterpret_cast<uint32_t*>(dst + head);
    constexpr uint32_t kUnroll = 4;
    for (uint32_t base = 0; base < words; base += kWarp * kUnroll) {
        uint32_t v[kUnroll];
#pragma unroll
        for (uint32_t u = 0; u < kUnroll; ++u) {
            const uint32_t k = base + u * kWarp + lane;
            v[u]             = 0;
            if (k < words) {
                const uint32_t w0 = ws.sw[k];
                const uint32_t w1 = ws.shift != 0 ? ws.sw[k + 1] : 0;
                v[u]              = __funnelshift_r(w0, w1, ws.shift);
            }
        }
        W::sync();
#pragma unroll
        for (uint32_t u = 0; u < kUnroll; ++u) {
            const uint32_t k = base + u * kWarp + lane;
            if (k < words) {
                dw[k] = v[u];
            }
        }
    }
    const uint32_t done = head + words * 4;
    W::sync();
    warpCopyBytes<kWarp>(dst + done, src + done, n - done, lane);
}

template <int kWarp>
__device__ void warpFill(uint8_t* dst, uint8_t value, uint32_t n, int lane)
{
    using W             = WarpOps<kWarp>;
    const uint32_t head = min(n, alignHead4(dst));
    if ((uint32_t)lane < head) {
        dst[lane] = value;
    }
    const uint32_t words = (n - head) / 4;
    uint32_t* const dw   = reinterpret_cast<uint32_t*>(dst + head);
    const uint32_t v     = value * 0x01010101u;
    for (uint32_t k = lane; k < words; k += kWarp) {
        dw[k] = v;
    }
    const uint32_t done = head + words * 4;
    if ((uint32_t)lane < n - done) {
        dst[done + lane] = value;
    }
    W::sync();
}

/**
 * Copies a match of @p len bytes to @p out from @p out - @p offset, where
 * @p offset is below 32: the match repeats the last @p offset bytes. Lanes
 * share the pattern through shuffles and store aligned words.
 */
template <int kWarp>
__device__ void
warpCopyShortOffsetMatch(uint8_t* out, uint32_t offset, uint32_t len, int lane)
{
    using W = WarpOps<kWarp>;
    const uint32_t pat =
            (uint32_t)lane < offset ? out[(int)lane - (int)offset] : 0;
    const uint32_t head = min(len, alignHead4(out));
    {
        const uint32_t b = W::shfl(pat, (uint32_t)lane % offset);
        if ((uint32_t)lane < head) {
            out[lane] = (uint8_t)b;
        }
    }
    const uint32_t words = (len - head) / 4;
    uint32_t* const dw   = reinterpret_cast<uint32_t*>(out + head);
    // r: pattern index of byte head + 4 * k, for this lane's k.
    uint32_t r          = (head + 4 * (uint32_t)lane) % offset;
    const uint32_t step = (4 * kWarp) % offset;
    for (uint32_t base = 0; base < words; base += kWarp) {
        uint32_t word = 0;
        uint32_t idx  = r;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t byte = W::shfl(pat, idx);
            word |= (byte & 0xFF) << (8 * b);
            idx = idx + 1 == offset ? 0 : idx + 1;
        }
        if (base + lane < words) {
            dw[base + lane] = word;
        }
        r += step;
        if (r >= offset) {
            r -= offset;
        }
    }
    const uint32_t done = head + words * 4;
    {
        const uint32_t j = done + (uint32_t)lane;
        const uint32_t b = W::shfl(pat, j % offset);
        if (j < len) {
            out[j] = (uint8_t)b;
        }
    }
    W::sync();
}

/**
 * Copies a match of @p len bytes to @p out from @p out - @p offset with all
 * lanes. A chunk reads only bytes that earlier chunks or earlier sequences
 * wrote. [@p lo, @p hi) bounds the readable memory around the source.
 */
template <int kWarp>
__device__ void warpCopyMatch(
        uint8_t* out,
        uint32_t offset,
        uint32_t len,
        int lane,
        const uint8_t* lo,
        const uint8_t* hi)
{
    using W = WarpOps<kWarp>;
    if (offset < kWarp) {
        warpCopyShortOffsetMatch<kWarp>(out, offset, len, lane);
        return;
    }
    const uint8_t* const src = out - offset;
    if (offset < kWordCopyMin || len < kWordCopyMin) {
        for (uint32_t base = 0; base < len; base += kWarp) {
            const uint32_t i = base + lane;
            if (i < len) {
                out[i] = src[i];
            }
            W::sync();
        }
        return;
    }
    // Chunks of 128 bytes (one word per lane): the source of a chunk ends at
    // least 128 bytes back, in completed output.
    const uint32_t head = alignHead4(out);
    if ((uint32_t)lane < head) {
        out[lane] = src[lane];
    }
    const WordSource ws  = wordSource(src + head);
    uint32_t* const dw   = reinterpret_cast<uint32_t*>(out + head);
    const uint32_t words = readableWords(ws, (len - head) / 4, hi);
    const bool inRange   = reinterpret_cast<const uint8_t*>(ws.sw) >= lo;
    W::sync();
    for (uint32_t base = 0; base < words; base += kWarp) {
        const uint32_t k = base + lane;
        if (k < words) {
            if (inRange) {
                const uint32_t w0 = ws.sw[k];
                const uint32_t w1 = ws.shift != 0 ? ws.sw[k + 1] : 0;
                dw[k]             = __funnelshift_r(w0, w1, ws.shift);
            } else {
                const uint8_t* const b = src + head + 4 * k;
                dw[k]                  = (uint32_t)b[0] | ((uint32_t)b[1] << 8)
                        | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
            }
        }
        W::sync();
    }
    const uint32_t done = head + words * 4;
    for (uint32_t base = done; base < len; base += kWarp) {
        const uint32_t i = base + lane;
        if (i < len) {
            out[i] = src[i];
        }
        W::sync();
    }
}

/**
 * Reads the sequence count at @p sp of a block that ends at @p send, as
 * libzstd's ZSTD_decodeSeqHeaders does, and moves @p sp past it. @returns
 * false if the count does not end before @p send.
 */
__device__ __forceinline__ bool
readSeqCount(const uint8_t*& sp, const uint8_t* send, uint32_t& nbSeq)
{
    if (sp >= send) {
        return false; // MIN_SEQUENCES_SIZE
    }
    nbSeq = loadByte(sp++);
    if (nbSeq > 0x7F) {
        if (nbSeq == 0xFF) {
            if (sp + 2 > send) {
                return false;
            }
            nbSeq = loadLE16(sp) + 0x7F00;
            sp += 2;
        } else {
            if (sp >= send) {
                return false;
            }
            nbSeq = ((nbSeq - 0x80) << 8) + loadByte(sp++);
        }
    }
    return true;
}

__device__ bool
parseLiterals(const uint8_t* ip, uint32_t blockSize, Literals& lit)
{
    if (blockSize < 2) {
        return false;
    }
    const uint32_t b0         = loadByte(ip);
    const uint32_t sizeFormat = (b0 >> 2) & 3;
    lit.type                  = b0 & 3;
    if (lit.type == kLitRaw || lit.type == kLitRle) {
        lit.singleStream = true;
        switch (sizeFormat) {
            case 1:
                lit.headerSize = 2;
                lit.size       = loadLE16(ip) >> 4;
                break;
            case 3:
                if (blockSize < 3) {
                    return false;
                }
                lit.headerSize = 3;
                lit.size       = loadLE24(ip) >> 4;
                break;
            default:
                lit.headerSize = 1;
                lit.size       = b0 >> 3;
                break;
        }
        const uint32_t payload = lit.type == kLitRaw ? lit.size : 1;
        if (lit.headerSize + payload > blockSize) {
            return false;
        }
        lit.sectionSize    = lit.headerSize + payload;
        lit.compressedSize = payload;
        return true;
    }
    if (blockSize < 5) {
        return false;
    }
    const uint32_t lhc = loadLE32(ip);
    switch (sizeFormat) {
        case 2:
            lit.singleStream   = false;
            lit.headerSize     = 4;
            lit.size           = (lhc >> 4) & 0x3FFF;
            lit.compressedSize = lhc >> 18;
            break;
        case 3:
            lit.singleStream   = false;
            lit.headerSize     = 5;
            lit.size           = (lhc >> 4) & 0x3FFFF;
            lit.compressedSize = (lhc >> 22) + (loadByte(ip + 4) << 10);
            break;
        default:
            lit.singleStream   = sizeFormat == 0;
            lit.headerSize     = 3;
            lit.size           = (lhc >> 4) & 0x3FF;
            lit.compressedSize = (lhc >> 14) & 0x3FF;
            break;
    }
    if (!lit.singleStream && lit.size < kMinLiteralsFor4Streams) {
        return false;
    }
    if (lit.compressedSize + lit.headerSize > blockSize) {
        return false;
    }
    lit.sectionSize = lit.headerSize + lit.compressedSize;
    return true;
}

/**
 * Decodes the Huffman streams of a literals section into @p litDst. Lanes 0-3
 * each decode one stream.
 *
 * @returns true on every lane if all streams decode exactly.
 */
template <int kWarp>
__device__ bool decodeHufLiterals(
        const uint8_t* src,
        const uint8_t* srcEnd,
        int tableLog,
        const uint8_t* streams,
        uint32_t streamsSize,
        uint32_t litSize,
        bool singleStream,
        const uint16_t* table,
        uint8_t* litDst,
        int lane)
{
    using W = WarpOps<kWarp>;
    bool ok = true;
    if (singleStream) {
        if (lane == 0) {
            ok = decodeHufStream(
                    streams,
                    streamsSize,
                    src,
                    srcEnd,
                    table,
                    tableLog,
                    litDst,
                    litSize);
        }
        return W::all(ok);
    }
    Huf4XStream<uint32_t> s;
    if (!findHuf4XStream(streams, streamsSize, litSize, (uint32_t)lane, s)) {
        return false;
    }
    if (lane < 4) {
        ok = decodeHufStream(
                streams + s.srcOffset,
                s.srcSize,
                src,
                srcEnd,
                table,
                tableLog,
                litDst + s.dstOffset,
                s.dstSize);
    }
    return W::all(ok);
}

template <int kWarp>
/// Builds the decoding table of one sequence symbol type for @p mode.
/// @returns the bytes of table description consumed, or -1 on corruption.
__device__ int buildSeqTableWarp(
        uint32_t mode,
        SeqKind kind,
        int maxSymbol,
        int maxLog,
        const uint8_t* ip,
        const uint8_t* iend,
        FseCell* table,
        int& tableLog,
        bool hasRepeat,
        WarpScratch& ws,
        int lane)
{
    using W = WarpOps<kWarp>;
    switch (mode) {
        case kModePredefined:
            if (lane == 0) {
                buildDefaultTable(
                        table, kind, ws.tmp.fse.norm, ws.tmp.fse.symbolNext);
            }
            tableLog = kind == SeqKind::offset ? 5 : 6;
            W::sync();
            return 0;
        case kModeRle: {
            if (ip >= iend) {
                return -1;
            }
            const int symbol = (int)loadByte(ip);
            if (symbol > maxSymbol) {
                return -1;
            }
            if (lane == 0) {
                buildRleTable(table, symbol);
            }
            tableLog = 0;
            W::sync();
            return 1;
        }
        case kModeRepeat:
            return hasRepeat ? 0 : -1;
        default: {
            int lastSymbol = 0;
            int log        = 0;
            uint32_t n     = 0;
            if (lane == 0) {
                n = (uint32_t)readNCount(
                        ip,
                        (size_t)(iend - ip),
                        ws.tmp.fse.norm,
                        maxSymbol,
                        maxLog,
                        &lastSymbol,
                        &log);
                if (n != 0) {
                    buildFseTable(
                            table,
                            ws.tmp.fse.norm,
                            lastSymbol,
                            log,
                            ws.tmp.fse.symbolNext);
                }
            }
            n   = W::shfl(n, 0);
            log = W::shfl(log, 0);
            W::sync();
            if (n == 0) {
                return -1;
            }
            tableLog = log;
            return (int)n;
        }
    }
}

/// FSE decoding state for the three sequence symbol types.
struct SeqStates {
    uint32_t ll;
    uint32_t of;
    uint32_t ml;
};

/// Sequence decoder state of one block. Every lane holds an identical copy,
/// so the decode loop has no divergent branches.
struct SeqDecoder {
    SeqBitReader br;
    SeqStates st;
    uint32_t rep0;
    uint32_t rep1;
    uint32_t rep2;
};

/// Limits that every decoded sequence of a block must respect.
struct SeqLimits {
    uint32_t litSize;
    uint32_t matchCap;  // the block's output limit minus its literals
    size_t blockOffset; // frame bytes before the block
};

/**
 * Decodes one sequence and resolves its offset. With @p updateStates false
 * (the last sequence of a block), the FSE states stay as they are.
 */
__device__ __forceinline__ uint4
decodeSequence(SeqDecoder& d, const WarpScratch& ws, bool updateStates)
{
    const FseCell llc     = ws.llTable[d.st.ll];
    const FseCell mlc     = ws.mlTable[d.st.ml];
    const FseCell ofc     = ws.ofTable[d.st.of];
    const uint32_t llCode = kLLCode[llc.symbol];
    const uint32_t mlCode = kMLCode[mlc.symbol];
    const uint32_t ofBits = ofc.symbol;
    const uint32_t mlBits = mlCode >> 24;
    const uint32_t llBits = llCode >> 24;

    // Offset, then match length, then literal length (spec order). A refill
    // leaves at least 57 bits; the extra bits plus the state bits (at most
    // 9 + 9 + 8) fit unless the extra bits exceed 31.
    const uint32_t offsetValue = (1u << ofBits) + d.br.read(ofBits);
    const uint32_t ml          = (mlCode & 0xFFFFFF) + d.br.read(mlBits);
    if (ofBits + mlBits + llBits > 31) {
        d.br.refill();
    }
    const uint32_t ll = (llCode & 0xFFFFFF) + d.br.read(llBits);

    uint32_t offset;
    if (offsetValue > 3) {
        offset = offsetValue - 3;
        d.rep2 = d.rep1;
        d.rep1 = d.rep0;
        d.rep0 = offset;
    } else {
        const uint32_t idx = offsetValue - 1 + (ll == 0 ? 1 : 0);
        if (idx == 0) {
            offset = d.rep0;
        } else {
            offset = idx == 1 ? d.rep1 : (idx == 2 ? d.rep2 : d.rep0 - 1);
            if (idx != 1) {
                d.rep2 = d.rep1;
            }
            d.rep1 = d.rep0;
            d.rep0 = offset;
        }
    }

    if (updateStates) {
        // The LL, ML, and OF state bits are adjacent; read them at once.
        const uint32_t nm = mlc.nbBits;
        const uint32_t no = ofc.nbBits;
        const uint32_t v  = d.br.read(llc.nbBits + nm + no);
        d.st.ll           = llc.nextState + (v >> (nm + no));
        d.st.ml           = mlc.nextState + ((v >> no) & ((1u << nm) - 1));
        d.st.of           = ofc.nextState + (v & ((1u << no) - 1));
    }
    d.br.refill();
    return make_uint4(ll, ml, offset, 0);
}

/**
 * Decodes @p count sequences into @p out. Every lane decodes; lane 0 stores.
 * @p last means the block ends after these sequences, so the FSE states are
 * not updated after the final one. The execution checks the sequences.
 */
__device__ __forceinline__ void decodeSeqChunk(
        SeqDecoder& d,
        const WarpScratch& ws,
        SeqEntry* out,
        int count,
        bool last,
        int lane)
{
    uint4* const o = reinterpret_cast<uint4*>(out);
    for (int i = 0; i + 1 < count; ++i) {
        const uint4 e = decodeSequence(d, ws, true);
        if (lane == 0) {
            o[i] = e;
        }
    }
    const uint4 e = decodeSequence(d, ws, !last);
    if (lane == 0) {
        o[count - 1] = e;
    }
}

/// Copies up to 16 bytes with one thread: all loads, then all stores.
__device__ __forceinline__ void
laneCopy16(uint8_t* dst, const uint8_t* src, uint32_t n)
{
    uint8_t t[16];
#pragma unroll
    for (uint32_t k = 0; k < 16; ++k) {
        if (k < n) {
            t[k] = src[k];
        }
    }
#pragma unroll
    for (uint32_t k = 0; k < 16; ++k) {
        if (k < n) {
            dst[k] = t[k];
        }
    }
}

/// Copies @p n bytes with one thread when the ranges do not overlap, in
/// 16-byte steps so the loads of a step are in flight together.
__device__ __forceinline__ void
laneCopy(uint8_t* dst, const uint8_t* src, uint32_t n)
{
    for (uint32_t i = 0; i < n; i += 16) {
        laneCopy16(dst + i, src + i, min(16u, n - i));
    }
}

__device__ __forceinline__ void laneFill(uint8_t* dst, uint8_t v, uint32_t n)
{
    for (uint32_t i = 0; i < n; ++i) {
        dst[i] = v;
    }
}

/**
 * Copies a match with one thread. With an offset of 16 or more, each 16-byte
 * step reads only bytes that are already final. A shorter offset repeats a
 * pattern of at most 15 bytes, read once into registers. A match shorter than
 * its offset reads only its own source bytes, because the bytes after them
 * can belong to a run that another lane has not written yet.
 */
__device__ __forceinline__ void
laneCopyMatch(uint8_t* out, uint32_t offset, uint32_t n)
{
    const uint8_t* const src = out - offset;
    if (offset >= 16) {
        for (uint32_t i = 0; i < n; i += 16) {
            laneCopy16(out + i, src + i, min(16u, n - i));
        }
        return;
    }
    uint64_t lo = 0;
    uint64_t hi = 0;
#pragma unroll
    for (uint32_t k = 0; k < 16; ++k) {
        if (k < offset && k < n) {
            const uint64_t b = src[k];
            if (k < 8) {
                lo |= b << (8 * k);
            } else {
                hi |= b << (8 * (k - 8));
            }
        }
    }
    uint32_t r = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint64_t w = r < 8 ? lo : hi;
        out[i]           = (uint8_t)(w >> (8 * (r & 7)));
        r                = r + 1 == offset ? 0 : r + 1;
    }
}

/// Literal or match runs longer than this use the whole warp. Shorter runs
/// copy on their own lane, so the copies of a sub-batch overlap.
constexpr uint32_t kLaneCopyMax = 256;
/// Sub-batches whose runs are all this short may go through the window.
constexpr uint32_t kWindowRunMax = 32;

/// Position of one sub-batch inside its block.
struct SubBatchCursor {
    uint32_t out; // block output bytes before the sub-batch
    uint32_t lit; // literals consumed before the sub-batch
};

/// Literals of a block, for the copies.
struct LiteralSource {
    const uint8_t* ptr;
    bool rle;
    uint8_t rleByte;
    bool inDst; // Huffman literals decoded into the block's output region
    // The memory that a word copy can read around the literals. Huffman
    // literals take only their own bytes: the destination bytes around them
    // are output that the decoder has not written yet.
    const uint8_t* lo;
    const uint8_t* hi;
};

/// A repeat offset that refers to the block's starting history: bit 29 set,
/// the history index in bits 27-28, and the number of "minus one" steps in
/// bits 0-26 (spec "Repeat offsets", the `Repeated_Offset1 - 1` case). Other
/// offsets stay below bit 29, which frames under kPipelineMaxFrame allow.
constexpr uint32_t kRepTag = 1u << 29;

__host__ __device__ constexpr uint32_t repTag(uint32_t j)
{
    return kRepTag | (j << 27);
}

/// Resolves a tagged repeat offset against the block's starting history.
__device__ __forceinline__ uint32_t
resolveRep(uint32_t v, uint32_t rep0, uint32_t rep1, uint32_t rep2)
{
    if ((v & kRepTag) == 0) {
        return v;
    }
    const uint32_t j     = (v >> 27) & 3;
    const uint32_t delta = v & ((1u << 27) - 1);
    const uint32_t base  = j == 0 ? rep0 : (j == 1 ? rep1 : rep2);
    return base > delta ? base - delta : 0; // 0 is rejected as corruption
}

/// One lane's sequence of a sub-batch, with its prefix sums.
struct SubBatch {
    uint32_t ll;
    uint32_t ml;
    uint32_t off;
    uint32_t pos;      // block output position of the literals
    uint32_t lp;       // position in the block's literals
    uint32_t mpos;     // block output position of the match
    uint32_t total;    // block output bytes of the sub-batch
    uint32_t totalLit; // literal bytes of the sub-batch
};

/**
 * Computes the prefix sums of a sub-batch whose lanes hold `ll`, `ml`, and
 * `off` (zero on lanes at or above @p count), and checks it before any copy:
 * literals in range, block output within its limit, and every match source
 * inside the frame. @returns false on corruption.
 */
template <int kWarp>
__device__ bool prepareSubBatch(
        SubBatch& sb,
        int count,
        const SubBatchCursor& cur,
        const SeqLimits& lim,
        int lane)
{
    using W                = WarpOps<kWarp>;
    const uint32_t outIncl = W::inclusiveSum(sb.ll + sb.ml, lane);
    const uint32_t litIncl = W::inclusiveSum(sb.ll, lane);
    sb.total               = W::shfl(outIncl, kWarp - 1);
    sb.totalLit            = W::shfl(litIncl, kWarp - 1);
    sb.pos                 = cur.out + outIncl - (sb.ll + sb.ml);
    sb.lp                  = cur.lit + litIncl - sb.ll;
    sb.mpos                = sb.pos + sb.ll;
    const uint32_t litEnd  = cur.lit + sb.totalLit;
    const uint32_t outEnd  = cur.out + sb.total;
    const bool laneBad     = lane < count
            && (sb.off == 0 || (size_t)sb.off > lim.blockOffset + sb.mpos);
    return !(
            litEnd > lim.litSize || outEnd - litEnd > lim.matchCap
            || W::any(laneBad));
}

/**
 * Copies a prepared sub-batch straight to the destination, one sequence per
 * lane.
 *
 * Literal copies run in parallel. They go to disjoint output ranges, but a
 * write can reach the literals of an earlier sequence when the literals sit
 * at the end of the block's output region; then the copies run in order.
 * Matches run in rounds: a match runs when its source is final, either below
 * the first unfinished match or inside its own literals.
 */
template <int kWarp>
__device__ void copySubBatch(
        const SubBatch& sb,
        int count,
        uint8_t* blockOut,
        const SubBatchCursor& cur,
        const LiteralSource& lits,
        bool literalsPlaced,
        const uint8_t* outLo,
        const uint8_t* outHi,
        int lane)
{
    using W             = WarpOps<kWarp>;
    const uint32_t ll   = sb.ll;
    const uint32_t ml   = sb.ml;
    const uint32_t off  = sb.off;
    const uint32_t pos  = sb.pos;
    const uint32_t lp   = sb.lp;
    const uint32_t mpos = sb.mpos;
    const bool inOrder =
            lits.inDst && blockOut + cur.out + sb.total > lits.ptr + cur.lit;
    if (literalsPlaced) {
        // The placement kernel moved the literals.
    } else if (!inOrder) {
        if (ll <= kLaneCopyMax) {
            if (lits.rle) {
                laneFill(blockOut + pos, lits.rleByte, ll);
            } else {
                laneCopy(blockOut + pos, lits.ptr + lp, ll);
            }
        }
        typename W::Mask longMask = W::ballot(ll > kLaneCopyMax);
        while (longMask) {
            const int j      = W::ffs(longMask) - 1;
            const uint32_t p = W::shfl(pos, j);
            const uint32_t q = W::shfl(lp, j);
            const uint32_t n = W::shfl(ll, j);
            if (lits.rle) {
                warpFill<kWarp>(blockOut + p, lits.rleByte, n, lane);
            } else {
                warpCopyForward<kWarp>(
                        blockOut + p, lits.ptr + q, n, lane, lits.lo, lits.hi);
            }
            longMask &= longMask - 1;
        }
    } else {
        for (int j = 0; j < count; ++j) {
            const uint32_t p = W::shfl(pos, j);
            const uint32_t q = W::shfl(lp, j);
            const uint32_t n = W::shfl(ll, j);
            warpCopyForward<kWarp>(
                    blockOut + p, lits.ptr + q, n, lane, lits.lo, lits.hi);
        }
    }
    W::sync();

    bool pending = ml > 0;
    for (;;) {
        const typename W::Mask pend = W::ballot(pending);
        if (pend == 0) {
            break;
        }
        const int first         = W::ffs(pend) - 1;
        const uint32_t frontier = W::shfl(mpos, first);
        const int64_t srcEnd =
                (int64_t)mpos - (int64_t)off + (int64_t)min(ml, off);
        const bool ready =
                pending && (srcEnd <= (int64_t)frontier || off <= ll);
        if (ready && ml <= kLaneCopyMax) {
            laneCopyMatch(blockOut + mpos, off, ml);
        }
        typename W::Mask longMask = W::ballot(ready && ml > kLaneCopyMax);
        while (longMask) {
            const int j      = W::ffs(longMask) - 1;
            const uint32_t p = W::shfl(mpos, j);
            const uint32_t o = W::shfl(off, j);
            const uint32_t n = W::shfl(ml, j);
            warpCopyMatch<kWarp>(blockOut + p, o, n, lane, outLo, outHi);
            longMask &= longMask - 1;
        }
        W::sync();
        pending = pending && !ready;
    }
}

/**
 * Executes up to 32 decoded sequences, one per lane, straight in the
 * destination. @p rep, when set, resolves tagged repeat offsets.
 * @returns false on corruption.
 */
template <int kWarp>
__device__ bool executeSubBatch(
        const SeqEntry* seqs,
        int count,
        uint8_t* blockOut,
        SubBatchCursor& cur,
        const LiteralSource& lits,
        const SeqLimits& lim,
        const uint8_t* outLo,
        const uint8_t* outHi,
        int lane,
        const uint32_t* rep)
{
    SubBatch sb{};
    if (lane < count) {
        const uint4 e = reinterpret_cast<const uint4*>(seqs)[lane];
        sb.ll         = e.x;
        sb.ml         = e.y;
        sb.off        = e.z;
        if (rep != nullptr) {
            sb.off = resolveRep(sb.off, rep[0], rep[1], rep[2]);
        }
    }
    if (!prepareSubBatch<kWarp>(sb, count, cur, lim, lane)) {
        return false;
    }
    copySubBatch<kWarp>(
            sb, count, blockOut, cur, lits, false, outLo, outHi, lane);
    cur.out += sb.total;
    cur.lit += sb.totalLit;
    return true;
}

/// Recent output of the frame that an execution warp keeps in shared memory.
constexpr uint32_t kWindowBytes = 4096;
constexpr uint32_t kWindowMask  = kWindowBytes - 1;
/// Largest sub-batch output that goes through the window.
constexpr uint32_t kWindowBatchMax = kWindowBytes / 2;
/// A sub-batch goes through the window when a match offset is below this.
constexpr uint32_t kWindowNearOffset = 16;

/**
 * Output window of one execution warp. Frame output position p lives at
 * `buf[(p + bias) & kWindowMask]`, and `bias` gives a window index the
 * alignment of its destination address modulo 16. All output below `pos` is
 * final. Output below `flushed` is in the destination. The window holds the
 * output in [`low`, `pos`).
 */
struct OutWindow {
    uint8_t* buf;
    uint32_t bias;
    uint32_t pos;
    uint32_t flushed;
    uint32_t low;
};

template <int kWarp>
/// Copies the window output in [`flushed`, @p upTo) to @p dst. Without
/// @p all, the copy stops at a 16-byte boundary of the destination.
__device__ void
flushWindow(OutWindow& win, uint8_t* dst, uint32_t upTo, bool all, int lane)
{
    using W       = WarpOps<kWarp>;
    uint32_t from = win.flushed;
    if (from >= upTo) {
        return;
    }
    const uint32_t mis =
            (uint32_t)(reinterpret_cast<uintptr_t>(dst + from) & 15);
    const uint32_t head = min((16 - mis) & 15, upTo - from);
    if ((uint32_t)lane < head) {
        dst[from + lane] = win.buf[(from + lane + win.bias) & kWindowMask];
    }
    from += head;
    const uint32_t chunks = (upTo - from) / 16;
    for (uint32_t c = lane; c < chunks; c += kWarp) {
        const uint32_t p                   = from + c * 16;
        *reinterpret_cast<uint4*>(dst + p) = *reinterpret_cast<const uint4*>(
                win.buf + ((p + win.bias) & kWindowMask));
    }
    from += chunks * 16;
    if (all) {
        if ((uint32_t)lane < upTo - from) {
            dst[from + lane] = win.buf[(from + lane + win.bias) & kWindowMask];
        }
        from = upTo;
    }
    win.flushed = from;
    W::sync();
}

template <int kWarp>
/// Flushes all window output and empties the window at frame position
/// @p pos, where the destination holds everything below.
__device__ void
resetWindow(OutWindow& win, uint8_t* dst, uint32_t pos, int lane)
{
    flushWindow<kWarp>(win, dst, win.pos, true, lane);
    win.pos     = pos;
    win.flushed = pos;
    win.low     = pos;
}

/// Groups of 32 output bytes whose loads a window sub-batch issues together.
constexpr int kWindowGroups = 4;

/**
 * Executes a prepared sub-batch of short sequences in the output window, and
 * writes the output [@p start, @p start + total) one byte per lane. A match
 * source inside the same 32-byte group is the value of a lower lane, which
 * the lanes resolve by pointer jumping. @p base is the frame position of the
 * block. Match sources below @p srcLow come from the destination.
 */
template <int kWarp>
__device__ void windowSubBatch(
        const OutWindow& win,
        const SubBatch& sb,
        int count,
        uint32_t base,
        uint32_t start,
        const LiteralSource& lits,
        const uint8_t* dst,
        uint32_t srcLow,
        int lane)
{
    using W                  = WarpOps<kWarp>;
    uint8_t* const buf       = win.buf;
    const uint32_t bias      = win.bias;
    const bool valid         = lane < count;
    const uint32_t seqStart  = base + sb.pos;
    const uint32_t mpos      = base + sb.mpos;
    const uint32_t end       = start + sb.total;
    constexpr uint32_t kSpan = kWindowGroups * kWarp;
    for (uint32_t c = start; c < end; c += kSpan) {
        uint32_t val[kWindowGroups];
        uint32_t src[kWindowGroups]; // deferred source, or ~0u when loaded
#pragma unroll
        for (int k = 0; k < kWindowGroups; ++k) {
            const uint32_t g = c + (uint32_t)k * kWarp;
            val[k]           = 0;
            src[k]           = ~0u;
            if (g >= end) {
                continue;
            }
            // Sequences start at distinct positions: every match has 3 or
            // more bytes.
            const uint32_t rel          = seqStart - g;
            const typename W::Mask here = valid && seqStart >= g && rel < kWarp
                    ? typename W::Mask{ 1 } << rel
                    : 0;
            const typename W::Mask starts = W::orReduce(here);
            const int before = W::popc(W::ballot(valid && seqStart < g));
            const int j = before + W::popc(starts & (W::lanesUpTo(lane))) - 1;
            const uint32_t jStart = W::shfl(seqStart, j);
            const uint32_t jMpos  = W::shfl(mpos, j);
            const uint32_t jLp    = W::shfl(sb.lp, j);
            const uint32_t jOff   = W::shfl(sb.off, j);
            const uint32_t p      = g + (uint32_t)lane;
            if (p < end) {
                if (p < jMpos) {
                    val[k] = lits.rle ? lits.rleByte
                                      : __ldcg(lits.ptr + jLp + (p - jStart));
                } else {
                    const uint32_t s = p - jOff;
                    if (s < c) {
                        val[k] = s >= srcLow ? buf[(s + bias) & kWindowMask]
                                             : __ldcg(dst + s);
                    } else {
                        src[k] = s;
                    }
                }
            }
        }
#pragma unroll
        for (int k = 0; k < kWindowGroups; ++k) {
            const uint32_t g = c + (uint32_t)k * kWarp;
            if (g >= end) {
                continue;
            }
            const uint32_t s = src[k];
            uint32_t v       = val[k];
            bool pending     = false;
            uint32_t q       = 0;
            if (s != ~0u) {
                if (s < g) {
                    v = buf[(s + bias) & kWindowMask];
                } else {
                    pending = true;
                    q       = s - g;
                }
            }
            while (W::any(pending)) {
                const uint32_t qVal  = W::shfl(v, (int)q);
                const int qPending   = W::shfl((int)pending, (int)q);
                const uint32_t qNext = W::shfl(q, (int)q);
                if (pending) {
                    if (qPending == 0) {
                        v       = qVal;
                        pending = false;
                    } else {
                        q = qNext;
                    }
                }
            }
            const uint32_t p = g + (uint32_t)lane;
            if (p < end) {
                buf[(p + bias) & kWindowMask] = (uint8_t)v;
            }
            W::sync();
        }
    }
}

/**
 * Decodes and executes the sequences of one block. Lane 0 decodes a chunk of
 * sequences into shared memory; then all lanes execute the chunk.
 *
 * @returns the bytes written at @p op, or -1 on corruption.
 */
template <int kWarp>
__device__ int64_t executeSequences(
        FrameState& fs,
        WarpScratch& ws,
        const uint8_t* bitstream,
        uint32_t bitstreamSize,
        int nbSeq,
        uint8_t* op,
        uint32_t maxBlockOut,
        const LiteralSource& lits,
        uint32_t litSize,
        int lane)
{
    using W = WarpOps<kWarp>;
    SeqDecoder d{};
    if (!d.br.init(bitstream, bitstreamSize, fs.src, fs.srcEnd)) {
        return -1;
    }
    {
        // Initial states: LL, then OF, then ML (spec "Starting states").
        const uint32_t ns = (uint32_t)(fs.llLog + fs.ofLog + fs.mlLog);
        const uint32_t v  = d.br.read(ns);
        d.st.ll           = v >> (fs.ofLog + fs.mlLog);
        d.st.of           = (v >> fs.mlLog) & ((1u << fs.ofLog) - 1);
        d.st.ml           = v & ((1u << fs.mlLog) - 1);
        d.br.refill();
    }
    d.rep0 = fs.rep[0];
    d.rep1 = fs.rep[1];
    d.rep2 = fs.rep[2];
    const SeqLimits lim{ litSize,
                         maxBlockOut - litSize,
                         (size_t)(op - fs.dst) };
    SubBatchCursor cur{ 0, 0 };
    for (int done = 0; done < nbSeq; done += kSeqChunk) {
        const int count = min(kSeqChunk, nbSeq - done);
        decodeSeqChunk(d, ws, ws.tmp.seq, count, done + count == nbSeq, lane);
        W::sync();
        for (int base = 0; base < count; base += kWarp) {
            if (!executeSubBatch<kWarp>(
                        ws.tmp.seq + base,
                        min(kWarp, count - base),
                        op,
                        cur,
                        lits,
                        lim,
                        fs.dst,
                        fs.dstEnd,
                        lane,
                        nullptr)) {
                return -1;
            }
        }
        W::sync();
    }
    if (!d.br.exactlyConsumed()) {
        return -1;
    }
    fs.rep[0]               = d.rep0;
    fs.rep[1]               = d.rep1;
    fs.rep[2]               = d.rep2;
    const uint32_t lastLits = litSize - cur.lit;
    if (lits.rle) {
        warpFill<kWarp>(op + cur.out, lits.rleByte, lastLits, lane);
    } else {
        warpCopyForward<kWarp>(
                op + cur.out,
                lits.ptr + cur.lit,
                lastLits,
                lane,
                lits.lo,
                lits.hi);
    }
    return (int64_t)cur.out + lastLits;
}

/**
 * Decodes one compressed block of @p blockSize bytes at @p ip to @p op.
 *
 * @returns the bytes written, or -1 on corruption.
 */
template <int kWarp>
__device__ int64_t decodeCompressedBlock(
        FrameState& fs,
        WarpScratch& ws,
        const uint8_t* ip,
        uint32_t blockSize,
        uint8_t* op,
        int lane)
{
    using W = WarpOps<kWarp>;
    if (blockSize > fs.blockSizeMax) {
        return -1;
    }
    Literals lit;
    if (!parseLiterals(ip, blockSize, lit)) {
        return -1;
    }
    const size_t dstLeft = (size_t)(fs.dstEnd - op);
    const uint32_t maxBlockOut =
            (uint32_t)min((size_t)fs.blockSizeMax, dstLeft);
    if (lit.size > maxBlockOut) {
        return -1;
    }

    // Sequences section header, read first: a block without sequences gets
    // its literals decoded straight to the output.
    const uint8_t* sp         = ip + lit.sectionSize;
    const uint8_t* const send = ip + blockSize;
    uint32_t seqCount         = 0;
    if (!readSeqCount(sp, send, seqCount)) {
        return -1;
    }
    const int nbSeq = (int)seqCount;
    if (nbSeq == 0 && sp != send) {
        return -1;
    }

    // Literals: raw literals stay in the source. Huffman literals decode to
    // the end of this block's largest possible output; the sequence execution
    // never overtakes unread literals there, because the block output cannot
    // exceed that size.
    const uint8_t* litPtr = ip + lit.headerSize;
    uint8_t rleByte       = 0;
    const bool litIsHuf =
            lit.type == kLitCompressed || lit.type == kLitTreeless;
    if (lit.type == kLitRle) {
        rleByte = (uint8_t)loadByte(ip + lit.headerSize);
    } else if (litIsHuf) {
        const uint8_t* streams = ip + lit.headerSize;
        uint32_t streamsSize   = lit.compressedSize;
        if (lit.type == kLitCompressed) {
            HufTreeInfo info{ 0, 0, 0 };
            if (lane == 0) {
                info = readHufTree(
                        streams, streamsSize, fs.src, fs.srcEnd, ws.tmp.huf);
            }
            info.headerSize = W::shfl(info.headerSize, 0);
            info.nbSymbols  = W::shfl(info.nbSymbols, 0);
            info.tableLog   = W::shfl(info.tableLog, 0);
            if (info.headerSize == 0 || info.headerSize >= streamsSize) {
                return -1;
            }
            buildHufTableWarp<kWarp>(
                    ws.hufTable,
                    ws.tmp.huf,
                    info.nbSymbols,
                    info.tableLog,
                    lane);
            fs.hufTableLog = info.tableLog;
            streams += info.headerSize;
            streamsSize -= info.headerSize;
        } else if (fs.hufTableLog == 0) {
            return -1;
        }
        uint8_t* const litDst = nbSeq == 0 ? op : op + maxBlockOut - lit.size;
        if (!decodeHufLiterals<kWarp>(
                    fs.src,
                    fs.srcEnd,
                    fs.hufTableLog,
                    streams,
                    streamsSize,
                    lit.size,
                    lit.singleStream,
                    ws.hufTable,
                    litDst,
                    lane)) {
            return -1;
        }
        W::sync();
        litPtr = litDst;
    }

    const bool litIsRle = lit.type == kLitRle;
    if (nbSeq == 0) {
        if (litIsRle) {
            warpFill<kWarp>(op, rleByte, lit.size, lane);
        } else if (!litIsHuf) {
            warpCopyForward<kWarp>(
                    op, litPtr, lit.size, lane, fs.src, fs.srcEnd);
        }
        return lit.size;
    }
    if (sp >= send) {
        return -1;
    }
    const uint32_t modes = loadByte(sp++);
    if (modes & 3) {
        return -1;
    }
    int n = buildSeqTableWarp<kWarp>(
            modes >> 6,
            SeqKind::literalLength,
            kMaxLLSymbol,
            kMaxLLTableLog,
            sp,
            send,
            ws.llTable,
            fs.llLog,
            fs.hasSeqTables,
            ws,
            lane);
    if (n < 0) {
        return -1;
    }
    sp += n;
    n = buildSeqTableWarp<kWarp>(
            (modes >> 4) & 3,
            SeqKind::offset,
            kMaxOFSymbol,
            kMaxOFTableLog,
            sp,
            send,
            ws.ofTable,
            fs.ofLog,
            fs.hasSeqTables,
            ws,
            lane);
    if (n < 0) {
        return -1;
    }
    sp += n;
    n = buildSeqTableWarp<kWarp>(
            (modes >> 2) & 3,
            SeqKind::matchLength,
            kMaxMLSymbol,
            kMaxMLTableLog,
            sp,
            send,
            ws.mlTable,
            fs.mlLog,
            fs.hasSeqTables,
            ws,
            lane);
    if (n < 0) {
        return -1;
    }
    sp += n;
    fs.hasSeqTables = true;
    const LiteralSource lits{ litPtr,
                              litIsRle,
                              rleByte,
                              litIsHuf,
                              litIsHuf ? litPtr : fs.src,
                              litIsHuf ? litPtr + lit.size : fs.srcEnd };
    return executeSequences<kWarp>(
            fs,
            ws,
            sp,
            (uint32_t)(send - sp),
            nbSeq,
            op,
            maxBlockOut,
            lits,
            lit.size,
            lane);
}

/**
 * Whether the compressed block of @p size bytes at @p ip regenerates nothing
 * in libzstd: literals of size 0, then a sequence count of 0 that ends the
 * block. Huffman literals of size 0 need a valid tree and a stream that is its
 * end mark alone, as libzstd's HUF_decompress1X1_DCtx_wksp requires, and
 * treeless literals need an earlier tree in the frame. @p hasTree tracks that
 * tree. @p huf is the scratch that reads a tree, and [@p lo, @p hi) is the
 * readable source.
 */
__device__ bool emptyCompressedBlock(
        const uint8_t* ip,
        uint32_t size,
        bool& hasTree,
        const uint8_t* lo,
        const uint8_t* hi,
        HufBuildScratch& huf)
{
    Literals lit;
    if (!parseLiterals(ip, size, lit) || lit.size != 0) {
        return false;
    }
    if (lit.type == kLitCompressed || lit.type == kLitTreeless) {
        // parseLiterals() rejects four streams of fewer than 6 literals, so
        // the literals are one stream.
        const uint8_t* const payload = ip + lit.headerSize;
        uint32_t treeSize            = 0;
        if (lit.type == kLitCompressed) {
            treeSize = readHufTree(payload, lit.compressedSize, lo, hi, huf)
                               .headerSize;
            if (treeSize == 0) {
                return false;
            }
            hasTree = true;
        } else if (!hasTree) {
            return false;
        }
        if (lit.compressedSize != treeSize + 1
            || loadByte(payload + treeSize) != 1) {
            return false;
        }
    }
    const uint8_t* sp = ip + lit.sectionSize;
    uint32_t nbSeq    = 0;
    if (!readSeqCount(sp, ip + size, nbSeq) || nbSeq != 0 || sp != ip + size) {
        return false;
    }
    return true;
}

/**
 * Whether libzstd decodes the bytes of @p src from @p pos to @p srcSize, after
 * the first frame, to no bytes. Core gives libzstd the stream from the first
 * frame on, with an output that holds exactly the first frame's content, so
 * libzstd decodes the stream only if every later frame is empty: a skippable
 * frame (with magic numbers only), or a frame of content size 0 or of unknown
 * size whose blocks regenerate nothing and whose checksum, if any, is that of
 * no bytes.
 * @p huf is the scratch that reads a Huffman tree. The check is not inlined,
 * so that it takes no registers from the decode of the first frame.
 */
__device__ __noinline__ bool emptyTrailingFrames(
        const uint8_t* src,
        size_t pos,
        size_t srcSize,
        bool magicless,
        HufBuildScratch& huf)
{
    // The low 32 bits of XXH64 of no bytes, with seed 0.
    constexpr uint32_t kEmptyChecksum = 0x51D8E999u;
    while (pos < srcSize) {
        if (!magicless) {
            if (srcSize - pos < 4) {
                return false;
            }
            const uint32_t magic = loadLE32(src + pos);
            if ((magic & kSkippableMask) == kSkippableMagic) {
                if (srcSize - pos < 8) {
                    return false;
                }
                // libzstd rejects a size whose sum with the 8 header bytes
                // wraps in 32 bits.
                const uint64_t size = loadLE32(src + pos + 4);
                if (size >= 0xFFFFFFF8u || size > srcSize - pos - 8) {
                    return false;
                }
                pos += 8 + size;
                continue;
            }
            if (magic != kMagicNumber) {
                return false;
            }
            pos += 4;
        }
        if (pos >= srcSize) {
            return false;
        }
        const uint32_t fhd = loadByte(src + pos++);
        if ((fhd & 0x08) != 0) {
            return false; // reserved bit
        }
        const uint32_t dictIdFlag = fhd & 3;
        const bool checksum       = (fhd >> 2) & 1;
        const bool singleSegment  = (fhd >> 5) & 1;
        const uint32_t fcsFlag    = fhd >> 6;
        const uint32_t didSize    = dictIdFlag == 3 ? 4 : dictIdFlag;
        const uint32_t fcsSize =
                fcsFlag == 0 ? (singleSegment ? 1 : 0) : (1u << fcsFlag);
        if (srcSize - pos < (singleSegment ? 0 : 1) + didSize + fcsSize) {
            return false;
        }
        uint64_t windowSize = 0;
        if (!singleSegment) {
            const uint32_t wl   = loadByte(src + pos++);
            const int windowLog = (int)(wl >> 3) + kWindowLogAbsoluteMin;
            if (windowLog > kWindowLogMax) {
                return false;
            }
            windowSize = 1ull << windowLog;
            windowSize += (windowSize >> 3) * (wl & 7);
        }
        const uint64_t contentSize =
                loadBytesLE(src + pos + didSize, (int)fcsSize);
        // libzstd has no dictionary, so it rejects a nonzero dictionary ID. A
        // 2-byte content size holds the size minus 256, and an 8-byte size of
        // all ones is libzstd's unknown size.
        const bool unknownSize =
                fcsSize == 0 || (fcsSize == 8 && contentSize == UINT64_MAX);
        if (loadBytesLE(src + pos, (int)didSize) != 0
            || (!unknownSize && (fcsSize == 2 || contentSize != 0))) {
            return false;
        }
        pos += didSize + fcsSize;
        if (singleSegment) {
            windowSize = contentSize;
        }
        const uint64_t blockSizeMax = min(windowSize, (uint64_t)kBlockSizeMax);
        bool hasTree                = false;
        bool last                   = false;
        while (!last) {
            if (srcSize - pos < 3) {
                return false;
            }
            const uint32_t bh = loadLE24(src + pos);
            pos += 3;
            last                = (bh & 1) != 0;
            const uint32_t type = (bh >> 1) & 3;
            const uint32_t size = bh >> 3;
            if (type == 0 && size == 0) {
                continue; // an empty raw block
            }
            if (type == 1 && size == 0) {
                if (pos >= srcSize) {
                    return false;
                }
                ++pos; // an RLE block of no bytes
                continue;
            }
            if (type != 2 || size > blockSizeMax || size > srcSize - pos) {
                return false;
            }
            if (!emptyCompressedBlock(
                        src + pos, size, hasTree, src, src + srcSize, huf)) {
                return false;
            }
            pos += size;
        }
        if (checksum) {
            if (srcSize - pos < 4 || loadLE32(src + pos) != kEmptyChecksum) {
                return false;
            }
            pos += 4;
        }
    }
    return true;
}

struct FrameHeader {
    ZstdFrameStatus status;
    uint32_t headerEnd; // offset of the first block header
    uint64_t contentSize;
    uint64_t windowSize;
    bool checksum;
};

__device__ FrameHeader parseFrameHeader(const ZstdFrame& f)
{
    FrameHeader h{ ZstdFrameStatus::corruption, 0, 0, 0, false };
    const uint8_t* const src = f.src_d;
    const size_t srcSize     = f.srcSize;
    size_t pos               = 0;
    if (!f.magicless) {
        if (srcSize < 4) {
            return h;
        }
        const uint32_t magic = loadLE32(src);
        if ((magic & kSkippableMask) == kSkippableMagic) {
            h.status = ZstdFrameStatus::unsupportedSkippableFrame;
            return h;
        }
        if (magic != kMagicNumber) {
            return h;
        }
        pos = 4;
    }
    if (pos + 1 > srcSize) {
        return h;
    }
    const uint32_t fhd        = loadByte(src + pos);
    const uint32_t dictIdFlag = fhd & 3;
    const bool checksum       = (fhd >> 2) & 1;
    const bool singleSegment  = (fhd >> 5) & 1;
    const uint32_t fcsFlag    = fhd >> 6;
    // Field sizes 0, 1, 2, 4 and 0, 2, 4, 8 bytes.
    const uint32_t didSize = dictIdFlag == 3 ? 4 : dictIdFlag;
    const uint32_t fcsSize =
            fcsFlag == 0 ? (singleSegment ? 1 : 0) : (1u << fcsFlag);
    const uint32_t headerSize = 1 + (singleSegment ? 0 : 1) + didSize + fcsSize;
    if (pos + headerSize + 3 > srcSize) {
        return h;
    }
    if (fhd & 0x08) {
        return h; // reserved bit
    }
    size_t p            = pos + 1;
    uint64_t windowSize = 0;
    if (!singleSegment) {
        const uint32_t wl   = loadByte(src + p++);
        const int windowLog = (int)(wl >> 3) + kWindowLogAbsoluteMin;
        if (windowLog > kWindowLogMax) {
            h.status = ZstdFrameStatus::unsupportedWindowSize;
            return h;
        }
        windowSize = 1ull << windowLog;
        windowSize += (windowSize >> 3) * (wl & 7);
    }
    const uint64_t dictId = loadBytesLE(src + p, (int)didSize);
    p += didSize;
    if (fcsSize == 0) {
        h.status = ZstdFrameStatus::unsupportedUnknownContentSize;
        return h;
    }
    uint64_t fcs = loadBytesLE(src + p, (int)fcsSize);
    if (fcsSize == 2) {
        fcs += 256;
    }
    // libzstd reserves ZSTD_CONTENTSIZE_UNKNOWN (~0ULL) even when an 8-byte
    // frame content size field holds all ones.
    if (fcs == ~uint64_t{ 0 }) {
        h.status = ZstdFrameStatus::unsupportedUnknownContentSize;
        return h;
    }
    if (dictId != 0) {
        h.status = ZstdFrameStatus::unsupportedDictionary;
        return h;
    }
    if (singleSegment) {
        windowSize = fcs;
    }
    if (fcs != f.dstSize) {
        h.status = ZstdFrameStatus::contentSizeMismatch;
        return h;
    }
    h.status      = ZstdFrameStatus::ok;
    h.headerEnd   = (uint32_t)(pos + headerSize);
    h.contentSize = fcs;
    h.windowSize  = windowSize;
    h.checksum    = checksum;
    return h;
}

template <int kWarp>
__device__ ZstdFrameStatus
decodeFrameWarp(const ZstdFrame& f, WarpScratch& ws, int lane)
{
    const FrameHeader h = parseFrameHeader(f);
    if (h.status != ZstdFrameStatus::ok) {
        return h.status;
    }
    FrameState fs;
    fs.src          = f.src_d;
    fs.srcEnd       = f.src_d + f.srcSize;
    fs.dst          = f.dst_d;
    fs.dstEnd       = f.dst_d + f.dstSize;
    fs.blockSizeMax = (uint32_t)min(h.windowSize, (uint64_t)kBlockSizeMax);
    fs.hufTableLog  = 0;
    fs.hasSeqTables = false;
    fs.llLog        = 0;
    fs.ofLog        = 0;
    fs.mlLog        = 0;
    fs.rep[0]       = 1;
    fs.rep[1]       = 4;
    fs.rep[2]       = 8;

    size_t pos  = h.headerEnd;
    uint8_t* op = f.dst_d;
    for (;;) {
        if (f.srcSize - pos < 3) {
            return ZstdFrameStatus::corruption;
        }
        const uint32_t bh   = loadLE24(f.src_d + pos);
        const bool last     = bh & 1;
        const uint32_t type = (bh >> 1) & 3;
        const uint32_t size = bh >> 3;
        pos += 3;
        if (type == 3) {
            return ZstdFrameStatus::corruption;
        }
        const size_t cSize = type == 1 ? 1 : size;
        if (cSize > f.srcSize - pos) {
            return ZstdFrameStatus::corruption;
        }
        const size_t dstLeft = (size_t)(fs.dstEnd - op);
        if (type == 0) {
            if (size > dstLeft) {
                return ZstdFrameStatus::corruption;
            }
            warpCopyForward<kWarp>(
                    op, f.src_d + pos, size, lane, fs.src, fs.srcEnd);
            op += size;
        } else if (type == 1) {
            if (size > dstLeft) {
                return ZstdFrameStatus::corruption;
            }
            warpFill<kWarp>(op, (uint8_t)loadByte(f.src_d + pos), size, lane);
            op += size;
        } else {
            const int64_t produced = decodeCompressedBlock<kWarp>(
                    fs, ws, f.src_d + pos, size, op, lane);
            if (produced < 0) {
                return ZstdFrameStatus::corruption;
            }
            op += produced;
        }
        pos += cSize;
        if (last) {
            break;
        }
    }
    if ((uint64_t)(op - f.dst_d) != h.contentSize) {
        return ZstdFrameStatus::corruption;
    }
    if (h.checksum) {
        // TODO: Verify the zstd content checksum when the frame includes one.
        if (f.srcSize - pos < 4) {
            return ZstdFrameStatus::corruption;
        }
        pos += 4;
    }
    if (pos != f.srcSize) {
        // Lane 0 reads any Huffman tree into the warp's scratch, which the
        // blocks no longer use.
        using W = WarpOps<kWarp>;
        W::sync();
        int empty = 0;
        if (lane == 0) {
            empty = emptyTrailingFrames(
                    f.src_d, pos, f.srcSize, f.magicless, ws.tmp.huf);
        }
        if (W::shfl(empty, 0) == 0) {
            return ZstdFrameStatus::trailingBytes;
        }
    }
    return ZstdFrameStatus::ok;
}

// Blocks of the same frame can fail concurrently. The status does not
// publish other data. A stale ok lets an independent block finish its work.
using StatusRef = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;

__device__ inline bool frameOkForBlock(uint32_t& status)
{
    return StatusRef(status).load(cuda::memory_order_relaxed)
            == (uint32_t)ZstdFrameStatus::ok;
}

/**
 * Writes @p status as the final status of zstd frame @p fi. A status other
 * than ok also reports corruption to @p failure, with the index of the
 * OpenZL frame that holds @p f. Planning gives the decoder no frame with a
 * feature that it does not support (see zstdFrameInfoOf), so every failure is
 * corruption.
 */
__device__ inline void writeFinalStatus(
        uint32_t* statuses,
        uint32_t fi,
        ZstdFrameStatus status,
        const ZstdFrame& f,
        FailureOutputs failure)
{
    StatusRef(statuses[fi]).store((uint32_t)status, cuda::memory_order_relaxed);
    if (status != ZstdFrameStatus::ok) {
        reportDecodeFailure(
                failure, ZL_ErrorCode_corruption, f.frameIndex, f.reportRank);
    }
}

template <int kWarp>
__global__ void __launch_bounds__(kWarpsPerBlock* kWarp) decodeFramesWarpKernel(
        const ZstdFrame* __restrict__ frames,
        uint32_t numFrames,
        const uint32_t* __restrict__ frameList,
        const uint32_t* __restrict__ listCount,
        uint32_t* __restrict__ statuses,
        FailureOutputs failure)
{
    using W = WarpOps<kWarp>;
    // With a frame list, decode only the listed frames (the pipeline's
    // fallback frames); listCount is in device memory.
    if (listCount != nullptr) {
        numFrames = *listCount;
    }
    extern __shared__ __align__(16) uint8_t smem[];
    const int warp      = static_cast<int>(threadIdx.x) / kWarp;
    const int lane      = static_cast<int>(threadIdx.x) % kWarp;
    WarpScratch& ws     = reinterpret_cast<WarpScratch*>(smem)[warp];
    const uint32_t step = gridDim.x * kWarpsPerBlock;
    for (uint32_t i = blockIdx.x * kWarpsPerBlock + warp; i < numFrames;
         i += step) {
        const uint32_t fi            = frameList != nullptr ? frameList[i] : i;
        const ZstdFrame f            = frames[fi];
        const ZstdFrameStatus status = decodeFrameWarp<kWarp>(f, ws, lane);
        if (lane == 0) {
            writeFinalStatus(statuses, fi, status, f, failure);
        }
        W::sync();
    }
}

// -----------------------------------------------------------------------------
// Block pipeline: scan, sequence decode, prefix, copies, Huffman literals,
// literal placement, execution.
// -----------------------------------------------------------------------------

/// Frames of this size or more use the warp-per-frame kernel: the pipeline
/// packs offsets below kRepTag.
constexpr uint64_t kPipelineMaxFrame = 1ull << 29;

/**
 * A decoded sequence in 8 bytes: the literal length in bits 0-16, the match
 * length minus 3 in bits 17-33, and the offset (possibly tagged, below
 * 2 * kRepTag) in bits 34-63. Every length that the codes can express fits:
 * at most 65536 + 0xFFFF literals, and 65539 + 0xFFFF match bytes.
 */
__device__ __forceinline__ uint2
packSequence(uint32_t ll, uint32_t ml, uint32_t offset)
{
    const uint32_t m = ml - 3;
    return make_uint2(ll | (m << 17), (m >> 15) | (offset << 2));
}

__device__ __forceinline__ void
unpackSequence(uint2 e, uint32_t& ll, uint32_t& ml, uint32_t& offset)
{
    ll     = e.x & 0x1FFFF;
    ml     = (((e.x >> 17) | (e.y << 15)) & 0x1FFFF) + 3;
    offset = e.y >> 2;
}

/// Blocks with this many sequences or fewer, and this many literals or
/// more, move their literals in the placement kernel, one warp per block.
/// Literal-heavy frames otherwise spend most of the execution moving
/// literals, one warp per frame.
constexpr uint32_t kPlaceMaxSeq      = 32;
constexpr uint32_t kPlaceMinLiterals = 8192;

/// Status of a frame that the warp-per-frame kernel must decode.
constexpr uint32_t kStatusFallback = 0xFFFFFFFFu;

enum : uint8_t { kBlockRaw = 0, kBlockRle = 1, kBlockCompressed = 2 };

/// One block of a frame, filled by the scan, the sequence decode (output
/// size and final repeat offsets), and the prefix pass (output offset).
/// Offsets are relative to the frame source and destination.
struct alignas(8) BlockDesc {
    // Raw/RLE block content offset, or compressed block literals payload
    // offset.
    uint32_t srcOrLitOff;
    uint32_t outOff;  // set by the prefix pass
    uint32_t outSize; // set by the scan, or by the sequence decode
    uint32_t litSize;
    uint32_t litCSize;   // Huffman payload size, tree description included
    uint32_t hufTreeOff; // tree description that the literals use
    uint32_t nbSeq;
    uint32_t seqOff; // sequence bitstream
    // Sequence bitstream size during sequence decode and two-warp execution.
    // In the pipeline, prefixKernel overwrites this with the staged Huffman
    // literal end offset from the end of the frame's seqs_d region, or 0
    // when literals stay in dst_d or src_d.
    uint32_t seqSizeOrLitStageEnd;
    uint32_t seqStart; // first sequence slot of the frame's region
    // Table descriptions in LL, OF, ML order. The block pipeline replaces
    // them with final repeat offsets after sequence decode. For jumping
    // frames, jumpRepKernel then stores the starting repeat offsets.
    // The two-warp decoder keeps the table descriptions.
    uint32_t descOrRep[3];
    uint32_t frame;  // index of the block's frame
    uint8_t mode[3]; // per LL, OF, ML: predefined, RLE, or FSE
    uint8_t tableLog[3];
    uint8_t rleByte;
    uint8_t type : 2;
    uint8_t litType : 2;
    uint8_t singleStream : 1;
    uint8_t placed : 1; // the placement kernel moves the literals
};
static_assert(sizeof(BlockDesc) == 64);

/// Indices into `Pipeline::counters_d`.
enum : int {
    kCountLongSeq   = 0, // long streams at the start of `seqBlocks`
    kCountLitBlocks = 1, // entries of `litBlocks`
    kCountFallback  = 2, // entries of `fallback`
    kCursorLit      = 3, // next `litBlocks` entry for a literals warp
    kCursorExec     = 4, // next frame for an execution warp
    kCountHufBlocks = 5, // short/single-stream blocks at end of `hufBlocks`
    kCursorHuf      = 6, // short Huffman batches of kHufGroups blocks after the
                         // first wave
    kCountPlaceBlocks = 7, // entries of `placeBlocks`
    kCursorPlace      = 8, // next `placeBlocks` entry for a placement warp
    kCursorJumpBlock =
            9, // next index in sequence work order for pointer jumping
    kCursorJumpTile = 10, // next tile of the pointer-jump resolution
    kCountShortSeq  = 11, // short streams at the end of `seqBlocks`
    kCountLongHuf =
            12, // long 4-stream Huffman blocks at the front of `hufBlocks`
    kCursorLongHuf = 13, // next `hufBlocks` entry past `gridDim.x`
    kCountMedHuf   = 14, // medium 4-stream Huffman blocks at end of `litBlocks`
    kCountMedSeq   = 15, // medium sequence streams at end of `placeBlocks`
    kCursorSeq     = 16, // compact sequence batches after the first wave
    kCursorMedHuf  = 17, // medium Huffman blocks after the first wave
    kNumCounters   = 18,
};

/// Per-frame results of the scan.
struct FrameScan {
    uint32_t numBlocks;
    uint32_t blockSizeMax;
};

/// Device scratch regions of the pipeline. Frame i owns the blocks
/// [blockBase_d[i], blockBase_d[i + 1]) and the packed sequence slots
/// [seqBase_d[i], seqBase_d[i + 1]) assigned by seqBasesKernel.
struct Pipeline {
    FrameScan* scans_d;
    BlockDesc* blocks_d;
    uint2* seqs_d;
    uint32_t* blockBase_d;   // numFrames + 1 entries, from frameBasesKernel
    uint64_t* seqBase_d;     // numFrames + 1 entries, from seqBasesKernel
    uint32_t* seqBlocks_d;   // blocks with sequences (global block index)
    uint32_t* litBlocks_d;   // raw or RLE blocks at the front, medium Huffman
                             // blocks at the back
    uint32_t* hufBlocks_d;   // blocks with Huffman literals
    uint32_t* placeBlocks_d; // placed blocks at the front, medium sequence
                             // blocks at the back
    uint32_t* fallback_d;    // frames for the warp-per-frame kernel
    uint32_t* counters_d;    // counts and cursors, by kCount* and kCursor*
    uint32_t totalBlocks;    // entries of blocks_d
    uint64_t totalSeqs;      // entries of seqs_d
};

/// Returns the Huffman literals destination for block @p b: the proven-free
/// tail of the frame's `seqs_d` slice when staged for pointer jumping
/// (`seqSizeOrLitStageEnd != 0`), or the end of the block's output region in
/// `dst_d`.
__device__ __forceinline__ uint8_t* hufLiteralsDst(
        const ZstdFrame& f,
        const BlockDesc& b,
        const Pipeline& pl,
        uint32_t fi)
{
    if (b.seqSizeOrLitStageEnd != 0u) {
        return reinterpret_cast<uint8_t*>(pl.seqs_d + pl.seqBase_d[fi + 1])
                - b.seqSizeOrLitStageEnd;
    }
    return f.dst_d + b.outOff + b.outSize - b.litSize;
}

/// Returns the literal source of @p b: staged in the frame's `seqs_d` tail,
/// decoded at the end of the block's output in `dst_d`, or in `src_d`.
__device__ __forceinline__ LiteralSource blockLiterals(
        const ZstdFrame& f,
        const BlockDesc& b,
        const Pipeline& pl,
        uint32_t fi)
{
    const bool huf = b.litType == kLitCompressed || b.litType == kLitTreeless;
    const uint8_t* const ptr =
            huf ? hufLiteralsDst(f, b, pl, fi) : f.src_d + b.srcOrLitOff;
    const bool inDst = huf && b.seqSizeOrLitStageEnd == 0u;
    return LiteralSource{
        .ptr     = ptr,
        .rle     = b.litType == kLitRle,
        .rleByte = b.rleByte,
        .inDst   = inDst,
        .lo      = huf ? ptr : f.src_d,
        .hi      = huf ? ptr + b.litSize : f.src_d + f.srcSize,
    };
}

/// Minimum sequence count that gets priority for wide-table decoding.
constexpr uint32_t kLongSeqMin = 4096;

/// Minimum sequence count for medium streams promoted into spare wide slots.
/// Must exceed `kPlaceMaxSeq` so medium streams never overlap `placeBlocks`
/// at the front of `placeBlocks_d`.
constexpr uint32_t kMedSeqMin = 1024;
static_assert(kMedSeqMin > kPlaceMaxSeq && kMedSeqMin < kLongSeqMin);

/// Returns global block index @p i in sequence work order: long streams first,
/// then medium streams from the back of `placeBlocks_d`, then short streams.
__device__ inline uint32_t seqBlockAt(const Pipeline& pl, uint32_t i)
{
    const uint32_t nLong = pl.counters_d[kCountLongSeq];
    if (i < nLong) {
        return pl.seqBlocks_d[i];
    }
    const uint32_t nMed = pl.counters_d[kCountMedSeq];
    if (i - nLong < nMed) {
        return pl.placeBlocks_d[pl.totalBlocks - 1u - (i - nLong)];
    }
    return pl.seqBlocks_d[pl.totalBlocks - 1u - (i - nLong - nMed)];
}

/// Returns the total count of sequence blocks across long, medium, and short
/// lists.
__device__ inline uint32_t seqWorkCount(const uint32_t* counters)
{
    return counters[kCountLongSeq] + counters[kCountMedSeq]
            + counters[kCountShortSeq];
}

/// Returns true when a 4-stream Huffman block routes to `hufSyncKernel`.
__device__ __forceinline__ bool isLongHufBlock(
        bool singleStream,
        uint32_t litSize)
{
    return !singleStream && litSize >= kLongHufMinLit;
}

/// Returns true when a 4-stream Huffman block routes to 1-warp self-sync.
__device__ __forceinline__ bool isMedHufBlock(
        bool singleStream,
        uint32_t litSize)
{
    return !singleStream && litSize >= kMedHufMinLit
            && litSize < kLongHufMinLit;
}

/// Largest block count of a pipeline launch, because the work lists hold
/// 32-bit block indexes.
constexpr uint64_t kMaxTotalBlocks = 0xFFFFFFFFu;

/// Block budget for a frame of @p dstSize content bytes. Frames with more
/// blocks decode with the warp-per-frame kernel.
__host__ __device__ constexpr uint64_t blockBudgetFor(uint64_t dstSize)
{
    return dstSize / 4096 + 2;
}

/// Sequence-slot contribution for a frame of @p dstSize content bytes.
/// seqBasesKernel packs exact per-frame sequence and staged-literal slots
/// across the batch pool; frames that exceed the pool fall back to the
/// warp-per-frame kernel.
__host__ __device__ constexpr uint64_t seqBudgetFor(uint64_t dstSize)
{
    return dstSize / 6 + 4;
}

/// Positions of the pointer-jump state of a frame of @p dstSize content
/// bytes, in a launch whose frames of at least @p jumpMinBytes jump: the
/// content size, rounded up to a multiple of 4, and at least 4. A frame below
/// the minimum takes none and executes serially.
__host__ __device__ constexpr uint64_t jumpPositionsOfFrame(
        uint64_t dstSize,
        uint64_t jumpMinBytes)
{
    if (dstSize < jumpMinBytes) {
        return 0;
    }
    return dstSize == 0 ? 4 : (dstSize + 3) / 4 * 4;
}

/// Whether frame @p fi resolves its matches by pointer jumping: its range
/// of the pointer-jump state (@p base, see JumpState) holds its content.
__device__ __forceinline__ bool
isJumpFrame(const uint32_t* base, uint32_t fi, size_t dstSize)
{
    return base != nullptr && dstSize != 0
            && base[fi + 1] - base[fi] >= dstSize;
}

/// Table source of one sequence symbol type, after Repeat_Mode resolution.
struct TableSource {
    uint8_t mode;
    uint8_t log;
    uint32_t desc;
};

/**
 * Parses the table description of one symbol type at @p off in the frame,
 * like ZSTD_buildSeqTable, without building the table. This function accepts
 * only non-repeat modes. The frame scan resolves repeat modes after local
 * parsing.
 *
 * @returns the description size, or -1 on corruption.
 */
__device__ int scanSeqTable(
        uint32_t mode,
        int maxSymbol,
        int maxLog,
        const uint8_t* frameSrc,
        uint32_t off,
        uint32_t end,
        TableSource& src,
        int16_t* norm)
{
    switch (mode) {
        case kModePredefined:
            src = TableSource{ kModePredefined, 0, 0 };
            return 0;
        case kModeRle: {
            if (off >= end) {
                return -1;
            }
            const uint32_t symbol = loadByte(frameSrc + off);
            if ((int)symbol > maxSymbol) {
                return -1;
            }
            src = TableSource{ kModeRle, 0, symbol };
            return 1;
        }
        default: {
            int lastSymbol = 0;
            int log        = 0;
            const size_t n = readNCount(
                    frameSrc + off,
                    end - off,
                    norm,
                    maxSymbol,
                    maxLog,
                    &lastSymbol,
                    &log);
            if (n == 0) {
                return -1;
            }
            src = TableSource{ kModeCompressed, (uint8_t)log, off };
            return (int)n;
        }
    }
}

/// Block-header coordinates collected by the serial 3-byte header walk.
struct ScanHeaderEntry {
    uint32_t srcOff;
    uint32_t cSize;
    uint32_t rawSize;
    uint8_t type;
};

/// Block-local parse outputs before cross-block repeat and sequence-budget
/// scans.
struct ParsedBlock {
    BlockDesc desc;
    TableSource table[3];
    uint8_t rawMode[3];
    uint32_t nbSeq;
    uint32_t treeOff;
    uint8_t setsTree;
    uint8_t needsTree;
    uint8_t setsSeq;
    uint8_t enqLit;
    uint8_t enqLongSeq;
    uint8_t enqMedSeq;
    uint8_t enqShortSeq;
    uint8_t enqPlace;
    uint8_t enqLongHuf;
    uint8_t enqMedHuf;
    uint8_t enqShortHuf;
};

__device__ __forceinline__ uint32_t minBlockOutput(const ParsedBlock& pb)
{
    // parseBlockLocal bounds the compressed block's minimum by blockMax.
    return pb.desc.type == kBlockCompressed ? pb.desc.litSize + 3u * pb.nbSeq
                                            : pb.desc.outSize;
}

__device__ __forceinline__ void
classifyHufBlock(ParsedBlock& out, bool singleStream, uint32_t litSize)
{
    if (isLongHufBlock(singleStream, litSize)) {
        out.enqLongHuf = 1;
    } else if (isMedHufBlock(singleStream, litSize)) {
        out.enqMedHuf = 1;
    } else {
        out.enqShortHuf = 1;
    }
}

/**
 * Parses one block's local headers and non-repeat FSE table headers without
 * resolving cross-block repeat dependencies or sequence budgets. Populates
 * work-list enqueue flags only when @p kEnqueueLists is true.
 *
 * @returns false on block corruption.
 */
template <bool kEnqueueLists>
__device__ bool parseBlockLocal(
        const uint8_t* src,
        uint32_t fi,
        uint32_t blockMax,
        const ScanHeaderEntry& he,
        int16_t* norm,
        ParsedBlock& out)
{
    out           = ParsedBlock{};
    BlockDesc& b  = out.desc;
    b.frame       = fi;
    b.srcOrLitOff = he.srcOff;
    b.type        = he.type;
    if (he.type == kBlockRaw || he.type == kBlockRle) {
        b.outSize = he.rawSize;
        b.rleByte =
                he.type == kBlockRle ? (uint8_t)loadByte(src + he.srcOff) : 0;
        if constexpr (kEnqueueLists) {
            out.enqLit = 1;
        }
        return true;
    }
    if (he.cSize > blockMax) {
        return false;
    }
    const uint8_t* const ip = src + he.srcOff;
    Literals lit;
    if (!parseLiterals(ip, he.cSize, lit) || lit.size > blockMax) {
        return false;
    }
    b.litType      = (uint8_t)lit.type;
    b.litSize      = lit.size;
    b.singleStream = lit.singleStream;
    b.srcOrLitOff  = he.srcOff + lit.headerSize;
    b.litCSize     = lit.compressedSize;
    if (lit.type == kLitRle) {
        b.rleByte = (uint8_t)loadByte(ip + lit.headerSize);
    } else if (lit.type == kLitCompressed) {
        out.setsTree = 1;
        out.treeOff  = b.srcOrLitOff;
        b.hufTreeOff = b.srcOrLitOff;
    } else if (lit.type == kLitTreeless) {
        out.needsTree = 1;
    }
    const uint8_t* seqHeader = src + he.srcOff + lit.sectionSize;
    const uint32_t send      = he.srcOff + he.cSize;
    uint32_t nbSeq           = 0;
    if (!readSeqCount(seqHeader, src + send, nbSeq)
        || nbSeq > (blockMax - lit.size) / 3u) {
        return false;
    }
    uint32_t sp = (uint32_t)(seqHeader - src);
    b.nbSeq     = nbSeq;
    if (nbSeq == 0) {
        if (sp != send) {
            return false;
        }
        b.outSize = lit.size;
        if constexpr (kEnqueueLists) {
            if (lit.type == kLitCompressed || lit.type == kLitTreeless) {
                classifyHufBlock(out, lit.singleStream, lit.size);
            } else if (lit.size != 0) {
                out.enqLit = 1;
            }
        }
        return true;
    }
    if (sp >= send) {
        return false;
    }
    const uint32_t modes = loadByte(src + sp++);
    if (modes & 3u) {
        return false;
    }
    const uint32_t modeOf[3] = { modes >> 6,
                                 (modes >> 4) & 3u,
                                 (modes >> 2) & 3u };
    const int maxSym[3]      = { kMaxLLSymbol, kMaxOFSymbol, kMaxMLSymbol };
    const int maxLog[3] = { kMaxLLTableLog, kMaxOFTableLog, kMaxMLTableLog };
    for (int t = 0; t < 3; ++t) {
        out.rawMode[t] = (uint8_t)modeOf[t];
        if (modeOf[t] == kModeRepeat) {
            continue;
        }
        TableSource ts{};
        const int used = scanSeqTable(
                modeOf[t], maxSym[t], maxLog[t], src, sp, send, ts, norm);
        if (used < 0) {
            return false;
        }
        sp += (uint32_t)used;
        out.table[t]   = ts;
        b.mode[t]      = ts.mode;
        b.tableLog[t]  = ts.log;
        b.descOrRep[t] = ts.desc;
    }
    out.setsSeq            = 1;
    out.nbSeq              = nbSeq;
    b.seqOff               = sp;
    b.seqSizeOrLitStageEnd = send - sp;
    if (nbSeq <= kPlaceMaxSeq && lit.size >= kPlaceMinLiterals) {
        b.placed = 1;
    }
    if constexpr (kEnqueueLists) {
        const bool isLng = nbSeq >= kLongSeqMin;
        const bool isMed = !isLng && nbSeq >= kMedSeqMin;
        out.enqLongSeq   = isLng ? 1 : 0;
        out.enqMedSeq    = isMed ? 1 : 0;
        out.enqShortSeq  = (!isLng && !isMed) ? 1 : 0;
        if (b.placed != 0) {
            out.enqPlace = 1;
        }
        if (lit.type == kLitCompressed || lit.type == kLitTreeless) {
            classifyHufBlock(out, lit.singleStream, lit.size);
        }
    }
    return true;
}

__device__ __forceinline__ TableSource
shflTableSource(const TableSource& ts, int srcLane)
{
    using W               = WarpOps<kWarpSize>;
    const uint32_t packed = (uint32_t)ts.mode | ((uint32_t)ts.log << 8);
    const uint32_t shPack = W::shfl(packed, srcLane);
    const uint32_t shDesc = W::shfl(ts.desc, srcLane);
    return TableSource{ (uint8_t)(shPack & 0xFFu),
                        (uint8_t)((shPack >> 8) & 0xFFu),
                        shDesc };
}

__device__ __forceinline__ void warpEnqueueBlock(
        uint32_t* list,
        uint32_t* counter,
        bool active,
        uint32_t gb,
        bool fromBack,
        uint32_t totalBlocks,
        int lane)
{
    using W             = WarpOps<kWarpSize>;
    const uint32_t mask = W::ballot(active);
    if (mask == 0) {
        return;
    }
    uint32_t base = 0;
    if (lane == 0) {
        base = atomicAdd(counter, (uint32_t)W::popc(mask));
    }
    base = W::shfl(base, 0);
    if (active) {
        const uint32_t rank =
                base + (uint32_t)W::popc(mask & ((1u << lane) - 1u));
        list[fromBack ? (totalBlocks - 1u - rank) : rank] = gb;
    }
}

/// Maximum blocks scanned serially on one lane in packed mode before deferring
/// to warp-parallel scanning.
constexpr uint32_t kInlineMaxBlocks = 4;

enum : uint32_t {
    kEnqLit      = 1u << 0,
    kEnqLongSeq  = 1u << 1,
    kEnqShortSeq = 1u << 2,
    kEnqPlace    = 1u << 3,
    kEnqLongHuf  = 1u << 4,
    kEnqShortHuf = 1u << 5,
    kEnqMedHuf   = 1u << 6,
    kEnqMedSeq   = 1u << 7,
};
static_assert(kEnqMedSeq <= 0xFFu);

__device__ __forceinline__ uint32_t packEnqFlags(const ParsedBlock& pb)
{
    return (pb.enqLit ? kEnqLit : 0u) | (pb.enqLongSeq ? kEnqLongSeq : 0u)
            | (pb.enqMedSeq ? kEnqMedSeq : 0u)
            | (pb.enqShortSeq ? kEnqShortSeq : 0u)
            | (pb.enqPlace ? kEnqPlace : 0u)
            | (pb.enqLongHuf ? kEnqLongHuf : 0u)
            | (pb.enqMedHuf ? kEnqMedHuf : 0u)
            | (pb.enqShortHuf ? kEnqShortHuf : 0u);
}

/**
 * Scans a single-block frame on one lane, or up to `kInlineMaxBlocks` blocks
 * serially on one lane when @p packedMode is true. Reports false when the frame
 * has more blocks so the warp scans it cooperatively without leaking partial
 * work. Records enqueue flags in @p enqBase, @p enqCount, and @p enqPacked only
 * when the frame succeeds so the warp can coalesce list updates after
 * reconvergence.
 *
 * @returns true if frame @p fi is finished, false if deferred to scanFrameWarp.
 */
template <bool kEnqueueLists>
__device__ bool scanInlineOrDefer(
        const ZstdFrame& f,
        uint32_t fi,
        const Pipeline& pl,
        const uint32_t* jumpBases,
        uint32_t* statuses,
        FailureOutputs failure,
        int16_t* norm,
        bool packedMode,
        uint32_t& enqBase,
        uint32_t& enqCount,
        uint32_t& enqPacked)
{
    enqCount            = 0;
    enqPacked           = 0;
    const FrameHeader h = parseFrameHeader(f);
    if (h.status != ZstdFrameStatus::ok) {
        writeFinalStatus(statuses, fi, h.status, f, failure);
        return true;
    }
    auto fallback = [&]() {
        statuses[fi] = kStatusFallback;
        pl.fallback_d[atomicAdd(&pl.counters_d[kCountFallback], 1u)] = fi;
    };
    if (f.srcSize >= kPipelineMaxFrame || f.dstSize >= kPipelineMaxFrame
        || pl.blockBase_d[fi + 1] > pl.totalBlocks) {
        fallback();
        return true;
    }
    const uint8_t* const src   = f.src_d;
    const uint32_t srcSize     = (uint32_t)f.srcSize;
    const uint32_t blockBase   = pl.blockBase_d[fi];
    const uint32_t blockBudget = pl.blockBase_d[fi + 1] - blockBase;
    const uint32_t blockMax =
            (uint32_t)min(h.windowSize, (uint64_t)kBlockSizeMax);
    const bool jumping = kEnqueueLists && isJumpFrame(jumpBases, fi, f.dstSize);
    uint32_t pos       = h.headerEnd;
    auto corrupt       = [&]() {
        writeFinalStatus(statuses, fi, ZstdFrameStatus::corruption, f, failure);
    };
    if (srcSize - pos < 3) {
        corrupt();
        return true;
    }
    const uint32_t bh0   = loadLE24(src + pos);
    const bool isLast0   = (bh0 & 1u) != 0;
    const uint32_t type0 = (bh0 >> 1) & 3u;
    const uint32_t size0 = bh0 >> 3;
    if (type0 == 3u) {
        corrupt();
        return true;
    }
    const uint32_t cSize0 = type0 == 1u ? 1u : size0;
    if (cSize0 > srcSize - (pos + 3)) {
        corrupt();
        return true;
    }
    if (blockBudget == 0) {
        fallback();
        return true;
    }
    if (type0 == kBlockCompressed && size0 > blockMax) {
        corrupt();
        return true;
    }
    pos += 3;
    const ScanHeaderEntry he0{ pos, cSize0, size0, (uint8_t)type0 };
    pos += cSize0;
    if (isLast0) {
        ParsedBlock pb;
        if (!parseBlockLocal<kEnqueueLists>(src, fi, blockMax, he0, norm, pb)
            || pb.needsTree || minBlockOutput(pb) > f.dstSize) {
            corrupt();
            return true;
        }
        uint64_t needSlots = 0;
        if (pb.setsSeq) {
            if (pb.rawMode[0] == kModeRepeat || pb.rawMode[1] == kModeRepeat
                || pb.rawMode[2] == kModeRepeat) {
                corrupt();
                return true;
            }
            pb.desc.seqStart    = 0;
            uint64_t stageBytes = 0;
            if (jumping && !pb.desc.placed
                && (pb.desc.litType == kLitCompressed
                    || pb.desc.litType == kLitTreeless)) {
                stageBytes = pb.desc.litSize;
            }
            needSlots = (uint64_t)pb.nbSeq + ((stageBytes + 7u) >> 3);
        }
        if (h.checksum) {
            if (srcSize - pos < 4) {
                corrupt();
                return true;
            }
            pos += 4;
        }
        if (pos != srcSize) {
            fallback();
            return true;
        }
        pl.blocks_d[blockBase] = pb.desc;
        if constexpr (kEnqueueLists) {
            enqBase   = blockBase;
            enqCount  = 1;
            enqPacked = packEnqFlags(pb);
        }
        pl.seqBase_d[fi] = needSlots;
        pl.scans_d[fi]   = FrameScan{ 1, blockMax };
        statuses[fi]     = (uint32_t)ZstdFrameStatus::ok;
        return true;
    }
    if (!packedMode) {
        return false;
    }

    ScanHeaderEntry localHdr[kInlineMaxBlocks];
    localHdr[0]       = he0;
    uint32_t count    = 1;
    uint32_t chainErr = 0; // 0=none, 1=corrupt, 2=fallback
    bool done         = false;
#pragma unroll
    for (uint32_t k = 1; k < kInlineMaxBlocks; ++k) {
        if (srcSize - pos < 3) {
            chainErr = 1;
            break;
        }
        const uint32_t bh   = loadLE24(src + pos);
        const bool isLast   = (bh & 1u) != 0;
        const uint32_t type = (bh >> 1) & 3u;
        const uint32_t size = bh >> 3;
        pos += 3;
        if (type == 3u) {
            chainErr = 1;
            break;
        }
        const uint32_t cSize = type == 1u ? 1u : size;
        if (cSize > srcSize - pos) {
            chainErr = 1;
            break;
        }
        if (k == blockBudget) {
            chainErr = 2;
            break;
        }
        if (type == kBlockCompressed && size > blockMax) {
            chainErr = 1;
            break;
        }
        localHdr[k] = ScanHeaderEntry{ pos, cSize, size, (uint8_t)type };
        pos += cSize;
        count = k + 1;
        if (isLast) {
            done = true;
            break;
        }
    }
    if (!done && chainErr == 0) {
        return false;
    }

    bool hasTree        = false;
    uint32_t lastTree   = 0;
    bool hasSeqTables   = false;
    TableSource last[3] = {};
    uint64_t minOut     = 0;
    uint64_t seqUsed    = 0;
    uint64_t stageUsed  = 0;
    uint32_t packed     = 0;
    for (uint32_t k = 0; k < count; ++k) {
        ParsedBlock pb;
        if (!parseBlockLocal<kEnqueueLists>(
                    src, fi, blockMax, localHdr[k], norm, pb)) {
            corrupt();
            return true;
        }
        minOut += minBlockOutput(pb);
        if (minOut > f.dstSize) {
            corrupt();
            return true;
        }
        if (pb.setsTree) {
            lastTree = pb.treeOff;
            hasTree  = true;
        } else if (pb.needsTree) {
            if (!hasTree) {
                corrupt();
                return true;
            }
            pb.desc.hufTreeOff = lastTree;
        }
        if (pb.setsSeq) {
            for (int t = 0; t < 3; ++t) {
                if (pb.rawMode[t] == kModeRepeat) {
                    if (!hasSeqTables) {
                        corrupt();
                        return true;
                    }
                    pb.desc.mode[t]      = last[t].mode;
                    pb.desc.tableLog[t]  = last[t].log;
                    pb.desc.descOrRep[t] = last[t].desc;
                } else {
                    last[t] = pb.table[t];
                }
            }
            hasSeqTables     = true;
            pb.desc.seqStart = (uint32_t)seqUsed;
            seqUsed += pb.nbSeq;
            if (jumping && !pb.desc.placed
                && (pb.desc.litType == kLitCompressed
                    || pb.desc.litType == kLitTreeless)) {
                stageUsed += pb.desc.litSize;
            }
        }
        pl.blocks_d[blockBase + k] = pb.desc;
        if constexpr (kEnqueueLists) {
            packed |= packEnqFlags(pb) << (k * 8u);
        }
    }
    if (chainErr != 0) {
        if (chainErr == 1) {
            corrupt();
        } else {
            fallback();
        }
        return true;
    }
    if (h.checksum) {
        if (srcSize - pos < 4) {
            corrupt();
            return true;
        }
        pos += 4;
    }
    if (pos != srcSize) {
        fallback();
        return true;
    }
    if constexpr (kEnqueueLists) {
        enqBase   = blockBase;
        enqCount  = count;
        enqPacked = packed;
    }
    pl.seqBase_d[fi] = seqUsed + ((stageUsed + 7u) >> 3);
    pl.scans_d[fi]   = FrameScan{ count, blockMax };
    statuses[fi]     = (uint32_t)ZstdFrameStatus::ok;
    return true;
}

/**
 * Walks one multi-block frame cooperatively on one warp. Lane 0 walks the
 * ordered 3-byte block headers in 32-block chunks; all 32 lanes parse block
 * descriptors in parallel and resolve tree/table repeats, sequence budgets,
 * and first-error precedence with warp scans.
 */
template <bool kEnqueueLists>
__device__ void scanFrameWarp(
        const ZstdFrame& f,
        uint32_t fi,
        const Pipeline& pl,
        const uint32_t* jumpBases,
        uint32_t* statuses,
        FailureOutputs failure,
        ScanHeaderEntry* hdr,
        int16_t* norm,
        int lane)
{
    using W            = WarpOps<kWarpSize>;
    const auto corrupt = [&]() {
        writeFinalStatus(statuses, fi, ZstdFrameStatus::corruption, f, failure);
    };
    const auto fallback = [&]() {
        statuses[fi] = kStatusFallback;
        pl.fallback_d[atomicAdd(&pl.counters_d[kCountFallback], 1u)] = fi;
    };

    uint32_t pos      = 0;
    uint32_t blockMax = 0;
    uint32_t checksum = 0;
    if (lane == 0) {
        const FrameHeader h = parseFrameHeader(f);
        pos                 = h.headerEnd;
        blockMax = (uint32_t)min(h.windowSize, (uint64_t)kBlockSizeMax);
        checksum = h.checksum ? 1u : 0u;
    }
    pos      = W::shfl(pos, 0);
    blockMax = W::shfl(blockMax, 0);
    checksum = W::shfl(checksum, 0);

    const uint8_t* const src   = f.src_d;
    const uint32_t srcSize     = (uint32_t)f.srcSize;
    const uint32_t blockBase   = pl.blockBase_d[fi];
    const uint32_t blockBudget = pl.blockBase_d[fi + 1] - blockBase;
    const bool jumping = kEnqueueLists && isJumpFrame(jumpBases, fi, f.dstSize);
    BlockDesc* const blocks  = pl.blocks_d + blockBase;
    const uint32_t priorMask = (1u << lane) - 1u;

    bool carryHasTree    = false;
    uint32_t carryTree   = 0;
    bool carryHasSeq     = false;
    TableSource carry[3] = {};
    uint32_t carryMinOut = 0;
    uint64_t carrySeq    = 0;
    uint64_t carryStage  = 0;

    for (uint32_t chunkBase = 0;; chunkBase += kWarpSize) {
        uint32_t count    = 0;
        uint32_t chainErr = 0; // 0=none, 1=corrupt, 2=fallback
        uint32_t done     = 0;
        if (lane == 0) {
            for (uint32_t k = 0; k < kWarpSize; ++k) {
                if (srcSize - pos < 3) {
                    chainErr = 1;
                    break;
                }
                const uint32_t bh   = loadLE24(src + pos);
                const bool isLast   = (bh & 1u) != 0;
                const uint32_t type = (bh >> 1) & 3u;
                const uint32_t size = bh >> 3;
                pos += 3;
                if (type == 3u) {
                    chainErr = 1;
                    break;
                }
                const uint32_t cSize = type == 1u ? 1u : size;
                if (cSize > srcSize - pos) {
                    chainErr = 1;
                    break;
                }
                if (chunkBase + k == blockBudget) {
                    chainErr = 2;
                    break;
                }
                if (type == kBlockCompressed && size > blockMax) {
                    chainErr = 1;
                    break;
                }
                hdr[k] = ScanHeaderEntry{ pos, cSize, size, (uint8_t)type };
                pos += cSize;
                count = k + 1;
                if (isLast) {
                    done = 1;
                    break;
                }
            }
        }
        W::sync();
        count    = W::shfl(count, 0);
        chainErr = W::shfl(chainErr, 0);
        done     = W::shfl(done, 0);
        pos      = W::shfl(pos, 0);

        ParsedBlock pb{};
        uint32_t localErr = 0;
        if ((uint32_t)lane < count) {
            if (!parseBlockLocal<kEnqueueLists>(
                        src, fi, blockMax, hdr[lane], norm, pb)) {
                localErr    = 1;
                pb.setsTree = 0;
                pb.setsSeq  = 0;
                pb.nbSeq    = 0;
            }
        }

        // Resolve Huffman tree carry across blocks in this chunk.
        const uint32_t mTree = W::ballot(pb.setsTree != 0);
        const uint32_t pTree = mTree & priorMask;
        const bool hasTree   = pTree != 0 || carryHasTree;
        const int srcTree    = pTree ? (31 - __clz(pTree)) : 0;
        const uint32_t shTr  = W::shfl(pb.treeOff, srcTree);
        const uint32_t rTree = pTree ? shTr : carryTree;
        if (pb.needsTree && localErr == 0) {
            if (!hasTree) {
                localErr = 1;
            } else {
                pb.desc.hufTreeOff = rTree;
            }
        }

        // Resolve FSE repeat-table carries across blocks in this chunk.
        const uint32_t mSeq = W::ballot(pb.setsSeq != 0);
        const bool hasSeq   = (mSeq & priorMask) != 0 || carryHasSeq;
        for (int t = 0; t < 3; ++t) {
            const uint32_t mT =
                    W::ballot(pb.setsSeq && pb.rawMode[t] != kModeRepeat);
            const uint32_t pT     = mT & priorMask;
            const int srcT        = pT ? (31 - __clz(pT)) : 0;
            const TableSource shT = shflTableSource(pb.table[t], srcT);
            const TableSource res = pT ? shT : carry[t];
            if (pb.setsSeq && pb.rawMode[t] == kModeRepeat && localErr == 0) {
                if (!hasSeq) {
                    localErr = 1;
                } else {
                    pb.desc.mode[t]      = res.mode;
                    pb.desc.tableLog[t]  = res.log;
                    pb.desc.descOrRep[t] = res.desc;
                }
            }
            if (mT != 0) {
                carry[t] = shflTableSource(pb.table[t], 31 - __clz(mT));
            }
        }

        const bool valid = (uint32_t)lane < count;
        // The validated prefix is below kPipelineMaxFrame. One chunk adds
        // at most 32 blocks with 21-bit sizes, so the sum fits in 32 bits.
        const uint32_t inclMinOut = W::inclusiveSum(
                valid && localErr == 0 ? minBlockOutput(pb) : 0u, lane);
        if (localErr == 0 && carryMinOut + inclMinOut > f.dstSize) {
            localErr = 1;
        }

        // Lowest failing block index decides corruption vs fallback.
        const uint32_t mErr =
                W::ballot((uint32_t)lane < count && localErr != 0);
        const uint32_t firstErr =
                mErr ? W::shfl(localErr, W::ffs(mErr) - 1) : chainErr;
        if (firstErr != 0) {
            if (lane == 0) {
                if (firstErr == 1) {
                    corrupt();
                } else {
                    fallback();
                }
            }
            return;
        }

        // The output bound limits every sequence prefix before any work is
        // enqueued. Each sequence produces at least three bytes.
        const uint32_t inclSeq   = W::inclusiveSum(pb.nbSeq, lane);
        pb.desc.seqStart         = (uint32_t)(carrySeq + inclSeq - pb.nbSeq);
        const uint32_t laneStage = (jumping && pb.setsSeq && !pb.desc.placed
                                    && (pb.desc.litType == kLitCompressed
                                        || pb.desc.litType == kLitTreeless))
                ? pb.desc.litSize
                : 0u;
        const uint32_t inclStage = W::inclusiveSum(laneStage, lane);
        if (valid) {
            blocks[chunkBase + (uint32_t)lane] = pb.desc;
        }
        if constexpr (kEnqueueLists) {
            const uint32_t gb = blockBase + chunkBase + (uint32_t)lane;
            warpEnqueueBlock(
                    pl.litBlocks_d,
                    &pl.counters_d[kCountLitBlocks],
                    valid && pb.enqLit,
                    gb,
                    false,
                    pl.totalBlocks,
                    lane);
            warpEnqueueBlock(
                    pl.seqBlocks_d,
                    &pl.counters_d[kCountLongSeq],
                    valid && pb.enqLongSeq,
                    gb,
                    false,
                    pl.totalBlocks,
                    lane);
            warpEnqueueBlock(
                    pl.placeBlocks_d,
                    &pl.counters_d[kCountMedSeq],
                    valid && pb.enqMedSeq,
                    gb,
                    true,
                    pl.totalBlocks,
                    lane);
            warpEnqueueBlock(
                    pl.seqBlocks_d,
                    &pl.counters_d[kCountShortSeq],
                    valid && pb.enqShortSeq,
                    gb,
                    true,
                    pl.totalBlocks,
                    lane);
            warpEnqueueBlock(
                    pl.placeBlocks_d,
                    &pl.counters_d[kCountPlaceBlocks],
                    valid && pb.enqPlace,
                    gb,
                    false,
                    pl.totalBlocks,
                    lane);
            warpEnqueueBlock(
                    pl.hufBlocks_d,
                    &pl.counters_d[kCountLongHuf],
                    valid && pb.enqLongHuf,
                    gb,
                    false,
                    pl.totalBlocks,
                    lane);
            warpEnqueueBlock(
                    pl.litBlocks_d,
                    &pl.counters_d[kCountMedHuf],
                    valid && pb.enqMedHuf,
                    gb,
                    true,
                    pl.totalBlocks,
                    lane);
            warpEnqueueBlock(
                    pl.hufBlocks_d,
                    &pl.counters_d[kCountHufBlocks],
                    valid && pb.enqShortHuf,
                    gb,
                    true,
                    pl.totalBlocks,
                    lane);
        }

        const uint64_t totalSeq =
                carrySeq + (uint64_t)W::shfl(inclSeq, kWarpSize - 1);
        const uint64_t totalStage =
                carryStage + (uint64_t)W::shfl(inclStage, kWarpSize - 1);
        if (done != 0) {
            if (lane == 0) {
                if (checksum != 0 && srcSize - pos < 4) {
                    corrupt();
                } else {
                    if (checksum != 0) {
                        pos += 4;
                    }
                    if (pos != srcSize) {
                        fallback();
                    } else {
                        pl.seqBase_d[fi] = totalSeq + ((totalStage + 7u) >> 3);
                        pl.scans_d[fi] =
                                FrameScan{ chunkBase + count, blockMax };
                        statuses[fi] = (uint32_t)ZstdFrameStatus::ok;
                    }
                }
            }
            return;
        }

        if (mTree != 0) {
            carryHasTree = true;
            carryTree    = W::shfl(pb.treeOff, 31 - __clz(mTree));
        }
        if (mSeq != 0) {
            carryHasSeq = true;
        }
        carryMinOut += W::shfl(inclMinOut, kWarpSize - 1);
        carrySeq   = totalSeq;
        carryStage = totalStage;
        W::sync();
    }
}

template <bool kEnqueueLists>
__global__ void __launch_bounds__(kWarpSize) scanFramesWarpKernel(
        const ZstdFrame* __restrict__ frames,
        uint32_t numFrames,
        Pipeline pl,
        const uint32_t* __restrict__ jumpBases,
        uint32_t* __restrict__ statuses,
        FailureOutputs failure)
{
    using W = WarpOps<kWarpSize>;
    __shared__ ScanHeaderEntry hdr[kWarpSize];
    int16_t norm[kMaxMLSymbol + 1];
    const int lane             = static_cast<int>(threadIdx.x);
    const bool packedMode      = numFrames >= (uint64_t)gridDim.x * 2u;
    const uint32_t maxSteps    = packedMode ? kInlineMaxBlocks : 1u;
    const uint64_t stripStride = (uint64_t)gridDim.x * kWarpSize;
    for (uint64_t strip = 0; strip < numFrames; strip += stripStride) {
        const uint64_t fi64 =
                strip + (uint64_t)blockIdx.x + (uint64_t)lane * gridDim.x;
        bool isMulti       = false;
        uint32_t enqBase   = 0;
        uint32_t enqCount  = 0;
        uint32_t enqPacked = 0;
        if (fi64 < numFrames) {
            const uint32_t fi = (uint32_t)fi64;
            isMulti           = !scanInlineOrDefer<kEnqueueLists>(
                    frames[fi],
                    fi,
                    pl,
                    jumpBases,
                    statuses,
                    failure,
                    norm,
                    packedMode,
                    enqBase,
                    enqCount,
                    enqPacked);
        }
        if constexpr (kEnqueueLists) {
            for (uint32_t step = 0; step < maxSteps; ++step) {
                const bool active = step < enqCount;
                if (!W::any(active)) {
                    break;
                }
                const uint32_t flags = (enqPacked >> (step * 8u)) & 0xFFu;
                const uint32_t gb    = enqBase + step;
                warpEnqueueBlock(
                        pl.litBlocks_d,
                        &pl.counters_d[kCountLitBlocks],
                        active && ((flags & kEnqLit) != 0),
                        gb,
                        false,
                        pl.totalBlocks,
                        lane);
                warpEnqueueBlock(
                        pl.seqBlocks_d,
                        &pl.counters_d[kCountLongSeq],
                        active && ((flags & kEnqLongSeq) != 0),
                        gb,
                        false,
                        pl.totalBlocks,
                        lane);
                warpEnqueueBlock(
                        pl.placeBlocks_d,
                        &pl.counters_d[kCountMedSeq],
                        active && ((flags & kEnqMedSeq) != 0),
                        gb,
                        true,
                        pl.totalBlocks,
                        lane);
                warpEnqueueBlock(
                        pl.seqBlocks_d,
                        &pl.counters_d[kCountShortSeq],
                        active && ((flags & kEnqShortSeq) != 0),
                        gb,
                        true,
                        pl.totalBlocks,
                        lane);
                warpEnqueueBlock(
                        pl.placeBlocks_d,
                        &pl.counters_d[kCountPlaceBlocks],
                        active && ((flags & kEnqPlace) != 0),
                        gb,
                        false,
                        pl.totalBlocks,
                        lane);
                warpEnqueueBlock(
                        pl.hufBlocks_d,
                        &pl.counters_d[kCountLongHuf],
                        active && ((flags & kEnqLongHuf) != 0),
                        gb,
                        false,
                        pl.totalBlocks,
                        lane);
                warpEnqueueBlock(
                        pl.litBlocks_d,
                        &pl.counters_d[kCountMedHuf],
                        active && ((flags & kEnqMedHuf) != 0),
                        gb,
                        true,
                        pl.totalBlocks,
                        lane);
                warpEnqueueBlock(
                        pl.hufBlocks_d,
                        &pl.counters_d[kCountHufBlocks],
                        active && ((flags & kEnqShortHuf) != 0),
                        gb,
                        true,
                        pl.totalBlocks,
                        lane);
            }
        }
        uint32_t multiMask = W::ballot(isMulti);
        while (multiMask != 0) {
            const int j        = W::ffs(multiMask) - 1;
            const uint32_t mfi = W::shfl((uint32_t)fi64, j);
            scanFrameWarp<kEnqueueLists>(
                    frames[mfi],
                    mfi,
                    pl,
                    jumpBases,
                    statuses,
                    failure,
                    hdr,
                    norm,
                    lane);
            W::sync();
            multiMask &= multiMask - 1;
        }
    }
}

constexpr uint32_t kBaseThreads = 1024;

/**
 * Writes the block base and, when pointer jumping is enabled, the jump base of
 * every frame, plus the totals at index @p numFrames. One CTA: each thread
 * sums the budgets of a run of frames, the CTA scans the run sums, and each
 * thread writes the bases of its run.
 */
__global__ void __launch_bounds__(kBaseThreads) frameBasesKernel(
        const ZstdFrame* __restrict__ frames,
        uint32_t numFrames,
        Pipeline pl,
        uint32_t* __restrict__ jumpBases,
        uint32_t jumpPositions,
        uint64_t jumpMinBytes)
{
    __shared__ uint64_t blockSums[kBaseThreads];
    __shared__ uint64_t jumpSums[kBaseThreads];
    const uint32_t t   = threadIdx.x;
    const uint32_t run = static_cast<uint32_t>(
            ((uint64_t)numFrames + kBaseThreads - 1) / kBaseThreads);
    const uint32_t first = min(numFrames, t * run);
    const uint32_t end =
            (uint32_t)min((uint64_t)numFrames, (uint64_t)first + run);
    const bool doJump = jumpBases != nullptr;
    uint64_t blocks   = 0;
    uint64_t jpos     = 0;
    for (uint32_t i = first; i < end; ++i) {
        const uint64_t ds = frames[i].dstSize;
        blocks += blockBudgetFor(ds);
        if (doJump) {
            jpos += jumpPositionsOfFrame(ds, jumpMinBytes);
        }
    }
    blockSums[t] = blocks;
    if (doJump) {
        jumpSums[t] = jpos;
    }
    __syncthreads();
    for (uint32_t d = 1; d < kBaseThreads; d <<= 1) {
        const uint64_t blocksBefore = t >= d ? blockSums[t - d] : 0;
        const uint64_t jumpBefore   = (doJump && t >= d) ? jumpSums[t - d] : 0;
        __syncthreads();
        blockSums[t] += blocksBefore;
        if (doJump) {
            jumpSums[t] += jumpBefore;
        }
        __syncthreads();
    }
    // A block base above kMaxTotalBlocks saturates, so it never wraps around
    // into the blocks of another frame.
    const auto blockBase = [](uint64_t v) {
        return (uint32_t)min(v, kMaxTotalBlocks);
    };
    blocks = blockSums[t] - blocks;
    jpos   = doJump ? (jumpSums[t] - jpos) : 0;
    for (uint32_t i = first; i < end; ++i) {
        const uint64_t ds = frames[i].dstSize;
        pl.blockBase_d[i] = blockBase(blocks);
        blocks += blockBudgetFor(ds);
        if (doJump) {
            jumpBases[i] = (uint32_t)min(jpos, (uint64_t)jumpPositions);
            jpos += jumpPositionsOfFrame(ds, jumpMinBytes);
        }
    }
    if (t == kBaseThreads - 1) {
        pl.blockBase_d[numFrames] = blockBase(blockSums[t]);
        if (doJump) {
            jumpBases[numFrames] =
                    (uint32_t)min(jumpSums[t], (uint64_t)jumpPositions);
        }
    }
}

/**
 * Packs exact per-frame sequence and staged-literal slots across `pl.seqs_d`
 * after `scanFramesWarpKernel`. Pack frames in index order. A frame larger
 * than the whole pool falls back without reserving slots. Other frames
 * advance the prefix even if their slots do not fit after earlier frames.
 * Frames without space fall back to `decodeFramesWarpKernel`.
 */
__global__ void __launch_bounds__(kBaseThreads) seqBasesKernel(
        uint32_t numFrames,
        Pipeline pl,
        uint32_t* __restrict__ statuses)
{
    __shared__ uint64_t seqSums[kBaseThreads];
    const uint32_t t   = threadIdx.x;
    const uint32_t run = static_cast<uint32_t>(
            ((uint64_t)numFrames + kBaseThreads - 1) / kBaseThreads);
    const uint32_t first = min(numFrames, t * run);
    const uint32_t end =
            (uint32_t)min((uint64_t)numFrames, (uint64_t)first + run);
    uint64_t mine = 0;
    for (uint32_t i = first; i < end; ++i) {
        uint64_t need = 0;
        if (statuses[i] == (uint32_t)ZstdFrameStatus::ok) {
            need = pl.seqBase_d[i];
            if (need > pl.totalSeqs) {
                statuses[i] = kStatusFallback;
                pl.fallback_d[atomicAdd(&pl.counters_d[kCountFallback], 1u)] =
                        i;
                pl.seqBase_d[i] = 0;
                need            = 0;
            }
        } else {
            pl.seqBase_d[i] = 0;
        }
        mine += need;
    }
    seqSums[t] = mine;
    __syncthreads();
    for (uint32_t d = 1; d < kBaseThreads; d <<= 1) {
        const uint64_t before = t >= d ? seqSums[t - d] : 0;
        __syncthreads();
        seqSums[t] += before;
        __syncthreads();
    }
    uint64_t pos  = seqSums[t] - mine;
    bool accepted = false;
    for (uint32_t i = first; i < end; ++i) {
        const uint64_t need = pl.seqBase_d[i];
        pl.seqBase_d[i]     = min(pos, pl.totalSeqs);
        if (need != 0 && (pos > pl.totalSeqs || need > pl.totalSeqs - pos)) {
            statuses[i] = kStatusFallback;
            pl.fallback_d[atomicAdd(&pl.counters_d[kCountFallback], 1u)] = i;
        } else if (need != 0) {
            accepted = true;
        }
        pos += need;
    }
    if (t == kBaseThreads - 1) {
        pl.seqBase_d[numFrames] = min(seqSums[t], pl.totalSeqs);
    }
    const bool anyAcceptedSeq = __syncthreads_or(accepted) != 0;
    if (t == 0 && !anyAcceptedSeq) {
        pl.counters_d[kCountLongSeq]  = 0;
        pl.counters_d[kCountMedSeq]   = 0;
        pl.counters_d[kCountShortSeq] = 0;
    }
}

/// A long work list uses one lane per block. Limit the number of lanes
/// so that several sets of tables fit on each SM.
constexpr int kSeqLanes = 8;

/// Cap the number of wide tables by the number of SMs on the device.
constexpr uint32_t kWideBlocksPerSM = 4;

/// 16-bit FSE cells of one lane (buildFseTableX): LL, then OF, then ML, each
/// at its largest size.
constexpr int kLaneLLCells    = 1 << kMaxLLTableLog;
constexpr int kLaneOFCells    = 1 << kMaxOFTableLog;
constexpr int kLaneMLCells    = 1 << kMaxMLTableLog;
constexpr int kLaneTableCells = kLaneLLCells + kLaneOFCells + kLaneMLCells;

/// Literal and match length codes in shared memory: the lanes index them
/// with different symbols, which constant memory would serialize.
struct SeqCodeTables {
    uint32_t ll[kMaxLLSymbol + 1];
    uint32_t ml[kMaxMLSymbol + 1];
};

constexpr size_t kSeqKernelCodeBytes = (sizeof(SeqCodeTables) + 15) / 16 * 16;
static_assert(kSeqKernelCodeBytes % alignof(uint32_t) == 0);
static_assert((kLaneLLCells * sizeof(uint16_t)) % alignof(uint32_t) == 0);
static_assert((kLaneOFCells * sizeof(uint16_t)) % alignof(uint32_t) == 0);
static_assert((kLaneTableCells * sizeof(uint16_t)) % alignof(uint32_t) == 0);

__host__ __device__ constexpr size_t seqKernelSmemBytes(int lanes)
{
    return kSeqKernelCodeBytes
            + (size_t)lanes * kLaneTableCells * sizeof(uint16_t);
}

/// Precomputed 16-bit FSE tables for Zstd predefined sequence distributions
/// (matches buildDefaultTableX bit-for-bit).
alignas(4) __constant__ const uint16_t kLLDefaultTableX[64] = {
    0x0100u, 0x0140u, 0x00c1u, 0x0083u, 0x0084u, 0x0086u, 0x0087u, 0x0089u,
    0x008au, 0x008cu, 0x004eu, 0x0090u, 0x0092u, 0x0093u, 0x0095u, 0x0096u,
    0x0098u, 0x00d9u, 0x009au, 0x005bu, 0x005du, 0x005fu, 0x0180u, 0x0101u,
    0x0082u, 0x00c4u, 0x0085u, 0x00c7u, 0x0088u, 0x00cau, 0x008bu, 0x004du,
    0x00d0u, 0x0091u, 0x00d3u, 0x0094u, 0x00d6u, 0x0097u, 0x0119u, 0x0159u,
    0x00dau, 0x005cu, 0x005eu, 0x01c0u, 0x0141u, 0x00c2u, 0x00c3u, 0x00c5u,
    0x00c6u, 0x00c8u, 0x00c9u, 0x00cbu, 0x00ccu, 0x004fu, 0x00d1u, 0x00d2u,
    0x00d4u, 0x00d5u, 0x00d7u, 0x00d8u, 0x0063u, 0x0062u, 0x0061u, 0x0060u,
};
alignas(4) __constant__ const uint16_t kMLDefaultTableX[64] = {
    0x0040u, 0x0101u, 0x00c2u, 0x0083u, 0x0085u, 0x0086u, 0x0088u, 0x004au,
    0x004du, 0x0050u, 0x0053u, 0x0056u, 0x0059u, 0x005cu, 0x005fu, 0x0061u,
    0x0063u, 0x0065u, 0x0067u, 0x0069u, 0x006bu, 0x006du, 0x0141u, 0x0102u,
    0x00c3u, 0x0084u, 0x00c6u, 0x0087u, 0x0049u, 0x004cu, 0x004fu, 0x0052u,
    0x0055u, 0x0058u, 0x005bu, 0x005eu, 0x0060u, 0x0062u, 0x0064u, 0x0066u,
    0x0068u, 0x006au, 0x006cu, 0x0181u, 0x01c1u, 0x0142u, 0x00c4u, 0x00c5u,
    0x00c7u, 0x00c8u, 0x004bu, 0x004eu, 0x0051u, 0x0054u, 0x0057u, 0x005au,
    0x005du, 0x0074u, 0x0073u, 0x0072u, 0x0071u, 0x0070u, 0x006fu, 0x006eu,
};
alignas(4) __constant__ const uint16_t kOFDefaultTableX[32] = {
    0x0040u, 0x0086u, 0x0049u, 0x004fu, 0x0055u, 0x0043u, 0x0087u, 0x004cu,
    0x0052u, 0x0057u, 0x0045u, 0x0088u, 0x004eu, 0x0054u, 0x0042u, 0x00c7u,
    0x004bu, 0x0051u, 0x0056u, 0x0044u, 0x00c8u, 0x004du, 0x0053u, 0x0041u,
    0x00c6u, 0x004au, 0x0050u, 0x005cu, 0x005bu, 0x005au, 0x0059u, 0x0058u,
};

static_assert(__alignof__(kLLDefaultTableX) >= alignof(uint32_t));
static_assert(__alignof__(kMLDefaultTableX) >= alignof(uint32_t));
static_assert(__alignof__(kOFDefaultTableX) >= alignof(uint32_t));

/// Builds one lane's table of @p kind from @p ts. The scan checked the
/// description, so a compressed description decodes. @returns the table log.
__device__ int buildLaneTable(
        uint16_t* table,
        const TableSource& ts,
        SeqKind kind,
        int maxSymbol,
        int maxLog,
        const uint8_t* frameSrc,
        uint32_t end,
        int16_t* norm,
        uint16_t* symbolNext)
{
    if (ts.mode == kModePredefined) {
        const uint16_t* src;
        int log;
        if (kind == SeqKind::literalLength) {
            src = kLLDefaultTableX;
            log = 6;
        } else if (kind == SeqKind::matchLength) {
            src = kMLDefaultTableX;
            log = 6;
        } else {
            src = kOFDefaultTableX;
            log = 5;
        }
        auto* const tbl =
                static_cast<uint16_t*>(__builtin_assume_aligned(table, 4));
        const auto* const entries =
                static_cast<const uint16_t*>(__builtin_assume_aligned(src, 4));
#pragma unroll 4
        for (int i = 0; i < (1 << log); i += 2) {
            tbl[i]     = entries[i];
            tbl[i + 1] = entries[i + 1];
        }
        return log;
    }
    if (ts.mode == kModeRle) {
        table[0] = (uint16_t)((1u << 6) | ts.desc);
        return 0;
    }
    int lastSymbol = 0;
    int log        = 0;
    readNCount(
            frameSrc + ts.desc,
            end - ts.desc,
            norm,
            maxSymbol,
            maxLog,
            &lastSymbol,
            &log);
    buildFseTableX(table, norm, lastSymbol, log, symbolNext);
    return log;
}

/// Next state from a 16-bit cell and the state bits (see buildFseTableX).
__device__ __forceinline__ uint32_t
nextFseState(uint32_t x, uint32_t nbBits, uint32_t log, uint32_t bits)
{
    return (x << nbBits) - (1u << log) + bits;
}

/**
 * Decodes the @p nbSeq sequences of the bitstream at [@p seq, @p seq +
 * @p seqSize) on one lane and passes each to @p sink(i, ll, ml, offset).
 * @p rep holds the starting repeat offsets and receives the final offsets.
 * With kTagged, the starting offsets can be tagged. Derived offsets keep
 * their tags. Otherwise, @p rep must hold resolved offsets.
 * [@p lo, @p hi) is the readable frame source.
 *
 * @returns false if the bitstream is not exactly consumed or an offset
 * reaches kRepTag. With kTagged, the limit applies only to explicit offsets.
 * The execution checks the sizes and offsets.
 */
template <bool kTagged = true, typename Sink>
__device__ __forceinline__ bool decodeLaneSequences(
        const uint8_t* seq,
        uint32_t seqSize,
        const uint8_t* lo,
        const uint8_t* hi,
        uint32_t nbSeq,
        const uint16_t* llT,
        const uint16_t* ofT,
        const uint16_t* mlT,
        const int logs[3],
        const SeqCodeTables& codes,
        uint32_t rep[3],
        Sink&& sink)
{
    SeqBitReader br;
    if (!br.init(seq, seqSize, lo, hi)) {
        return false;
    }
    const uint32_t llLog = (uint32_t)logs[0];
    const uint32_t ofLog = (uint32_t)logs[1];
    const uint32_t mlLog = (uint32_t)logs[2];
    uint32_t llState;
    uint32_t ofState;
    uint32_t mlState;
    {
        const uint32_t v = br.read(llLog + ofLog + mlLog);
        llState          = v >> (ofLog + mlLog);
        ofState          = (v >> mlLog) & ((1u << ofLog) - 1);
        mlState          = v & ((1u << mlLog) - 1);
        br.refill();
    }
    uint32_t rep0  = rep[0];
    uint32_t rep1  = rep[1];
    uint32_t rep2  = rep[2];
    bool farOffset = false;
    for (uint32_t i = 0; i < nbSeq; ++i) {
        const uint32_t llc    = llT[llState];
        const uint32_t mlc    = mlT[mlState];
        const uint32_t ofc    = ofT[ofState];
        const uint32_t llCode = codes.ll[llc & 63];
        const uint32_t mlCode = codes.ml[mlc & 63];
        const uint32_t ofBits = ofc & 63;
        const uint32_t mlBits = mlCode >> 24;
        const uint32_t llBits = llCode >> 24;

        const uint32_t offsetValue = (1u << ofBits) + br.read(ofBits);
        const uint32_t ml          = (mlCode & 0xFFFFFF) + br.read(mlBits);
        if (ofBits + mlBits + llBits > 31) {
            br.refill();
        }
        const uint32_t ll = (llCode & 0xFFFFFF) + br.read(llBits);

        // Repeat offsets with selects: the lanes of a warp take different
        // paths, which branches would serialize.
        const bool literal = offsetValue > 3;
        const uint32_t idx = offsetValue - 1 + (ll == 0 ? 1 : 0);
        const uint32_t rep0m1 =
                kTagged && (rep0 & kRepTag) != 0 ? rep0 + 1 : rep0 - 1;
        const uint32_t repV = idx == 1 ? rep1 : (idx == 2 ? rep2 : rep0m1);
        const uint32_t offset =
                literal ? offsetValue - 3 : (idx == 0 ? rep0 : repV);
        farOffset = farOffset || ((!kTagged || literal) && offset >= kRepTag);
        const bool shift2 = literal || idx >= 2;
        const bool shift1 = literal || idx >= 1;
        rep2              = shift2 ? rep1 : rep2;
        rep1              = shift1 ? rep0 : rep1;
        rep0              = offset;

        // The last sequence reads no state bits; its next states go unused.
        const uint32_t llx = llc >> 6;
        const uint32_t mlx = mlc >> 6;
        const uint32_t ofx = ofc >> 6;
        const uint32_t nl  = llLog - (uint32_t)highbit32(llx);
        const uint32_t nm  = mlLog - (uint32_t)highbit32(mlx);
        const uint32_t no  = ofLog - (uint32_t)highbit32(ofx);
        const uint32_t v   = br.read(i + 1 < nbSeq ? nl + nm + no : 0);
        llState            = nextFseState(llx, nl, llLog, v >> (nm + no));
        mlState = nextFseState(mlx, nm, mlLog, (v >> no) & ((1u << nm) - 1));
        ofState = nextFseState(ofx, no, ofLog, v & ((1u << no) - 1));
        br.refill();
        sink(i, ll, ml, offset);
    }
    rep[0] = rep0;
    rep[1] = rep1;
    rep[2] = rep2;
    return !farOffset && br.exactlyConsumed();
}

/**
 * Decodes the sequences of block @p b on one lane into @p out, and fills the
 * block's output size and final repeat offsets. Offsets that refer to the
 * block's starting history stay tagged (kRepTag); the execution resolves
 * them. @returns false on corruption.
 */
__device__ bool decodeLaneBlock(
        const ZstdFrame& f,
        BlockDesc& b,
        uint2* out,
        const uint16_t* llT,
        const uint16_t* ofT,
        const uint16_t* mlT,
        const int logs[3],
        const SeqCodeTables& codes,
        uint32_t blockMax)
{
    uint32_t rep[3] = { repTag(0), repTag(1), repTag(2) };
    // Saturates, so that a corrupt block cannot wrap the sum. The execution
    // checks the literal and match sizes of each sequence against the block.
    uint32_t matchBytes = 0;
    uint2* next         = out;
    const bool ok       = decodeLaneSequences(
            f.src_d + b.seqOff,
            b.seqSizeOrLitStageEnd,
            f.src_d,
            f.src_d + f.srcSize,
            b.nbSeq,
            llT,
            ofT,
            mlT,
            logs,
            codes,
            rep,
            // decodeLaneSequences passes i = 0, 1, ... in order, so next is
            // out + i.
            [&](uint32_t, uint32_t ll, uint32_t ml, uint32_t offset) {
                *next++    = packSequence(ll, ml, offset);
                matchBytes = min(matchBytes + ml, 1u << 30);
            });
    b.outSize      = b.litSize + matchBytes;
    b.descOrRep[0] = rep[0];
    b.descOrRep[1] = rep[1];
    b.descOrRep[2] = rep[2];
    return ok && matchBytes <= blockMax - b.litSize;
}

__device__ inline void decodeWideBlock(
        const ZstdFrame* frames,
        Pipeline pl,
        uint32_t* statuses,
        FailureOutputs failure,
        uint8_t* smem);

__global__ void __maxnreg__(80) decodeSeqBlocksKernel(
        const ZstdFrame* __restrict__ frames,
        Pipeline pl,
        uint32_t* __restrict__ statuses,
        FailureOutputs failure,
        uint32_t wideLimit)
{
    extern __shared__ __align__(16) uint8_t smem[];
    const uint32_t count     = seqWorkCount(pl.counters_d);
    const uint32_t longCount = pl.counters_d[kCountLongSeq];
    const uint32_t medCount  = pl.counters_d[kCountMedSeq];
    using W                  = WarpOps<kWarpSize>;
    // Use wide tables for short lists. For longer lists, give long streams
    // priority, then fill spare wide slots with medium streams. If long
    // streams alone exceed the cap, use compact tables for the whole list.
    const uint32_t wideCap = min(wideLimit, gridDim.x / 2);
    const uint32_t wide    = count <= wideLimit ? count
               : longCount <= wideCap ? min(longCount + medCount, wideCap)
                                      : 0;
    const uint64_t wave1End =
            (uint64_t)wide + (uint64_t)(gridDim.x - wide) * kSeqLanes;
    const bool isWide  = blockIdx.x < wide;
    const bool hasMore = count > wave1End;
    if (isWide) {
        decodeWideBlock(frames, pl, statuses, failure, smem);
        W::sync();
        // Wide and compact warps both claim work after the first wave.
        if (!hasMore) {
            return;
        }
    } else if (
            (uint64_t)wide + (uint64_t)(blockIdx.x - wide) * kSeqLanes
            >= count) {
        return;
    }
    SeqCodeTables& codes = *reinterpret_cast<SeqCodeTables*>(smem);
    for (int i = static_cast<int>(threadIdx.x); i <= kMaxLLSymbol;
         i += static_cast<int>(blockDim.x)) {
        codes.ll[i] = kLLCode[i];
    }
    for (int i = static_cast<int>(threadIdx.x); i <= kMaxMLSymbol;
         i += static_cast<int>(blockDim.x)) {
        codes.ml[i] = kMLCode[i];
    }
    __syncthreads();
    if (threadIdx.x >= kSeqLanes) {
        return;
    }
    uint16_t* const llT =
            reinterpret_cast<uint16_t*>(smem + kSeqKernelCodeBytes)
            + (size_t)threadIdx.x * kLaneTableCells;
    uint16_t* const ofT = llT + kLaneLLCells;
    uint16_t* const mlT = ofT + kLaneOFCells;
    int16_t norm[kMaxMLSymbol + 1];
    uint16_t symbolNext[kMaxMLSymbol + 1];
    const auto decodeCompact = [&](uint64_t w) {
        const uint32_t gb = seqBlockAt(pl, (uint32_t)w);
        const uint32_t fi = pl.blocks_d[gb].frame;
        if (!frameOkForBlock(statuses[fi])) {
            return;
        }
        const ZstdFrame f  = frames[fi];
        BlockDesc& b       = pl.blocks_d[gb];
        const uint32_t end = b.seqOff + b.seqSizeOrLitStageEnd;
        int logs[3];
        logs[0] = buildLaneTable(
                llT,
                TableSource{ b.mode[0], b.tableLog[0], b.descOrRep[0] },
                SeqKind::literalLength,
                kMaxLLSymbol,
                kMaxLLTableLog,
                f.src_d,
                end,
                norm,
                symbolNext);
        logs[1] = buildLaneTable(
                ofT,
                TableSource{ b.mode[1], b.tableLog[1], b.descOrRep[1] },
                SeqKind::offset,
                kMaxOFSymbol,
                kMaxOFTableLog,
                f.src_d,
                end,
                norm,
                symbolNext);
        logs[2] = buildLaneTable(
                mlT,
                TableSource{ b.mode[2], b.tableLog[2], b.descOrRep[2] },
                SeqKind::matchLength,
                kMaxMLSymbol,
                kMaxMLTableLog,
                f.src_d,
                end,
                norm,
                symbolNext);
        uint2* const out = pl.seqs_d + pl.seqBase_d[fi] + b.seqStart;
        if (!decodeLaneBlock(
                    f,
                    b,
                    out,
                    llT,
                    ofT,
                    mlT,
                    logs,
                    codes,
                    pl.scans_d[fi].blockSizeMax)) {
            writeFinalStatus(
                    statuses, fi, ZstdFrameStatus::corruption, f, failure);
        }
    };
    if (!isWide) {
        const uint64_t w = (uint64_t)wide
                + (uint64_t)(blockIdx.x - wide) * kSeqLanes + threadIdx.x;
        if (w < count) {
            decodeCompact(w);
        }
    }
    if (hasMore) {
        const auto mask        = W::laneGroup(0, kSeqLanes);
        const uint64_t batches = (count - wave1End + kSeqLanes - 1) / kSeqLanes;
        for (;;) {
            uint32_t batch = 0;
            if (threadIdx.x == 0) {
                batch = atomicAdd(&pl.counters_d[kCursorSeq], 1u);
            }
            batch = __shfl_sync(mask, batch, 0);
            if (batch >= batches) {
                break;
            }
            const uint64_t w =
                    wave1End + (uint64_t)batch * kSeqLanes + threadIdx.x;
            if (w < count) {
                decodeCompact(w);
            }
        }
    }
}

/// Computes block output offsets, checks block sizes against the frame, and
/// assigns disjoint staging slices for non-placed Huffman literals of jumping
/// frames at the end of each frame's `seqs_d` region.
///
/// `seqBasesKernel` reserves `seqUsed + ceil(stageUsed / 8)` 8-byte slots per
/// jumping frame, so staged literals in the tail never overlap decoded
/// sequences.
__global__ void prefixKernel(
        const ZstdFrame* __restrict__ frames,
        uint32_t numFrames,
        Pipeline pl,
        const uint32_t* __restrict__ jumpBases,
        uint32_t* __restrict__ statuses,
        FailureOutputs failure)
{
    for (uint32_t fi = blockIdx.x * blockDim.x + threadIdx.x; fi < numFrames;
         fi += gridDim.x * blockDim.x) {
        if (statuses[fi] != (uint32_t)ZstdFrameStatus::ok) {
            continue;
        }
        const FrameScan scan    = pl.scans_d[fi];
        BlockDesc* const blocks = pl.blocks_d + pl.blockBase_d[fi];
        const uint32_t dstSize  = (uint32_t)frames[fi].dstSize;
        const bool jumping      = isJumpFrame(jumpBases, fi, dstSize);
        uint32_t off            = 0;
        uint32_t stageUsed      = 0;
        uint64_t seqUsed        = 0;
        bool ok                 = true;
        for (uint32_t k = 0; k < scan.numBlocks && ok; ++k) {
            BlockDesc& b        = blocks[k];
            const uint32_t left = dstSize - off;
            if (b.type == kBlockCompressed) {
                const uint32_t maxOut = min(scan.blockSizeMax, left);
                ok = b.litSize <= b.outSize && b.outSize <= maxOut;
                if (ok && b.nbSeq != 0u) {
                    seqUsed += b.nbSeq;
                    const bool huf = b.litType == kLitCompressed
                            || b.litType == kLitTreeless;
                    if (jumping && !b.placed && huf && b.litSize != 0u) {
                        stageUsed += b.litSize;
                        b.seqSizeOrLitStageEnd = stageUsed;
                    } else {
                        b.seqSizeOrLitStageEnd = 0u;
                    }
                } else {
                    b.seqSizeOrLitStageEnd = 0u;
                }
            } else {
                ok                     = b.outSize <= left;
                b.seqSizeOrLitStageEnd = 0u;
            }
            b.outOff = off;
            off += b.outSize;
        }
        const uint64_t seqRegionBytes =
                (pl.seqBase_d[fi + 1] - pl.seqBase_d[fi]) * sizeof(uint2);
        if (!ok || off != dstSize
            || seqUsed * sizeof(uint2) + (uint64_t)stageUsed > seqRegionBytes) {
            writeFinalStatus(
                    statuses,
                    fi,
                    ZstdFrameStatus::corruption,
                    frames[fi],
                    failure);
        }
    }
}

/**
 * Copies one raw or RLE block, or the raw or RLE literals of a block without
 * sequences, to its final bytes with one warp.
 */
template <int kWarp>
__device__ void
copyBlockLiterals(const ZstdFrame& f, const BlockDesc& b, int lane)
{
    uint8_t* const out          = f.dst_d + b.outOff;
    const uint8_t* const srcEnd = f.src_d + f.srcSize;
    if (b.type == kBlockRaw) {
        warpCopyForward<kWarp>(
                out, f.src_d + b.srcOrLitOff, b.outSize, lane, f.src_d, srcEnd);
    } else if (b.type == kBlockRle) {
        warpFill<kWarp>(out, b.rleByte, b.outSize, lane);
    } else if (b.litType == kLitRaw) {
        warpCopyForward<kWarp>(
                out, f.src_d + b.srcOrLitOff, b.litSize, lane, f.src_d, srcEnd);
    } else {
        warpFill<kWarp>(out, b.rleByte, b.litSize, lane);
    }
}

template <int kWarp>
__global__ void __launch_bounds__(kWarp) literalsKernel(
        const ZstdFrame* __restrict__ frames,
        Pipeline pl,
        uint32_t* __restrict__ statuses)
{
    using W              = WarpOps<kWarp>;
    const int lane       = static_cast<int>(threadIdx.x);
    const uint32_t count = pl.counters_d[kCountLitBlocks];
    for (;;) {
        uint32_t w = 0;
        if (lane == 0) {
            w = atomicAdd(&pl.counters_d[kCursorLit], 1u);
        }
        w = W::shfl(w, 0);
        if (w >= count) {
            break;
        }
        const uint32_t gb = pl.litBlocks_d[w];
        const uint32_t fi = pl.blocks_d[gb].frame;
        if (statuses[fi] != (uint32_t)ZstdFrameStatus::ok) {
            continue;
        }
        copyBlockLiterals<kWarp>(frames[fi], pl.blocks_d[gb], lane);
        W::sync();
    }
}

/// Lanes per short-block group in `hufKernel`.
constexpr int kHufGroupLanes = 8;

/// Blocks of short Huffman literals per warp: one block per group of eight
/// lanes.
template <int kWarp>
constexpr int kHufGroups = kWarp / kHufGroupLanes;

/// Shared memory of one group of the Huffman kernel.
struct alignas(8) HufGroupSlot {
    using FastTable = uint16_t[1 << kHufFastTableLog];
    union {
        FastTable table;
        HufCanonical canonical;
        HufWeightScratch treeScratch;
    };

    // The existing stream helpers convert the canonical pointer back to its
    // original type before reading it.
    __device__ const uint16_t* decodeTable() const
    {
        return tableLog <= kHufFastTableLog
                ? table
                : reinterpret_cast<const uint16_t*>(&canonical);
    }
    uint8_t weights[256];
    uint16_t symbolStart[256];
    uint16_t rankStats[fse::kMaxHufTableLog + 2];
    uint32_t gb;      // global block index, or ~0u for no work
    uint32_t streams; // Huffman streams, after the tree description
    uint32_t streamsSize;
    int nbSymbols;
    int tableLog;
};
static_assert(alignof(HufGroupSlot) >= alignof(uint64_t));
static_assert(offsetof(HufGroupSlot, table) % alignof(uint64_t) == 0);
static_assert(
        sizeof(HufCanonical) <= sizeof(HufGroupSlot::table),
        "HufCanonical too large");
// A tree decode uses the table storage of its group as scratch.
static_assert(
        sizeof(HufWeightScratch) <= sizeof(HufGroupSlot::table),
        "HufWeightScratch too large");

template <int kWarp>
struct HufKernelSmem {
    HufGroupSlot slots[kHufGroups<kWarp>];
};

/// Mirrors fse::readHufTree with caller-owned shared memory for @p rankStats.
/// Writes decoded weights to @p weights and counts by weight to @p rankStats.
__device__ __forceinline__ HufTreeInfo readHufTreeSmem(
        const uint8_t* src,
        size_t srcSize,
        const uint8_t* lo,
        const uint8_t* hi,
        HufWeightScratch& s,
        uint8_t* weights,
        uint16_t* rankStats)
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
        oSize = fse::decodeFseWeights(src + 1, iSize, lo, hi, s, weights);
        if (oSize < 0) {
            return bad;
        }
    }
#pragma unroll
    for (int w = 0; w <= fse::kMaxHufTableLog; ++w) {
        rankStats[w] = 0;
    }
    uint32_t weightTotal = 0;
    for (int n = 0; n < oSize; ++n) {
        const uint32_t w = weights[n];
        if (w > (uint32_t)fse::kMaxHufTableLog) {
            return bad;
        }
        rankStats[w]++;
        weightTotal += (1u << w) >> 1;
    }
    if (weightTotal == 0) {
        return bad;
    }
    const int tableLog = highbit32(weightTotal) + 1;
    if (tableLog > fse::kMaxHufTableLog) {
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

/// Uses the weight counts in rankStats to compute symbolStart in shared memory.
__device__ __forceinline__ void hufSymbolStartsSmem(
        const uint8_t* weights,
        int nbSymbols,
        int tableLog,
        uint16_t* rankStats,
        uint16_t* symbolStart)
{
    uint32_t next = 0;
    rankStats[0]  = 0;
    for (int w = 1; w <= tableLog; ++w) {
        const uint32_t count = rankStats[w];
        rankStats[w]         = (uint16_t)next;
        next += count << (w - 1);
    }
    for (int n = 0; n < nbSymbols; ++n) {
        const uint32_t w = weights[n];
        const uint16_t s = rankStats[w];
        symbolStart[n]   = s;
        rankStats[w]     = (uint16_t)(s + ((1u << w) >> 1));
    }
}

/// O(tableLog) GCD of nonzero codeword lengths directly from
/// `rankStats[1..tableLog]`.
__device__ __forceinline__ uint32_t
computeHufCodeGcdFromRanks(const uint16_t* rankStats, int tableLog)
{
    uint32_t g = 0;
    for (int w = 1; w <= tableLog && g != 1u; ++w) {
        if (rankStats[w] != 0u) {
            uint32_t b = (uint32_t)(tableLog + 1 - w);
            if (g == 0u) {
                g = b;
            } else {
                while (b != 0u) {
                    const uint32_t r = g % b;
                    g                = b;
                    b                = r;
                }
            }
        }
    }
    return g ? g : 1u;
}

/// Vectorized shared-memory Huffman direct-table fill (32-bit/64-bit aligned
/// stores for w >= 2).
__device__ __forceinline__ void fillHufTableFast(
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
        const uint16_t nbBits = (uint16_t)(tableLog + 1 - (int)w);
        const uint16_t entry  = (uint16_t)(n | (nbBits << 8));
        if (w == 1) {
            table[start] = entry;
            continue;
        }
        // `rankStats[1]` is even and all weights >= 2 have even lengths, so
        // `start` is always even (4-byte aligned in `uint16_t table[]`).
        const uint32_t len = 1u << (w - 1);
        auto* const tbl =
                static_cast<uint16_t*>(__builtin_assume_aligned(table, 8));
        const uint32_t startEven = start & ~1u;
        if (len >= 4u && (start & 2u) == 0u) {
            const uint32_t startQuad = start & ~3u;
            for (uint32_t i = 0; i < len; i += 4u) {
                tbl[startQuad + i]      = entry;
                tbl[startQuad + i + 1u] = entry;
                tbl[startQuad + i + 2u] = entry;
                tbl[startQuad + i + 3u] = entry;
            }
        } else {
            for (uint32_t i = 0; i < len; i += 2u) {
                tbl[startEven + i]      = entry;
                tbl[startEven + i + 1u] = entry;
            }
        }
    }
}

/**
 * Reads the tree description of global block @p gb on one thread and fills
 * @p slot. A block whose frame failed, or whose tree is corrupt, gets no work.
 */
__device__ void readHufBlockTreeGb(
        const ZstdFrame* frames,
        const Pipeline& pl,
        uint32_t* statuses,
        FailureOutputs failure,
        uint32_t gb,
        HufWeightScratch& scratch,
        HufGroupSlot& slot)
{
    slot.gb           = ~0u;
    const uint32_t fi = pl.blocks_d[gb].frame;
    if (!frameOkForBlock(statuses[fi])) {
        return;
    }
    const ZstdFrame f           = frames[fi];
    const BlockDesc& b          = pl.blocks_d[gb];
    const uint8_t* const srcEnd = f.src_d + f.srcSize;
    // Treeless literals use the tree of the previous compressed-literals
    // block.
    const HufTreeInfo info = readHufTreeSmem(
            f.src_d + b.hufTreeOff,
            srcEnd - (f.src_d + b.hufTreeOff),
            f.src_d,
            srcEnd,
            scratch,
            slot.weights,
            slot.rankStats);
    uint32_t streams     = b.srcOrLitOff;
    uint32_t streamsSize = b.litCSize;
    bool ok              = info.headerSize != 0;
    if (ok && b.litType == kLitCompressed) {
        ok = info.headerSize < streamsSize;
        streams += info.headerSize;
        streamsSize -= info.headerSize;
    }
    if (!ok) {
        writeFinalStatus(statuses, fi, ZstdFrameStatus::corruption, f, failure);
        return;
    }
    slot.gb          = gb;
    slot.streams     = streams;
    slot.streamsSize = streamsSize;
    slot.nbSymbols   = info.nbSymbols;
    slot.tableLog    = info.tableLog;
}

/**
 * Reads the tree description of the block at `pl.hufBlocks_d[listSlot]` on one
 * thread and fills @p slot.
 */
__device__ __forceinline__ void readHufBlockTree(
        const ZstdFrame* frames,
        const Pipeline& pl,
        uint32_t* statuses,
        FailureOutputs failure,
        uint32_t listSlot,
        HufWeightScratch& scratch,
        HufGroupSlot& slot)
{
    readHufBlockTreeGb(
            frames,
            pl,
            statuses,
            failure,
            pl.hufBlocks_d[listSlot],
            scratch,
            slot);
}

/**
 * Decodes the Huffman literals of the block in @p slot with one group of
 * `kHufGroupLanes` lanes. All lanes of the group fill the direct table, and
 * lanes 0..3 decode the four streams (or lane 0 decodes a single stream).
 * `hufLiteralsDst` chooses the staging slice at the tail of `seqs_d` for
 * non-placed jumping blocks with sequences, or the end of the block's output
 * region in `dst_d`.
 * @returns false on corruption, on every lane of the group.
 */
template <int kWarp>
__device__ bool decodeHufBlockGroup(
        const ZstdFrame& f,
        const BlockDesc& b,
        const Pipeline& pl,
        uint32_t fi,
        HufGroupSlot& slot,
        int gl,
        typename WarpOps<kWarp>::Mask gmask)
{
    using W = WarpOps<kWarp>;
    if (slot.tableLog > kHufFastTableLog) {
        if (gl == 0) {
            buildHufCanonical(
                    *::new (&slot.canonical) HufCanonical,
                    slot.weights,
                    slot.nbSymbols);
        }
        W::groupSync(gmask);
    } else {
        if (gl == 0) {
            ::new (&slot.table) HufGroupSlot::FastTable;
            hufSymbolStartsSmem(
                    slot.weights,
                    slot.nbSymbols,
                    slot.tableLog,
                    slot.rankStats,
                    slot.symbolStart);
        }
        W::groupSync(gmask);
        fillHufTableFast(
                slot.table,
                slot.weights,
                slot.symbolStart,
                slot.nbSymbols,
                slot.tableLog,
                gl,
                kHufGroupLanes);
        W::groupSync(gmask);
    }
    const uint8_t* const srcEnd  = f.src_d + f.srcSize;
    const uint8_t* const streams = f.src_d + slot.streams;
    const uint32_t streamsSize   = slot.streamsSize;
    const uint32_t litSize       = b.litSize;
    uint8_t* const litDst        = hufLiteralsDst(f, b, pl, fi);
    bool ok                      = true;
    if (b.singleStream) {
        if (gl == 0) {
            ok = decodeHufStream(
                    streams,
                    streamsSize,
                    f.src_d,
                    srcEnd,
                    slot.decodeTable(),
                    slot.tableLog,
                    litDst,
                    litSize);
        }
    } else if (gl < 4) {
        Huf4XStream<uint32_t> s;
        ok = findHuf4XStream(streams, streamsSize, litSize, (uint32_t)gl, s)
                && decodeHufStream(
                        streams + s.srcOffset,
                        s.srcSize,
                        f.src_d,
                        srcEnd,
                        slot.decodeTable(),
                        slot.tableLog,
                        litDst + s.dstOffset,
                        s.dstSize);
    }
    return W::groupAll(gmask, ok);
}

/**
 * Decodes one medium 4-stream Huffman block (`[kMedHufMinLit, kLongHufMinLit)`)
 * cooperatively across all 32 lanes of one warp (eight lanes per stream).
 */
__device__ __noinline__ void decodeMedHufWarp(
        const ZstdFrame* frames,
        const Pipeline& pl,
        uint32_t* statuses,
        FailureOutputs failure,
        uint32_t gb,
        HufGroupSlot& slot,
        int lane)
{
    using W          = WarpOps<kWarpSize>;
    uint32_t codeGcd = 1u;
    if (lane == 0) {
        readHufBlockTreeGb(
                frames,
                pl,
                statuses,
                failure,
                gb,
                *::new (&slot.treeScratch) HufWeightScratch,
                slot);
        if (slot.gb != ~0u) {
            codeGcd = computeHufCodeGcdFromRanks(slot.rankStats, slot.tableLog);
            if (slot.tableLog <= kHufFastTableLog) {
                ::new (&slot.table) HufGroupSlot::FastTable;
                hufSymbolStartsSmem(
                        slot.weights,
                        slot.nbSymbols,
                        slot.tableLog,
                        slot.rankStats,
                        slot.symbolStart);
            }
        }
    }
    W::sync();
    codeGcd             = W::shfl(codeGcd, 0);
    const uint32_t okGb = slot.gb;
    if (okGb == ~0u) {
        return;
    }
    const BlockDesc& b = pl.blocks_d[okGb];
    const uint32_t fi  = b.frame;
    const ZstdFrame f  = frames[fi];
    if (slot.tableLog > kHufFastTableLog) {
        if (lane == 0) {
            buildHufCanonical(
                    *::new (&slot.canonical) HufCanonical,
                    slot.weights,
                    slot.nbSymbols);
        }
        W::sync();
    } else {
        fillHufTableFast(
                slot.table,
                slot.weights,
                slot.symbolStart,
                slot.nbSymbols,
                slot.tableLog,
                lane,
                kWarpSize);
        W::sync();
    }
    const uint8_t* const streams = f.src_d + slot.streams;
    uint8_t* const litDst        = hufLiteralsDst(f, b, pl, fi);
    const int sIdx               = lane >> 3;
    const int sl                 = lane & 7;
    Huf4XStream<uint32_t> s;
    bool ok = false;
    if (findHuf4XStream(
                streams, slot.streamsSize, b.litSize, (uint32_t)sIdx, s)) {
        ok = decodeHufStreamSync8(
                streams + s.srcOffset,
                s.srcSize,
                slot.decodeTable(),
                slot.tableLog,
                codeGcd,
                litDst + s.dstOffset,
                s.dstSize,
                sIdx,
                sl);
    }
    const bool allOk = W::all(ok);
    if (!allOk && lane == 0) {
        writeFinalStatus(statuses, fi, ZstdFrameStatus::corruption, f, failure);
    }
}

/**
 * Decodes medium 4-stream Huffman blocks (one block per warp, eight lanes per
 * stream) and short or single-stream Huffman blocks (`kHufGroups` blocks per
 * warp, `kHufGroupLanes` lanes per block) in one launch so medium and short
 * blocks execute concurrently across SMs.
 */
template <int kWarp>
__global__ void __launch_bounds__(kWarp) hufKernel(
        const ZstdFrame* __restrict__ frames,
        Pipeline pl,
        uint32_t* __restrict__ statuses,
        FailureOutputs failure)
{
    using W = WarpOps<kWarp>;
    extern __shared__ __align__(16) uint8_t smem[];
    HufKernelSmem<kWarp>& sm = *reinterpret_cast<HufKernelSmem<kWarp>*>(smem);
    const int lane           = static_cast<int>(threadIdx.x);

    const uint32_t medCount   = pl.counters_d[kCountMedHuf];
    const uint32_t shortCount = pl.counters_d[kCountHufBlocks];
    if (medCount == 0u && shortCount == 0u) {
        return;
    }
    const uint32_t grid = gridDim.x;
    const bool didMed   = blockIdx.x < medCount;
    if (didMed) {
        for (uint32_t mw = blockIdx.x;;) {
            const uint32_t gb = pl.litBlocks_d[pl.totalBlocks - 1u - mw];
            decodeMedHufWarp(
                    frames, pl, statuses, failure, gb, sm.slots[0], lane);
            W::sync();
            if (medCount <= grid) {
                break;
            }
            uint32_t rank = 0;
            if (lane == 0) {
                rank = atomicAdd(&pl.counters_d[kCursorMedHuf], 1u);
            }
            rank = W::shfl(rank, 0);
            if (rank >= medCount - grid) {
                break;
            }
            mw = grid + rank;
        }
    }

    if (shortCount == 0u) {
        return;
    }
    const uint32_t freeWarps = (medCount < grid) ? (grid - medCount) : 0u;
    const uint64_t wave1Cap = (uint64_t)freeWarps * (uint64_t)kHufGroups<kWarp>;
    uint32_t base           = 0;
    bool hasWave1           = false;
    if (!didMed) {
        const uint64_t b64 =
                (uint64_t)(blockIdx.x - medCount) * (uint64_t)kHufGroups<kWarp>;
        if (b64 < shortCount) {
            base     = (uint32_t)b64;
            hasWave1 = true;
        } else {
            return;
        }
    } else if ((uint64_t)shortCount <= wave1Cap) {
        return;
    }

    const uint32_t remBatches = ((uint64_t)shortCount > wave1Cap)
            ? (uint32_t)((((uint64_t)shortCount - wave1Cap)
                          + (uint64_t)kHufGroups<kWarp> - 1u)
                         / (uint64_t)kHufGroups<kWarp>)
            : 0u;
    const uint32_t wave1Base  = (remBatches != 0u) ? (uint32_t)wave1Cap : 0u;

    const int grp = lane / kHufGroupLanes;
    const int gl  = lane % kHufGroupLanes;
    const typename W::Mask gmask =
            W::laneGroup(grp * kHufGroupLanes, kHufGroupLanes);
    for (;;) {
        if (hasWave1) {
            hasWave1 = false;
        } else {
            if (remBatches == 0u) {
                break;
            }
            uint32_t batch = 0;
            if (lane == 0) {
                batch = atomicAdd(&pl.counters_d[kCursorHuf], 1u);
            }
            batch = W::shfl(batch, 0);
            if (batch >= remBatches) {
                break;
            }
            base = wave1Base + batch * (uint32_t)kHufGroups<kWarp>;
        }
        HufGroupSlot& slot = sm.slots[grp];
        if (gl == 0) {
            if ((uint32_t)grp < shortCount - base) {
                readHufBlockTree(
                        frames,
                        pl,
                        statuses,
                        failure,
                        pl.totalBlocks - 1u - (base + (uint32_t)grp),
                        *::new (&slot.treeScratch) HufWeightScratch,
                        slot);
            } else {
                slot.gb = ~0u;
            }
        }
        W::groupSync(gmask);
        const uint32_t gb = slot.gb;
        if (gb != ~0u) {
            const uint32_t fi = pl.blocks_d[gb].frame;
            const bool ok     = decodeHufBlockGroup<kWarp>(
                    frames[fi], pl.blocks_d[gb], pl, fi, slot, gl, gmask);
            if (!ok && gl == 0) {
                writeFinalStatus(
                        statuses,
                        fi,
                        ZstdFrameStatus::corruption,
                        frames[fi],
                        failure);
            }
        }
        W::sync();
    }
}

/// Shared memory of one 4-warp CTA of `hufSyncKernel`.
struct HufSyncSmem {
    HufGroupSlot slot;
    uint32_t workIdx;
    uint32_t codeGcd;
    HufSyncTail tails[4];
};

/// Decodes long 4-stream Huffman blocks (`litSize >= kLongHufMinLit`),
/// one 4-warp CTA per block (one warp per stream). Deferred tails from early
/// probe bailout or prefix reuse coalesce onto warp 0 (lanes 0-3).
__global__ void __launch_bounds__(kHufSyncThreads) hufSyncKernel(
        const ZstdFrame* __restrict__ frames,
        Pipeline pl,
        uint32_t* __restrict__ statuses,
        FailureOutputs failure)
{
    const uint32_t count = pl.counters_d[kCountLongHuf];
    uint32_t w           = blockIdx.x;
    if (w >= count) {
        return;
    }
    extern __shared__ __align__(16) uint8_t smem[];
    HufSyncSmem& sm     = *reinterpret_cast<HufSyncSmem*>(smem);
    const int warp      = static_cast<int>(threadIdx.x) / kWarpSize;
    const int lane      = static_cast<int>(threadIdx.x) % kWarpSize;
    const uint32_t grid = gridDim.x;

    for (;;) {
        if (threadIdx.x == 0) {
            readHufBlockTree(
                    frames,
                    pl,
                    statuses,
                    failure,
                    w,
                    *::new (&sm.slot.treeScratch) HufWeightScratch,
                    sm.slot);
            if (sm.slot.gb != ~0u) {
                sm.codeGcd = computeHufCodeGcdFromRanks(
                        sm.slot.rankStats, sm.slot.tableLog);
                if (sm.slot.tableLog <= kHufFastTableLog) {
                    ::new (&sm.slot.table) HufGroupSlot::FastTable;
                    hufSymbolStartsSmem(
                            sm.slot.weights,
                            sm.slot.nbSymbols,
                            sm.slot.tableLog,
                            sm.slot.rankStats,
                            sm.slot.symbolStart);
                }
                for (int i = 0; i < 4; ++i) {
                    sm.tails[i] = HufSyncTail{ 0, 0 };
                }
            }
        }
        __syncthreads();
        const uint32_t gb = sm.slot.gb;
        if (gb != ~0u) {
            const BlockDesc& b = pl.blocks_d[gb];
            const uint32_t fi  = b.frame;
            const ZstdFrame f  = frames[fi];

            if (sm.slot.tableLog > kHufFastTableLog) {
                if (threadIdx.x == 0) {
                    buildHufCanonical(
                            *::new (&sm.slot.canonical) HufCanonical,
                            sm.slot.weights,
                            sm.slot.nbSymbols);
                }
                __syncthreads();
            } else {
                fillHufTableFast(
                        sm.slot.table,
                        sm.slot.weights,
                        sm.slot.symbolStart,
                        sm.slot.nbSymbols,
                        sm.slot.tableLog,
                        static_cast<int>(threadIdx.x),
                        kHufSyncThreads);
                __syncthreads();
            }

            const uint8_t* const streams = f.src_d + sm.slot.streams;
            uint8_t* const litDst        = hufLiteralsDst(f, b, pl, fi);
            Huf4XStream<uint32_t> s;
            HufSyncTail tail{ 0, 0 };
            detail::HufSyncResult res = detail::HufSyncResult::corrupt;
            if (findHuf4XStream(
                        streams,
                        sm.slot.streamsSize,
                        b.litSize,
                        (uint32_t)warp,
                        s)) {
                res = decodeHufStreamSync(
                        streams + s.srcOffset,
                        s.srcSize,
                        sm.slot.decodeTable(),
                        sm.slot.tableLog,
                        sm.codeGcd,
                        litDst + s.dstOffset,
                        s.dstSize,
                        lane,
                        tail);
            }
            if (lane == 0 && res == detail::HufSyncResult::deferredTail) {
                sm.tails[warp] = tail;
            }
            const bool anyCorrupt =
                    (__syncthreads_or(res == detail::HufSyncResult::corrupt)
                     != 0);
            bool allOk = !anyCorrupt;
            if (!anyCorrupt
                && (sm.tails[0].startBit | sm.tails[1].startBit
                    | sm.tails[2].startBit | sm.tails[3].startBit)
                        != 0) {
                bool tailOk = true;
                if (warp == 0 && lane < 4 && sm.tails[lane].startBit > 0) {
                    Huf4XStream<uint32_t> fs;
                    tailOk = findHuf4XStream(
                                     streams,
                                     sm.slot.streamsSize,
                                     b.litSize,
                                     (uint32_t)lane,
                                     fs)
                            && decodeHufStreamTail(
                                     streams + fs.srcOffset,
                                     fs.srcSize,
                                     sm.slot.decodeTable(),
                                     sm.slot.tableLog,
                                     litDst + fs.dstOffset,
                                     fs.dstSize,
                                     sm.tails[lane]);
                }
                allOk = (__syncthreads_and(tailOk) != 0);
            }
            if (!allOk && threadIdx.x == 0) {
                writeFinalStatus(
                        statuses, fi, ZstdFrameStatus::corruption, f, failure);
            }
        }
        if (count <= grid) {
            return;
        }
        // Claim remaining items past the initial `blockIdx.x` ownership.
        // At most `count` claims occur across the grid (`count - grid`
        // successes and `grid` exits), so `kCursorLongHuf` never wraps
        // even at `UINT32_MAX`.
        __syncthreads();
        if (threadIdx.x == 0) {
            sm.workIdx = atomicAdd(&pl.counters_d[kCursorLongHuf], 1u);
        }
        __syncthreads();
        const uint32_t rank = sm.workIdx;
        if (rank >= count - grid) {
            return;
        }
        w = grid + rank;
    }
}

/**
 * Moves the literals of blocks with few sequences and many literals to
 * their final bytes, one warp per block, so that the execution only copies
 * the matches. The runs move in order. Huffman literals sit at the end of
 * the block's output region, and a run never moves up, so a run never
 * overwrites a later run before that run moves; the last run is already in
 * place.
 */
template <int kWarp>
__global__ void __launch_bounds__(kWarp) placeLiteralsKernel(
        const ZstdFrame* __restrict__ frames,
        Pipeline pl,
        uint32_t* __restrict__ statuses,
        FailureOutputs failure)
{
    using W = WarpOps<kWarp>;
    static_assert(kPlaceMaxSeq <= kWarp, "one sequence per lane");
    const int lane       = static_cast<int>(threadIdx.x);
    const uint32_t count = pl.counters_d[kCountPlaceBlocks];
    for (;;) {
        uint32_t w = 0;
        if (lane == 0) {
            w = atomicAdd(&pl.counters_d[kCursorPlace], 1u);
        }
        w = W::shfl(w, 0);
        if (w >= count) {
            break;
        }
        const uint32_t gb = pl.placeBlocks_d[w];
        const uint32_t fi = pl.blocks_d[gb].frame;
        // All lanes must agree before the warp computes the prefix sums.
        const bool ok = lane == 0 && frameOkForBlock(statuses[fi]);
        if (!W::shfl(ok, 0)) {
            continue;
        }
        const ZstdFrame f  = frames[fi];
        const BlockDesc& b = pl.blocks_d[gb];
        uint32_t ll        = 0;
        uint32_t ml        = 0;
        if ((uint32_t)lane < b.nbSeq) {
            uint32_t off = 0;
            unpackSequence(
                    pl.seqs_d[pl.seqBase_d[fi] + b.seqStart + lane],
                    ll,
                    ml,
                    off);
        }
        const uint32_t outIncl  = W::inclusiveSum(ll + ml, lane);
        const uint32_t litIncl  = W::inclusiveSum(ll, lane);
        const uint32_t total    = W::shfl(outIncl, kWarp - 1);
        const uint32_t totalLit = W::shfl(litIncl, kWarp - 1);
        // The limits of prepareSubBatch, checked before any write.
        if (totalLit > b.litSize || total - totalLit > b.outSize - b.litSize) {
            if (lane == 0) {
                writeFinalStatus(
                        statuses, fi, ZstdFrameStatus::corruption, f, failure);
            }
            continue;
        }
        uint8_t* const out       = f.dst_d + b.outOff;
        const LiteralSource lits = blockLiterals(f, b, pl, fi);
        for (uint32_t j = 0; j < b.nbSeq; ++j) {
            const uint32_t p = W::shfl(outIncl - (ll + ml), j);
            const uint32_t q = W::shfl(litIncl - ll, j);
            const uint32_t n = W::shfl(ll, j);
            if (lits.rle) {
                warpFill<kWarp>(out + p, lits.rleByte, n, lane);
            } else {
                warpCopyForward<kWarp>(
                        out + p, lits.ptr + q, n, lane, lits.lo, lits.hi);
            }
        }
        const uint32_t lastLits = b.litSize - totalLit;
        if (lits.rle) {
            warpFill<kWarp>(out + total, lits.rleByte, lastLits, lane);
        } else if (!lits.inDst) {
            warpCopyForward<kWarp>(
                    out + total,
                    lits.ptr + totalLit,
                    lastLits,
                    lane,
                    lits.lo,
                    lits.hi);
        }
        W::sync();
    }
}

/// Empties the window at frame position @p pos, where the destination holds
/// everything below.
__device__ __forceinline__ void emptyWindowAt(OutWindow& win, uint32_t pos)
{
    win.pos     = pos;
    win.flushed = pos;
    win.low     = pos;
}

/**
 * Executes a prepared sub-batch at block offset @p cur.out of the block at
 * frame position @p blockStart. Sub-batches of short runs with a near match
 * go through the window @p win; the others run straight in the destination.
 * @p placed means the placement kernel moved the block's literals.
 */
template <int kWarp>
__device__ __forceinline__ void runSubBatch(
        const SubBatch& sb,
        int count,
        uint32_t blockStart,
        const SubBatchCursor& cur,
        const LiteralSource& lits,
        bool placed,
        uint8_t* dst,
        uint8_t* dstEnd,
        OutWindow& win,
        int lane)
{
    using W              = WarpOps<kWarp>;
    const uint32_t start = blockStart + cur.out;
    // The window pays off for short runs with near matches. Far matches read
    // the destination either way.
    const bool useWindow = !placed
            && W::all(sb.ll <= kWindowRunMax && sb.ml <= kWindowRunMax)
            && sb.total <= kWindowBatchMax
            && W::any(sb.ml > 0 && sb.off < kWindowNearOffset);
    if (!useWindow) {
        resetWindow<kWarp>(win, dst, start, lane);
        copySubBatch<kWarp>(
                sb,
                count,
                dst + blockStart,
                cur,
                lits,
                placed,
                dst,
                dstEnd,
                lane);
        emptyWindowAt(win, start + sb.total);
        return;
    }
    // Writes at p replace the window byte of p - kWindowBytes, which must be
    // in the destination by then.
    if (start + sb.total - win.flushed > kWindowBytes) {
        flushWindow<kWarp>(win, dst, start, false, lane);
    }
    const uint32_t end = start + sb.total;
    const uint32_t srcLow =
            end > kWindowBytes ? max(win.low, end - kWindowBytes) : win.low;
    windowSubBatch<kWarp>(
            win, sb, count, blockStart, start, lits, dst, srcLow, lane);
    win.pos = end;
    win.low = srcLow;
}

/**
 * Finishes the block at frame position @p blockStart after its last
 * sub-batch: flushes the window and copies the literals after the last
 * match. @returns the block's output size.
 */
template <int kWarp>
__device__ __forceinline__ uint32_t finishBlock(
        uint32_t blockStart,
        const SubBatchCursor& cur,
        uint32_t litSize,
        const LiteralSource& lits,
        bool placed,
        uint8_t* dst,
        OutWindow& win,
        int lane)
{
    resetWindow<kWarp>(win, dst, blockStart + cur.out, lane);
    uint8_t* const op       = dst + blockStart;
    const uint32_t lastLits = litSize - cur.lit;
    if (placed) {
        // The placement kernel moved the last literals too.
    } else if (lits.rle) {
        warpFill<kWarp>(op + cur.out, lits.rleByte, lastLits, lane);
    } else {
        warpCopyForward<kWarp>(
                op + cur.out,
                lits.ptr + cur.lit,
                lastLits,
                lane,
                lits.lo,
                lits.hi);
    }
    emptyWindowAt(win, blockStart + cur.out + lastLits);
    return cur.out + lastLits;
}

/**
 * Executes the decoded sequences of frame @p fi with one warp, block by
 * block, and resolves tagged repeat offsets. See runSubBatch for the use of
 * @p win. @returns false on corruption.
 */
template <int kWarp>
__device__ bool executeFrame(
        const ZstdFrame& f,
        uint32_t fi,
        const Pipeline& pl,
        OutWindow& win,
        int lane)
{
    const FrameScan scan        = pl.scans_d[fi];
    const BlockDesc* blocks     = pl.blocks_d + pl.blockBase_d[fi];
    const uint2* const frameSeq = pl.seqs_d + pl.seqBase_d[fi];
    uint8_t* const dst          = f.dst_d;
    uint8_t* const dstEnd       = dst + f.dstSize;
    win.bias = (uint32_t)(reinterpret_cast<uintptr_t>(dst) & 15);
    emptyWindowAt(win, 0);
    uint32_t rep[3] = { 1, 4, 8 };
    for (uint32_t k = 0; k < scan.numBlocks; ++k) {
        const BlockDesc& b = blocks[k];
        if (b.type != kBlockCompressed || b.nbSeq == 0) {
            // The copy or Huffman kernel wrote this block.
            resetWindow<kWarp>(win, dst, b.outOff + b.outSize, lane);
            continue;
        }
        const LiteralSource lits = blockLiterals(f, b, pl, fi);
        const SeqLimits lim{ b.litSize, b.outSize - b.litSize, b.outOff };
        SubBatchCursor cur{ 0, 0 };
        const uint2* const seqs = frameSeq + b.seqStart;
        uint2 next              = make_uint2(0, 0);
        if ((uint32_t)lane < b.nbSeq) {
            next = seqs[lane];
        }
        for (uint32_t base = 0; base < b.nbSeq; base += kWarp) {
            const int count = (int)min((uint32_t)kWarp, b.nbSeq - base);
            SubBatch sb{};
            if (lane < count) {
                uint32_t tagged = 0;
                unpackSequence(next, sb.ll, sb.ml, tagged);
                sb.off = resolveRep(tagged, rep[0], rep[1], rep[2]);
            }
            if (base + kWarp + lane < b.nbSeq) {
                next = seqs[base + kWarp + lane];
            }
            if (!prepareSubBatch<kWarp>(sb, count, cur, lim, lane)) {
                return false;
            }
            runSubBatch<kWarp>(
                    sb,
                    count,
                    b.outOff,
                    cur,
                    lits,
                    b.placed != 0,
                    dst,
                    dstEnd,
                    win,
                    lane);
            cur.out += sb.total;
            cur.lit += sb.totalLit;
        }
        finishBlock<kWarp>(
                b.outOff, cur, b.litSize, lits, b.placed != 0, dst, win, lane);
        const uint32_t r0 = resolveRep(b.descOrRep[0], rep[0], rep[1], rep[2]);
        const uint32_t r1 = resolveRep(b.descOrRep[1], rep[0], rep[1], rep[2]);
        const uint32_t r2 = resolveRep(b.descOrRep[2], rep[0], rep[1], rep[2]);
        rep[0]            = r0;
        rep[1]            = r1;
        rep[2]            = r2;
    }
    return true;
}

// Request 16 resident CTAs per SM for high occupancy.
template <int kWarp>
__global__ void __launch_bounds__(kWarp, 16) executeFramesKernel(
        const ZstdFrame* __restrict__ frames,
        uint32_t numFrames,
        Pipeline pl,
        const uint32_t* __restrict__ jumpBases,
        uint32_t* __restrict__ statuses,
        FailureOutputs failure)
{
    using W = WarpOps<kWarp>;
    extern __shared__ __align__(16) uint8_t smem[];
    OutWindow win{ smem, 0, 0, 0, 0 };
    const int lane = static_cast<int>(threadIdx.x);
    for (;;) {
        uint32_t fi = 0;
        if (lane == 0) {
            fi = atomicAdd(&pl.counters_d[kCursorExec], 1u);
        }
        fi = W::shfl(fi, 0);
        if (fi >= numFrames) {
            break;
        }
        const bool ready = lane == 0 && frameOkForBlock(statuses[fi]);
        if (!W::shfl(ready, 0)) {
            continue;
        }
        const ZstdFrame f = frames[fi];
        if (isJumpFrame(jumpBases, fi, f.dstSize)) {
            continue;
        }
        const bool ok = executeFrame<kWarp>(f, fi, pl, win, lane);
        if (!ok && lane == 0) {
            writeFinalStatus(
                    statuses, fi, ZstdFrameStatus::corruption, f, failure);
        }
        W::sync();
    }
}

// -----------------------------------------------------------------------------
// Two warps per frame, for small batches. The pipeline decodes the sequences
// of a block, then executes them in a later kernel, so the latency of a batch
// of single-block frames is the sum of both. Here one warp decodes the
// sequences of each block in order and publishes them in sub-batches, and the
// other warp executes each sub-batch as soon as it is published.
// -----------------------------------------------------------------------------

/// Published sequence count after a decode error.
constexpr uint32_t kPublishError = 0xFFFFFFFFu;

/// Sequences per warp-local tile in the decoupled parallel FSE decoder.
constexpr int kParSeqTile = 128;
static_assert(
        kParSeqTile >= kWarpSize && (kParSeqTile % kWarpSize) == 0,
        "kParSeqTile must be a positive multiple of kWarpSize");

/// Maximum bits a single sequence can consume: extra bits (31 + 16 + 16) plus
/// FSE state bits (9 + 9 + 8).
constexpr uint32_t kMaxSeqBits = 89u;

/// Streams shorter than this decode serially from the 16-bit narrow tables
/// without expanding walk tables or running a warp prefix scan.
constexpr uint32_t kMinParallelSeq = 256;

/// Walk tables, shared length-code tables, and warp-local descriptor buffer
/// for decoupled parallel FSE sequence decoding.
///
/// Walk-table cell layout (uint2 per FSE state):
/// - llWalk: .x = nextState (0..511),
///           .y = [0..8] llMask, [17..22] llSym, [27..31] llBits + nl
/// - mlWalk: .x = nextState (0..511),
///           .y = [0..8] mlMask, [9..12] nm, [13..18] mlSym, [27..31] mlBits +
///           nm
/// - ofWalk: .x = nextState (0..255),
///           .y = [0..7] ofMask, [8..11] no, [12..16] ofBits, [26..31] ofBits +
///           no
///
/// Compact descriptor (uint2 per sequence):
/// - .x = bit offset from the 8-byte aligned base at the start of extra bits
/// - .y = [12..16] ofBits, [17..22] llSym, [23..28] mlSym
struct SeqBuildScratch {
    int16_t norm[64];
    uint16_t symbolNext[64];
    uint16_t pad[8];
};
static_assert(sizeof(SeqBuildScratch) == 136 * sizeof(uint16_t));
static_assert(sizeof(SeqBuildScratch) * 3 <= sizeof(uint2) * kParSeqTile);

struct ParallelSeqTables {
    uint2 llWalk[1 << kMaxLLTableLog];
    uint2 mlWalk[1 << kMaxMLTableLog];
    uint2 ofWalk[1 << kMaxOFTableLog];
    SeqCodeTables codes;
    union {
        uint2 desc[kParSeqTile];
        SeqBuildScratch buildScratch[3];
    };
};
static_assert(sizeof(ParallelSeqTables) <= seqKernelSmemBytes(kSeqLanes));

/// Shared memory of one CTA of the two-warp kernel.
struct TwoWarpSmem {
    uint8_t window[kWindowBytes];             // executor
    uint16_t hufTable[1 << kHufFastTableLog]; // executor, or HufCanonical
    HufBuildScratch hufScratch;               // executor
    ParallelSeqTables tables;
    uint32_t published; // sequence slots of the frame that the decoder wrote
    uint32_t abort;     // set by the executor after an error
};
static_assert(
        sizeof(HufCanonical) <= sizeof(TwoWarpSmem::hufTable),
        "HufCanonical too large");

// Handoff between the two warps of a CTA, on shared memory, with block-scope
// release and acquire. The waiting warp polls with an atomic instruction so
// compute-sanitizer racecheck sees the synchronization. The decoder warp
// publishes with st.release so the compiler emits no YIELD in each loop
// iteration.

__device__ __forceinline__ uint32_t sharedAddress(const uint32_t& x)
{
    return (uint32_t)__cvta_generic_to_shared(&x);
}

/// Makes this thread's earlier writes visible to a thread of the CTA that
/// reads @p v with loadAcquire.
__device__ __forceinline__ void storeRelease(uint32_t& x, uint32_t v)
{
    asm volatile("st.release.cta.shared.u32 [%0], %1;"
                 :
                 : "r"(sharedAddress(x)), "r"(v)
                 : "memory");
}

__device__ __forceinline__ uint32_t loadAcquire(uint32_t& x)
{
    uint32_t v;
    asm volatile("atom.acquire.cta.shared.or.b32 %0, [%1], 0;"
                 : "=r"(v)
                 : "r"(sharedAddress(x))
                 : "memory");
    return v;
}

__device__ __forceinline__ void storeRelaxed(uint32_t& x, uint32_t v)
{
    [[maybe_unused]] uint32_t old;
    asm volatile("atom.relaxed.cta.shared.exch.b32 %0, [%1], %2;"
                 : "=r"(old)
                 : "r"(sharedAddress(x)), "r"(v)
                 : "memory");
}

__device__ __forceinline__ uint32_t loadRelaxed(uint32_t& x)
{
    uint32_t v;
    asm volatile("atom.relaxed.cta.shared.or.b32 %0, [%1], 0;"
                 : "=r"(v)
                 : "r"(sharedAddress(x))
                 : "memory");
    return v;
}

/// Byte offset of the 16-bit narrow table inside each uint2 walk table: the
/// top quarter at the largest table log.
__host__ __device__ constexpr size_t narrowWalkOffset(SeqKind kind)
{
    return (sizeof(uint2) - sizeof(uint16_t))
            << (kind == SeqKind::offset
                        ? kMaxOFTableLog
                        : (kind == SeqKind::literalLength ? kMaxLLTableLog
                                                          : kMaxMLTableLog));
}

static_assert(
        narrowWalkOffset(SeqKind::literalLength) % alignof(uint32_t) == 0);
static_assert(narrowWalkOffset(SeqKind::offset) % alignof(uint32_t) == 0);
static_assert(narrowWalkOffset(SeqKind::matchLength) % alignof(uint32_t) == 0);
static_assert(alignof(uint2) >= alignof(uint32_t));

__device__ __forceinline__ const uint16_t* narrowWalkPtr(
        const uint2* cells,
        SeqKind kind)
{
    return reinterpret_cast<const uint16_t*>(
            reinterpret_cast<const uint8_t*>(cells) + narrowWalkOffset(kind));
}

/// Builds the 16-bit narrow FSE table for one symbol type on one lane at
/// narrowWalkOffset() inside @p cells. @returns the table log.
__device__ int buildNarrowWalkTable(
        void* cells,
        const TableSource& ts,
        SeqKind kind,
        const uint8_t* frameSrc,
        uint32_t end,
        int16_t* norm,
        uint16_t* symbolNext)
{
    const int maxLog    = kind == SeqKind::offset
               ? kMaxOFTableLog
               : (kind == SeqKind::literalLength ? kMaxLLTableLog
                                                 : kMaxMLTableLog);
    const int maxSymbol = kind == SeqKind::offset
            ? kMaxOFSymbol
            : (kind == SeqKind::literalLength ? kMaxLLSymbol : kMaxMLSymbol);
    return buildLaneTable(
            reinterpret_cast<uint16_t*>(
                    static_cast<uint8_t*>(cells) + narrowWalkOffset(kind)),
            ts,
            kind,
            maxSymbol,
            maxLog,
            frameSrc,
            end,
            norm,
            symbolNext);
}

/// Expands the 16-bit narrow table at narrowWalkOffset() into 64-bit walk
/// cells with all lanes of the warp. Every lane reads its narrow entries
/// before any lane writes the overlapping walk storage.
template <int kWarp>
__device__ uint32_t
expandWalkTable(uint2* cells, SeqKind kind, int log, int lane)
{
    using W                   = WarpOps<kWarp>;
    constexpr int kMaxPerLane = (1 << kMaxLLTableLog) / kWarp;
    static_assert(kMaxMLTableLog == kMaxLLTableLog, "same largest table");
    const uint16_t* const narrow = narrowWalkPtr(cells, kind);
    const uint32_t size          = 1u << log;
    uint32_t e[kMaxPerLane];
#pragma unroll
    for (int k = 0; k < kMaxPerLane; ++k) {
        const uint32_t u = (uint32_t)(lane + k * kWarp);
        e[k]             = u < size ? narrow[u] : 0;
    }
    W::sync();
    const uint32_t* const codes =
            kind == SeqKind::literalLength ? kLLCode : kMLCode;
    uint32_t maxTot = 0;
#pragma unroll
    for (int k = 0; k < kMaxPerLane; ++k) {
        const uint32_t u = (uint32_t)(lane + k * kWarp);
        if (u < size) {
            const uint32_t symbol    = e[k] & 63u;
            const uint32_t x         = e[k] >> 6;
            const uint32_t nbBits    = (uint32_t)log - (uint32_t)highbit32(x);
            const uint32_t nextState = (x << nbBits) - size;
            const uint32_t mask      = (1u << nbBits) - 1u;
            if (kind == SeqKind::offset) {
                const uint32_t ofTot = symbol + nbBits;
                maxTot               = max(maxTot, ofTot);
                cells[u]             = make_uint2(
                        nextState,
                        mask | (nbBits << 8) | (symbol << 12) | (ofTot << 26));
            } else if (kind == SeqKind::literalLength) {
                const uint32_t llBits = codes[symbol] >> 24;
                const uint32_t llTot  = llBits + nbBits;
                maxTot                = max(maxTot, llTot);
                cells[u]              = make_uint2(
                        nextState, mask | (symbol << 17) | (llTot << 27));
            } else {
                const uint32_t mlBits = codes[symbol] >> 24;
                const uint32_t mlTot  = mlBits + nbBits;
                maxTot                = max(maxTot, mlTot);
                cells[u]              = make_uint2(
                        nextState,
                        mask | (nbBits << 9) | (symbol << 13) | (mlTot << 27));
            }
        }
    }
#pragma unroll
    for (unsigned d = 1; d < (unsigned)kWarp; d <<= 1) {
        const uint32_t below = W::shflUp(maxTot, d);
        if (lane >= (int)d) {
            maxTot = max(maxTot, below);
        }
    }
    maxTot = W::shfl(maxTot, kWarp - 1);
    W::sync();
    return maxTot;
}

/// Three lanes build narrow 16-bit tables while all lanes load code tables.
template <int kWarp>
__device__ inline void buildNarrowSeqTables(
        const ZstdFrame& f,
        const BlockDesc& b,
        ParallelSeqTables& sm,
        int logs[3],
        int lane)
{
    using W = WarpOps<kWarp>;
    int log = 0;
    if (lane < 3) {
        const SeqKind kinds[3] = { SeqKind::literalLength,
                                   SeqKind::offset,
                                   SeqKind::matchLength };
        void* const cells[3]   = { sm.llWalk, sm.ofWalk, sm.mlWalk };
        // The walk reuses this scratch after table construction. The three
        // lanes start their scratch four banks apart.
        SeqBuildScratch& scratch = sm.buildScratch[lane];
        log                      = buildNarrowWalkTable(
                cells[lane],
                TableSource{
                        b.mode[lane], b.tableLog[lane], b.descOrRep[lane] },
                kinds[lane],
                f.src_d,
                b.seqOff + b.seqSizeOrLitStageEnd,
                scratch.norm,
                scratch.symbolNext);
    }
    for (int i = lane; i <= kMaxLLSymbol; i += kWarp) {
        sm.codes.ll[i] = kLLCode[i];
    }
    for (int i = lane; i <= kMaxMLSymbol; i += kWarp) {
        sm.codes.ml[i] = kMLCode[i];
    }
    logs[0] = W::shfl(log, 0);
    logs[1] = W::shfl(log, 1);
    logs[2] = W::shfl(log, 2);
    W::sync();
}

template <int kWarp>
__device__ inline uint32_t
expandParallelSeqTables(ParallelSeqTables& sm, const int logs[3], int lane)
{
    const uint32_t m0 = expandWalkTable<kWarp>(
            sm.llWalk, SeqKind::literalLength, logs[0], lane);
    const uint32_t m1 =
            expandWalkTable<kWarp>(sm.ofWalk, SeqKind::offset, logs[1], lane);
    const uint32_t m2 = expandWalkTable<kWarp>(
            sm.mlWalk, SeqKind::matchLength, logs[2], lane);
    return m0 + m1 + m2;
}

/// 128-bit sliding register window plus a 64-bit prefetched word for the FSE
/// entropy walk. All bit positions are unsigned offsets from the 8-byte
/// aligned pointer `base` inside `[lo, end)`.
///
/// Invariant: `pos < aBit + 128` and `(aBit == 0 || pos >= aBit + 64)`, where
/// `aBit` is a multiple of 64.
struct WalkBitWindow {
    const uint8_t* base;
    const uint8_t* end;
    uint32_t w0, w1, w2, w3;
    uint32_t wn0, wn1;
    uint32_t aBit;
    uint32_t startBit;
    uint32_t pos;

    __device__ __forceinline__ bool init(
            const uint8_t* seq,
            uint32_t seqSize,
            const uint8_t* lo,
            const uint8_t* hi)
    {
        if (seq < lo || seq > hi || seqSize < 1u || seqSize > kBlockSizeMax
            || (size_t)seqSize > (size_t)(hi - seq)) {
            return false;
        }
        const uint32_t lastByte = loadByte(seq + seqSize - 1u);
        if (lastByte == 0u) {
            return false;
        }
        const uintptr_t seqAddr  = reinterpret_cast<uintptr_t>(seq);
        const uintptr_t loAddr   = reinterpret_cast<uintptr_t>(lo);
        const uintptr_t baseAddr = seqAddr & ~uintptr_t{ 7 };
        // Check aligned-down address in integer space before forming `base`.
        if (baseAddr < loAddr) {
            return false;
        }
        base                    = reinterpret_cast<const uint8_t*>(baseAddr);
        end                     = seq + seqSize;
        const uint32_t startOff = (uint32_t)(seqAddr - baseAddr);
        const uint32_t endOff   = startOff + seqSize;
        startBit                = startOff * 8u;
        const uint32_t totalBits =
                (seqSize - 1u) * 8u + (uint32_t)highbit32(lastByte);
        pos                 = startBit + totalBits;
        aBit                = (pos >= 64u) ? ((pos - 64u) & ~63u) : 0u;
        const uint32_t aOff = aBit >> 3;
        const uint64_t wa   = (aOff + 8u <= endOff)
                  ? __ldg(reinterpret_cast<const uint64_t*>(base + aOff))
                  : loadWordClamped(
                          reinterpret_cast<const uint64_t*>(base + aOff),
                          lo,
                          end);
        const uint64_t wb   = (aOff + 16u <= endOff)
                  ? __ldg(reinterpret_cast<const uint64_t*>(base + aOff + 8u))
                  : ((aOff + 8u < endOff)
                             ? loadWordClamped(
                                     reinterpret_cast<const uint64_t*>(
                                             base + aOff + 8u),
                                     lo,
                                     end)
                             : 0ull);
        w0                  = (uint32_t)wa;
        w1                  = (uint32_t)(wa >> 32);
        w2                  = (uint32_t)wb;
        w3                  = (uint32_t)(wb >> 32);
        if (aBit >= 64u) {
            const uint64_t wn =
                    __ldg(reinterpret_cast<const uint64_t*>(base + aOff - 8u));
            wn0 = (uint32_t)wn;
            wn1 = (uint32_t)(wn >> 32);
        } else {
            wn0 = 0u;
            wn1 = 0u;
        }
        return true;
    }

    /// Slides by 64 bits when `pos < aBit + 64`. Caller guarantees `aBit >=
    /// 128` before the call so `base + (aBit >> 3) - 8` stays inside `[base,
    /// end)`.
    __device__ __forceinline__ void slideFast()
    {
        const bool s = pos < aBit + 64u;
        w2           = s ? w0 : w2;
        w3           = s ? w1 : w3;
        w0           = s ? wn0 : w0;
        w1           = s ? wn1 : w1;
        aBit -= s ? 64u : 0u;
        if (s) {
            const uint32_t aOff = aBit >> 3;
            const uint64_t wn =
                    __ldg(reinterpret_cast<const uint64_t*>(base + aOff - 8u));
            wn0 = (uint32_t)wn;
            wn1 = (uint32_t)(wn >> 32);
        }
    }

    __device__ __forceinline__ void slideChecked()
    {
        const bool s = (pos < aBit + 64u) && (aBit >= 64u);
        w2           = s ? w0 : w2;
        w3           = s ? w1 : w3;
        w0           = s ? wn0 : w0;
        w1           = s ? wn1 : w1;
        aBit -= s ? 64u : 0u;
        if (s && aBit >= 64u) {
            const uint32_t aOff = aBit >> 3;
            const uint64_t wn =
                    __ldg(reinterpret_cast<const uint64_t*>(base + aOff - 8u));
            wn0 = (uint32_t)wn;
            wn1 = (uint32_t)(wn >> 32);
        }
    }

    /// Extracts 32 bits starting at @p bitPos inside `[aBit, aBit + 128)`.
    __device__ __forceinline__ uint32_t peek32At(uint32_t bitPos) const
    {
        const uint32_t d  = bitPos - aBit;
        const bool b5     = (d & 32u) != 0;
        const bool b6     = (d & 64u) != 0;
        const uint32_t lo = b6 ? (b5 ? w3 : w2) : (b5 ? w1 : w0);
        const uint32_t hi = b6 ? (b5 ? 0u : w3) : (b5 ? w2 : w1);
        return __funnelshift_r(lo, hi, d);
    }
};

/// Lane-0 entropy walk for one tile: decodes symbol triples, skips extra
/// fields, updates FSE states, and saves compact descriptors in @p descOut.
/// Returns 0 on bitstream underflow or unconsumed trailing bits.
template <int kWarp, bool kTagged = true>
__device__ __forceinline__ int walkTile(
        WalkBitWindow& win,
        uint32_t& llState,
        uint32_t& mlState,
        uint32_t& ofState,
        const uint2* __restrict__ llW,
        const uint2* __restrict__ mlW,
        const uint2* __restrict__ ofW,
        uint2* __restrict__ descOut,
        uint32_t tileCount,
        bool isLastTile,
        uint32_t maxStep)
{
    using W                  = WarpOps<kWarp>;
    int walkOk               = 1;
    const uint32_t fullSteps = isLastTile ? tileCount - 1u : tileCount;
    // Steps of at most 64 bits cannot cross below aBit. Keep a 256-bit
    // margin above startBit + fullSteps * maxStep for the lookahead loads.
    const bool safeTile = (maxStep <= 64u)
            && (win.pos >= win.startBit + fullSteps * maxStep + 256u);
    if (safeTile) {
        if (fullSteps > 0u) {
            const uint32_t pfOff       = win.aBit >> 3;
            const uint32_t seqStartOff = (win.startBit + 7u) >> 3;
            if (pfOff >= seqStartOff + 128u) {
                SeqBitReader::prefetchL1(win.base + pfOff - 128u);
            }
            if (pfOff >= seqStartOff + 256u) {
                SeqBitReader::prefetchL1(win.base + pfOff - 256u);
            }
            if (pfOff >= seqStartOff + 384u) {
                SeqBitReader::prefetchL1(win.base + pfOff - 384u);
            }
            if (pfOff >= seqStartOff + 512u) {
                SeqBitReader::prefetchL1(win.base + pfOff - 512u);
            }
            const uint64_t wpInit = __ldg(
                    reinterpret_cast<const uint64_t*>(win.base + pfOff - 16u));
            uint32_t wp0        = (uint32_t)wpInit;
            uint32_t wp1        = (uint32_t)(wpInit >> 32);
            const auto stepOnce = [&](uint32_t k) {
                const uint2 le = llW[llState];
                const uint2 me = mlW[mlState];
                const uint2 oe = ofW[ofState];
                const uint32_t step =
                        (le.y >> 27) + (me.y >> 27) + (oe.y >> 26);
                const uint32_t oldPos   = win.pos;
                const uint32_t statePos = oldPos - step;
                const uint32_t raw      = win.peek32At(statePos);
                const uint32_t no       = (oe.y >> 8) & 15u;
                const uint32_t nm       = (me.y >> 9) & 15u;
                ofState                 = oe.x + (raw & (oe.y & 255u));
                mlState                 = me.x + ((raw >> no) & (me.y & 511u));
                llState = le.x + ((raw >> (no + nm)) & (le.y & 511u));
                const uint32_t symPack = (oe.y & 0x0001F000u)
                        | (le.y & 0x007E0000u) | ((me.y & 0x0007E000u) << 10);
                descOut[k]   = make_uint2(oldPos, symPack);
                win.pos      = statePos;
                const bool s = statePos < win.aBit + 64u;
                win.w2       = s ? win.w0 : win.w2;
                win.w3       = s ? win.w1 : win.w3;
                win.w0       = s ? win.wn0 : win.w0;
                win.w1       = s ? win.wn1 : win.w1;
                win.wn0      = s ? wp0 : win.wn0;
                win.wn1      = s ? wp1 : win.wn1;
                win.aBit -= s ? 64u : 0u;
                if (s) {
                    const uint64_t wp =
                            __ldg(reinterpret_cast<const uint64_t*>(
                                    win.base + (win.aBit >> 3) - 16u));
                    wp0 = (uint32_t)wp;
                    wp1 = (uint32_t)(wp >> 32);
                }
            };
            if constexpr (kTagged) {
#pragma unroll 4
                for (uint32_t k = 0; k < fullSteps; ++k) {
                    stepOnce(k);
                }
            } else {
#pragma unroll 2
                for (uint32_t k = 0; k < fullSteps; ++k) {
                    stepOnce(k);
                }
            }
        }
    } else if (win.pos >= win.startBit + fullSteps * maxStep + 256u) {
        for (uint32_t k = 0; k < fullSteps; ++k) {
            const uint2 le        = llW[llState];
            const uint2 me        = mlW[mlState];
            const uint2 oe        = ofW[ofState];
            const uint32_t step   = (le.y >> 27) + (me.y >> 27) + (oe.y >> 26);
            const uint32_t oldPos = win.pos;
            const uint32_t statePos = oldPos - step;
            if (statePos < win.aBit) {
                win.pos = statePos;
                win.slideFast();
            }
            const uint32_t raw = win.peek32At(statePos);
            const uint32_t no  = (oe.y >> 8) & 15u;
            const uint32_t nm  = (me.y >> 9) & 15u;
            ofState            = oe.x + (raw & (oe.y & 255u));
            mlState            = me.x + ((raw >> no) & (me.y & 511u));
            llState            = le.x + ((raw >> (no + nm)) & (le.y & 511u));
            const uint32_t symPack = (oe.y & 0x0001F000u) | (le.y & 0x007E0000u)
                    | ((me.y & 0x0007E000u) << 10);
            descOut[k] = make_uint2(oldPos, symPack);
            win.pos    = statePos;
            win.slideFast();
        }
    } else {
        for (uint32_t k = 0; k < fullSteps; ++k) {
            const uint2 le        = llW[llState];
            const uint2 me        = mlW[mlState];
            const uint2 oe        = ofW[ofState];
            const uint32_t step   = (le.y >> 27) + (me.y >> 27) + (oe.y >> 26);
            const uint32_t oldPos = win.pos;
            if (oldPos < win.startBit + step) {
                walkOk = 0;
                break;
            }
            const uint32_t statePos = oldPos - step;
            if (statePos < win.aBit) {
                win.pos = statePos;
                win.slideChecked();
            }
            const uint32_t raw = win.peek32At(statePos);
            const uint32_t no  = (oe.y >> 8) & 15u;
            const uint32_t nm  = (me.y >> 9) & 15u;
            ofState            = oe.x + (raw & (oe.y & 255u));
            mlState            = me.x + ((raw >> no) & (me.y & 511u));
            llState            = le.x + ((raw >> (no + nm)) & (le.y & 511u));
            const uint32_t symPack = (oe.y & 0x0001F000u) | (le.y & 0x007E0000u)
                    | ((me.y & 0x0007E000u) << 10);
            descOut[k] = make_uint2(oldPos, symPack);
            win.pos    = statePos;
            win.slideChecked();
        }
    }
    if (walkOk && isLastTile) {
        const uint2 le         = llW[llState];
        const uint2 me         = mlW[mlState];
        const uint2 oe         = ofW[ofState];
        const uint32_t symPack = (oe.y & 0x0001F000u) | (le.y & 0x007E0000u)
                | ((me.y & 0x0007E000u) << 10);
        descOut[fullSteps] = make_uint2(win.pos, symPack);
        const uint32_t nl  = (uint32_t)W::popc(le.y & 511u);
        const uint32_t nm  = (me.y >> 9) & 15u;
        const uint32_t no  = (oe.y >> 8) & 15u;
        const uint32_t extra =
                ((le.y >> 27) - nl) + ((me.y >> 27) - nm) + ((oe.y >> 26) - no);
        if (win.pos != win.startBit + extra) {
            walkOk = 0;
        } else {
            win.pos = win.startBit;
        }
    }
    return walkOk;
}

/// Element of the associative monoid acting on the 3-tuple of repeat offsets
/// `(r0, r1, r2)`. Each entry is either an explicit offset (< kRepTag) or a
/// tagged reference `repTag(j) | delta` denoting `input.r[j] - delta`.
struct RepTransform {
    uint32_t e0;
    uint32_t e1;
    uint32_t e2;
};

__device__ __forceinline__ uint32_t
applyRepElem(uint32_t b, uint32_t a0, uint32_t a1, uint32_t a2, bool& underflow)
{
    if ((b & kRepTag) == 0u) {
        return b;
    }
    const uint32_t j = (b >> 27) & 3u;
    const uint32_t d = b & ((1u << 27) - 1u);
    const uint32_t a = j == 0u ? a0 : (j == 1u ? a1 : a2);
    if ((a & kRepTag) != 0u) {
        return a + d;
    }
    if (a < d) {
        underflow = true;
    }
    return a - d;
}

__device__ __forceinline__ RepTransform
composeRep(RepTransform a, RepTransform b, bool& underflow)
{
    return RepTransform{
        applyRepElem(b.e0, a.e0, a.e1, a.e2, underflow),
        applyRepElem(b.e1, a.e0, a.e1, a.e2, underflow),
        applyRepElem(b.e2, a.e0, a.e1, a.e2, underflow),
    };
}

__device__ __forceinline__ RepTransform
seqRepTransform(uint32_t offsetValue, uint32_t ll, bool& laneFar)
{
    if (offsetValue > 3u) {
        const uint32_t d = offsetValue - 3u;
        if (d >= kRepTag) {
            laneFar = true;
            return RepTransform{ 0u, repTag(0), repTag(1) };
        }
        return RepTransform{ d, repTag(0), repTag(1) };
    }
    const uint32_t idx = offsetValue - 1u + (ll == 0u ? 1u : 0u);
    if (idx == 0u) {
        return RepTransform{ repTag(0), repTag(1), repTag(2) };
    }
    if (idx == 1u) {
        return RepTransform{ repTag(1), repTag(0), repTag(2) };
    }
    if (idx == 2u) {
        return RepTransform{ repTag(2), repTag(0), repTag(1) };
    }
    return RepTransform{ repTag(0) + 1u, repTag(0), repTag(1) };
}

__device__ __forceinline__ void decodeExtraBits(
        uint2 d,
        const SeqCodeTables& codes,
        const uint64_t* base64,
        uint32_t fullQwords,
        const uint8_t* lo,
        const uint8_t* end,
        uint32_t& llOut,
        uint32_t& mlOut,
        uint32_t& offValOut)
{
    const uint32_t pos    = d.x;
    const uint32_t sp     = d.y;
    const uint32_t ofBits = (sp >> 12) & 31u;
    const uint32_t llSym  = (sp >> 17) & 63u;
    const uint32_t mlSym  = (sp >> 23) & 63u;
    const uint32_t llCode = codes.ll[llSym];
    const uint32_t mlCode = codes.ml[mlSym];
    const uint32_t llBits = llCode >> 24;
    const uint32_t mlBits = mlCode >> 24;
    const uint32_t extra  = ofBits + mlBits + llBits;
    uint64_t extraWord    = 0ull;
    if (extra != 0u) {
        const uint32_t llPos = pos - extra;
        const uint32_t qIdx  = llPos >> 6;
        const uint32_t sh    = llPos & 63u;
        const uint64_t q0    = qIdx < fullQwords
                   ? __ldg(base64 + qIdx)
                   : loadWordClamped(base64 + qIdx, lo, end);
        const uint64_t q1    = (sh + extra > 64u)
                   ? (qIdx + 1u < fullQwords
                              ? __ldg(base64 + qIdx + 1u)
                              : loadWordClamped(base64 + qIdx + 1u, lo, end))
                   : 0ull;
        extraWord = (sh == 0u) ? q0 : ((q0 >> sh) | (q1 << (64u - sh)));
    }
    const uint32_t llExtra = (uint32_t)extraWord & ((1u << llBits) - 1u);
    const uint32_t mlExtra =
            (uint32_t)(extraWord >> llBits) & ((1u << mlBits) - 1u);
    const uint32_t ofExtra =
            (uint32_t)(extraWord >> (llBits + mlBits)) & ((1u << ofBits) - 1u);
    llOut     = (llCode & 0xFFFFFFu) + llExtra;
    mlOut     = (mlCode & 0xFFFFFFu) + mlExtra;
    offValOut = (1u << ofBits) + ofExtra;
}

/// Decoupled warp-parallel FSE sequence decoder. All @p kWarp lanes call this
/// function together. Lane 0 walks @p kTile FSE states into shared descriptors;
/// all lanes then extract extra bits, resolve repeat offsets with a warp
/// prefix scan and sum match bytes. Each lane writes consecutive entries,
/// so the global stores are strided across lanes.
template <int kWarp, int kTile, bool kTagged, typename OnTile>
__device__ __forceinline__ bool decodeParallelSequences(
        const uint8_t* seq,
        uint32_t seqSize,
        const uint8_t* lo,
        const uint8_t* hi,
        uint32_t nbSeq,
        ParallelSeqTables& sm,
        const int logs[3],
        uint32_t rep[3],
        uint2* out,
        uint32_t& matchBytesOut,
        int lane,
        OnTile&& onTile,
        uint32_t maxStep = kMaxSeqBits)
{
    using W                = WarpOps<kWarp>;
    constexpr int kPerLane = kTile / kWarp;
    static_assert(kPerLane >= 1 && kPerLane * kWarp == kTile);

    WalkBitWindow win{};
    uint32_t llState = 0;
    uint32_t ofState = 0;
    uint32_t mlState = 0;
    bool initOk      = true;
    if (lane == 0) {
        initOk = win.init(seq, seqSize, lo, hi);
        if (initOk) {
            const uint32_t llLog    = (uint32_t)logs[0];
            const uint32_t ofLog    = (uint32_t)logs[1];
            const uint32_t mlLog    = (uint32_t)logs[2];
            const uint32_t initBits = llLog + ofLog + mlLog;
            if (win.pos < win.startBit + initBits) {
                initOk = false;
            } else {
                const uint32_t nextPos = win.pos - initBits;
                const uint32_t raw     = win.peek32At(nextPos);
                mlState                = raw & ((1u << mlLog) - 1u);
                ofState                = (raw >> mlLog) & ((1u << ofLog) - 1u);
                llState = (raw >> (mlLog + ofLog)) & ((1u << llLog) - 1u);
                win.pos = nextPos;
                win.slideChecked();
            }
        }
    }
    if (!W::shfl(initOk ? 1 : 0, 0)) {
        return false;
    }
    if (nbSeq == 0u) {
        matchBytesOut = 0u;
        return W::shfl(win.pos == win.startBit ? 1 : 0, 0) != 0;
    }

    const uintptr_t baseAddr =
            reinterpret_cast<uintptr_t>(seq) & ~uintptr_t{ 7 };
    const uint8_t* const basePtr = reinterpret_cast<const uint8_t*>(baseAddr);
    const uint64_t* const base64 = reinterpret_cast<const uint64_t*>(basePtr);
    const uint8_t* const endPtr  = seq + seqSize;
    const uint32_t fullQwords    = (uint32_t)((endPtr - basePtr) >> 3);

    RepTransform curRep{ rep[0], rep[1], rep[2] };
    uint32_t matchBytes = 0;
    bool farOffset      = false;
    bool repWrapped     = false;

    for (uint32_t base = 0; base < nbSeq;) {
        // Start with one warp-sized sub-batch on the two-warp path so the
        // executor warp receives its first sequences without waiting for a
        // full tile.
        const uint32_t tileCap =
                (!kTagged && base == 0u) ? (uint32_t)kWarp : (uint32_t)kTile;
        const uint32_t tileCount = min(tileCap, nbSeq - base);
        const bool isLastTile    = (base + tileCount == nbSeq);

        int walkOk = 1;
        if (lane == 0) {
            walkOk = walkTile<kWarp, kTagged>(
                    win,
                    llState,
                    mlState,
                    ofState,
                    sm.llWalk,
                    sm.mlWalk,
                    sm.ofWalk,
                    sm.desc,
                    tileCount,
                    isLastTile,
                    maxStep);
        }
        walkOk = W::shfl(walkOk, 0);
        W::sync();
        if (!walkOk) {
            return false;
        }

        uint32_t ll[kPerLane];
        uint32_t ml[kPerLane];
        uint32_t offVal[kPerLane];
        uint32_t off[kPerLane];
        RepTransform f[kPerLane];
        uint32_t laneMlSum = 0;
        bool laneFar       = false;
        bool underflow     = repWrapped;

        const uint32_t laneBase = (uint32_t)(lane * kPerLane);
#pragma unroll
        for (int j = 0; j < kPerLane; ++j) {
            const uint32_t s = laneBase + (uint32_t)j;
            if (s < tileCount) {
                decodeExtraBits(
                        sm.desc[s],
                        sm.codes,
                        base64,
                        fullQwords,
                        lo,
                        endPtr,
                        ll[j],
                        ml[j],
                        offVal[j]);
                laneMlSum += ml[j];
                f[j] = seqRepTransform(offVal[j], ll[j], laneFar);
            } else {
                ll[j]     = 0u;
                ml[j]     = 0u;
                offVal[j] = 1u;
                f[j]      = RepTransform{ repTag(0), repTag(1), repTag(2) };
            }
        }

        RepTransform scan = f[0];
#pragma unroll
        for (int j = 1; j < kPerLane; ++j) {
            scan = composeRep(scan, f[j], underflow);
        }

#pragma unroll
        for (unsigned d = 1; d < (unsigned)kWarp; d <<= 1) {
            const uint32_t a0 = W::shflUp(scan.e0, d);
            const uint32_t a1 = W::shflUp(scan.e1, d);
            const uint32_t a2 = W::shflUp(scan.e2, d);
            if (lane >= (int)d) {
                scan = composeRep(RepTransform{ a0, a1, a2 }, scan, underflow);
            }
        }

        const RepTransform rAfter = composeRep(curRep, scan, underflow);
        const uint32_t prev0      = W::shflUp(rAfter.e0, 1);
        const uint32_t prev1      = W::shflUp(rAfter.e1, 1);
        const uint32_t prev2      = W::shflUp(rAfter.e2, 1);
        RepTransform rCur =
                lane == 0 ? curRep : RepTransform{ prev0, prev1, prev2 };

#pragma unroll
        for (int j = 0; j < kPerLane - 1; ++j) {
            rCur   = composeRep(rCur, f[j], underflow);
            off[j] = rCur.e0;
        }
        off[kPerLane - 1] = rAfter.e0;

        if (W::any(underflow)) {
            // Exact serial fallback when a corrupt stream decrements an
            // explicit offset below zero; stays active for remaining tiles of
            // this block so wrapped state stays bit-exact with serial decoding.
            repWrapped = true;
            W::sync();
#pragma unroll
            for (int j = 0; j < kPerLane; ++j) {
                const uint32_t s = laneBase + (uint32_t)j;
                if (s < tileCount) {
                    sm.desc[s] = make_uint2(offVal[j], ll[j]);
                }
            }
            W::sync();
            uint32_t sr0 = curRep.e0;
            uint32_t sr1 = curRep.e1;
            uint32_t sr2 = curRep.e2;
            int sFar     = 0;
            if (lane == 0) {
                for (uint32_t k = 0; k < tileCount; ++k) {
                    const uint2 p         = sm.desc[k];
                    const uint32_t ov     = p.x;
                    const uint32_t lv     = p.y;
                    const bool literal    = ov > 3u;
                    const uint32_t idx    = ov - 1u + (lv == 0u ? 1u : 0u);
                    const uint32_t rep0m1 = kTagged && (sr0 & kRepTag) != 0
                            ? sr0 + 1u
                            : sr0 - 1u;
                    const uint32_t repV =
                            idx == 1u ? sr1 : (idx == 2u ? sr2 : rep0m1);
                    const uint32_t oVal =
                            literal ? ov - 3u : (idx == 0u ? sr0 : repV);
                    if ((!kTagged || literal) && oVal >= kRepTag) {
                        sFar = 1;
                    }
                    const bool shift2 = literal || idx >= 2u;
                    const bool shift1 = literal || idx >= 1u;
                    sr2               = shift2 ? sr1 : sr2;
                    sr1               = shift1 ? sr0 : sr1;
                    sr0               = oVal;
                    sm.desc[k].x      = oVal;
                }
            }
            W::sync();
#pragma unroll
            for (int j = 0; j < kPerLane; ++j) {
                const uint32_t s = laneBase + (uint32_t)j;
                if (s < tileCount) {
                    off[j] = sm.desc[s].x;
                }
            }
            curRep.e0 = W::shfl(sr0, 0);
            curRep.e1 = W::shfl(sr1, 0);
            curRep.e2 = W::shfl(sr2, 0);
            if (W::shfl(sFar, 0) != 0) {
                farOffset = true;
            }
        } else {
            if (W::any(laneFar)) {
                farOffset = true;
            }
            curRep.e0 = W::shfl(rAfter.e0, kWarp - 1);
            curRep.e1 = W::shfl(rAfter.e1, kWarp - 1);
            curRep.e2 = W::shfl(rAfter.e2, kWarp - 1);
        }

#pragma unroll
        for (int j = 0; j < kPerLane; ++j) {
            const uint32_t s = laneBase + (uint32_t)j;
            if (s < tileCount) {
                out[base + s] = packSequence(ll[j], ml[j], off[j]);
            }
        }

        const uint32_t tileMlSum =
                W::shfl(W::inclusiveSum(laneMlSum, lane), kWarp - 1);
        matchBytes = min(matchBytes + tileMlSum, 1u << 30);

        if constexpr (!kTagged) {
            // Order every lane's global sequence stores at CTA scope before
            // lane 0 publishes the updated sequence count to the executor warp.
            __threadfence_block();
        }
        W::sync();
        if (lane == 0 && !isLastTile) {
            onTile(base + tileCount);
        }
        base += tileCount;
    }

    rep[0]        = curRep.e0;
    rep[1]        = curRep.e1;
    rep[2]        = curRep.e2;
    matchBytesOut = matchBytes;
    return !farOffset;
}

__device__ inline void decodeWideBlock(
        const ZstdFrame* frames,
        Pipeline pl,
        uint32_t* statuses,
        FailureOutputs failure,
        uint8_t* smem)
{
    using W           = WarpOps<kWarpSize>;
    const int lane    = (int)threadIdx.x;
    const uint32_t gb = seqBlockAt(pl, blockIdx.x);
    BlockDesc& b      = pl.blocks_d[gb];
    const uint32_t fi = b.frame;
    const bool ready  = lane == 0 && frameOkForBlock(statuses[fi]);
    if (!W::shfl(ready, 0)) {
        return;
    }
    const ZstdFrame f     = frames[fi];
    ParallelSeqTables& sm = *reinterpret_cast<ParallelSeqTables*>(smem);
    int logs[3];
    buildNarrowSeqTables<kWarpSize>(f, b, sm, logs, lane);
    uint2* const out = pl.seqs_d + pl.seqBase_d[fi] + b.seqStart;
    if (b.nbSeq < kMinParallelSeq) {
        if (lane != 0) {
            return;
        }
        if (!decodeLaneBlock(
                    f,
                    b,
                    out,
                    narrowWalkPtr(sm.llWalk, SeqKind::literalLength),
                    narrowWalkPtr(sm.ofWalk, SeqKind::offset),
                    narrowWalkPtr(sm.mlWalk, SeqKind::matchLength),
                    logs,
                    sm.codes,
                    pl.scans_d[fi].blockSizeMax)) {
            writeFinalStatus(
                    statuses, fi, ZstdFrameStatus::corruption, f, failure);
        }
        return;
    }
    const uint32_t maxStep = expandParallelSeqTables<kWarpSize>(sm, logs, lane);
    uint32_t rep[3]        = { repTag(0), repTag(1), repTag(2) };
    uint32_t matchBytes    = 0;
    const bool ok = decodeParallelSequences<kWarpSize, kParSeqTile, true>(
            f.src_d + b.seqOff,
            b.seqSizeOrLitStageEnd,
            f.src_d,
            f.src_d + f.srcSize,
            b.nbSeq,
            sm,
            logs,
            rep,
            out,
            matchBytes,
            lane,
            [](uint32_t) {},
            maxStep);
    if (lane == 0) {
        b.outSize      = b.litSize + matchBytes;
        b.descOrRep[0] = rep[0];
        b.descOrRep[1] = rep[1];
        b.descOrRep[2] = rep[2];
        if (!ok || matchBytes > pl.scans_d[fi].blockSizeMax - b.litSize) {
            writeFinalStatus(
                    statuses, fi, ZstdFrameStatus::corruption, f, failure);
        }
    }
}

/**
 * Decoder warp: decodes the sequences of the blocks of frame @p fi in order
 * into the frame's sequence region and publishes completed sequences to the
 * executor warp.
 */
template <int kWarp>
__device__ void decodeFrameSequences(
        const ZstdFrame& f,
        uint32_t fi,
        const Pipeline& pl,
        TwoWarpSmem& sm,
        int lane)
{
    using W                       = WarpOps<kWarp>;
    const FrameScan scan          = pl.scans_d[fi];
    const BlockDesc* const blocks = pl.blocks_d + pl.blockBase_d[fi];
    uint2* const frameSeq         = pl.seqs_d + pl.seqBase_d[fi];
    uint32_t rep[3]               = { 1, 4, 8 };
    for (uint32_t k = 0; k < scan.numBlocks; ++k) {
        const BlockDesc& b = blocks[k];
        if (b.type != kBlockCompressed || b.nbSeq == 0) {
            continue;
        }
        uint32_t aborted = 0;
        if (lane == 0) {
            aborted = loadRelaxed(sm.abort);
        }
        if (W::shfl(aborted, 0) != 0) {
            return;
        }
        int logs[3];
        buildNarrowSeqTables<kWarp>(f, b, sm.tables, logs, lane);
        const uint32_t first = b.seqStart;
        const uint32_t nbSeq = b.nbSeq;
        if (nbSeq < kMinParallelSeq) {
            bool ok = true;
            if (lane == 0) {
                uint2* next = frameSeq + first;
                ok          = decodeLaneSequences<false>(
                        f.src_d + b.seqOff,
                        b.seqSizeOrLitStageEnd,
                        f.src_d,
                        f.src_d + f.srcSize,
                        nbSeq,
                        narrowWalkPtr(sm.tables.llWalk, SeqKind::literalLength),
                        narrowWalkPtr(sm.tables.ofWalk, SeqKind::offset),
                        narrowWalkPtr(sm.tables.mlWalk, SeqKind::matchLength),
                        logs,
                        sm.tables.codes,
                        rep,
                        [&](uint32_t i,
                            uint32_t ll,
                            uint32_t ml,
                            uint32_t offset) {
                            *next++ = packSequence(ll, ml, offset);
                            if (((i + 1) & (kWarp - 1)) == 0 && i + 1 < nbSeq) {
                                storeRelease(sm.published, first + i + 1);
                            }
                        });
                storeRelease(sm.published, ok ? first + nbSeq : kPublishError);
            }
            if (!W::shfl(ok ? 1 : 0, 0)) {
                return;
            }
            rep[0] = W::shfl(rep[0], 0);
            rep[1] = W::shfl(rep[1], 0);
            rep[2] = W::shfl(rep[2], 0);
            W::sync();
            continue;
        }
        const uint32_t maxStep =
                expandParallelSeqTables<kWarp>(sm.tables, logs, lane);
        uint32_t matchBytes = 0;
        const bool ok = decodeParallelSequences<kWarp, kParSeqTile, false>(
                f.src_d + b.seqOff,
                b.seqSizeOrLitStageEnd,
                f.src_d,
                f.src_d + f.srcSize,
                nbSeq,
                sm.tables,
                logs,
                rep,
                frameSeq + first,
                matchBytes,
                lane,
                [&](uint32_t written) {
                    storeRelease(sm.published, first + written);
                },
                maxStep);
        if (lane == 0) {
            storeRelease(sm.published, ok ? first + nbSeq : kPublishError);
        }
        if (!ok) {
            return;
        }
        W::sync();
    }
}

/// Huffman table state of the executor warp.
struct HufTableState {
    uint32_t treeOff; // tree description of the table in shared memory
    int tableLog;
    uint32_t headerSize; // size of that tree description
};

/**
 * Decodes the Huffman literals of block @p b to @p litDst with the executor
 * warp. Reads and builds the tree first unless the table in shared memory
 * comes from the same tree description. @returns false on corruption.
 */
template <int kWarp>
__device__ bool decodeBlockHufLiterals(
        const ZstdFrame& f,
        const BlockDesc& b,
        uint8_t* litDst,
        TwoWarpSmem& sm,
        HufTableState& ht,
        int lane)
{
    using W                     = WarpOps<kWarp>;
    const uint8_t* const src    = f.src_d;
    const uint8_t* const srcEnd = src + f.srcSize;
    if (b.hufTreeOff != ht.treeOff) {
        HufTreeInfo info{ 0, 0, 0 };
        if (lane == 0) {
            info = readHufTree(
                    src + b.hufTreeOff,
                    (size_t)(srcEnd - (src + b.hufTreeOff)),
                    src,
                    srcEnd,
                    sm.hufScratch);
        }
        info.headerSize = W::shfl(info.headerSize, 0);
        info.nbSymbols  = W::shfl(info.nbSymbols, 0);
        info.tableLog   = W::shfl(info.tableLog, 0);
        if (info.headerSize == 0) {
            return false;
        }
        buildHufTableWarp<kWarp>(
                sm.hufTable,
                sm.hufScratch,
                info.nbSymbols,
                info.tableLog,
                lane);
        ht = HufTableState{ b.hufTreeOff, info.tableLog, info.headerSize };
    }
    uint32_t streams     = b.srcOrLitOff;
    uint32_t streamsSize = b.litCSize;
    if (b.litType == kLitCompressed) {
        // The tree description starts the block's literals.
        if (ht.headerSize >= streamsSize) {
            return false;
        }
        streams += ht.headerSize;
        streamsSize -= ht.headerSize;
    }
    return decodeHufLiterals<kWarp>(
            src,
            srcEnd,
            ht.tableLog,
            src + streams,
            streamsSize,
            b.litSize,
            b.singleStream != 0,
            sm.hufTable,
            litDst,
            lane);
}

/**
 * Executor warp: writes the blocks of frame @p fi in order. It copies raw and
 * RLE content, decodes Huffman literals (to the end of the block's largest
 * possible output when the block has sequences, as decodeCompressedBlock
 * does), and executes each published sub-batch of sequences.
 * @returns false on corruption, including a decode error of the decoder warp.
 */
template <int kWarp>
__device__ bool executeFrameSequences(
        const ZstdFrame& f,
        uint32_t fi,
        const Pipeline& pl,
        TwoWarpSmem& sm,
        int lane)
{
    using W                       = WarpOps<kWarp>;
    const FrameScan scan          = pl.scans_d[fi];
    const BlockDesc* const blocks = pl.blocks_d + pl.blockBase_d[fi];
    const uint2* const frameSeq   = pl.seqs_d + pl.seqBase_d[fi];
    const uint8_t* const src      = f.src_d;
    const uint8_t* const srcEnd   = src + f.srcSize;
    uint8_t* const dst            = f.dst_d;
    uint8_t* const dstEnd         = dst + f.dstSize;
    const uint32_t dstSize        = (uint32_t)f.dstSize;
    OutWindow win{
        sm.window, (uint32_t)(reinterpret_cast<uintptr_t>(dst) & 15), 0, 0, 0
    };
    HufTableState ht{ ~0u, 0, 0 };
    uint32_t pos = 0;
    for (uint32_t k = 0; k < scan.numBlocks; ++k) {
        const BlockDesc& b  = blocks[k];
        const uint32_t left = dstSize - pos;
        if (b.type != kBlockCompressed) {
            if (b.outSize > left) {
                return false;
            }
            if (b.type == kBlockRaw) {
                warpCopyForward<kWarp>(
                        dst + pos,
                        src + b.srcOrLitOff,
                        b.outSize,
                        lane,
                        src,
                        srcEnd);
            } else {
                warpFill<kWarp>(dst + pos, b.rleByte, b.outSize, lane);
            }
            pos += b.outSize;
            emptyWindowAt(win, pos);
            continue;
        }
        const uint32_t maxOut = min(scan.blockSizeMax, left);
        if (b.litSize > maxOut) {
            return false;
        }
        const bool huf =
                b.litType == kLitCompressed || b.litType == kLitTreeless;
        uint8_t* const litDst =
                dst + pos + (b.nbSeq == 0 ? 0 : maxOut - b.litSize);
        if (huf && !decodeBlockHufLiterals<kWarp>(f, b, litDst, sm, ht, lane)) {
            return false;
        }
        W::sync();
        if (b.nbSeq == 0) {
            if (b.litType == kLitRaw) {
                warpCopyForward<kWarp>(
                        dst + pos,
                        src + b.srcOrLitOff,
                        b.litSize,
                        lane,
                        src,
                        srcEnd);
            } else if (b.litType == kLitRle) {
                warpFill<kWarp>(dst + pos, b.rleByte, b.litSize, lane);
            }
            pos += b.litSize;
            emptyWindowAt(win, pos);
            continue;
        }
        const LiteralSource lits{
            huf ? litDst : src + b.srcOrLitOff,
            b.litType == kLitRle,
            b.rleByte,
            huf,
            huf ? litDst : src,
            huf ? litDst + b.litSize : srcEnd,
        };
        const SeqLimits lim{ b.litSize, maxOut - b.litSize, pos };
        SubBatchCursor cur{ 0, 0 };
        const uint2* const seqs = frameSeq + b.seqStart;
        for (uint32_t base = 0; base < b.nbSeq; base += kWarp) {
            const int count = (int)min((uint32_t)kWarp, b.nbSeq - base);
            // Lane 0 waits; the warp sync orders the other lanes' loads of
            // the sub-batch after its acquire.
            const uint32_t need = b.seqStart + base + (uint32_t)count;
            uint32_t published  = 0;
            if (lane == 0) {
                while ((published = loadAcquire(sm.published)) < need) {
                }
            }
            W::sync();
            if (W::shfl(published, 0) == kPublishError) {
                return false;
            }
            SubBatch sb{};
            if (lane < count) {
                unpackSequence(seqs[base + lane], sb.ll, sb.ml, sb.off);
            }
            if (!prepareSubBatch<kWarp>(sb, count, cur, lim, lane)) {
                return false;
            }
            runSubBatch<kWarp>(
                    sb, count, pos, cur, lits, false, dst, dstEnd, win, lane);
            cur.out += sb.total;
            cur.lit += sb.totalLit;
        }
        pos += finishBlock<kWarp>(
                pos, cur, b.litSize, lits, false, dst, win, lane);
    }
    return pos == dstSize;
}

/**
 * Decodes frames that the scan accepted, one CTA of two warps per frame:
 * warp 0 decodes sequences (decodeFrameSequences), warp 1 writes the output
 * (executeFrameSequences). Uses the scan's block descriptors and the frame's
 * sequence region of the pipeline scratch.
 */
template <int kWarp>
__global__ void __launch_bounds__(2 * kWarp) decodeFramesTwoWarpKernel(
        const ZstdFrame* __restrict__ frames,
        uint32_t numFrames,
        Pipeline pl,
        uint32_t* __restrict__ statuses,
        FailureOutputs failure)
{
    extern __shared__ __align__(16) uint8_t smem[];
    TwoWarpSmem& sm = *reinterpret_cast<TwoWarpSmem*>(smem);
    const int warp  = static_cast<int>(threadIdx.x) / kWarp;
    const int lane  = static_cast<int>(threadIdx.x) % kWarp;
    for (uint32_t fi = blockIdx.x; fi < numFrames; fi += gridDim.x) {
        if (threadIdx.x == 0) {
            sm.published = 0;
            sm.abort     = 0;
        }
        const bool scanned = statuses[fi] == (uint32_t)ZstdFrameStatus::ok;
        __syncthreads();
        if (scanned) {
            const ZstdFrame f = frames[fi];
            if (warp == 0) {
                decodeFrameSequences<kWarp>(f, fi, pl, sm, lane);
            } else if (!executeFrameSequences<kWarp>(f, fi, pl, sm, lane)) {
                if (lane == 0) {
                    storeRelaxed(sm.abort, 1);
                    writeFinalStatus(
                            statuses,
                            fi,
                            ZstdFrameStatus::corruption,
                            f,
                            failure);
                }
            }
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// Match resolution by pointer jumping (ZstdMatchResolution::pointerJump).
//
// After the sequence decode, the output position of every literal and match
// byte is known. A literal byte is final once it is copied. A match byte at
// position p equals the byte at p - offset, which is a literal byte or
// another match byte, always at a lower position of the same frame. So every
// match byte has a chain of earlier positions that ends at a literal byte.
// The pointer array holds, for each position, a position with the same byte:
// the position itself for a literal byte, the source for a match byte.
//
// - jumpBlocksKernel copies the literals of each block to their final
//   positions and writes the pointer of each match byte, one CTA per block.
//   An overlapping match (offset < length) points every byte into the period
//   before the match, so no chain runs inside one match.
// - jumpResolveKernel follows the chain of each match byte to its literal
//   byte and copies it. It writes the resolved position back if it shortens
//   the chain. Warps take tiles in position order, so later tiles can use
//   pointers that earlier tiles resolved.
//
// A thread never waits for another thread: it reads whatever pointer is
// there. Every pointer value that a thread can read or store, old or new, is
// a position with the same byte, so a stale read only makes a chain longer.
// Pointers only point down, and a literal pointer never changes, so every
// chain ends. Frame-local: offsets are checked against the frame position
// before any pointer is written.
// -----------------------------------------------------------------------------

/**
 * Scratch of the pointer-jump resolution, kept separate from Pipeline so the
 * scan kernel's by-value Pipeline parameter stays small. ptr_d holds the
 * source position of each output position. positions is a multiple of 4.
 */
struct JumpState {
    uint32_t* ptr_d;
    uint32_t positions;
    /// First position of each frame, then the end of the last frame. A
    /// frame whose range is shorter than its content executes its sequences
    /// on one warp instead (isJumpFrame).
    uint32_t* base_d;
};

/// The first position of frame @p fi in the pointer array.
__device__ __forceinline__ uint32_t jumpBase(const JumpState& js, uint32_t fi)
{
    return js.base_d[fi];
}

/// Makes every position a literal: its own source.
__global__ void jumpInitKernel(JumpState js, const uint32_t* counters)
{
    // Without sequences, every pointer would stay a self-pointer and the
    // resolver would write nothing. Skip both passes over the array.
    if (seqWorkCount(counters) == 0) {
        return;
    }
    const uint32_t quads = js.positions / 4;
    uint4* const ptr4    = reinterpret_cast<uint4*>(js.ptr_d);
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < quads;
         i += gridDim.x * blockDim.x) {
        const uint32_t p = 4 * i;
        ptr4[i]          = make_uint4(p, p + 1, p + 2, p + 3);
    }
}

/**
 * Writes the repeat offsets at the start of each block with sequences, as
 * the serial execution resolves them, one warp per frame. The lanes load 32
 * blocks at a time; the resolution then runs block by block on every lane.
 */
template <int kWarp>
__global__ void __launch_bounds__(kWarp) jumpRepKernel(
        uint32_t numFrames,
        const ZstdFrame* __restrict__ frames,
        Pipeline pl,
        JumpState js,
        const uint32_t* __restrict__ statuses)
{
    using W        = WarpOps<kWarp>;
    const int lane = static_cast<int>(threadIdx.x);
    for (uint32_t fi = blockIdx.x; fi < numFrames; fi += gridDim.x) {
        if (statuses[fi] != (uint32_t)ZstdFrameStatus::ok
            || !isJumpFrame(js.base_d, fi, frames[fi].dstSize)) {
            continue;
        }
        const uint32_t numBlocks = pl.scans_d[fi].numBlocks;
        const uint32_t base      = pl.blockBase_d[fi];
        uint32_t rep[3]          = { 1, 4, 8 };
        for (uint32_t k0 = 0; k0 < numBlocks; k0 += kWarp) {
            bool seqs    = false;
            uint32_t fr0 = 0;
            uint32_t fr1 = 0;
            uint32_t fr2 = 0;
            if (k0 + lane < numBlocks) {
                const BlockDesc& b = pl.blocks_d[base + k0 + lane];
                seqs               = b.type == kBlockCompressed && b.nbSeq != 0;
                fr0                = b.descOrRep[0];
                fr1                = b.descOrRep[1];
                fr2                = b.descOrRep[2];
            }
            const uint32_t n = min((uint32_t)kWarp, numBlocks - k0);
            for (uint32_t j = 0; j < n; ++j) {
                if (!W::shfl(seqs, j)) {
                    continue;
                }
                if ((uint32_t)lane == j) {
                    uint32_t* const out = pl.blocks_d[base + k0 + j].descOrRep;
                    out[0]              = rep[0];
                    out[1]              = rep[1];
                    out[2]              = rep[2];
                }
                const uint32_t r0 =
                        resolveRep(W::shfl(fr0, j), rep[0], rep[1], rep[2]);
                const uint32_t r1 =
                        resolveRep(W::shfl(fr1, j), rep[0], rep[1], rep[2]);
                const uint32_t r2 =
                        resolveRep(W::shfl(fr2, j), rep[0], rep[1], rep[2]);
                rep[0] = r0;
                rep[1] = r1;
                rep[2] = r2;
            }
        }
    }
}

/// Copies non-overlapping bytes with aligned 32-bit stores to limit register
/// use in jumpBlocksKernel.
__device__ __forceinline__ void
jumpLaneCopy(uint8_t* dst, const uint8_t* src, uint32_t n)
{
    if (n >= 4u) {
        while ((reinterpret_cast<uintptr_t>(dst) & 3u) != 0u) {
            *dst++ = *src++;
            --n;
        }
        if ((reinterpret_cast<uintptr_t>(src) & 3u) == 0u) {
            while (n >= 8u) {
                const uint32_t w0 = *reinterpret_cast<const uint32_t*>(src);
                const uint32_t w1 = *reinterpret_cast<const uint32_t*>(src + 4);
                *reinterpret_cast<uint32_t*>(dst)     = w0;
                *reinterpret_cast<uint32_t*>(dst + 4) = w1;
                src += 8;
                dst += 8;
                n -= 8;
            }
            if (n >= 4u) {
                *reinterpret_cast<uint32_t*>(dst) =
                        *reinterpret_cast<const uint32_t*>(src);
                src += 4;
                dst += 4;
                n -= 4;
            }
        } else {
            while (n >= 4u) {
                const uint32_t b0 = src[0];
                const uint32_t b1 = src[1];
                const uint32_t b2 = src[2];
                const uint32_t b3 = src[3];
                *reinterpret_cast<uint32_t*>(dst) =
                        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                src += 4;
                dst += 4;
                n -= 4;
            }
        }
    }
    while (n > 0u) {
        *dst++ = *src++;
        --n;
    }
}

/// Copies the literal runs of a prepared sub-batch to their final bytes.
/// The source never overlaps the block's output region.
template <int kWarp>
__device__ __forceinline__ void jumpCopyLiterals(
        const SubBatch& sb,
        uint8_t* blockOut,
        const LiteralSource& lits,
        int lane)
{
    using W = WarpOps<kWarp>;
    if (sb.ll <= kLaneCopyMax) {
        if (lits.rle) {
            laneFill(blockOut + sb.pos, lits.rleByte, sb.ll);
        } else {
            jumpLaneCopy(blockOut + sb.pos, lits.ptr + sb.lp, sb.ll);
        }
    }
    typename W::Mask longMask = W::ballot(sb.ll > kLaneCopyMax);
    while (longMask) {
        const int j      = W::ffs(longMask) - 1;
        const uint32_t p = W::shfl(sb.pos, j);
        const uint32_t q = W::shfl(sb.lp, j);
        const uint32_t n = W::shfl(sb.ll, j);
        if (lits.rle) {
            warpFill<kWarp>(blockOut + p, lits.rleByte, n, lane);
        } else {
            warpCopyForward<kWarp>(
                    blockOut + p, lits.ptr + q, n, lane, lits.lo, lits.hi);
        }
        longMask &= longMask - 1;
    }
}

/// Writes the source pointer of every match byte of a prepared sub-batch.
/// @p blockPtr is the pointer array at the block start, which is position
/// @p blockPos.
template <int kWarp>
__device__ __forceinline__ void jumpWriteMatches(
        const SubBatch& sb,
        uint32_t* blockPtr,
        uint32_t blockPos,
        int lane)
{
    using W = WarpOps<kWarp>;
    if (sb.ml <= kLaneCopyMax) {
        const uint32_t src = blockPos + sb.mpos - sb.off;
        uint32_t* const p  = blockPtr + sb.mpos;
        if (sb.off >= sb.ml) {
            uint32_t k = 0;
            if (sb.ml >= 4u) {
                if ((reinterpret_cast<uintptr_t>(p) & 4u) != 0u) {
                    p[0] = src;
                    k    = 1;
                }
                for (; k + 2u <= sb.ml; k += 2u) {
                    *reinterpret_cast<uint2*>(p + k) =
                            make_uint2(src + k, src + k + 1u);
                }
            }
            for (; k < sb.ml; ++k) {
                p[k] = src + k;
            }
        } else {
            uint32_t j = 0;
            for (uint32_t k = 0; k < sb.ml; ++k) {
                p[k] = src + j;
                j    = j + 1 == sb.off ? 0 : j + 1;
            }
        }
    }
    typename W::Mask longMask = W::ballot(sb.ml > kLaneCopyMax);
    while (longMask) {
        const int j         = W::ffs(longMask) - 1;
        const uint32_t mpos = W::shfl(sb.mpos, j);
        const uint32_t off  = W::shfl(sb.off, j);
        const uint32_t n    = W::shfl(sb.ml, j);
        const uint32_t src  = blockPos + mpos - off;
        uint32_t* const p   = blockPtr + mpos;
        for (uint32_t k = (uint32_t)lane; k < n; k += kWarp) {
            p[k] = src + (off >= n ? k : k % off);
        }
        longMask &= longMask - 1;
    }
}

/// Warps of a jumpBlocksKernel CTA, which takes one block at a time.
constexpr int kJumpBlockWarps = 8;

/**
 * Copies the literals of each block with sequences to their final bytes and
 * writes the pointers of its match bytes, one CTA per block. The warps take
 * 32 sequences each, kJumpBlockWarps runs of 32 at a time, and share their
 * output and literal totals, so each warp knows where its sequences start.
 * Each warp checks its sequences as the serial execution does
 * (prepareSubBatch), and writes only after its own check passes.
 */
template <int kWarp>
__global__ void __launch_bounds__(kJumpBlockWarps* kWarp, 5) jumpBlocksKernel(
        const ZstdFrame* __restrict__ frames,
        Pipeline pl,
        JumpState js,
        uint32_t* __restrict__ statuses,
        FailureOutputs failure)
{
    using W = WarpOps<kWarp>;
    __shared__ uint32_t sWork;
    __shared__ uint32_t sOk;
    __shared__ uint32_t sOut[kJumpBlockWarps];
    __shared__ uint32_t sLit[kJumpBlockWarps];
    const int lane       = static_cast<int>(threadIdx.x) % kWarp;
    const int warp       = static_cast<int>(threadIdx.x) / kWarp;
    const uint32_t count = seqWorkCount(pl.counters_d);
    for (;;) {
        if (threadIdx.x == 0) {
            sWork = atomicAdd(&pl.counters_d[kCursorJumpBlock], 1u);
            sOk   = 0;
            if (sWork < count) {
                const uint32_t fi = pl.blocks_d[seqBlockAt(pl, sWork)].frame;
                // Another CTA can mark the frame failed at any time, so one
                // thread reads the status for the whole CTA.
                sOk = frameOkForBlock(statuses[fi])
                        && isJumpFrame(js.base_d, fi, frames[fi].dstSize);
            }
        }
        __syncthreads();
        const uint32_t w   = sWork;
        const bool frameOk = sOk != 0;
        __syncthreads();
        if (w >= count) {
            return;
        }
        if (!frameOk) {
            continue;
        }
        const uint32_t gb        = seqBlockAt(pl, w);
        const BlockDesc& b       = pl.blocks_d[gb];
        const uint32_t fi        = b.frame;
        const ZstdFrame f        = frames[fi];
        const uint32_t blockPos  = jumpBase(js, fi) + b.outOff;
        const bool placed        = b.placed != 0;
        const LiteralSource lits = blockLiterals(f, b, pl, fi);
        uint8_t* const op        = f.dst_d + b.outOff;
        const uint32_t rep0      = b.descOrRep[0];
        const uint32_t rep1      = b.descOrRep[1];
        const uint32_t rep2      = b.descOrRep[2];
        const SeqLimits lim{ b.litSize, b.outSize - b.litSize, b.outOff };
        const uint2* const seqs  = pl.seqs_d + pl.seqBase_d[fi] + b.seqStart;
        uint32_t* const blockPtr = js.ptr_d + blockPos;
        bool bad                 = false;
        SubBatchCursor cur{ 0, 0 };
        for (uint32_t round = 0; round < b.nbSeq;
             round += kJumpBlockWarps * kWarp) {
            const uint32_t first = round + (uint32_t)warp * kWarp;
            const int n          = first < b.nbSeq
                             ? (int)min((uint32_t)kWarp, b.nbSeq - first)
                             : 0;
            SubBatch sb{};
            if (lane < n) {
                uint32_t tagged = 0;
                unpackSequence(seqs[first + lane], sb.ll, sb.ml, tagged);
                sb.off = resolveRep(tagged, rep0, rep1, rep2);
            }
            const uint32_t outIncl = W::inclusiveSum(sb.ll + sb.ml, lane);
            const uint32_t litIncl = W::inclusiveSum(sb.ll, lane);
            if (lane == kWarp - 1) {
                sOut[warp] = outIncl;
                sLit[warp] = litIncl;
            }
            __syncthreads();
            SubBatchCursor mine = cur;
            for (int k = 0; k < kJumpBlockWarps; ++k) {
                if (k < warp) {
                    mine.out += sOut[k];
                    mine.lit += sLit[k];
                }
                cur.out += sOut[k];
                cur.lit += sLit[k];
            }
            // A failed check in the last round ends the block, as in the
            // serial execution. The cursors add untrusted lengths in 32 bits,
            // so after more failed rounds they can wrap back into the block
            // and pass the checks of a later round.
            if (__syncthreads_or(bad) != 0) {
                bad = true;
                break;
            }
            if (n == 0) {
                continue;
            }
            if (!prepareSubBatch<kWarp>(sb, n, mine, lim, lane)) {
                bad = true;
                continue;
            }
            if (!placed) {
                jumpCopyLiterals<kWarp>(sb, op, lits, lane);
            }
            jumpWriteMatches<kWarp>(sb, blockPtr, blockPos, lane);
        }
        bad = __syncthreads_or(bad) != 0;
        if (bad) {
            if (threadIdx.x == 0) {
                writeFinalStatus(
                        statuses,
                        fi,
                        ZstdFrameStatus::corruption,
                        frames[fi],
                        failure);
            }
            continue;
        }
        if (!placed) {
            const uint32_t lastLits = b.litSize - cur.lit;
            for (uint32_t i = threadIdx.x; i < lastLits; i += blockDim.x) {
                op[cur.out + i] =
                        lits.rle ? lits.rleByte : lits.ptr[cur.lit + i];
            }
        }
    }
}

constexpr uint32_t kJumpTile     = 4096;
constexpr uint32_t kJumpWarpTile = 512;
constexpr int kJumpThreads       = 256;

/// The last frame in [@p lo, @p numFrames) whose first position is at or
/// below @p pos. The first position of frame @p lo must be at or below
/// @p pos. Frames with empty ranges share the first position of the next
/// frame, so the search skips them.
__device__ __forceinline__ uint32_t
jumpFrameAt(const JumpState& js, uint32_t lo, uint32_t numFrames, uint32_t pos)
{
    uint32_t hi = numFrames;
    while (hi - lo > 1) {
        const uint32_t mid = (lo + hi) / 2;
        if (jumpBase(js, mid) <= pos) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

/**
 * Resolves every match byte of every frame: follows its pointer chain to a
 * literal byte, stores that position as its pointer when shortened, and copies
 * the byte. Warps claim independent tiles of kJumpWarpTile positions with no
 * CTA barriers.
 */
__global__ void __launch_bounds__(kJumpThreads) jumpResolveKernel(
        const ZstdFrame* __restrict__ frames,
        uint32_t numFrames,
        Pipeline pl,
        JumpState js,
        const uint32_t* __restrict__ statuses)
{
    if (seqWorkCount(pl.counters_d) == 0) {
        return;
    }
    using W          = WarpOps<kWarpSize>;
    using PointerRef = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;
    const int lane   = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const uint32_t numTiles =
            (js.positions + kJumpWarpTile - 1) / kJumpWarpTile;
    uint32_t* const ptr = js.ptr_d;
    for (;;) {
        uint32_t tile = 0;
        if (lane == 0) {
            tile = atomicAdd(&pl.counters_d[kCursorJumpTile], 1u);
        }
        tile = W::shfl(tile, 0);
        if (tile >= numTiles) {
            return;
        }
        const uint32_t start   = tile * kJumpWarpTile;
        const uint32_t tileEnd = min(start + kJumpWarpTile, js.positions);
        uint32_t fi            = jumpFrameAt(js, 0, numFrames, start);
        uint32_t frameBase     = jumpBase(js, fi);
        uint32_t frameEnd      = jumpBase(js, fi + 1);
        uint8_t* dst           = frames[fi].dst_d;
        size_t dstSize         = frames[fi].dstSize;
        bool ok                = statuses[fi] == (uint32_t)ZstdFrameStatus::ok
                && isJumpFrame(js.base_d, fi, dstSize);
        for (uint32_t g = start + (uint32_t)lane; g < tileEnd; g += kWarpSize) {
            if (g >= frameEnd && fi + 1 < numFrames) {
                fi        = jumpFrameAt(js, fi + 1, numFrames, g);
                frameBase = jumpBase(js, fi);
                frameEnd  = jumpBase(js, fi + 1);
                dst       = frames[fi].dst_d;
                dstSize   = frames[fi].dstSize;
                ok        = statuses[fi] == (uint32_t)ZstdFrameStatus::ok
                        && isJumpFrame(js.base_d, fi, dstSize);
            }
            const uint32_t local = g - frameBase;
            if (!ok || g >= frameEnd || local >= dstSize) {
                continue;
            }
            const PointerRef source(ptr[g]);
            const uint32_t q0 = source.load(cuda::memory_order_relaxed);
            if (q0 == g) {
                continue;
            }
            uint32_t q = q0;
            for (;;) {
                const uint32_t r =
                        PointerRef(ptr[q]).load(cuda::memory_order_relaxed);
                if (r == q) {
                    break;
                }
                const uint32_t s =
                        PointerRef(ptr[r]).load(cuda::memory_order_relaxed);
                if (s == r) {
                    q = r;
                    break;
                }
                PointerRef(ptr[q]).store(s, cuda::memory_order_relaxed);
                q = s;
            }
            if (q != q0) {
                source.store(q, cuda::memory_order_relaxed);
            }
            dst[local] = dst[q - frameBase];
        }
    }
}

} // namespace

namespace {

constexpr size_t kScratchAlign = 256;

constexpr size_t alignUp(size_t v)
{
    return (v + kScratchAlign - 1) / kScratchAlign * kScratchAlign;
}

/// Byte offsets of the pipeline regions in the scratch.
struct PipelineLayout {
    size_t scans;
    size_t blockBase;
    size_t seqBase;
    size_t blocks;
    size_t seqs;
    size_t seqBlocks;
    size_t litBlocks;
    size_t hufBlocks;
    size_t placeBlocks;
    size_t fallback;
    size_t counters;
    size_t jumpPtr; // with pointer jumping only, else 0
    size_t jumpBase;
    size_t jumpPositions;
    size_t total;
};

/// Positions of the pointer array for @p budget, or 0 if the batch executes
/// its sequences serially: the budget has no jump positions, or the
/// positions do not fit in 32 bits. jumpInitKernel initializes groups of 4
/// positions, so a caller's budget rounds down to a multiple of 4. A frame
/// whose range the rounding cuts executes serially (isJumpFrame).
size_t jumpPositionsFor(const ZstdScratchBudget& budget)
{
    const uint64_t positions = budget.jumpPositions & ~uint64_t{ 3 };
    return positions < (1ull << 32) - kJumpTile ? positions : 0;
}

/// The regions for @p numFrames frames whose budgets add up to @p budget. Each
/// region grows linearly with its count, so the layouts of the parts of a
/// batch add up to at least the layout of the whole batch.
PipelineLayout pipelineLayout(size_t numFrames, const ZstdScratchBudget& budget)
{
    PipelineLayout l{};
    size_t off = 0;
    l.scans    = off;
    off += alignUp(numFrames * sizeof(FrameScan));
    l.blockBase = off;
    off += alignUp((numFrames + 1) * sizeof(uint32_t));
    l.seqBase = off;
    off += alignUp((numFrames + 1) * sizeof(uint64_t));
    l.blocks = off;
    off += alignUp(budget.blocks * sizeof(BlockDesc));
    l.seqs = off;
    off += alignUp(budget.seqs * sizeof(uint2));
    l.seqBlocks = off;
    off += alignUp(budget.blocks * sizeof(uint32_t));
    l.litBlocks = off;
    off += alignUp(budget.blocks * sizeof(uint32_t));
    l.hufBlocks = off;
    off += alignUp(budget.blocks * sizeof(uint32_t));
    l.placeBlocks = off;
    off += alignUp(budget.blocks * sizeof(uint32_t));
    l.fallback = off;
    off += alignUp(numFrames * sizeof(uint32_t));
    l.counters = off;
    off += alignUp(kNumCounters * sizeof(uint32_t));
    l.jumpPositions = jumpPositionsFor(budget);
    if (l.jumpPositions != 0) {
        l.jumpPtr = off;
        off += alignUp(l.jumpPositions * sizeof(uint32_t));
        l.jumpBase = off;
        off += alignUp((numFrames + 1) * sizeof(uint32_t));
    }
    l.total = off;
    return l;
}

/// Launches the pointer-jump match resolution of a pipeline batch.
cudaError_t launchPointerJump(
        const ZstdFrame* frames_d,
        uint32_t numFrames,
        const Pipeline& pl,
        const JumpState& js,
        uint32_t* statuses_d,
        FailureOutputs failure,
        int numSMs,
        cudaStream_t stream)
{
    cudaError_t err;
    int blocksPerSM  = 0;
    int resolvePerSM = 0;
    if ((err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                 &blocksPerSM,
                 jumpBlocksKernel<kWarpSize>,
                 kJumpBlockWarps * kWarpSize,
                 0))
                != cudaSuccess
        || (err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &resolvePerSM, jumpResolveKernel, kJumpThreads, 0))
                != cudaSuccess) {
        return err;
    }
    constexpr uint32_t kInitThreads = 256;
    const uint32_t quads            = js.positions / 4;
    const uint32_t initGrid         = std::min<uint32_t>(
            (quads + kInitThreads - 1) / kInitThreads, (uint32_t)numSMs * 16);
    const uint32_t blocksGrid = std::min<uint32_t>(
            pl.totalBlocks,
            (uint32_t)numSMs * (uint32_t)std::max(1, blocksPerSM));
    const uint32_t numTiles =
            (js.positions + kJumpWarpTile - 1) / kJumpWarpTile;
    constexpr uint32_t kResolveWarps = kJumpThreads / kWarpSize;
    const uint32_t neededResolveCtas =
            (numTiles + kResolveWarps - 1) / kResolveWarps;
    const uint32_t resolveGrid = std::min<uint32_t>(
            neededResolveCtas,
            (uint32_t)numSMs * (uint32_t)std::max(1, resolvePerSM));
    if ((err = launchKernel(
                 jumpInitKernel,
                 initGrid,
                 kInitThreads,
                 0,
                 stream,
                 js,
                 pl.counters_d))
                != cudaSuccess
        || (err = launchKernel(
                    jumpRepKernel<kWarpSize>,
                    std::min<uint32_t>(numFrames, (uint32_t)numSMs * 32),
                    kWarpSize,
                    0,
                    stream,
                    numFrames,
                    frames_d,
                    pl,
                    js,
                    statuses_d))
                != cudaSuccess
        || (err = launchKernel(
                    jumpBlocksKernel<kWarpSize>,
                    std::max(1u, blocksGrid),
                    kJumpBlockWarps * kWarpSize,
                    0,
                    stream,
                    frames_d,
                    pl,
                    js,
                    statuses_d,
                    failure))
                != cudaSuccess) {
        return err;
    }
    return launchKernel(
            jumpResolveKernel,
            std::max(1u, resolveGrid),
            kJumpThreads,
            0,
            stream,
            frames_d,
            numFrames,
            pl,
            js,
            statuses_d);
}

DecodePath gDecodePath = DecodePath::automatic;

/**
 * Frames per SM up to which the automatic path decodes with two warps per
 * frame, on a device of compute capability @p ccMajor. Above this limit,
 * multiple decoder warps share each SM sub-partition while the pipeline
 * decodes eight blocks per warp: 8 before sm_100, and on sm_100 and newer
 * 32 for frames up to one block (16 when no frame exceeds 16 KiB).
 */
uint32_t twoWarpFramesPerSM(int ccMajor, size_t maxDstSize)
{
    if (ccMajor < 10) {
        return 8;
    }
    return maxDstSize <= 16 * 1024 ? 16 : 32;
}

/// The two-warp kernel decodes the blocks of a frame one after another, while
/// the pipeline decodes them at the same time, so the automatic path takes it
/// only for frames of at most one full block and only when the device supports
/// enough opt-in dynamic shared memory for a CTA.
bool useTwoWarp(
        DecodePath path,
        uint32_t numFrames,
        size_t maxDstSize,
        int numSMs,
        int ccMajor,
        int smemOptin)
{
    switch (path) {
        case DecodePath::twoWarp:
            return true;
        case DecodePath::automatic:
            return (int64_t)smemOptin >= (int64_t)sizeof(TwoWarpSmem)
                    && numFrames <= twoWarpFramesPerSM(ccMajor, maxDstSize)
                            * (uint32_t)numSMs
                    && maxDstSize <= kBlockSizeMax;
        default:
            return false;
    }
}

cudaError_t launchWarpPerFrame(
        const ZstdFrame* frames_d,
        uint32_t numFrames,
        const uint32_t* frameList_d,
        const uint32_t* listCount_d,
        uint32_t* statuses_d,
        FailureOutputs failure,
        cudaStream_t stream)
{
    const size_t smemBytes = sizeof(WarpScratch) * kWarpsPerBlock;
    cudaError_t err        = cudaFuncSetAttribute(
            decodeFramesWarpKernel<kWarpSize>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smemBytes);
    if (err != cudaSuccess) {
        return err;
    }
    int device = 0;
    int numSMs = 0;
    int perSM  = 0;
    if ((err = cudaGetDevice(&device)) != cudaSuccess
        || (err = cudaDeviceGetAttribute(
                    &numSMs, cudaDevAttrMultiProcessorCount, device))
                != cudaSuccess
        || (err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &perSM,
                    decodeFramesWarpKernel<kWarpSize>,
                    kWarpsPerBlock * kWarpSize,
                    smemBytes))
                != cudaSuccess) {
        return err;
    }
    const uint32_t needed = (numFrames + kWarpsPerBlock - 1) / kWarpsPerBlock;
    const uint32_t resident =
            (uint32_t)(perSM > 0 ? perSM : 1) * (uint32_t)numSMs;
    const uint32_t grid = needed < resident ? needed : resident;
    return launchKernel(
            decodeFramesWarpKernel<kWarpSize>,
            grid,
            kWarpsPerBlock * kWarpSize,
            smemBytes,
            stream,
            frames_d,
            numFrames,
            frameList_d,
            listCount_d,
            statuses_d,
            failure);
}

cudaError_t launchTwoWarp(
        const ZstdFrame* frames_d,
        uint32_t numFrames,
        const Pipeline& pl,
        uint32_t* statuses_d,
        FailureOutputs failure,
        int device,
        int numSMs,
        cudaStream_t stream)
{
    // The block scheduler can put up to 10 of these CTAs on one SM while
    // other SMs stay idle, and decoder warps that share an SM sub-partition
    // run slower. Requesting more shared memory caps the CTAs per SM at
    // ceil(numFrames / numSMs), which spreads them over all SMs.
    int smemPerSM   = 0;
    int reserved    = 0;
    int smemOptin   = 0;
    cudaError_t err = cudaDeviceGetAttribute(
            &smemPerSM, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device);
    if (err == cudaSuccess) {
        err = cudaDeviceGetAttribute(
                &reserved, cudaDevAttrReservedSharedMemoryPerBlock, device);
    }
    if (err == cudaSuccess) {
        err = cudaDeviceGetAttribute(
                &smemOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    }
    if (err != cudaSuccess) {
        return err;
    }
    // Each CTA needs a whole TwoWarpSmem, and the size below is at most
    // smemOptin.
    if ((int64_t)smemOptin < (int64_t)sizeof(TwoWarpSmem)) {
        return cudaErrorNotSupported;
    }
    // With s bytes per CTA, floor(smemPerSM / (s + reserved)) CTAs fit.
    const int64_t perSMWanted = ((int64_t)numFrames + numSMs - 1) / numSMs;
    const int64_t capSmem =
            (int64_t)smemPerSM / (perSMWanted + 1) + 1 - reserved;
    const size_t smem = (size_t)std::min<int64_t>(
            std::max<int64_t>((int64_t)sizeof(TwoWarpSmem), capSmem),
            smemOptin);
    int perSM = 0;
    // cudaFuncSetAttribute changes the kernel for every launch on the device,
    // and a concurrent launch can request more shared memory than this one.
    // So the limit is the device maximum, which no launch exceeds.
    if ((err = cudaFuncSetAttribute(
                 decodeFramesTwoWarpKernel<kWarpSize>,
                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                 smemOptin))
                != cudaSuccess
        || (err = cudaFuncSetAttribute(
                    decodeFramesTwoWarpKernel<kWarpSize>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    100))
                != cudaSuccess
        || (err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &perSM,
                    decodeFramesTwoWarpKernel<kWarpSize>,
                    2 * kWarpSize,
                    smem))
                != cudaSuccess) {
        return err;
    }
    const uint32_t resident =
            (uint32_t)numSMs * (uint32_t)(perSM > 0 ? perSM : 1);
    return launchKernel(
            decodeFramesTwoWarpKernel<kWarpSize>,
            std::min(numFrames, resident),
            2 * kWarpSize,
            smem,
            stream,
            frames_d,
            numFrames,
            pl,
            statuses_d,
            failure);
}

/// Launches the pipeline kernels after the scan: sequences, prefix, copies,
/// Huffman literals, literal placement, and execution.
cudaError_t launchPipeline(
        const ZstdFrame* frames_d,
        uint32_t numFrames,
        const Pipeline& pl,
        const JumpState& js,
        uint32_t* statuses_d,
        FailureOutputs failure,
        int numSMs,
        cudaStream_t stream)
{
    cudaError_t err;
    constexpr uint32_t kThreads = 128;
    const uint32_t frameGrid    = (numFrames + kThreads - 1) / kThreads;
    const size_t seqSmem        = seqKernelSmemBytes(kSeqLanes);
    int seqPerSM                = 0;
    if ((err = cudaFuncSetAttribute(
                 decodeSeqBlocksKernel,
                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                 (int)seqSmem))
                != cudaSuccess
        || (err = cudaFuncSetAttribute(
                    decodeSeqBlocksKernel,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    100))
                != cudaSuccess
        || (err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &seqPerSM, decodeSeqBlocksKernel, kWarpSize, seqSmem))
                != cudaSuccess) {
        return err;
    }
    // The kernels take work from atomic cursors or stride over a count that
    // an earlier kernel wrote, so one wave of resident CTAs balances the load.
    // A work list has at most one entry per block, which caps the grid of a
    // small batch so the launch does not schedule idle CTAs. A caller's budget
    // can hold no block, and a launch needs at least one CTA.
    const size_t maxListEntries = pl.totalBlocks;
    const auto workListGrid     = [&](int perSM, size_t entriesPerCta) {
        const size_t resident =
                (size_t)numSMs * (size_t)(perSM > 0 ? perSM : 1);
        const size_t needed =
                (maxListEntries + entriesPerCta - 1) / entriesPerCta;
        return (uint32_t)std::max<size_t>(1, std::min(resident, needed));
    };
    // The counts stay on the device. Cover the maximum number of wide
    // streams and let the compact warps stride over the remaining work.
    const uint32_t wideLimit = std::min(
            workListGrid(seqPerSM, 1), (uint32_t)numSMs * kWideBlocksPerSM);
    const uint32_t seqGrid = std::min(
            workListGrid(seqPerSM, 1),
            std::max(wideLimit * 2u, workListGrid(seqPerSM, kSeqLanes)));
    if ((err = launchKernel(
                 decodeSeqBlocksKernel,
                 seqGrid,
                 kWarpSize,
                 seqSmem,
                 stream,
                 frames_d,
                 pl,
                 statuses_d,
                 failure,
                 wideLimit))
                != cudaSuccess
        || (err = launchKernel(
                    prefixKernel,
                    frameGrid,
                    kThreads,
                    0,
                    stream,
                    frames_d,
                    numFrames,
                    pl,
                    static_cast<const uint32_t*>(js.base_d),
                    statuses_d,
                    failure))
                != cudaSuccess) {
        return err;
    }

    constexpr size_t kHufSmem     = sizeof(HufKernelSmem<kWarpSize>);
    constexpr size_t kHufSyncSmem = sizeof(HufSyncSmem);
    int litPerSM                  = 0;
    int hufPerSM                  = 0;
    int hufSyncPerSM              = 0;
    int execPerSM                 = 0;
    int placePerSM                = 0;
    if ((err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                 &litPerSM, literalsKernel<kWarpSize>, kWarpSize, 0))
                != cudaSuccess
        || (err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &placePerSM, placeLiteralsKernel<kWarpSize>, kWarpSize, 0))
                != cudaSuccess
        || (err = cudaFuncSetAttribute(
                    hufKernel<kWarpSize>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    (int)kHufSmem))
                != cudaSuccess
        || (err = cudaFuncSetAttribute(
                    hufKernel<kWarpSize>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    100))
                != cudaSuccess
        || (err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &hufPerSM, hufKernel<kWarpSize>, kWarpSize, kHufSmem))
                != cudaSuccess
        || (err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &hufSyncPerSM,
                    hufSyncKernel,
                    kHufSyncThreads,
                    kHufSyncSmem))
                != cudaSuccess
        || (err = cudaFuncSetAttribute(
                    executeFramesKernel<kWarpSize>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    (int)kWindowBytes))
                != cudaSuccess
        || (err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &execPerSM,
                    executeFramesKernel<kWarpSize>,
                    kWarpSize,
                    kWindowBytes))
                != cudaSuccess) {
        return err;
    }
    if ((err = launchKernel(
                 literalsKernel<kWarpSize>,
                 workListGrid(litPerSM, 1),
                 kWarpSize,
                 0,
                 stream,
                 frames_d,
                 pl,
                 statuses_d))
                != cudaSuccess
        || (err = launchKernel(
                    hufSyncKernel,
                    workListGrid(hufSyncPerSM, 1),
                    kHufSyncThreads,
                    kHufSyncSmem,
                    stream,
                    frames_d,
                    pl,
                    statuses_d,
                    failure))
                != cudaSuccess
        || (err = launchKernel(
                    hufKernel<kWarpSize>,
                    workListGrid(hufPerSM, 1),
                    kWarpSize,
                    kHufSmem,
                    stream,
                    frames_d,
                    pl,
                    statuses_d,
                    failure))
                != cudaSuccess
        || (err = launchKernel(
                    placeLiteralsKernel<kWarpSize>,
                    workListGrid(placePerSM, 1),
                    kWarpSize,
                    0,
                    stream,
                    frames_d,
                    pl,
                    statuses_d,
                    failure))
                != cudaSuccess) {
        return err;
    }
    const uint32_t execResident =
            (uint32_t)(numSMs * (execPerSM > 0 ? execPerSM : 1));
    if ((err = launchKernel(
                 executeFramesKernel<kWarpSize>,
                 std::min(numFrames, execResident),
                 kWarpSize,
                 kWindowBytes,
                 stream,
                 frames_d,
                 numFrames,
                 pl,
                 static_cast<const uint32_t*>(js.base_d),
                 statuses_d,
                 failure))
        != cudaSuccess) {
        return err;
    }
    if (js.ptr_d != nullptr) {
        return launchPointerJump(
                frames_d,
                numFrames,
                pl,
                js,
                statuses_d,
                failure,
                numSMs,
                stream);
    }
    return cudaSuccess;
}

} // namespace

void setDecodePathForTesting(DecodePath path)
{
    gDecodePath = path;
}

size_t twoWarpSmemBytesForTesting()
{
    return sizeof(TwoWarpSmem);
}

bool shouldUseTwoWarpForTesting(
        DecodePath path,
        uint32_t numFrames,
        size_t maxDstSize,
        int numSMs,
        int ccMajor,
        int smemOptin)
{
    return useTwoWarp(path, numFrames, maxDstSize, numSMs, ccMajor, smemOptin);
}

cudaError_t getTwoWarpKernelAttributesForTesting(cudaFuncAttributes& attributes)
{
    return cudaFuncGetAttributes(
            &attributes, decodeFramesTwoWarpKernel<kWarpSize>);
}

size_t decodeScratchBytes(size_t numFrames, const ZstdScratchBudget& budget)
{
    return pipelineLayout(numFrames, budget).total;
}

ZstdScratchBudget frameScratchBudget(size_t dstSize, uint64_t jumpMinBytes)
{
    return { .blocks        = blockBudgetFor(dstSize),
             .seqs          = seqBudgetFor(dstSize),
             .jumpPositions = jumpPositionsOfFrame(dstSize, jumpMinBytes) };
}

cudaError_t launchDecodeFrames(
        const ZstdFrame* frames_d,
        uint32_t numFrames,
        size_t maxDstSize,
        const ZstdScratchBudget& budget,
        uint32_t* statuses_d,
        FailureOutputs failure,
        void* scratch_d,
        size_t scratchBytes,
        cudaStream_t stream,
        uint64_t jumpMinBytes)
{
    if (numFrames == 0) {
        return cudaSuccess;
    }
    int device      = 0;
    int numSMs      = 0;
    int warpSize    = 0;
    int ccMajor     = 0;
    int smemOptin   = 0;
    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess
        || (err = cudaDeviceGetAttribute(
                    &numSMs, cudaDevAttrMultiProcessorCount, device))
                != cudaSuccess
        || (err = cudaDeviceGetAttribute(
                    &warpSize, cudaDevAttrWarpSize, device))
                != cudaSuccess
        || (err = cudaDeviceGetAttribute(
                    &ccMajor, cudaDevAttrComputeCapabilityMajor, device))
                != cudaSuccess
        || (err = cudaDeviceGetAttribute(
                    &smemOptin,
                    cudaDevAttrMaxSharedMemoryPerBlockOptin,
                    device))
                != cudaSuccess) {
        return err;
    }
    // Only the kernels for kWarpSize lanes, the warp width of NVIDIA GPUs,
    // are built.
    if (warpSize != kWarpSize) {
        return cudaErrorNotSupported;
    }
    const PipelineLayout l = pipelineLayout(numFrames, budget);
    if (gDecodePath == DecodePath::warpPerFrame || scratch_d == nullptr
        || scratchBytes < l.total || budget.blocks > kMaxTotalBlocks) {
        return launchWarpPerFrame(
                frames_d,
                numFrames,
                nullptr,
                nullptr,
                statuses_d,
                failure,
                stream);
    }
    uint8_t* const scratchBase_d = static_cast<uint8_t*>(scratch_d);
    Pipeline pl{};
    pl.scans_d     = reinterpret_cast<FrameScan*>(scratchBase_d + l.scans);
    pl.blocks_d    = reinterpret_cast<BlockDesc*>(scratchBase_d + l.blocks);
    pl.seqs_d      = reinterpret_cast<uint2*>(scratchBase_d + l.seqs);
    pl.seqBlocks_d = reinterpret_cast<uint32_t*>(scratchBase_d + l.seqBlocks);
    pl.litBlocks_d = reinterpret_cast<uint32_t*>(scratchBase_d + l.litBlocks);
    pl.hufBlocks_d = reinterpret_cast<uint32_t*>(scratchBase_d + l.hufBlocks);
    pl.placeBlocks_d =
            reinterpret_cast<uint32_t*>(scratchBase_d + l.placeBlocks);
    pl.fallback_d  = reinterpret_cast<uint32_t*>(scratchBase_d + l.fallback);
    pl.counters_d  = reinterpret_cast<uint32_t*>(scratchBase_d + l.counters);
    pl.blockBase_d = reinterpret_cast<uint32_t*>(scratchBase_d + l.blockBase);
    pl.seqBase_d   = reinterpret_cast<uint64_t*>(scratchBase_d + l.seqBase);
    pl.totalBlocks = (uint32_t)budget.blocks;
    pl.totalSeqs   = budget.seqs;
    JumpState js{};
    if (l.jumpPositions != 0) {
        js.ptr_d     = reinterpret_cast<uint32_t*>(scratchBase_d + l.jumpPtr);
        js.positions = (uint32_t)l.jumpPositions;
        js.base_d    = reinterpret_cast<uint32_t*>(scratchBase_d + l.jumpBase);
    }

    err = cudaMemsetAsync(
            pl.counters_d, 0, kNumCounters * sizeof(uint32_t), stream);
    if (err != cudaSuccess) {
        return err;
    }
    const bool twoWarpPath = useTwoWarp(
            gDecodePath, numFrames, maxDstSize, numSMs, ccMajor, smemOptin);
    err = launchKernel(
            frameBasesKernel,
            1,
            kBaseThreads,
            0,
            stream,
            frames_d,
            numFrames,
            pl,
            (!twoWarpPath && js.ptr_d != nullptr)
                    ? js.base_d
                    : static_cast<uint32_t*>(nullptr),
            js.positions,
            jumpMinBytes);
    if (err != cudaSuccess) {
        return err;
    }
    // Give each frame its own warp up to 2 warps per SM; on larger batches,
    // keep at least 2 warps per SM so multi-block scans do not drop to ~10
    // warps at 2 * numSMs + 1, and pack up to 32 frames per warp with strided
    // assignment as batch size grows.
    const uint32_t scanGrid = std::min<uint32_t>(
            numFrames,
            static_cast<uint32_t>(std::clamp<uint64_t>(
                    ((uint64_t)numFrames + kWarpSize - 1) / kWarpSize,
                    (uint64_t)numSMs * 2u,
                    (uint64_t)numSMs * 16u)));
    err = launchKernel(
            twoWarpPath ? scanFramesWarpKernel<false>
                        : scanFramesWarpKernel<true>,
            scanGrid,
            kWarpSize,
            0,
            stream,
            frames_d,
            numFrames,
            pl,
            twoWarpPath ? static_cast<const uint32_t*>(nullptr)
                        : static_cast<const uint32_t*>(js.base_d),
            statuses_d,
            failure);
    if (err != cudaSuccess) {
        return err;
    }
    err = launchKernel(
            seqBasesKernel,
            1,
            kBaseThreads,
            0,
            stream,
            numFrames,
            pl,
            statuses_d);
    if (err != cudaSuccess) {
        return err;
    }
    if (twoWarpPath) {
        err = launchTwoWarp(
                frames_d,
                numFrames,
                pl,
                statuses_d,
                failure,
                device,
                numSMs,
                stream);
    } else {
        err = launchPipeline(
                frames_d,
                numFrames,
                pl,
                js,
                statuses_d,
                failure,
                numSMs,
                stream);
    }
    if (err != cudaSuccess) {
        return err;
    }
    return launchWarpPerFrame(
            frames_d,
            numFrames,
            pl.fallback_d,
            pl.counters_d + kCountFallback,
            statuses_d,
            failure,
            stream);
}

} // namespace openzl::gpu::zstd
