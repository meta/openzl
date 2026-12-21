// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

// Self-synchronizing warp-cooperative decoder for zstd Huffman literal streams.
// Uses speculative bit splits, an early convergence probe, lockstep boundary
// intersection against verified predecessors, bounded repair with prefix
// reuse, and exact-end validation matching libzstd 1.5.7.

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "contrib/gpu/src/common/bits.cuh"
#include "contrib/gpu/src/common/mem.cuh"
#include "contrib/gpu/src/common/warp_ops.cuh"
#include "contrib/gpu/src/fse/huf_decode.cuh"

namespace openzl::gpu::zstd {

/// Minimum literals in a four-stream block for the four-warp hufSyncKernel.
constexpr uint32_t kLongHufMinLit = 32768;

/// Threads per CTA for `hufSyncKernel`: four warps, one warp per stream.
constexpr int kHufSyncThreads = 4 * 32;

/// Descriptor for a stream tail deferred to single-warp coalesced decode.
struct HufSyncTail {
    int32_t startBit; // > 0 when a deferred tail remains, 0 when done
    uint32_t dstOff;  // symbols already written by verified prefix lanes
};

namespace detail {

/// Target bits per active lane used to choose lane count before GCD alignment.
constexpr int32_t kSyncMinBitsPerLane = 3072;

/// Combined cursor steps (G + T) for the pre-count convergence probe.
constexpr uint32_t kSyncProbeSteps = 320;

/// Combined cursor steps (G + T) for each Round-1 or repair merge walk.
constexpr uint32_t kSyncMaxMergeSteps = 512;

/// Bounded per-stream repair rounds before deferring the remaining tail.
constexpr int kSyncMaxRepairRounds = 3;

/// Result of warp-cooperative self-sync decoding on one stream.
enum class HufSyncResult : uint8_t {
    ok           = 0,
    corrupt      = 1,
    deferredTail = 2,
};

/// Immutable aligned view of one backward Huffman bitstream [src, srcEnd).
struct SyncBitView {
    const uint64_t* words; // 8-byte aligned base <= src
    const uint8_t* src;
    const uint8_t* srcEnd;
    uint32_t startBit; // (src - (const uint8_t*)words) * 8, in [0, 56]
    int32_t fullLoIdx; // first word index fully inside [src, srcEnd)
    int32_t fullHiIdx; // one past last word index fully inside [src, srcEnd)

    __device__ __forceinline__ void init(const uint8_t* s, size_t size)
    {
        src                     = s;
        srcEnd                  = s + size;
        const uintptr_t a       = reinterpret_cast<uintptr_t>(s);
        const uintptr_t aligned = a & ~uintptr_t{ 7 };
        words                   = reinterpret_cast<const uint64_t*>(aligned);
        startBit                = (uint32_t)(a - aligned) * 8u;
        fullLoIdx               = (startBit == 0u) ? 0 : 1;
        const uintptr_t endA    = reinterpret_cast<uintptr_t>(srcEnd);
        fullHiIdx               = (int32_t)((endA - aligned) >> 3);
    }

    __device__ __forceinline__ uint64_t loadWord(int32_t idx) const
    {
        if (idx >= fullLoIdx && idx < fullHiIdx) {
            return __ldg(words + idx);
        }
        if (idx < 0) {
            return 0;
        }
        return loadWordClamped(words + idx, src, srcEnd);
    }
};

/// Direct-table lookup for tableLog in [1, kHufFastTableLog].
/// Requires a table built from weights accepted by `fse::readHufTree`, which
/// enforces a complete prefix tree so every entry has `nbBits` in
/// [1, tableLog] and every bit-cursor loop terminates.
struct SyncFastLookup {
    const uint16_t* table;
    uint32_t shift32; // 32 - tableLog, in [21, 31]

    __device__ __forceinline__ uint32_t decodeLen(uint64_t container) const
    {
        const uint32_t hi = (uint32_t)(container >> 32);
        return table[hi >> shift32] >> 8;
    }

    __device__ __forceinline__ uint32_t
    decodeSymLen(uint64_t container, uint32_t& nb) const
    {
        const uint32_t hi = (uint32_t)(container >> 32);
        const uint32_t e  = table[hi >> shift32];
        nb                = e >> 8;
        return e & 0xFFu;
    }
};

/// Canonical lookup for tableLog == kMaxHufTableLog (12).
struct SyncCanonicalLookup {
    const fse::HufCanonical* c;

    __device__ __forceinline__ uint32_t decodeLen(uint64_t container) const
    {
        const uint32_t v =
                (uint32_t)(container >> 32) >> (32u - fse::kMaxHufTableLog);
        uint32_t w = 1;
        while (w < (uint32_t)fse::kMaxHufTableLog && v >= c->rankStart[w + 1]) {
            ++w;
        }
        return (uint32_t)fse::kMaxHufTableLog + 1u - w;
    }

    __device__ __forceinline__ uint32_t
    decodeSymLen(uint64_t container, uint32_t& nb) const
    {
        const uint32_t v =
                (uint32_t)(container >> 32) >> (32u - fse::kMaxHufTableLog);
        uint32_t w = 1;
        while (w < (uint32_t)fse::kMaxHufTableLog && v >= c->rankStart[w + 1]) {
            ++w;
        }
        const uint32_t idx =
                c->rankFirst[w] + ((v - c->rankStart[w]) >> (w - 1));
        nb = (uint32_t)fse::kMaxHufTableLog + 1u - w;
        return c->symbols[idx & 255u];
    }
};

/**
 * Seekable cursor over a backward Huffman bitstream.
 *
 * `bitPos` is the count of unread bits remaining above bit 0 of `src[0]`.
 * Every entry in a validated Huffman table consumes 1..12 bits, so `bitPos`
 * decreases strictly on every symbol and every loop terminates. Bytes outside
 * [src, srcEnd) read as zero via `loadWordClamped`, giving exact zero-fill
 * below bit 0 of `src[0]`.
 */
struct SyncBitCursor {
    uint64_t wHi;
    uint64_t wLo;
    uint64_t wNext;
    uint64_t container;
    int32_t wordIdx;
    uint32_t bitOff; // in [0, 63] immediately after seek() or refill()
    int32_t bitPos;

    __device__ __forceinline__ void seek(const SyncBitView& v, int32_t pos)
    {
        bitPos = pos;
        if (pos <= 0) {
            wordIdx   = -1;
            bitOff    = 0;
            wHi       = 0;
            wLo       = 0;
            wNext     = 0;
            container = 0;
            return;
        }
        const int32_t absBit = pos + (int32_t)v.startBit;
        wordIdx              = (absBit - 1) >> 6;
        bitOff               = 63u - (uint32_t)((absBit - 1) & 63);
        wHi                  = v.loadWord(wordIdx);
        wLo                  = v.loadWord(wordIdx - 1);
        wNext                = v.loadWord(wordIdx - 2);
        container = bitOff ? ((wHi << bitOff) | (wLo >> (64u - bitOff))) : wHi;
    }

    /// Requires at most 64 bits consumed since the last seek() or refill().
    __device__ __forceinline__ void refill(const SyncBitView& v)
    {
        const bool slide = bitOff >= 64u;
        if (slide) {
            bitOff -= 64u;
            wHi = wLo;
            wLo = wNext;
            --wordIdx;
        }
        container = bitOff ? ((wHi << bitOff) | (wLo >> (64u - bitOff))) : wHi;
        if (slide) {
            wNext = v.loadWord(wordIdx - 2);
        }
    }

    template <typename Lookup>
    __device__ __forceinline__ void stepOneLen(
            const SyncBitView& v,
            const Lookup& lookup)
    {
        const uint32_t nb = lookup.decodeLen(container);
        bitOff += nb;
        bitPos -= (int32_t)nb;
        refill(v);
    }

    /// Counts symbols from `startPos` down to the first boundary <= `loBit`.
    template <typename Lookup>
    __device__ __forceinline__ void countSlice(
            const SyncBitView& v,
            const Lookup& lookup,
            int32_t startPos,
            int32_t loBit,
            uint32_t& outCount,
            int32_t& outEnd)
    {
        seek(v, startPos);
        uint32_t cnt         = 0;
        const int32_t safeLo = loBit + 4 * fse::kMaxHufTableLog;
        while (bitPos > safeLo) {
            const uint32_t nb0 = lookup.decodeLen(container);
            container <<= nb0;
            const uint32_t nb1 = lookup.decodeLen(container);
            container <<= nb1;
            const uint32_t nb2 = lookup.decodeLen(container);
            container <<= nb2;
            const uint32_t nb3 = lookup.decodeLen(container);
            container <<= nb3;
            const uint32_t tot = nb0 + nb1 + nb2 + nb3;
            bitPos -= (int32_t)tot;
            bitOff += tot;
            cnt += 4;
            refill(v);
        }
        // `container` holds 64 valid bits and `bitPos - loBit <= 48`. Before
        // the final symbol crosses `loBit`, at most 47 bits are consumed,
        // leaving at least 17 >= 12 valid bits without another refill.
        while (bitPos > loBit) {
            const uint32_t nb = lookup.decodeLen(container);
            container <<= nb;
            bitPos -= (int32_t)nb;
            ++cnt;
        }
        outCount = cnt;
        outEnd   = bitPos;
    }

    /// Decodes `count` symbols from `startPos` into `out[0..count)` and
    /// returns the remaining bit position after the `count`-th symbol.
    template <typename Lookup>
    __device__ __forceinline__ int32_t writeSlice(
            const SyncBitView& v,
            const Lookup& lookup,
            int32_t startPos,
            uint8_t* out,
            uint32_t count)
    {
        if (count == 0) {
            return startPos;
        }
        seek(v, startPos);
        uint32_t i        = 0;
        uint32_t headBits = 0;
        while (i < count && (reinterpret_cast<uintptr_t>(out + i) & 3u) != 0) {
            uint32_t nb = 0;
            out[i++]    = (uint8_t)lookup.decodeSymLen(container, nb);
            container <<= nb;
            headBits += nb;
        }
        if (headBits != 0) {
            bitOff += headBits;
            bitPos -= (int32_t)headBits;
            refill(v);
        }
        for (; i + 4u <= count; i += 4u) {
            uint32_t nb0 = 0, nb1 = 0, nb2 = 0, nb3 = 0;
            const uint32_t s0 = lookup.decodeSymLen(container, nb0);
            container <<= nb0;
            const uint32_t s1 = lookup.decodeSymLen(container, nb1);
            container <<= nb1;
            const uint32_t s2 = lookup.decodeSymLen(container, nb2);
            container <<= nb2;
            const uint32_t s3 = lookup.decodeSymLen(container, nb3);
            container <<= nb3;
            *reinterpret_cast<uint32_t*>(out + i) =
                    s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            const uint32_t tot = nb0 + nb1 + nb2 + nb3;
            bitOff += tot;
            bitPos -= (int32_t)tot;
            refill(v);
        }
        while (i < count) {
            uint32_t nb = 0;
            out[i++]    = (uint8_t)lookup.decodeSymLen(container, nb);
            container <<= nb;
            bitPos -= (int32_t)nb;
        }
        return bitPos;
    }
};

/// Advances two cursors from `aPos` and `bPos` in lockstep until they meet at
/// an exact bit position > `loBit` or `maxSteps` expires.
template <typename Lookup>
__device__ __noinline__ bool mergeWalk(
        SyncBitView view,
        Lookup lookup,
        int32_t aPos,
        int32_t bPos,
        int32_t loBit,
        uint32_t maxSteps,
        uint32_t& aSyms,
        uint32_t& bSyms)
{
    aSyms = 0;
    bSyms = 0;
    if (bPos <= loBit || aPos <= loBit) {
        return false;
    }
    if (aPos == bPos) {
        return true;
    }
    SyncBitCursor ra;
    SyncBitCursor rb;
    ra.seek(view, aPos);
    rb.seek(view, bPos);
    for (uint32_t step = 0; step < maxSteps; ++step) {
        if (ra.bitPos == rb.bitPos) {
            break;
        }
        if (ra.bitPos > rb.bitPos) {
            if (ra.bitPos <= loBit) {
                break;
            }
            ra.stepOneLen(view, lookup);
            ++aSyms;
        } else {
            if (rb.bitPos <= loBit) {
                break;
            }
            rb.stepOneLen(view, lookup);
            ++bSyms;
        }
    }
    return ra.bitPos == rb.bitPos && rb.bitPos > loBit;
}

struct SyncGroup32 {
    static constexpr int width = 32;
    int lane;
    using W = WarpOps<width>;
    template <class T>
    __device__ T shfl(T value, int src) const
    {
        return W::shfl(value, src);
    }
    __device__ int32_t shflUp(int32_t value, unsigned d) const
    {
        return W::shflUp(value, d);
    }
    __device__ uint32_t ballot(bool pred) const
    {
        return W::ballot(pred);
    }
    __device__ void sync() const
    {
        W::sync();
    }
    __device__ uint32_t inclusiveSum(uint32_t value) const
    {
        return W::inclusiveSum(value, lane);
    }
};

// Hardware lane 8 * stream + lane belongs to this eight-lane group.
struct SyncGroup8 {
    static constexpr int width = 8;
    int stream;
    int lane;
    using W = WarpOps<32>;
    __device__ uint32_t mask() const
    {
        return W::laneGroup(stream * width, width);
    }
    template <class T>
    __device__ T shfl(T value, int src) const
    {
        return __shfl_sync(mask(), value, src, width);
    }
    __device__ int32_t shflUp(int32_t value, unsigned d) const
    {
        return __shfl_up_sync(mask(), value, d, width);
    }
    __device__ uint32_t ballot(bool pred) const
    {
        return (__ballot_sync(mask(), pred) >> (stream * width)) & 0xffu;
    }
    __device__ void sync() const
    {
        W::groupSync(mask());
    }
    __device__ uint32_t inclusiveSum(uint32_t value) const
    {
#pragma unroll
        for (unsigned d = 1; d < width; d <<= 1) {
            const uint32_t below = __shfl_up_sync(mask(), value, d, width);
            value += lane >= (int)d ? below : 0u;
        }
        return value;
    }
};

struct SyncConfig32 {
    static constexpr int minBits         = kSyncMinBitsPerLane;
    static constexpr int minLanes        = 2;
    static constexpr uint32_t probeSteps = kSyncProbeSteps;
    static constexpr uint32_t mergeSteps = kSyncMaxMergeSteps;
    static constexpr int repairRounds    = kSyncMaxRepairRounds;
    __device__ static bool probe(uint32_t gcd)
    {
        return gcd == 1;
    }
    __device__ static bool bail(uint32_t failed, int lanes)
    {
        using W             = WarpOps<32>;
        const int count     = W::popc(failed);
        const uint32_t head = (1u << (max(3, (lanes + 3) / 4) + 1)) - 2u;
        return (count >= 2 && count * 3 >= lanes - 1)
                || W::popc(failed & head) >= 2;
    }
};

struct SyncConfig8 {
    static constexpr int minBits         = 1024;
    static constexpr int minLanes        = 4;
    static constexpr uint32_t probeSteps = 128;
    static constexpr uint32_t mergeSteps = 256;
    static constexpr int repairRounds    = 2;
    __device__ static bool probe(uint32_t)
    {
        return true;
    }
    __device__ static bool bail(uint32_t failed, int lanes)
    {
        const int count = WarpOps<32>::popc(failed);
        return count >= 2 || (lanes <= 5 && count >= 1);
    }
};

template <typename Group, typename Config, typename Lookup>
__device__ HufSyncResult decodeHufStreamSyncCore(
        const Lookup& lookup,
        const uint8_t* src,
        size_t srcSize,
        uint32_t codeGcd,
        uint8_t* dst,
        size_t dstSize,
        Group group,
        HufSyncTail& outTail)
{
    using W        = WarpOps<32>;
    const int lane = group.lane;
    outTail        = HufSyncTail{ 0, 0 };
    if (srcSize < 1 || srcSize > (1u << 24) || dstSize > (1u << 24)) {
        return HufSyncResult::corrupt;
    }
    const uint32_t lastByte = loadByte(src + srcSize - 1);
    if (lastByte == 0) {
        return HufSyncResult::corrupt;
    }
    const int32_t totalBits = (int32_t)(srcSize - 1) * 8 + highbit32(lastByte);
    if (dstSize == 0) {
        return totalBits == 0 ? HufSyncResult::ok : HufSyncResult::corrupt;
    }
    // Every valid Huffman code consumes at least one bit.
    if (totalBits < (int32_t)dstSize
        || totalBits > (int32_t)dstSize * fse::kMaxHufTableLog) {
        return HufSyncResult::corrupt;
    }

    SyncBitView view;
    view.init(src, srcSize);
    SyncBitCursor cur;

    const int L = min(Group::width, max(1, totalBits / Config::minBits));
    if (L < Config::minLanes) {
        // Short stream inside a large block: decode directly on lane 0 in
        // parallel with sibling streams.
        bool ok = false;
        if (lane == 0) {
            ok = cur.writeSlice(view, lookup, totalBits, dst, (uint32_t)dstSize)
                    == 0;
        }
        return group.shfl(ok, 0) ? HufSyncResult::ok : HufSyncResult::corrupt;
    }

    const auto splitAt = [&](int t) -> int32_t {
        if (t <= 0) {
            return totalBits;
        }
        if (t >= L) {
            return 0;
        }
        int32_t off = (int32_t)(((int64_t)totalBits * t) / L);
        if (codeGcd > 1u) {
            off -= off % (int32_t)codeGcd;
        }
        return totalBits - off;
    };
    const int32_t hiBit = splitAt(lane);
    const int32_t loBit = splitAt(lane + 1);

    // Probe splits before counting. Defer streams whose splits do not converge.
    if (Config::probe(codeGcd)) {
        bool probeOk = true;
        if (lane > 0 && lane < L) {
            uint32_t a = 0, b = 0;
            probeOk = mergeWalk(
                    view,
                    lookup,
                    hiBit,
                    hiBit - (int32_t)codeGcd,
                    loBit,
                    Config::probeSteps,
                    a,
                    b);
        }
        if (Config::bail(group.ballot(!probeOk), L)) {
            outTail = HufSyncTail{ totalBits, 0 };
            return HufSyncResult::deferredTail;
        }
    }

    // Phase 1: Speculative count over (loBit, hiBit] on each active lane.
    uint32_t guessCount = 0;
    int32_t gEnd        = 0;
    if (lane < L) {
        cur.countSlice(view, lookup, hiBit, loBit, guessCount, gEnd);
    }

    // Phase 2: Round-1 parallel reconciliation from predecessor's Phase-1 exit.
    const int32_t initPredEnd = group.shflUp(gEnd, 1);
    int32_t curStart          = (lane == 0) ? totalBits : initPredEnd;
    uint32_t curCount         = guessCount;
    int32_t curEnd            = gEnd;
    bool valid                = (lane == 0 || lane >= L);
    if (lane > 0 && lane < L) {
        uint32_t gSyms = 0, tSyms = 0;
        if (mergeWalk(
                    view,
                    lookup,
                    hiBit,
                    curStart,
                    loBit,
                    Config::mergeSteps,
                    gSyms,
                    tSyms)) {
            curCount = tSyms + (guessCount - gSyms);
            curEnd   = gEnd;
            valid    = true;
        }
    }

    // curStart already uses the predecessor's initial end. Successful
    // reconciliation preserves curEnd, so this check needs no second shuffle.
    uint32_t badMask = group.ballot(!valid);

    // Phase 2b: Bounded repair only when few enough lanes failed Round 1 that
    // repair can clear them; otherwise skip wasted repairs and defer the tail.
    if (badMask != 0 && W::popc(badMask) <= Config::repairRounds) {
        for (int rep = 0; rep < Config::repairRounds && badMask != 0; ++rep) {
            const int firstBad            = W::ffs(badMask) - 1;
            const int32_t verifiedPredEnd = group.shfl(curEnd, firstBad - 1);
            if (lane == firstBad) {
                const bool predChanged = (verifiedPredEnd != curStart);
                curStart               = verifiedPredEnd;
                bool mergedNow         = false;
                if (predChanged) {
                    uint32_t gSyms = 0, tSyms = 0;
                    if (mergeWalk(
                                view,
                                lookup,
                                hiBit,
                                curStart,
                                loBit,
                                Config::mergeSteps,
                                gSyms,
                                tSyms)) {
                        curCount  = tSyms + (guessCount - gSyms);
                        curEnd    = gEnd;
                        mergedNow = true;
                    }
                }
                if (!mergedNow) {
                    cur.countSlice(
                            view, lookup, curStart, loBit, curCount, curEnd);
                }
                valid = true;
            }
            const int32_t predEnd = group.shflUp(curEnd, 1);
            const bool laneOk =
                    valid && (lane == 0 || lane >= L || curStart == predEnd);
            badMask = group.ballot(!laneOk);
        }
    }

    // If repair did not finish all lanes, write the verified prefix [0,
    // firstBad) in parallel and defer only the remaining tail to single-warp
    // execution.
    if (badMask != 0) {
        const int firstBad      = W::ffs(badMask) - 1;
        const uint32_t myCount  = (lane < firstBad) ? curCount : 0u;
        const uint32_t incl     = group.inclusiveSum(myCount);
        const uint32_t dstOff   = incl - myCount;
        const uint32_t prefSyms = group.shfl(incl, firstBad - 1);
        const int32_t tailBit   = group.shfl(curEnd, firstBad - 1);
        // A verified prefix must leave both input bits and output symbols
        // for the tail.
        if (prefSyms >= dstSize || tailBit <= 0) {
            return HufSyncResult::corrupt;
        }
        if (lane < firstBad) {
            cur.writeSlice(view, lookup, curStart, dst + dstOff, curCount);
        }
        group.sync();
        outTail = HufSyncTail{ tailBit, prefSyms };
        return HufSyncResult::deferredTail;
    }

    // Prefix sum verified symbol counts across active lanes [0, L).
    const uint32_t myCount  = (lane < L) ? curCount : 0u;
    const uint32_t incl     = group.inclusiveSum(myCount);
    const uint32_t dstOff   = incl - myCount;
    const uint32_t totalSym = group.shfl(incl, L - 1);
    const int32_t finalBit  = group.shfl(curEnd, L - 1);

    // Exact end check before writing any output byte.
    if (totalSym != dstSize || finalBit != 0) {
        return HufSyncResult::corrupt;
    }

    // Phase 3: Verified parallel decode into disjoint output slices.
    if (lane < L) {
        cur.writeSlice(view, lookup, curStart, dst + dstOff, curCount);
    }
    group.sync();
    return HufSyncResult::ok;
}

template <typename Lookup>
__device__ HufSyncResult decodeHufStreamSyncWith(
        const Lookup& lookup,
        const uint8_t* src,
        size_t srcSize,
        uint32_t codeGcd,
        uint8_t* dst,
        size_t dstSize,
        int lane,
        HufSyncTail& outTail)
{
    return decodeHufStreamSyncCore<SyncGroup32, SyncConfig32>(
            lookup,
            src,
            srcSize,
            codeGcd,
            dst,
            dstSize,
            SyncGroup32{ lane },
            outTail);
}

__device__ __noinline__ inline HufSyncResult decodeHufStreamSyncCanonical(
        const fse::HufCanonical* c,
        const uint8_t* src,
        size_t srcSize,
        uint32_t codeGcd,
        uint8_t* dst,
        size_t dstSize,
        int lane,
        HufSyncTail& outTail)
{
    return decodeHufStreamSyncWith(
            SyncCanonicalLookup{ c },
            src,
            srcSize,
            codeGcd,
            dst,
            dstSize,
            lane,
            outTail);
}

} // namespace detail

/**
 * Decodes one Huffman stream cooperatively across all 32 lanes of a warp.
 * On `deferredTail`, writes the unverified tail descriptor into @p outTail
 * (any verified prefix is already written) for coalesced single-warp finishing.
 */
__device__ inline detail::HufSyncResult decodeHufStreamSync(
        const uint8_t* src,
        size_t srcSize,
        const uint16_t* table,
        int tableLog,
        uint32_t codeGcd,
        uint8_t* dst,
        size_t dstSize,
        int lane,
        HufSyncTail& outTail)
{
    if (tableLog < 1 || tableLog > fse::kMaxHufTableLog) {
        outTail = HufSyncTail{ 0, 0 };
        return detail::HufSyncResult::corrupt;
    }
    if (tableLog > fse::kHufFastTableLog) {
        return detail::decodeHufStreamSyncCanonical(
                reinterpret_cast<const fse::HufCanonical*>(table),
                src,
                srcSize,
                codeGcd,
                dst,
                dstSize,
                lane,
                outTail);
    }
    return detail::decodeHufStreamSyncWith(
            detail::SyncFastLookup{ table, 32u - (uint32_t)tableLog },
            src,
            srcSize,
            codeGcd,
            dst,
            dstSize,
            lane,
            outTail);
}

/**
 * Finishes one deferred Huffman stream tail on a single lane (from
 * `tail.startBit`, writing `dstSize - tail.dstOff` symbols at `dst +
 * tail.dstOff`) and verifies exact bit consumption (`bitPos == 0`).
 */
__device__ __noinline__ inline bool decodeHufStreamTail(
        const uint8_t* src,
        size_t srcSize,
        const uint16_t* table,
        int tableLog,
        uint8_t* dst,
        size_t dstSize,
        HufSyncTail tail)
{
    if (tail.startBit <= 0 || tail.dstOff > dstSize || tableLog < 1
        || tableLog > fse::kMaxHufTableLog) {
        return false;
    }
    const uint32_t rem = (uint32_t)(dstSize - tail.dstOff);
    detail::SyncBitView view;
    view.init(src, srcSize);
    detail::SyncBitCursor cur;
    if (tableLog > fse::kHufFastTableLog) {
        return cur.writeSlice(
                       view,
                       detail::SyncCanonicalLookup{
                               reinterpret_cast<const fse::HufCanonical*>(
                                       table) },
                       tail.startBit,
                       dst + tail.dstOff,
                       rem)
                == 0;
    }
    return cur.writeSlice(
                   view,
                   detail::SyncFastLookup{ table, 32u - (uint32_t)tableLog },
                   tail.startBit,
                   dst + tail.dstOff,
                   rem)
            == 0;
}

/// Minimum literals in a four-stream block for one-warp self-sync.
constexpr uint32_t kMedHufMinLit = 12288;
static_assert(kMedHufMinLit < kLongHufMinLit);

namespace detail {

template <typename Lookup>
__device__ bool decodeHufStreamSync8With(
        const Lookup& lookup,
        const uint8_t* src,
        size_t srcSize,
        uint32_t codeGcd,
        uint8_t* dst,
        size_t dstSize,
        int stream,
        int lane)
{
    const SyncGroup8 group{ stream, lane };
    HufSyncTail tail;
    const auto result = decodeHufStreamSyncCore<SyncGroup8, SyncConfig8>(
            lookup, src, srcSize, codeGcd, dst, dstSize, group, tail);
    if (result != HufSyncResult::deferredTail) {
        return result == HufSyncResult::ok;
    }
    bool ok = true;
    if (lane == 0) {
        SyncBitView view;
        view.init(src, srcSize);
        SyncBitCursor cur;
        ok = cur.writeSlice(
                     view,
                     lookup,
                     tail.startBit,
                     dst + tail.dstOff,
                     (uint32_t)dstSize - tail.dstOff)
                == 0;
    }
    return WarpOps<32>::groupAll(group.mask(), ok);
}

__device__ __noinline__ inline bool decodeHufStreamSync8Canonical(
        const fse::HufCanonical* c,
        const uint8_t* src,
        size_t srcSize,
        uint32_t codeGcd,
        uint8_t* dst,
        size_t dstSize,
        int sIdx,
        int sl)
{
    return decodeHufStreamSync8With(
            SyncCanonicalLookup{ c },
            src,
            srcSize,
            codeGcd,
            dst,
            dstSize,
            sIdx,
            sl);
}

} // namespace detail

/**
 * Decodes one Huffman stream cooperatively across eight lanes of a warp
 * (sub-warp @p sIdx in `[0, 3]`, sub-lane @p sl in `[0, 7]`). Falls back to
 * serial decoding on sub-lane 0 when splits do not converge.
 */
__device__ __noinline__ inline bool decodeHufStreamSync8(
        const uint8_t* src,
        size_t srcSize,
        const uint16_t* table,
        int tableLog,
        uint32_t codeGcd,
        uint8_t* dst,
        size_t dstSize,
        int sIdx,
        int sl)
{
    if (tableLog < 1 || tableLog > fse::kMaxHufTableLog) {
        return false;
    }
    if (tableLog > fse::kHufFastTableLog) {
        return detail::decodeHufStreamSync8Canonical(
                reinterpret_cast<const fse::HufCanonical*>(table),
                src,
                srcSize,
                codeGcd,
                dst,
                dstSize,
                sIdx,
                sl);
    }
    return detail::decodeHufStreamSync8With(
            detail::SyncFastLookup{ table, 32u - (uint32_t)tableLog },
            src,
            srcSize,
            codeGcd,
            dst,
            dstSize,
            sIdx,
            sl);
}

} // namespace openzl::gpu::zstd
