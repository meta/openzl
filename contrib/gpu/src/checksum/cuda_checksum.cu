// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/checksum/cuda_checksum.hpp"

#include <algorithm>
#include <new>
#include <type_traits>
#include <vector>

#include <cuda_pipeline.h>
#include <cuda/atomic>

#include "contrib/gpu/src/common/cuda_launch.cuh"
#include "contrib/gpu/src/common/failure_word.cuh"
#include "openzl/common/assertion.h"
#include "openzl/common/errors_internal.h"
#include "openzl/shared/overflow.h"

// A port of XXH3_64bits with seed 0 and the default secret, from the xxhash
// 0.8 copy that core links (`openzl/shared/xxhash.h`). Core's checksums are
// the low 32 bits of this hash, so every value must match core bit for bit.

namespace openzl::gpu {
namespace {

constexpr uint64_t kPrime32_1 = 0x9E3779B1U;
constexpr uint64_t kPrime32_2 = 0x85EBCA77U;
constexpr uint64_t kPrime32_3 = 0xC2B2AE3DU;
constexpr uint64_t kPrime64_1 = 0x9E3779B185EBCA87ULL;
constexpr uint64_t kPrime64_2 = 0xC2B2AE3D27D4EB4FULL;
constexpr uint64_t kPrime64_3 = 0x165667B19E3779F9ULL;
constexpr uint64_t kPrime64_4 = 0x85EBCA77C2B2AE63ULL;
constexpr uint64_t kPrime64_5 = 0x27D4EB2F165667C5ULL;
constexpr uint64_t kPrimeMx1  = 0x165667919E3779F9ULL;
constexpr uint64_t kPrimeMx2  = 0x9FB21C651E98DF25ULL;

/// Longest input of XXH3's short paths, which take no accumulators.
constexpr size_t kMidSizeMax = 240;
constexpr size_t kStripeLen  = 64;
/// Stripes between two scrambles of the accumulators: (192 - 64) / 8.
constexpr unsigned kStripesPerBlock = 16;
constexpr size_t kBlockLen          = kStripeLen * kStripesPerBlock;
constexpr unsigned kNumAccs         = 8;
/// Threads that sum one block: each one takes 16 bytes of every stripe, which
/// feed two accumulators.
constexpr unsigned kThreadsPerItem = 4;
constexpr unsigned kWarpSize       = 32;
constexpr unsigned kItemsPerWarp   = kWarpSize / kThreadsPerItem;

/// The 1 KiB blocks of a long input, and the stripes of its last partial
/// block, form its items. A check with more items than this sums them in
/// tiles on every SM, and the block of threads that sums the last tile then
/// chains the sums in one warp. A shorter check takes one warp for all of its
/// work.
constexpr uint64_t kMaxDirectItems = 64;
constexpr unsigned kItemsPerTile   = 64;
constexpr unsigned kBlockThreads   = kItemsPerTile * kThreadsPerItem;
constexpr unsigned kWarpsPerBlock  = kBlockThreads / kWarpSize;
/// Rows of item sums that the chain stages in shared memory at a time.
constexpr unsigned kStageRows = 128;
/// The most blocks of threads for the checks that are not large.
constexpr uint64_t kMaxDirectBlocks = 1u << 16;
constexpr uint8_t kSecret[192]      = {
    0xb8, 0xfe, 0x6c, 0x39, 0x23, 0xa4, 0x4b, 0xbe, 0x7c, 0x01, 0x81, 0x2c,
    0xf7, 0x21, 0xad, 0x1c, 0xde, 0xd4, 0x6d, 0xe9, 0x83, 0x90, 0x97, 0xdb,
    0x72, 0x40, 0xa4, 0xa4, 0xb7, 0xb3, 0x67, 0x1f, 0xcb, 0x79, 0xe6, 0x4e,
    0xcc, 0xc0, 0xe5, 0x78, 0x82, 0x5a, 0xd0, 0x7d, 0xcc, 0xff, 0x72, 0x21,
    0xb8, 0x08, 0x46, 0x74, 0xf7, 0x43, 0x24, 0x8e, 0xe0, 0x35, 0x90, 0xe6,
    0x81, 0x3a, 0x26, 0x4c, 0x3c, 0x28, 0x52, 0xbb, 0x91, 0xc3, 0x00, 0xcb,
    0x88, 0xd0, 0x65, 0x8b, 0x1b, 0x53, 0x2e, 0xa3, 0x71, 0x64, 0x48, 0x97,
    0xa2, 0x0d, 0xf9, 0x4e, 0x38, 0x19, 0xef, 0x46, 0xa9, 0xde, 0xac, 0xd8,
    0xa8, 0xfa, 0x76, 0x3f, 0xe3, 0x9c, 0x34, 0x3f, 0xf9, 0xdc, 0xbb, 0xc7,
    0xc7, 0x0b, 0x4f, 0x1d, 0x8a, 0x51, 0xe0, 0x4b, 0xcd, 0xb4, 0x59, 0x31,
    0xc8, 0x9f, 0x7e, 0xc9, 0xd9, 0x78, 0x73, 0x64, 0xea, 0xc5, 0xac, 0x83,
    0x34, 0xd3, 0xeb, 0xc3, 0xc5, 0x81, 0xa0, 0xff, 0xfa, 0x13, 0x63, 0xeb,
    0x17, 0x0d, 0xdd, 0x51, 0xb7, 0xf0, 0xda, 0x49, 0xd3, 0x16, 0x55, 0x26,
    0x29, 0xd4, 0x68, 0x9e, 0x2b, 0x16, 0xbe, 0x58, 0x7d, 0x47, 0xa1, 0xfc,
    0x8f, 0xf8, 0xb8, 0xd1, 0x7a, 0xd0, 0x31, 0xce, 0x45, 0xcb, 0x3a, 0x8f,
    0x95, 0x16, 0x04, 0x28, 0xaf, 0xd7, 0xfb, 0xca, 0xbb, 0x4b, 0x40, 0x7e,
};

constexpr uint64_t secretWordAt(size_t offset)
{
    uint64_t word = 0;
    for (size_t b = 0; b < 8; ++b) {
        word |= uint64_t{ kSecret[offset + b] } << (8 * b);
    }
    return word;
}

/// The 64-bit words of the secret at each offset that XXH3 reads.
struct SecretWords {
    /// Offset 8 * w. Stripe s feeds accumulator i with word s + i, and
    /// words 16 to 23 scramble the accumulators.
    uint64_t aligned[24];
    /// Offset 3 + 8 * w: rounds 8 and later of the 129 to 240 byte path.
    uint64_t midRounds[14];
    /// Offsets 119 and 127: the last 16 bytes of the 129 to 240 byte path.
    uint64_t midLast[2];
    /// Offset 121 + 8 * i: the last stripe of a long input.
    uint64_t lastStripe[kNumAccs];
    /// Offset 11 + 8 * i: the merge of the accumulators.
    uint64_t merge[kNumAccs];
};

constexpr SecretWords makeSecretWords()
{
    SecretWords words{};
    for (size_t w = 0; w < 24; ++w) {
        words.aligned[w] = secretWordAt(8 * w);
    }
    for (size_t w = 0; w < 14; ++w) {
        words.midRounds[w] = secretWordAt(3 + 8 * w);
    }
    words.midLast[0] = secretWordAt(119);
    words.midLast[1] = secretWordAt(127);
    for (size_t i = 0; i < kNumAccs; ++i) {
        words.lastStripe[i] = secretWordAt(121 + 8 * i);
        words.merge[i]      = secretWordAt(11 + 8 * i);
    }
    return words;
}

__constant__ SecretWords kWords = makeSecretWords();

/// One check as the kernels read it from the scratch.
struct DeviceCheck {
    const uint8_t* data;
    uint64_t size;
    const uint8_t* expected;
    uint32_t frameIndex;
    uint32_t code;
    uint64_t reportRank;
};
static_assert(sizeof(DeviceCheck) == sizeof(ChecksumDescriptor));

/// A check whose item sums go to the scratch, and its first tile. A last
/// entry holds the total number of tiles.
struct LargeCheck {
    uint64_t check;
    uint64_t firstTile;
    /// The first row of the check's item sums.
    uint64_t firstRow;
    /// The tiles of the check that are summed. The copy of the descriptors
    /// sets it to 0.
    unsigned int tilesDone;
};

__host__ __device__ constexpr uint64_t itemsOf(uint64_t size)
{
    return (size - 1) / kBlockLen + 1;
}

/// The tiles of the sums of a large check with @p numItems items.
__host__ __device__ constexpr uint64_t tilesOf(uint64_t numItems)
{
    return (numItems + kItemsPerTile - 1) / kItemsPerTile;
}

/// A check that sums its items in the scratch.
__host__ __device__ constexpr bool isLarge(uint64_t size)
{
    return size > kMidSizeMax && itemsOf(size) > kMaxDirectItems;
}

__device__ __forceinline__ uint64_t mul32To64(uint64_t key)
{
    return uint64_t{ static_cast<uint32_t>(key) } * (key >> 32);
}

__device__ __forceinline__ uint64_t mul128Fold64(uint64_t lhs, uint64_t rhs)
{
    return (lhs * rhs) ^ __umul64hi(lhs, rhs);
}

__device__ __forceinline__ uint64_t rotl64(uint64_t x, unsigned r)
{
    return (x << r) | (x >> (64 - r));
}

__device__ __forceinline__ uint32_t swap32(uint32_t x)
{
    return __byte_perm(x, 0, 0x0123);
}

__device__ __forceinline__ uint64_t swap64(uint64_t x)
{
    return (uint64_t{ swap32(static_cast<uint32_t>(x)) } << 32)
            | swap32(static_cast<uint32_t>(x >> 32));
}

__device__ __forceinline__ uint64_t readLE64(const uint8_t* p)
{
    uint64_t word = 0;
#pragma unroll
    for (unsigned b = 0; b < 8; ++b) {
        word |= uint64_t{ p[b] } << (8 * b);
    }
    return word;
}

__device__ __forceinline__ uint32_t readLE32(const uint8_t* p)
{
    return uint32_t{ p[0] } | (uint32_t{ p[1] } << 8) | (uint32_t{ p[2] } << 16)
            | (uint32_t{ p[3] } << 24);
}

__device__ __forceinline__ uint64_t xxh64Avalanche(uint64_t h)
{
    h ^= h >> 33;
    h *= kPrime64_2;
    h ^= h >> 29;
    h *= kPrime64_3;
    return h ^ (h >> 32);
}

__device__ __forceinline__ uint64_t avalanche(uint64_t h)
{
    h ^= h >> 37;
    h *= kPrimeMx1;
    return h ^ (h >> 32);
}

__device__ __forceinline__ uint64_t rrmxmx(uint64_t h, uint64_t len)
{
    h ^= rotl64(h, 49) ^ rotl64(h, 24);
    h *= kPrimeMx2;
    h ^= (h >> 35) + len;
    h *= kPrimeMx2;
    return h ^ (h >> 28);
}

__device__ __forceinline__ uint64_t
mix16B(const uint8_t* p, uint64_t secretLo, uint64_t secretHi)
{
    return mul128Fold64(readLE64(p) ^ secretLo, readLE64(p + 8) ^ secretHi);
}

/// XXH3_64bits of the @p len bytes at @p p, for @p len of at most 240.
__device__ uint64_t hashShort(const uint8_t* p, uint64_t len)
{
    const uint64_t* const a = kWords.aligned;
    if (len > 128) {
        uint64_t acc = len * kPrime64_1;
        for (unsigned r = 0; r < 8; ++r) {
            acc += mix16B(p + 16 * r, a[2 * r], a[2 * r + 1]);
        }
        uint64_t accEnd =
                mix16B(p + len - 16, kWords.midLast[0], kWords.midLast[1]);
        acc                      = avalanche(acc);
        const unsigned numRounds = static_cast<unsigned>(len / 16);
        for (unsigned r = 8; r < numRounds; ++r) {
            accEnd +=
                    mix16B(p + 16 * r,
                           kWords.midRounds[2 * (r - 8)],
                           kWords.midRounds[2 * (r - 8) + 1]);
        }
        return avalanche(acc + accEnd);
    }
    if (len > 16) {
        uint64_t acc = len * kPrime64_1;
        if (len > 32) {
            if (len > 64) {
                if (len > 96) {
                    acc += mix16B(p + 48, a[12], a[13]);
                    acc += mix16B(p + len - 64, a[14], a[15]);
                }
                acc += mix16B(p + 32, a[8], a[9]);
                acc += mix16B(p + len - 48, a[10], a[11]);
            }
            acc += mix16B(p + 16, a[4], a[5]);
            acc += mix16B(p + len - 32, a[6], a[7]);
        }
        acc += mix16B(p, a[0], a[1]);
        acc += mix16B(p + len - 16, a[2], a[3]);
        return avalanche(acc);
    }
    if (len > 8) {
        const uint64_t lo  = readLE64(p) ^ (a[3] ^ a[4]);
        const uint64_t hi  = readLE64(p + len - 8) ^ (a[5] ^ a[6]);
        const uint64_t acc = len + swap64(lo) + hi + mul128Fold64(lo, hi);
        return avalanche(acc);
    }
    if (len >= 4) {
        const uint64_t input =
                readLE32(p + len - 4) + (uint64_t{ readLE32(p) } << 32);
        return rrmxmx(input ^ (a[1] ^ a[2]), len);
    }
    if (len > 0) {
        const uint32_t combined = (uint32_t{ p[0] } << 16)
                | (uint32_t{ p[len >> 1] } << 24) | uint32_t{ p[len - 1] }
                | (static_cast<uint32_t>(len) << 8);
        const uint64_t bitflip =
                static_cast<uint32_t>(a[0]) ^ static_cast<uint32_t>(a[0] >> 32);
        return xxh64Avalanche(combined ^ bitflip);
    }
    return xxh64Avalanche(a[7] ^ a[8]);
}

__device__ __forceinline__ uint64_t initialAcc(unsigned i)
{
    switch (i) {
        case 0:
            return kPrime32_3;
        case 1:
            return kPrime64_1;
        case 2:
            return kPrime64_2;
        case 3:
            return kPrime64_3;
        case 4:
            return kPrime64_4;
        case 5:
            return kPrime32_2;
        case 6:
            return kPrime64_5;
        default:
            return kPrime32_1;
    }
}

/**
 * The scramble of accumulator i after a full block, with @p key, the secret
 * word 16 + i, then the sums @p next of the following item. Each step of a
 * chain waits for the step before it, so the next sums go into the multiply
 * as its addend.
 */
__device__ __forceinline__ uint64_t
scrambleThenAdd(uint64_t acc, uint64_t key, uint64_t next)
{
    acc ^= acc >> 47;
    acc ^= key;
    return acc * kPrime32_1 + next;
}

/// The word at the 8-byte aligned address @p word, with the bytes outside
/// [@p lo, @p hi) set to 0, so that no byte outside the input is read.
/// Addresses stay integers so forming @p word before @p lo has no pointer UB.
__device__ __forceinline__ uint64_t
loadClipped(uintptr_t word, uintptr_t lo, uintptr_t hi)
{
    if (word >= lo && word <= hi && hi - word >= 8) {
        return *reinterpret_cast<const uint64_t*>(word);
    }
    uint64_t value = 0;
#pragma unroll
    for (unsigned b = 0; b < 8; ++b) {
        const uintptr_t addr = word + b;
        if (addr >= lo && addr < hi) {
            value |= uint64_t{ *reinterpret_cast<const uint8_t*>(addr) }
                    << (8 * b);
        }
    }
    return value;
}

/// How the input of a check is aligned. Every 16-byte load of one check has
/// the same alignment, so the kernels choose the load once for each check.
enum class Alignment { k16, k8, kAny };

/// The 16 bytes at @p p, inside [@p lo, @p hi), as two little-endian words.
template <Alignment kAlign>
__device__ __forceinline__ void load16(
        const uint8_t* p,
        const uint8_t* lo,
        const uint8_t* hi,
        uint64_t& v0,
        uint64_t& v1)
{
    if constexpr (kAlign == Alignment::k16) {
        const uint4 v = *reinterpret_cast<const uint4*>(p);
        v0            = uint64_t{ v.x } | (uint64_t{ v.y } << 32);
        v1            = uint64_t{ v.z } | (uint64_t{ v.w } << 32);
    } else if constexpr (kAlign == Alignment::k8) {
        v0 = reinterpret_cast<const uint64_t*>(p)[0];
        v1 = reinterpret_cast<const uint64_t*>(p)[1];
    } else {
        const uintptr_t addr   = reinterpret_cast<uintptr_t>(p);
        const uintptr_t loAddr = reinterpret_cast<uintptr_t>(lo);
        const uintptr_t hiAddr = reinterpret_cast<uintptr_t>(hi);
        const unsigned shift   = 8 * static_cast<unsigned>(addr & 7);
        const uintptr_t base   = addr - (addr & 7);
        const uint64_t w0      = loadClipped(base, loAddr, hiAddr);
        const uint64_t w1      = *reinterpret_cast<const uint64_t*>(base + 8);
        const uint64_t w2      = loadClipped(base + 16, loAddr, hiAddr);
        v0                     = (w0 >> shift) | (w1 << (64 - shift));
        v1                     = (w1 >> shift) | (w2 << (64 - shift));
    }
}

/// Secret words that one thread of an item needs: words 2q to 2q + 16.
struct ThreadSecret {
    uint64_t words[kStripesPerBlock + 1];
};

__device__ __forceinline__ ThreadSecret threadSecretOf(unsigned q)
{
    ThreadSecret secret;
#pragma unroll
    for (unsigned w = 0; w <= kStripesPerBlock; ++w) {
        secret.words[w] = kWords.aligned[2 * q + w];
    }
    return secret;
}

/**
 * The contributions of @p numStripes stripes at @p p to accumulators 2q and
 * 2q + 1, for the thread that reads bytes 16q to 16q + 15 of each stripe.
 * Within a block the accumulators only add, so the sum of a block's
 * contributions equals their effect in stripe order.
 */
template <Alignment kAlign>
__device__ __forceinline__ void sumItem(
        const uint8_t* p,
        unsigned numStripes,
        const uint8_t* lo,
        const uint8_t* hi,
        const ThreadSecret& secret,
        uint64_t& s0,
        uint64_t& s1)
{
    s0 = 0;
    s1 = 0;
#pragma unroll
    for (unsigned s = 0; s < kStripesPerBlock; ++s) {
        if (s < numStripes) {
            uint64_t v0;
            uint64_t v1;
            load16<kAlign>(p + kStripeLen * s, lo, hi, v0, v1);
            s0 += v1 + mul32To64(v0 ^ secret.words[s]);
            s1 += v0 + mul32To64(v1 ^ secret.words[s + 1]);
        }
    }
}

/// The stripes of item @p item of an input of @p size bytes.
__device__ __forceinline__ unsigned stripesOf(uint64_t size, uint64_t item)
{
    const uint64_t numBlocks = (size - 1) / kBlockLen;
    if (item < numBlocks) {
        return kStripesPerBlock;
    }
    return static_cast<unsigned>(
            ((size - 1) - kBlockLen * numBlocks) / kStripeLen);
}

template <typename Body>
__device__ __forceinline__ void withAlignment(const uint8_t* data, Body&& body)
{
    const uintptr_t address = reinterpret_cast<uintptr_t>(data);
    if ((address & 15) == 0) {
        body(std::integral_constant<Alignment, Alignment::k16>{});
    } else if ((address & 7) == 0) {
        body(std::integral_constant<Alignment, Alignment::k8>{});
    } else {
        body(std::integral_constant<Alignment, Alignment::kAny>{});
    }
}

/**
 * Lane @p i of an 8-lane group: adds the last stripe of the input to
 * accumulator @p i, then merges the 8 accumulators of the group. Every lane of
 * the warp takes part in the shuffles. Only the even lanes return the hash of
 * their group; the odd lanes return a value without meaning.
 */
__device__ __forceinline__ uint64_t
finishLong(const uint8_t* data, uint64_t size, unsigned i, uint64_t acc)
{
    const uint8_t* const last = data + size - kStripeLen;
    const uint64_t value      = readLE64(last + 8 * i);
    const uint64_t neighbor   = readLE64(last + 8 * (i ^ 1));
    acc += neighbor + mul32To64(value ^ kWords.lastStripe[i]);

    const uint64_t odd = __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    uint64_t merged    = (i & 1) == 0
               ? mul128Fold64(acc ^ kWords.merge[i], odd ^ kWords.merge[i + 1])
               : 0;
    merged += __shfl_xor_sync(0xFFFFFFFFu, merged, 2);
    merged += __shfl_xor_sync(0xFFFFFFFFu, merged, 4);
    return avalanche(size * kPrime64_1 + merged);
}

__device__ __forceinline__ void finishCheck(
        const DeviceCheck& check,
        uint64_t hash,
        const FailureOutputs& failure)
{
    if (static_cast<uint32_t>(hash) != readLE32(check.expected)) {
        reportDecodeFailure(
                failure,
                static_cast<ZL_ErrorCode>(check.code),
                check.frameIndex,
                check.reportRank);
    }
}

/**
 * The hash of a long check with few items, in one warp. Each group of 4
 * threads sums one item, 8 items at a time, and lanes 0 to 7 then add the
 * sums in item order, with a scramble after each full block. Lane 0 returns
 * the hash.
 */
template <Alignment kAlign>
__device__ uint64_t
hashInWarp(const DeviceCheck& check, unsigned lane, const ThreadSecret& secret)
{
    const uint8_t* const lo = check.data;
    const uint8_t* const hi = check.data + check.size;
    const uint64_t numItems = itemsOf(check.size);
    const unsigned q        = lane % kThreadsPerItem;
    const unsigned i        = lane % kNumAccs;
    const uint64_t key      = kWords.aligned[16 + i];
    uint64_t acc            = initialAcc(i);
    for (uint64_t first = 0; first < numItems; first += kItemsPerWarp) {
        const uint64_t item = first + lane / kThreadsPerItem;
        uint64_t s0         = 0;
        uint64_t s1         = 0;
        if (item < numItems) {
            const unsigned numStripes = stripesOf(check.size, item);
            if (numStripes != 0) {
                sumItem<kAlign>(
                        lo + kBlockLen * item + 16 * q,
                        numStripes,
                        lo,
                        hi,
                        secret,
                        s0,
                        s1);
            }
        }
#pragma unroll
        for (unsigned j = 0; j < kItemsPerWarp; ++j) {
            if (first + j < numItems) {
                const unsigned source = kThreadsPerItem * j + i / 2;
                const uint64_t even   = __shfl_sync(0xFFFFFFFFu, s0, source);
                const uint64_t odd    = __shfl_sync(0xFFFFFFFFu, s1, source);
                const uint64_t sums   = (i & 1) == 0 ? even : odd;
                // The first item adds to the initial value; every later item
                // follows the scramble of the full block before it.
                acc = first + j == 0 ? acc + sums
                                     : scrambleThenAdd(acc, key, sums);
            }
        }
    }
    return finishLong(check.data, check.size, i, acc);
}

/// Starts the copy of the 16 bytes at @p src to @p dst in shared memory. The
/// copy reads the L2, not the L1 of this SM.
__device__ __forceinline__ void copyThroughL2(
        uint64_t* dst,
        const uint64_t* src)
{
    const auto shared = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(shared),
                 "l"(src)
                 : "memory");
}

/**
 * Lanes 0 to 7 of the calling warp chain the item sums of large check @p l:
 * lane i adds the sums of accumulator i in item order, with a scramble after
 * each full block, then the warp finishes the hash. Each step of the chain
 * waits for the one before it, so the warp copies the rows of the next stage
 * to shared memory while it chains the rows of the current one.
 */
__device__ void chainLarge(
        const DeviceCheck* checks,
        const LargeCheck* large,
        uint64_t l,
        const uint64_t* sums,
        uint64_t (&stages)[2][kStageRows * kNumAccs],
        const FailureOutputs& failure)
{
    const unsigned lane        = threadIdx.x % kWarpSize;
    const unsigned i           = lane % kNumAccs;
    const uint64_t key         = kWords.aligned[16 + i];
    const uint64_t c           = large[l].check;
    const DeviceCheck check    = checks[c];
    const uint64_t numRows     = itemsOf(check.size);
    const uint64_t* const rows = sums + large[l].firstRow * kNumAccs;
    const uint64_t numStages   = (numRows + kStageRows - 1) / kStageRows;
    // Every lane commits one group per stage, also an empty one, so that
    // waiting for all but the newest group always finds the stage done. Other
    // blocks wrote the sums, so the copies read them from the L2.
    const auto copyStage = [&](uint64_t stage) {
        if (stage < numStages) {
            const uint64_t first = stage * kStageRows;
            const uint64_t count =
                    numRows - first < kStageRows ? numRows - first : kStageRows;
            uint64_t* const dst = stages[stage % 2];
            const uint64_t* src = rows + first * kNumAccs;
            for (uint64_t piece = lane; piece < count * kNumAccs / 2;
                 piece += kWarpSize) {
                copyThroughL2(dst + 2 * piece, src + 2 * piece);
            }
        }
        __pipeline_commit();
    };
    copyStage(0);
    copyStage(1);
    uint64_t acc = initialAcc(i);
    for (uint64_t stage = 0; stage < numStages; ++stage) {
        __pipeline_wait_prior(1);
        __syncwarp();
        const uint64_t* const rowsOfStage = stages[stage % 2];
        const uint64_t first              = stage * kStageRows;
        const unsigned count              = numRows - first < kStageRows
                             ? static_cast<unsigned>(numRows - first)
                             : kStageRows;
        unsigned r                        = 0;
        if (stage == 0) {
            acc += rowsOfStage[i];
            r = 1;
        }
#pragma unroll 16
        for (; r < count; ++r) {
            acc = scrambleThenAdd(acc, key, rowsOfStage[kNumAccs * r + i]);
        }
        __syncwarp();
        copyStage(stage + 2);
    }
    __pipeline_wait_prior(0);
    __syncwarp();
    const uint64_t hash = finishLong(check.data, check.size, i, acc);
    if (lane == 0) {
        finishCheck(check, hash, failure);
    }
}

/**
 * Sums tile @p tile of the large checks: @c kItemsPerTile items, four threads
 * for each, into one row of 8 accumulator sums per item. The block of
 * threads that sums the last tile of a check then chains the check's sums.
 */
__device__ void sumTile(
        const DeviceCheck* checks,
        LargeCheck* large,
        uint32_t numLarge,
        uint64_t tile,
        uint64_t* sums,
        const ThreadSecret& secret,
        const FailureOutputs& failure)
{
    __shared__ __align__(16) uint64_t stages[2][kStageRows * kNumAccs];
    __shared__ uint64_t tileLarge;
    __shared__ bool chains;
    if (threadIdx.x == 0) {
        // The last large check whose first tile is at or before this one.
        uint32_t lo = 0;
        uint32_t hi = numLarge;
        while (hi - lo > 1) {
            const uint32_t mid = lo + (hi - lo) / 2;
            if (large[mid].firstTile <= tile) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        tileLarge = lo;
    }
    __syncthreads();
    const uint64_t l        = tileLarge;
    const DeviceCheck check = checks[large[l].check];
    const uint64_t item     = (tile - large[l].firstTile) * kItemsPerTile
            + threadIdx.x / kThreadsPerItem;
    const unsigned q = threadIdx.x % kThreadsPerItem;
    if (item < itemsOf(check.size)) {
        const unsigned numStripes = stripesOf(check.size, item);
        uint64_t s0               = 0;
        uint64_t s1               = 0;
        if (numStripes != 0) {
            const uint8_t* const lo = check.data;
            const uint8_t* const hi = check.data + check.size;
            withAlignment(check.data, [&](auto align) {
                sumItem<decltype(align)::value>(
                        lo + kBlockLen * item + 16 * q,
                        numStripes,
                        lo,
                        hi,
                        secret,
                        s0,
                        s1);
            });
        }
        uint64_t* const row = sums + (large[l].firstRow + item) * kNumAccs;
        reinterpret_cast<ulonglong2*>(row)[q] = make_ulonglong2(s0, s1);
    }
    // The fence orders this block's sums before its count, and the count of
    // the last block orders every block's sums before the chain reads them.
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned int numTiles = static_cast<unsigned int>(
                large[l + 1].firstTile - large[l].firstTile);
        chains = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(
                         large[l].tilesDone)
                         .fetch_add(1u, cuda::memory_order_acq_rel)
                == numTiles - 1;
    }
    __syncthreads();
    if (chains && threadIdx.x < kWarpSize) {
        __threadfence();
        chainLarge(checks, large, l, sums, stages, failure);
    }
}

/**
 * Checks every checksum of one batch in one launch. Block b sums tile b of the
 * large checks, if there is one. The other blocks take one warp for each
 * check that is not large: one thread hashes an input of up to 240 bytes, and
 * the warp hashes a longer one. Three blocks fit on each SM; with fewer, the
 * hashes of many short inputs took about 30% longer on a B200.
 */
__global__ void __launch_bounds__(kBlockThreads, 3) checksumKernel(
        const DeviceCheck* checks,
        uint64_t numChecks,
        LargeCheck* large,
        uint32_t numLarge,
        uint64_t numTiles,
        uint64_t* sums,
        FailureOutputs failure)
{
    const unsigned lane       = threadIdx.x % kWarpSize;
    const ThreadSecret secret = threadSecretOf(lane % kThreadsPerItem);
    if (blockIdx.x < numTiles) {
        sumTile(checks, large, numLarge, blockIdx.x, sums, secret, failure);
        return;
    }
    const uint64_t numWarps = (gridDim.x - numTiles) * kWarpsPerBlock;
    for (uint64_t c = (blockIdx.x - numTiles) * kWarpsPerBlock
                 + threadIdx.x / kWarpSize;
         c < numChecks;
         c += numWarps) {
        const DeviceCheck check = checks[c];
        if (isLarge(check.size)) {
            continue;
        }
        uint64_t hash = 0;
        if (check.size <= kMidSizeMax) {
            if (lane == 0) {
                hash = hashShort(check.data, check.size);
            }
        } else {
            withAlignment(check.data, [&](auto align) {
                hash = hashInWarp<decltype(align)::value>(check, lane, secret);
            });
        }
        if (lane == 0) {
            finishCheck(check, hash, failure);
        }
    }
}

/// The error of a CUDA call of the checksum kernels, or success.
ZL_Report reportOf(cudaError_t error)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    ZL_ERR_IF_NE(
            error,
            cudaSuccess,
            transform_executionFailure,
            "checksum: %s",
            cudaGetErrorString(error));
    return ZL_returnSuccess();
}

/// The size of the bytes of check @p run, whose input 0 holds them.
uint64_t sizeOf(const CodecRunInfo& run)
{
    ZL_ASSERT_EQ(run.inputs.size(), 2);
    return run.inputs[0].availableStorage.dataBytes;
}

/// Sets @p bytes to the size of the list of @p numLarge large checks with its
/// sentinel entry (0 without large checks). Returns true on overflow.
bool largeBytesOf(uint64_t numLarge, size_t& bytes)
{
    if (numLarge == 0) {
        bytes = 0;
        return false;
    }
    if (numLarge > std::numeric_limits<size_t>::max() - 1) {
        return true;
    }
    size_t raw    = 0;
    size_t padded = 0;
    if (ZL_overflowMulST(
                static_cast<size_t>(numLarge) + 1, sizeof(LargeCheck), &raw)
        || ZL_overflowAddST(raw, 15, &padded)) {
        return true;
    }
    bytes = padded / 16 * 16;
    return false;
}

/// Sets @p extraBytes to the extra scratch size for @p numLarge large checks
/// and @p numRows sum rows. Returns true on overflow.
bool extraScratchBytesOf(
        uint64_t numLarge,
        uint64_t numRows,
        size_t& extraBytes)
{
    size_t largeBytes = 0;
    size_t sumsBytes  = 0;
    if (largeBytesOf(numLarge, largeBytes)
        || numRows > std::numeric_limits<size_t>::max()
        || ZL_overflowMulST(
                static_cast<size_t>(numRows),
                kNumAccs * sizeof(uint64_t),
                &sumsBytes)
        || ZL_overflowAddST(largeBytes, sumsBytes, &extraBytes)) {
        return true;
    }
    return false;
}

/**
 * The checks of one batch of the decode engine, which report @p kCode for a
 * mismatch. Each run is one check (see @c ChecksumDescriptor). The descriptors
 * are the checks, at the front of the scratch. The extra scratch holds the
 * large checks and then their item sums.
 */
template <ZL_ErrorCode kCode>
struct ChecksumEngineKernel {
    /// The engine plans the checks itself, so no codec run selects them.
    static bool accepts(const CodecRunInfo&)
    {
        return false;
    }

    /**
     * values[0..2]: the large checks, their rows of item sums, and their
     * tiles. A shard with large checks keeps room for the last entry of the
     * large checks, so the merged batch always has room for it.
     */
    static ZL_Report measure(
            poly::span<const CodecRunInfo> runs,
            ShardMeasure& measure)
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        uint64_t numLarge = 0;
        uint64_t numRows  = 0;
        uint64_t numTiles = 0;
        for (const CodecRunInfo& run : runs) {
            ZL_ERR_IF_NE(
                    run.inputs.size(),
                    2,
                    logicError,
                    "checksum: a check needs its bytes and its checksum");
            const uint64_t size = sizeOf(run);
            if (!isLarge(size)) {
                continue;
            }
            const uint64_t runItems = itemsOf(size);
            const uint64_t runTiles = tilesOf(runItems);
            ZL_ERR_IF(
                    ZL_overflowAddU64(numLarge, 1, &numLarge)
                            || ZL_overflowAddU64(numRows, runItems, &numRows)
                            || ZL_overflowAddU64(numTiles, runTiles, &numTiles),
                    allocation,
                    "checksum: large-check counts overflow");
        }
        size_t extraBytes = 0;
        ZL_ERR_IF(
                extraScratchBytesOf(numLarge, numRows, extraBytes),
                allocation,
                "checksum: extra scratch size overflows size_t");
        measure         = {};
        measure.values  = { numLarge, numRows, numTiles, 0 };
        measure.scratch = {
            .numDescriptors = runs.size(),
            .extraBytes     = extraBytes,
        };
        return ZL_returnSuccess();
    }

    static ZL_Report choose(
            poly::span<const ShardMeasure> shards,
            BatchChoices& choices)
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        choices = {};
        for (const ShardMeasure& shard : shards) {
            for (size_t v = 0; v < 3; ++v) {
                ZL_ERR_IF(
                        ZL_overflowAddU64(
                                choices.values[v],
                                shard.values[v],
                                &choices.values[v]),
                        temporaryLibraryLimitation,
                        "checksum: too many large checks for one launch");
            }
        }
        ZL_ERR_IF(
                choices.values[0] >= UINT32_MAX
                        || choices.values[2] > INT32_MAX - kMaxDirectBlocks,
                temporaryLibraryLimitation,
                "checksum: too many large checks for one launch");
        size_t extraBytes = 0;
        ZL_ERR_IF(
                extraScratchBytesOf(
                        choices.values[0], choices.values[1], extraBytes),
                allocation,
                "checksum: extra scratch size overflows size_t");
        choices.descriptorSize = sizeof(DeviceCheck);
        choices.alignment      = 16;
        return ZL_returnSuccess();
    }

    static ZL_Report describe(
            const BatchChoices&,
            poly::span<const BoundCodecRun> runs,
            poly::span<std::byte> descriptors_h)
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        ZL_ERR_IF_NE(
                descriptors_h.size(),
                runs.size() * sizeof(DeviceCheck),
                logicError,
                "checksum: the checks do not match their descriptors");
        for (size_t i = 0; i < runs.size(); ++i) {
            const BoundCodecRun& run = runs[i];
            ZL_ERR_IF_NE(
                    run.inputs.size(),
                    2,
                    logicError,
                    "checksum: a check has two inputs");
            const DeviceCheck check{
                .data       = static_cast<const uint8_t*>(run.inputs[0].data_d),
                .size       = sizeOf(run.info),
                .expected   = static_cast<const uint8_t*>(run.inputs[1].data_d),
                .frameIndex = run.info.frameIndex,
                .code       = static_cast<uint32_t>(kCode),
                .reportRank = run.info.reportRank,
            };
            std::copy_n(
                    reinterpret_cast<const std::byte*>(&check),
                    sizeof(check),
                    descriptors_h
                            .subspan(
                                    i * sizeof(DeviceCheck),
                                    sizeof(DeviceCheck))
                            .data());
        }
        return ZL_returnSuccess();
    }

    /**
     * Copies the checks to the front of @p scratch_d and the large checks to
     * the extra scratch, then launches the kernel.
     */
    static ZL_Report launch(
            const BatchChoices& choices,
            poly::span<const std::byte> descriptors_h,
            void* scratch_d,
            size_t scratchBytes,
            FailureOutputs failure,
            void* native)
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        if (descriptors_h.empty()) {
            return ZL_returnSuccess();
        }
        ZL_ERR_IF_NE(
                descriptors_h.size() % sizeof(DeviceCheck),
                0,
                logicError,
                "checksum: descriptors are not whole checks");
        const auto stream        = static_cast<cudaStream_t>(native);
        const uint64_t numChecks = descriptors_h.size() / sizeof(DeviceCheck);
        const uint64_t numLarge  = choices.values[0];
        const uint64_t numRows   = choices.values[1];
        const uint64_t numTiles  = choices.values[2];
        ZL_ERR_IF_LT(
                numChecks,
                numLarge,
                logicError,
                "checksum: more large checks than descriptors");
        const size_t checksBytes = descriptors_h.size();
        const size_t largeOffset = extraScratchOffset(choices, checksBytes);
        size_t largeBytes        = 0;
        size_t extraBytes        = 0;
        size_t needed            = checksBytes;
        if (numLarge != 0) {
            ZL_ERR_IF(
                    largeOffset < checksBytes
                            || largeBytesOf(numLarge, largeBytes)
                            || extraScratchBytesOf(
                                    numLarge, numRows, extraBytes)
                            || ZL_overflowAddST(
                                    largeOffset, extraBytes, &needed),
                    logicError,
                    "checksum: scratch size overflows size_t");
        }
        ZL_ERR_IF(
                scratch_d == nullptr || scratchBytes < needed
                        || reinterpret_cast<uintptr_t>(scratch_d) % 16 != 0,
                logicError,
                "checksum: the scratch is short or misaligned");
        std::vector<LargeCheck> large_h;
        if (numLarge != 0) {
            const auto* const checks_h =
                    reinterpret_cast<const DeviceCheck*>(descriptors_h.data());
            try {
                large_h.reserve(numLarge + 1);
                uint64_t rows  = 0;
                uint64_t tiles = 0;
                for (uint64_t c = 0; c < numChecks; ++c) {
                    if (!isLarge(checks_h[c].size)) {
                        continue;
                    }
                    const uint64_t numItems = itemsOf(checks_h[c].size);
                    large_h.push_back(
                            { .check     = c,
                              .firstTile = tiles,
                              .firstRow  = rows,
                              .tilesDone = 0 });
                    rows += numItems;
                    tiles += tilesOf(numItems);
                }
                large_h.push_back(
                        { .check     = numChecks,
                          .firstTile = tiles,
                          .firstRow  = rows,
                          .tilesDone = 0 });
                ZL_ERR_IF(
                        large_h.size() != numLarge + 1 || rows != numRows
                                || tiles != numTiles,
                        logicError,
                        "checksum: the large checks differ from their "
                        "measures");
            } catch (const std::bad_alloc&) {
                ZL_ERR(allocation,
                       "checksum: failed to allocate large-check table");
            }
        }
        auto* const base = static_cast<std::byte*>(scratch_d);
        // CUDA copies pageable host memory before this call returns.
        ZL_ERR_IF_ERR(reportOf(cudaMemcpyAsync(
                base,
                descriptors_h.data(),
                checksBytes,
                cudaMemcpyHostToDevice,
                stream)));
        LargeCheck* large_d = nullptr;
        uint64_t* sums_d    = nullptr;
        if (numLarge != 0) {
            large_d = reinterpret_cast<LargeCheck*>(base + largeOffset);
            sums_d  = reinterpret_cast<uint64_t*>(
                    base + largeOffset + largeBytes);
            ZL_ERR_IF_ERR(reportOf(cudaMemcpyAsync(
                    large_d,
                    large_h.data(),
                    large_h.size() * sizeof(LargeCheck),
                    cudaMemcpyHostToDevice,
                    stream)));
        }
        const uint64_t directBlocks = std::min<uint64_t>(
                (numChecks - numLarge + kWarpsPerBlock - 1) / kWarpsPerBlock,
                kMaxDirectBlocks);
        return reportOf(launchKernel(
                checksumKernel,
                static_cast<unsigned>(numTiles + directBlocks),
                kBlockThreads,
                0,
                stream,
                reinterpret_cast<const DeviceCheck*>(base),
                numChecks,
                large_d,
                static_cast<uint32_t>(numLarge),
                numTiles,
                sums_d,
                failure));
    }

    static constexpr DecodeKernel kKernel = {
        .name     = kCode == ZL_ErrorCode_compressedChecksumWrong
                    ? "checksum.compressed.cuda"
                    : "checksum.content.cuda",
        .accepts  = accepts,
        .measure  = measure,
        .choose   = choose,
        .describe = describe,
        .launch   = launch,
    };
};

} // namespace

const DecodeKernel& cudaChecksumKernel(ZL_ErrorCode code)
{
    ZL_ASSERT(
            code == ZL_ErrorCode_compressedChecksumWrong
                    || code == ZL_ErrorCode_contentChecksumWrong,
            "checksum: no kernel reports code %d",
            static_cast<int>(code));
    return code == ZL_ErrorCode_contentChecksumWrong
            ? ChecksumEngineKernel<ZL_ErrorCode_contentChecksumWrong>::kKernel
            : ChecksumEngineKernel<
                      ZL_ErrorCode_compressedChecksumWrong>::kKernel;
}

} // namespace openzl::gpu
