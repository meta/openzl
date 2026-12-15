// Copyright (c) Meta Platforms, Inc. and affiliates.

// note : relative-path include (same directory by default)
#include "decode_delta_kernel.h"

#include <assert.h>
#include <stdint.h> // uint32_t

#include "openzl/shared/mem.h"
#include "openzl/shared/portability.h"

// note : some template capability would be welcomed here

/* Vectorized helpers are optional accelerators for ZS_deltaDecodeXX().
 * They expect dst[0] to be already written, decode as many whole vectors as
 * possible starting from element 1, and return the index of the first element
 * not yet decoded. The scalar loop in ZS_deltaDecodeXX() finishes the job, so
 * removing a helper changes speed, not results. */

#if ZL_HAS_SSSE3

#    include <tmmintrin.h>

/* Each iteration computes the prefix sums of one vector of deltas, then adds
 * them to `prev`, the last value decoded so far. `prev` is updated from the
 * local prefix sums rather than from the stored result, so that only one add
 * sits on the dependency chain between iterations, not the shuffle. */

static size_t
ZS_deltaDecode8_ssse3(uint8_t* dst, uint8_t const* deltas, size_t nbElts)
{
    assert(nbElts > 0);
    size_t const kEltsPerIter = sizeof(__m128i) / sizeof(*deltas);
    __m128i prev              = _mm_set1_epi8((char)dst[0]);
    size_t n                  = 1;
    for (; n + kEltsPerIter <= nbElts; n += kEltsPerIter) {
        __m128i values = _mm_loadu_si128((__m128i_u const*)&deltas[n - 1]);
        values         = _mm_add_epi8(values, _mm_slli_si128(values, 8));
        values         = _mm_add_epi8(values, _mm_slli_si128(values, 4));
        values         = _mm_add_epi8(values, _mm_slli_si128(values, 2));
        values         = _mm_add_epi8(values, _mm_slli_si128(values, 1));
        _mm_storeu_si128((__m128i_u*)&dst[n], _mm_add_epi8(values, prev));
        prev = _mm_add_epi8(
                prev, _mm_shuffle_epi8(values, _mm_set1_epi8(0x0f)));
    }
    return n;
}

static size_t
ZS_deltaDecode16_ssse3(uint16_t* dst, uint16_t const* deltas, size_t nbElts)
{
    assert(nbElts > 0);
    size_t const kEltsPerIter = sizeof(__m128i) / sizeof(*deltas);
    __m128i prev              = _mm_set1_epi16((int16_t)dst[0]);
    size_t n                  = 1;
    for (; n + kEltsPerIter <= nbElts; n += kEltsPerIter) {
        __m128i values = _mm_loadu_si128((__m128i_u const*)&deltas[n - 1]);
        values         = _mm_add_epi16(values, _mm_slli_si128(values, 8));
        values         = _mm_add_epi16(values, _mm_slli_si128(values, 4));
        values         = _mm_add_epi16(values, _mm_slli_si128(values, 2));
        _mm_storeu_si128((__m128i_u*)&dst[n], _mm_add_epi16(values, prev));
        prev = _mm_add_epi16(
                prev, _mm_shuffle_epi8(values, _mm_set1_epi16(0x0f0e)));
    }
    return n;
}

static size_t
ZS_deltaDecode32_ssse3(uint32_t* dst, uint32_t const* deltas, size_t nbElts)
{
    // TODO: Consider aligning either the source or the destination buffer,
    // or both. I've measured that this loop is 10% slower when working on
    // unaligned output buffers. Interestingly, the other vectorized delta
    // decoders aren't affected by the alignment.
    // We could either align here by decoding a few scalar elements first.
    // Or ask zstrong to give us aligned buffers when it doesn't need an
    // extra memcpy to do so.
    assert(nbElts > 0);
    size_t const kEltsPerIter = sizeof(__m128i) / sizeof(*deltas);
    __m128i prev              = _mm_set1_epi32((int32_t)dst[0]);
    size_t n                  = 1;
    for (; n + kEltsPerIter <= nbElts; n += kEltsPerIter) {
        __m128i values = _mm_loadu_si128((__m128i_u const*)&deltas[n - 1]);
        values         = _mm_add_epi32(values, _mm_slli_si128(values, 8));
        values         = _mm_add_epi32(values, _mm_slli_si128(values, 4));
        _mm_storeu_si128((__m128i_u*)&dst[n], _mm_add_epi32(values, prev));
        prev = _mm_add_epi32(prev, _mm_shuffle_epi32(values, 0xff));
    }
    return n;
}

#endif // ZL_HAS_SSSE3

#if ZL_HAS_NEON

#    include <arm_neon.h>

/*
 * Prevent compiler optimizations that introduce additional dependencies
 * in the delta decoding kernels.
 */
#    if defined(__GNUC__) || defined(__clang__)
#        define ZL_COMPILER_GUARD_NEON_1(v) __asm__("" : "+w"(v))
#        define ZL_COMPILER_GUARD_4(a, b, c, d) \
            __asm__("" : "+r"(a), "+r"(b), "+r"(c), "+r"(d))
#    else
#        define ZL_COMPILER_GUARD_NEON_1(v)
#        define ZL_COMPILER_GUARD_4(a, b, c, d)
#    endif
#    if defined(__clang__)
#        define ZL_COMPILER_GUARD_CLANG_3(a, b, c) \
            __asm__("" : "+r"(a), "+r"(b), "+r"(c))
#    else
#        define ZL_COMPILER_GUARD_CLANG_3(a, b, c)
#    endif

static size_t
ZS_deltaDecode8_neon(uint8_t* dst, uint8_t const* deltas, size_t nbElts)
{
    uint8x16_t const zero = vdupq_n_u8(0);
    uint8x16_t prev       = vdupq_n_u8(dst[0]);
    size_t n              = 1;
    for (; n + 64 <= nbElts; n += 64) {
        uint8x16_t v0 = vld1q_u8(deltas + n - 1);
        uint8x16_t v1 = vld1q_u8(deltas + n + 15);
        uint8x16_t v2 = vld1q_u8(deltas + n + 31);
        uint8x16_t v3 = vld1q_u8(deltas + n + 47);

        v0 = vaddq_u8(v0, vextq_u8(zero, v0, 8));
        v1 = vaddq_u8(v1, vextq_u8(zero, v1, 8));
        v2 = vaddq_u8(v2, vextq_u8(zero, v2, 8));
        v3 = vaddq_u8(v3, vextq_u8(zero, v3, 8));
        v0 = vaddq_u8(v0, vextq_u8(zero, v0, 12));
        v1 = vaddq_u8(v1, vextq_u8(zero, v1, 12));
        v2 = vaddq_u8(v2, vextq_u8(zero, v2, 12));
        v3 = vaddq_u8(v3, vextq_u8(zero, v3, 12));
        v0 = vaddq_u8(v0, vextq_u8(zero, v0, 14));
        v1 = vaddq_u8(v1, vextq_u8(zero, v1, 14));
        v2 = vaddq_u8(v2, vextq_u8(zero, v2, 14));
        v3 = vaddq_u8(v3, vextq_u8(zero, v3, 14));
        v0 = vaddq_u8(v0, vextq_u8(zero, v0, 15));
        v1 = vaddq_u8(v1, vextq_u8(zero, v1, 15));
        v2 = vaddq_u8(v2, vextq_u8(zero, v2, 15));
        v3 = vaddq_u8(v3, vextq_u8(zero, v3, 15));

        v1 = vaddq_u8(v1, vdupq_laneq_u8(v0, 15));
        v2 = vaddq_u8(v2, vdupq_laneq_u8(v1, 15));
        v3 = vaddq_u8(v3, vdupq_laneq_u8(v2, 15));
        vst1q_u8(dst + n + 0, vaddq_u8(prev, v0));
        vst1q_u8(dst + n + 16, vaddq_u8(prev, v1));
        vst1q_u8(dst + n + 32, vaddq_u8(prev, v2));
        vst1q_u8(dst + n + 48, vaddq_u8(prev, v3));
        prev = vaddq_u8(prev, vdupq_laneq_u8(v3, 15));
    }
    return n;
}

static size_t
ZS_deltaDecode16_neon(uint16_t* dst, uint16_t const* deltas, size_t nbElts)
{
    uint16x8_t const zero = vdupq_n_u16(0);
    uint16x8_t one        = vdupq_n_u16(1);
    uint16x8_t prev       = vdupq_n_u16(dst[0]);
    size_t n              = 1;

    /* Keep MLA-by-one operations intact instead of rewriting them as DUP+ADD
     * pairs. The compiler guard requires `one` to be non-const. */
    ZL_COMPILER_GUARD_NEON_1(one);
    for (; n + 32 <= nbElts; n += 32) {
        uint16x8_t v0 = vld1q_u16(deltas + n - 1);
        uint16x8_t v1 = vld1q_u16(deltas + n + 7);
        uint16x8_t v2 = vld1q_u16(deltas + n + 15);
        uint16x8_t v3 = vld1q_u16(deltas + n + 23);

        v0 = vaddq_u16(v0, vextq_u16(zero, v0, 4));
        v1 = vaddq_u16(v1, vextq_u16(zero, v1, 4));
        v2 = vaddq_u16(v2, vextq_u16(zero, v2, 4));
        v3 = vaddq_u16(v3, vextq_u16(zero, v3, 4));
        v0 = vaddq_u16(v0, vextq_u16(zero, v0, 6));
        v1 = vaddq_u16(v1, vextq_u16(zero, v1, 6));
        v2 = vaddq_u16(v2, vextq_u16(zero, v2, 6));
        v3 = vaddq_u16(v3, vextq_u16(zero, v3, 6));
        v0 = vaddq_u16(v0, vextq_u16(zero, v0, 7));
        v1 = vaddq_u16(v1, vextq_u16(zero, v1, 7));
        v2 = vaddq_u16(v2, vextq_u16(zero, v2, 7));
        v3 = vaddq_u16(v3, vextq_u16(zero, v3, 7));

        v1 = vmlaq_laneq_u16(v1, one, v0, 7);
        v2 = vmlaq_laneq_u16(v2, one, v1, 7);
        v3 = vmlaq_laneq_u16(v3, one, v2, 7);
        vst1q_u16(dst + n + 0, vaddq_u16(prev, v0));
        vst1q_u16(dst + n + 8, vaddq_u16(prev, v1));
        vst1q_u16(dst + n + 16, vaddq_u16(prev, v2));
        vst1q_u16(dst + n + 24, vaddq_u16(prev, v3));
        prev = vmlaq_laneq_u16(prev, one, v3, 7);
    }
    return n;
}

static size_t
ZS_deltaDecode32_neon(uint32_t* dst, uint32_t const* deltas, size_t nbElts)
{
    uint32x4_t const zero = vdupq_n_u32(0);
    uint32x4_t one        = vdupq_n_u32(1);
    uint32x4_t prev       = vdupq_n_u32(dst[0]);
    size_t n              = 1;

    /* Keep MLA-by-one operations intact instead of rewriting them as DUP+ADD
     * pairs. The compiler guard requires `one` to be non-const. */
    ZL_COMPILER_GUARD_NEON_1(one);
    for (; n + 16 <= nbElts; n += 16) {
        uint32x4_t v0 = vld1q_u32(deltas + n - 1);
        uint32x4_t v1 = vld1q_u32(deltas + n + 3);
        uint32x4_t v2 = vld1q_u32(deltas + n + 7);
        uint32x4_t v3 = vld1q_u32(deltas + n + 11);

        v0 = vaddq_u32(v0, vextq_u32(zero, v0, 2));
        v1 = vaddq_u32(v1, vextq_u32(zero, v1, 2));
        v2 = vaddq_u32(v2, vextq_u32(zero, v2, 2));
        v3 = vaddq_u32(v3, vextq_u32(zero, v3, 2));
        v0 = vaddq_u32(v0, vextq_u32(zero, v0, 3));
        v1 = vaddq_u32(v1, vextq_u32(zero, v1, 3));
        v2 = vaddq_u32(v2, vextq_u32(zero, v2, 3));
        v3 = vaddq_u32(v3, vextq_u32(zero, v3, 3));

        v1 = vmlaq_laneq_u32(v1, one, v0, 3);
        v2 = vmlaq_laneq_u32(v2, one, v1, 3);
        v3 = vmlaq_laneq_u32(v3, one, v2, 3);
        vst1q_u32(dst + n + 0, vaddq_u32(prev, v0));
        vst1q_u32(dst + n + 4, vaddq_u32(prev, v1));
        vst1q_u32(dst + n + 8, vaddq_u32(prev, v2));
        vst1q_u32(dst + n + 12, vaddq_u32(prev, v3));
        prev = vmlaq_laneq_u32(prev, one, v3, 3);
    }
    return n;
}

static size_t
ZS_deltaDecode64_neon(uint64_t* dst, uint64_t const* deltas, size_t nbElts)
{
    uint64_t first = dst[0];

    size_t n = 1;
    for (; n + 8 <= nbElts; n += 8) {
        uint64_t v0 = deltas[n - 1];
        uint64_t v1 = deltas[n + 0];
        uint64_t v2 = deltas[n + 1];
        uint64_t v3 = deltas[n + 2];
        uint64_t v4 = deltas[n + 3];
        uint64_t v5 = deltas[n + 4];
        uint64_t v6 = deltas[n + 5];
        uint64_t v7 = deltas[n + 6];

        v1 += v0;
        v0 += first;
        v3 += v2;
        v1 += first;
        v5 += v4;
        v7 += v6;

        /*
         * Preserve the parallel prefix-sum dependency tree. Without these
         * guards, compilers may favor fewer instructions by collapsing it
         * into a mostly serial dependency chain. Despite the smaller code,
         * the resulting loss of instruction-level parallelism is considerably
         * slower on out-of-order CPUs. The first guard also improves GCC code
         * generation on some CPUs, while Clang requires the additional guard
         * below to preserve the intended dependency structure.
         */
        ZL_COMPILER_GUARD_4(v1, v3, v5, v7);
        v2 += v1;
        v3 += v1;
        v6 += v5;
        v7 += v5;
        ZL_COMPILER_GUARD_CLANG_3(v3, v6, v7);

        v4 += v3;
        v5 += v3;
        v6 += v3;
        first = v7 + v3;

        dst[n + 0] = v0;
        dst[n + 1] = v1;
        dst[n + 2] = v2;
        dst[n + 3] = v3;
        dst[n + 4] = v4;
        dst[n + 5] = v5;
        dst[n + 6] = v6;
        dst[n + 7] = first;
    }
    return n;
}

#endif // ZL_HAS_NEON

void ZS_deltaDecode8(
        uint8_t* dst,
        uint8_t first,
        uint8_t const* deltas,
        size_t nbElts)
{
    if (nbElts == 0) {
        return;
    }
    dst[0]   = first;
    size_t n = 1;
#if ZL_HAS_SSSE3
    n = ZS_deltaDecode8_ssse3(dst, deltas, nbElts);
#elif ZL_HAS_NEON
    n = ZS_deltaDecode8_neon(dst, deltas, nbElts);
#endif
    for (; n < nbElts; ++n) {
        dst[n] = (uint8_t)(dst[n - 1] + deltas[n - 1]);
    }
}

void ZS_deltaDecode16(
        uint16_t* dst,
        uint16_t first,
        uint16_t const* deltas,
        size_t nbElts)
{
    if (nbElts == 0) {
        return;
    }
    dst[0]   = first;
    size_t n = 1;
#if ZL_HAS_SSSE3
    n = ZS_deltaDecode16_ssse3(dst, deltas, nbElts);
#elif ZL_HAS_NEON
    n = ZS_deltaDecode16_neon(dst, deltas, nbElts);
#endif
    for (; n < nbElts; ++n) {
        dst[n] = (uint16_t)(dst[n - 1] + deltas[n - 1]);
    }
}

void ZS_deltaDecode32(
        uint32_t* dst,
        uint32_t first,
        uint32_t const* deltas,
        size_t nbElts)
{
    if (nbElts == 0) {
        return;
    }
    dst[0]   = first;
    size_t n = 1;
#if ZL_HAS_SSSE3
    n = ZS_deltaDecode32_ssse3(dst, deltas, nbElts);
#elif ZL_HAS_NEON
    n = ZS_deltaDecode32_neon(dst, deltas, nbElts);
#endif
    for (; n < nbElts; ++n) {
        dst[n] = dst[n - 1] + deltas[n - 1];
    }
}

void ZS_deltaDecode64(
        uint64_t* dst,
        uint64_t first,
        uint64_t const* deltas,
        size_t nbElts)
{
    if (nbElts == 0) {
        return;
    }
    dst[0]   = first;
    size_t n = 1;
#if ZL_HAS_NEON
    n = ZS_deltaDecode64_neon(dst, deltas, nbElts);
#endif
    for (; n < nbElts; ++n) {
        dst[n] = dst[n - 1] + deltas[n - 1];
    }
}

void ZS_deltaDecode(
        void* dst,
        void const* first,
        void const* deltas,
        size_t nbElts,
        size_t eltWidth)
{
    if (nbElts == 0) {
        return;
    }
    switch (eltWidth) {
        case 1:
            ZS_deltaDecode8(
                    (uint8_t*)dst,
                    ZL_read8(first),
                    (uint8_t const*)deltas,
                    nbElts);
            break;
        case 2:
            ZS_deltaDecode16(
                    (uint16_t*)dst,
                    ZL_readLE16(first),
                    (uint16_t const*)deltas,
                    nbElts);
            break;
        case 4:
            ZS_deltaDecode32(
                    (uint32_t*)dst,
                    ZL_readLE32(first),
                    (uint32_t const*)deltas,
                    nbElts);
            break;
        case 8:
            ZS_deltaDecode64(
                    (uint64_t*)dst,
                    ZL_readLE64(first),
                    (uint64_t const*)deltas,
                    nbElts);
            break;
        default:
            assert(false);
            break;
    }
}
