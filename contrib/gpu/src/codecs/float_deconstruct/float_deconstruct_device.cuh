// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

// Pure value-level CUDA vector operations for float_deconstruct.
//
// Each helper maps register values to decoded register values with no global
// memory loads, no global memory stores, and no launch-geometry assumptions,
// so standalone and fused device kernels can call them directly.

#include <cstdint>

#include <cuda_runtime.h>

#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_bf16.hpp"
#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_f16.hpp"
#include "contrib/gpu/src/codecs/float_deconstruct/float_deconstruct_f32.hpp"

namespace openzl::gpu {

__device__ __forceinline__ ushort4
decodeBf16Vec4(uchar4 exponent, uchar4 signFrac)
{
    ushort4 out;
    out.x = decodeBf16Elt(exponent.x, signFrac.x);
    out.y = decodeBf16Elt(exponent.y, signFrac.y);
    out.z = decodeBf16Elt(exponent.z, signFrac.z);
    out.w = decodeBf16Elt(exponent.w, signFrac.w);
    return out;
}

// Decodes 4 f32 elements from 4 packed exponent bytes and 12 packed signFrac
// bytes (3 little-endian 32-bit words). Each element packs [exp, sf_b2, sf_b1,
// sf_b0] and rotates right by 1 bit so bit 0 (sign) lands in bit 31, bits
// 1..23 (fraction) land in bits 0..22, and bits 24..31 (exponent) land in bits
// 23..30.
__device__ __forceinline__ uint4
decodeF32Vec4(uint32_t exp4, uint32_t sf0, uint32_t sf1, uint32_t sf2)
{
    const uint32_t t0 = __byte_perm(sf0, exp4, 0x4210u);
    const uint32_t t1 =
            __byte_perm(__byte_perm(sf0, sf1, 0x0543u), exp4, 0x5210u);
    const uint32_t t2 =
            __byte_perm(__byte_perm(sf1, sf2, 0x0432u), exp4, 0x6210u);
    const uint32_t t3 = __byte_perm(sf2, exp4, 0x7321u);
    return make_uint4(
            __funnelshift_r(t0, t0, 1),
            __funnelshift_r(t1, t1, 1),
            __funnelshift_r(t2, t2, 1),
            __funnelshift_r(t3, t3, 1));
}

__device__ __forceinline__ uint4
decodeF32Vec4(uchar4 exponent, uint32_t sf0, uint32_t sf1, uint32_t sf2)
{
    const uint32_t exp4 = static_cast<uint32_t>(exponent.x)
            | (static_cast<uint32_t>(exponent.y) << 8)
            | (static_cast<uint32_t>(exponent.z) << 16)
            | (static_cast<uint32_t>(exponent.w) << 24);
    return decodeF32Vec4(exp4, sf0, sf1, sf2);
}

// Decodes 2 f16 elements packed in one 32-bit word. `expPair` holds the two
// exponent bytes in bits 0..15 (bits 16..31 are masked out), and `sfPair` holds
// two little-endian 16-bit signFrac words. Matches decodeF16Elt bit-for-bit on
// all 8-bit exponent and 16-bit signFrac inputs, including non-zero upper bits,
// without cross-lane spillover.
__device__ __forceinline__ uint32_t
decodeF16Pair(uint32_t expPair, uint32_t sfPair)
{
    return ((sfPair >> 1) & 0x7fff7fffu) | ((sfPair & 0x00010001u) << 15)
            | ((expPair << 10) & 0xfc00u) | ((expPair & 0xff00u) << 18);
}

__device__ __forceinline__ ushort4
decodeF16Vec4(uchar4 exponent, uint32_t sf0, uint32_t sf1)
{
    const uint32_t e01 = static_cast<uint32_t>(exponent.x)
            | (static_cast<uint32_t>(exponent.y) << 8);
    const uint32_t e23 = static_cast<uint32_t>(exponent.z)
            | (static_cast<uint32_t>(exponent.w) << 8);
    const uint32_t p0 = decodeF16Pair(e01, sf0);
    const uint32_t p1 = decodeF16Pair(e23, sf1);
    ushort4 out;
    out.x = static_cast<uint16_t>(p0 & 0xffffu);
    out.y = static_cast<uint16_t>(p0 >> 16);
    out.z = static_cast<uint16_t>(p1 & 0xffffu);
    out.w = static_cast<uint16_t>(p1 >> 16);
    return out;
}

// Decodes 8 f16 elements from 8 packed exponent bytes and 16 packed signFrac
// bytes into 4 packed 32-bit pairs (16 bytes).
__device__ __forceinline__ uint4 decodeF16Vec8(uint2 exp8, uint4 sf8)
{
    return make_uint4(
            decodeF16Pair(exp8.x & 0xffffu, sf8.x),
            decodeF16Pair(exp8.x >> 16, sf8.y),
            decodeF16Pair(exp8.y & 0xffffu, sf8.z),
            decodeF16Pair(exp8.y >> 16, sf8.w));
}

} // namespace openzl::gpu
