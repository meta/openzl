// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/zstd/tests/zstd_corpus.h"

#ifndef ZSTD_STATIC_LINKING_ONLY
#    define ZSTD_STATIC_LINKING_ONLY // ZSTD_c_format, ZSTD_d_format
#endif
#include <zstd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>

#include "contrib/gpu/testkit/frame_factory.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/codecs/FloatDeconstruct.hpp"
#include "openzl/openzl.hpp"
#include "openzl/zl_reflection.h"

namespace openzl::gpu::test {
namespace {

void appendLE32(std::vector<uint8_t>& out, uint32_t v)
{
    for (int i = 0; i < 4; ++i) {
        out.push_back((uint8_t)(v >> (8 * i)));
    }
}

std::vector<uint8_t> makeLowEntropyInts(size_t size, std::mt19937_64& rng)
{
    std::vector<uint8_t> out;
    out.reserve(size + 4);
    std::discrete_distribution<int> step({ 1, 4, 10, 4, 1 });
    std::uniform_int_distribution<int> reset(0, 999);
    int32_t value = 1000;
    while (out.size() < size) {
        value += step(rng) - 2;
        if (reset(rng) == 0) {
            value = (int32_t)(rng() % 100000);
        }
        appendLE32(out, (uint32_t)value);
    }
    out.resize(size);
    return out;
}

std::vector<uint8_t> makeText(size_t size, std::mt19937_64& rng)
{
    static const char* const kSyllables[] = {
        "ka", "lo", "mi", "ne", "ru", "sa", "ti", "vo", "ze", "pa", "qu", "in",
        "or", "el", "an", "th", "st", "er", "on", "re", "de", "co", "ma", "li"
    };
    constexpr size_t kNumSyllables = sizeof(kSyllables) / sizeof(kSyllables[0]);
    constexpr size_t kVocabulary   = 4000;
    std::vector<std::string> words(kVocabulary);
    std::uniform_int_distribution<size_t> syllable(0, kNumSyllables - 1);
    std::uniform_int_distribution<int> numSyllables(1, 4);
    for (std::string& w : words) {
        const int n = numSyllables(rng);
        for (int i = 0; i < n; ++i) {
            w += kSyllables[syllable(rng)];
        }
    }
    std::vector<double> weights(kVocabulary);
    for (size_t i = 0; i < kVocabulary; ++i) {
        weights[i] = 1.0 / std::pow((double)(i + 1), 1.1);
    }
    std::discrete_distribution<size_t> zipf(weights.begin(), weights.end());
    std::uniform_int_distribution<int> punct(0, 19);
    std::vector<uint8_t> out;
    out.reserve(size + 64);
    while (out.size() < size) {
        const std::string& w = words[zipf(rng)];
        out.insert(out.end(), w.begin(), w.end());
        const int p = punct(rng);
        out.push_back(p == 0 ? '.' : (p == 1 ? ',' : (p == 2 ? '\n' : ' ')));
    }
    out.resize(size);
    return out;
}

uint16_t floatToBf16(float f)
{
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t rounding = 0x7FFF + ((bits >> 16) & 1);
    return (uint16_t)((bits + rounding) >> 16);
}

std::vector<uint8_t> makeBf16(size_t size, std::mt19937_64& rng)
{
    std::normal_distribution<float> dist(0.0f, 0.02f);
    std::vector<uint8_t> out(size);
    for (size_t i = 0; i + 1 < size; i += 2) {
        const uint16_t v = floatToBf16(dist(rng));
        out[i]           = (uint8_t)v;
        out[i + 1]       = (uint8_t)(v >> 8);
    }
    return out;
}

std::vector<uint8_t> makeHighlyCompressible(size_t size, std::mt19937_64& rng)
{
    std::vector<uint8_t> dict(4096);
    for (uint8_t& b : dict) {
        b = (uint8_t)rng();
    }
    std::vector<uint8_t> out;
    out.reserve(size + 8192);
    std::uniform_int_distribution<int> choice(0, 9);
    std::uniform_int_distribution<size_t> pos(0, dict.size() - 1);
    std::uniform_int_distribution<size_t> len(64, 2048);
    while (out.size() < size) {
        const int c = choice(rng);
        if (c < 2) {
            out.insert(out.end(), len(rng) * 2, (uint8_t)0);
        } else {
            const size_t p = pos(rng);
            const size_t n = std::min(len(rng), dict.size() - p);
            out.insert(out.end(), dict.begin() + p, dict.begin() + p + n);
            if (c == 9) {
                out.back() ^= (uint8_t)rng();
            }
        }
    }
    out.resize(size);
    return out;
}

std::vector<uint8_t> makeNearIncompressible(size_t size, std::mt19937_64& rng)
{
    std::vector<uint8_t> out(size);
    std::uniform_int_distribution<int> coin(0, 9);
    std::uniform_int_distribution<int> hot(0, 15);
    for (uint8_t& b : out) {
        b = coin(rng) == 0 ? (uint8_t)hot(rng) : (uint8_t)rng();
    }
    return out;
}

std::vector<uint8_t> makeRandom(size_t size, std::mt19937_64& rng)
{
    std::vector<uint8_t> out(size);
    for (uint8_t& b : out) {
        b = (uint8_t)rng();
    }
    return out;
}

void checkZstd(size_t ret, const char* what)
{
    if (ZSTD_isError(ret)) {
        throw std::runtime_error(
                std::string(what) + ": " + ZSTD_getErrorName(ret));
    }
}

/// @returns the size of the LEB128 varint at the start of @p data.
size_t varintSize(const uint8_t* data, size_t size)
{
    for (size_t i = 0; i < size && i < 10; ++i) {
        if ((data[i] & 0x80) == 0) {
            return i + 1;
        }
    }
    throw std::runtime_error("bad varint in an OpenZL zstd stream");
}

struct ReflectionDeleter {
    void operator()(ZL_ReflectionCtx* rctx) const noexcept
    {
        ZL_ReflectionCtx_free(rctx);
    }
};

/// Reads every zstd codec's streams in the last chunk of @p frame.
std::vector<HostFrame> zstdStreamsOf(const std::string& frame)
{
    std::unique_ptr<ZL_ReflectionCtx, ReflectionDeleter> rctx{
        ZL_ReflectionCtx_create()
    };
    if (!rctx
        || ZL_isError(ZL_ReflectionCtx_setCompressedFrame(
                rctx.get(), frame.data(), frame.size()))) {
        throw std::runtime_error("cannot reflect an OpenZL frame");
    }
    std::vector<HostFrame> out;
    const size_t numCodecs =
            ZL_ReflectionCtx_getNumCodecs_lastChunk(rctx.get());
    for (size_t i = 0; i < numCodecs; ++i) {
        const ZL_CodecInfo* const codec =
                ZL_ReflectionCtx_getCodec_lastChunk(rctx.get(), i);
        if (!ZL_CodecInfo_isStandardCodec(codec)
            || ZL_CodecInfo_getCodecID(codec) != ZL_StandardTransformID_zstd) {
            continue;
        }
        // Reflection is encoder-oriented: the codec output is the encoded
        // stream, and its input is the decoded content.
        const ZL_DataInfo* const enc = ZL_CodecInfo_getOutput(codec, 0);
        const ZL_DataInfo* const dec = ZL_CodecInfo_getInput(codec, 0);
        const auto* const encPtr =
                static_cast<const uint8_t*>(ZL_DataInfo_getDataPtr(enc));
        const size_t encSize = ZL_DataInfo_getContentSize(enc);
        const auto* const decPtr =
                static_cast<const uint8_t*>(ZL_DataInfo_getDataPtr(dec));
        const size_t decSize = ZL_DataInfo_getContentSize(dec);
        const size_t skip    = varintSize(encPtr, encSize);
        HostFrame f;
        f.frame.assign(encPtr + skip, encPtr + encSize);
        f.content.assign(decPtr, decPtr + decSize);
        f.magicless = true;
        out.push_back(std::move(f));
    }
    return out;
}

} // namespace

const char* dataKindName(DataKind kind)
{
    switch (kind) {
        case DataKind::lowEntropyInts:
            return "lowEntropyInts";
        case DataKind::text:
            return "text";
        case DataKind::bf16:
            return "bf16";
        case DataKind::highlyCompressible:
            return "highlyCompressible";
        case DataKind::nearIncompressible:
            return "nearIncompressible";
        case DataKind::random:
            return "random";
    }
    return "unknown";
}

std::vector<uint8_t> makeData(DataKind kind, size_t size, uint64_t seed)
{
    std::mt19937_64 rng(seed * 0x9E3779B97F4A7C15ull + (uint64_t)kind);
    switch (kind) {
        case DataKind::lowEntropyInts:
            return makeLowEntropyInts(size, rng);
        case DataKind::text:
            return makeText(size, rng);
        case DataKind::bf16:
            return makeBf16(size, rng);
        case DataKind::highlyCompressible:
            return makeHighlyCompressible(size, rng);
        case DataKind::nearIncompressible:
            return makeNearIncompressible(size, rng);
        case DataKind::random:
            return makeRandom(size, rng);
    }
    return {};
}

std::vector<uint8_t>
compressLibzstd(const uint8_t* data, size_t size, const LibzstdParams& params)
{
    std::unique_ptr<ZSTD_CCtx, size_t (*)(ZSTD_CCtx*)> cctx{ ZSTD_createCCtx(),
                                                             ZSTD_freeCCtx };
    checkZstd(
            ZSTD_CCtx_setParameter(
                    cctx.get(), ZSTD_c_compressionLevel, params.level),
            "level");
    checkZstd(
            ZSTD_CCtx_setParameter(
                    cctx.get(),
                    ZSTD_c_format,
                    params.magicless ? ZSTD_f_zstd1_magicless : ZSTD_f_zstd1),
            "format");
    checkZstd(
            ZSTD_CCtx_setParameter(
                    cctx.get(), ZSTD_c_checksumFlag, params.checksum ? 1 : 0),
            "checksum");
    checkZstd(
            ZSTD_CCtx_setParameter(
                    cctx.get(),
                    ZSTD_c_contentSizeFlag,
                    params.contentSize ? 1 : 0),
            "contentSize");
    if (params.windowLog != 0) {
        checkZstd(
                ZSTD_CCtx_setParameter(
                        cctx.get(), ZSTD_c_windowLog, params.windowLog),
                "windowLog");
    }
    if (params.rawLiterals) {
        checkZstd(
                ZSTD_CCtx_setParameter(
                        cctx.get(),
                        ZSTD_c_literalCompressionMode,
                        ZSTD_ps_disable),
                "literalCompressionMode");
    }
    std::vector<uint8_t> out(ZSTD_compressBound(size) + 1024 + size / 64);
    if (params.flushEvery == 0) {
        const size_t n =
                ZSTD_compress2(cctx.get(), out.data(), out.size(), data, size);
        checkZstd(n, "compress2");
        out.resize(n);
        return out;
    }
    if (params.contentSize) {
        checkZstd(ZSTD_CCtx_setPledgedSrcSize(cctx.get(), size), "pledge");
    }
    ZSTD_outBuffer ob{ out.data(), out.size(), 0 };
    size_t pos = 0;
    for (;;) {
        const size_t end = std::min(size, pos + params.flushEvery);
        ZSTD_inBuffer ib{ data, end, pos };
        const ZSTD_EndDirective dir = end == size ? ZSTD_e_end : ZSTD_e_flush;
        size_t remaining;
        do {
            if (ob.pos == ob.size) {
                out.resize(out.size() * 2);
                ob.dst  = out.data();
                ob.size = out.size();
            }
            remaining = ZSTD_compressStream2(cctx.get(), &ob, &ib, dir);
            checkZstd(remaining, "compressStream2");
        } while (remaining != 0 || ib.pos < ib.size);
        pos = end;
        if (dir == ZSTD_e_end) {
            break;
        }
    }
    out.resize(ob.pos);
    return out;
}

namespace {

bool decompressWithLibzstd(
        const uint8_t* src,
        size_t srcSize,
        bool magicless,
        bool checksums,
        size_t contentSize,
        std::vector<uint8_t>& out)
{
    std::unique_ptr<ZSTD_DCtx, size_t (*)(ZSTD_DCtx*)> dctx{ ZSTD_createDCtx(),
                                                             ZSTD_freeDCtx };
    ZSTD_DCtx_setParameter(
            dctx.get(),
            ZSTD_d_format,
            magicless ? ZSTD_f_zstd1_magicless : ZSTD_f_zstd1);
    if (!checksums) {
        ZSTD_DCtx_setParameter(
                dctx.get(), ZSTD_d_forceIgnoreChecksum, ZSTD_d_ignoreChecksum);
    }
    out.assign(contentSize, 0);
    const size_t n = ZSTD_decompressDCtx(
            dctx.get(), out.data(), out.size(), src, srcSize);
    return !ZSTD_isError(n) && n == contentSize;
}

} // namespace

bool decompressLibzstd(
        const uint8_t* src,
        size_t srcSize,
        bool magicless,
        size_t contentSize,
        std::vector<uint8_t>& out)
{
    return decompressWithLibzstd(
            src, srcSize, magicless, false, contentSize, out);
}

bool decompressLibzstdWithChecksums(
        const uint8_t* src,
        size_t srcSize,
        bool magicless,
        size_t contentSize,
        std::vector<uint8_t>& out)
{
    return decompressWithLibzstd(
            src, srcSize, magicless, true, contentSize, out);
}

std::vector<uint8_t> withMagic(const std::vector<uint8_t>& magiclessFrame)
{
    std::vector<uint8_t> out;
    out.reserve(magiclessFrame.size() + 4);
    appendLE32(out, ZSTD_MAGICNUMBER);
    out.insert(out.end(), magiclessFrame.begin(), magiclessFrame.end());
    return out;
}

std::vector<HostFrame>
openzlZstdFrames(const std::vector<uint8_t>& data, size_t eltWidth, int level)
{
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    compressor.setParameter(CParam::CompressionLevel, level);
    const Input input = eltWidth == 1
            ? Input::refSerial(data.data(), data.size())
            : Input::refNumeric(data.data(), eltWidth, data.size() / eltWidth);
    const std::string frame =
            testkit::makeFrameWithGraph(compressor, ZL_GRAPH_ZSTD, input);
    return zstdStreamsOf(frame);
}

std::vector<HostFrame> openzlBf16DeconstructZstdFrames(
        const std::vector<uint8_t>& bf16,
        int level)
{
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    compressor.setParameter(CParam::CompressionLevel, level);
    const Input input = Input::refNumeric(bf16.data(), 2, bf16.size() / 2);
    const std::string frame = testkit::makeFrameNodeWithSuccessors(
            compressor,
            nodes::BFloat16Deconstruct::node,
            { ZL_GRAPH_ZSTD, ZL_GRAPH_ZSTD },
            input);
    return zstdStreamsOf(frame);
}

void FrameFeatures::add(const FrameFeatures& o)
{
    frames += o.frames;
    rawBlocks += o.rawBlocks;
    rleBlocks += o.rleBlocks;
    compressedBlocks += o.compressedBlocks;
    rawLiterals += o.rawLiterals;
    rleLiterals += o.rleLiterals;
    huf1Stream += o.huf1Stream;
    huf4Streams += o.huf4Streams;
    treeless += o.treeless;
    zeroSeqBlocks += o.zeroSeqBlocks;
    for (int i = 0; i < 4; ++i) {
        seqMode[i] += o.seqMode[i];
    }
    singleSegment += o.singleSegment;
    windowDescriptor += o.windowDescriptor;
    checksum += o.checksum;
    multiBlockFrames += o.multiBlockFrames;
    sequences += o.sequences;
    literalHeavyBlocks += o.literalHeavyBlocks;
    maxBlocksInFrame = maxBlocksInFrame > o.maxBlocksInFrame
            ? maxBlocksInFrame
            : o.maxBlocksInFrame;
}

bool inspectFrame(
        const uint8_t* src,
        size_t size,
        bool magicless,
        FrameFeatures& f)
{
    size_t pos = magicless ? 0 : 4;
    if (pos + 1 > size) {
        return false;
    }
    const uint8_t fhd          = src[pos];
    const bool singleSegment   = (fhd >> 5) & 1;
    const uint32_t didSizes[4] = { 0, 1, 2, 4 };
    const uint32_t fcsSizes[4] = { 0, 2, 4, 8 };
    const uint32_t fcsSize =
            (fhd >> 6) == 0 && singleSegment ? 1 : fcsSizes[fhd >> 6];
    pos += 1 + (singleSegment ? 0 : 1) + didSizes[fhd & 3] + fcsSize;
    FrameFeatures g;
    g.frames           = 1;
    g.singleSegment    = singleSegment;
    g.windowDescriptor = !singleSegment;
    g.checksum         = (fhd >> 2) & 1;
    uint64_t blocks    = 0;
    for (;;) {
        if (pos + 3 > size) {
            return false;
        }
        const uint32_t bh =
                src[pos] | (src[pos + 1] << 8) | (src[pos + 2] << 16);
        pos += 3;
        const uint32_t type  = (bh >> 1) & 3;
        const uint32_t bsize = bh >> 3;
        ++blocks;
        if (type == 0) {
            ++g.rawBlocks;
            pos += bsize;
        } else if (type == 1) {
            ++g.rleBlocks;
            pos += 1;
        } else if (type == 2) {
            ++g.compressedBlocks;
            if (pos + bsize > size || bsize < 2) {
                return false;
            }
            const uint8_t* b       = src + pos;
            const uint32_t litType = b[0] & 3;
            const uint32_t sf      = (b[0] >> 2) & 3;
            size_t litSection      = 0;
            size_t litRegen        = 0;
            if (litType <= 1) {
                const size_t lh = sf == 1 ? 2 : (sf == 3 ? 3 : 1);
                if (bsize < lh) {
                    return false;
                }
                size_t litSize = sf == 1 ? ((b[0] | (b[1] << 8)) >> 4)
                        : sf == 3 ? ((b[0] | (b[1] << 8) | (b[2] << 16)) >> 4)
                                  : (b[0] >> 3);
                litSection     = lh + (litType == 0 ? litSize : 1);
                litRegen       = litSize;
                litType == 0 ? ++g.rawLiterals : ++g.rleLiterals;
            } else {
                const size_t lh = sf == 2 ? 4 : (sf == 3 ? 5 : 3);
                if (bsize < lh) {
                    return false;
                }
                const uint32_t lhc = b[0] | (b[1] << 8) | (b[2] << 16)
                        | (lh >= 4 ? ((uint32_t)b[3] << 24) : 0u);
                size_t cs = (lhc >> 14) & 0x3FF;
                litRegen  = (lhc >> 4) & 0x3FF;
                if (sf == 2) {
                    cs       = lhc >> 18;
                    litRegen = (lhc >> 4) & 0x3FFF;
                } else if (sf == 3) {
                    cs       = (lhc >> 22) + ((size_t)b[4] << 10);
                    litRegen = (lhc >> 4) & 0x3FFFF;
                }
                litSection = lh + cs;
                sf == 0 ? ++g.huf1Stream : ++g.huf4Streams;
                if (litType == 3) {
                    ++g.treeless;
                }
            }
            if (litSection < bsize) {
                const uint8_t* s = b + litSection;
                const size_t rem = bsize - litSection;
                int nbSeq        = s[0];
                size_t hdr       = 1;
                if (nbSeq == 0xFF) {
                    if (rem < 3) {
                        return false;
                    }
                    hdr   = 3;
                    nbSeq = (s[1] | (s[2] << 8)) + 0x7F00;
                } else if (nbSeq >= 0x80) {
                    if (rem < 2) {
                        return false;
                    }
                    hdr   = 2;
                    nbSeq = ((nbSeq - 0x80) << 8) + s[1];
                }
                g.sequences += (uint64_t)nbSeq;
                if (nbSeq >= 1 && nbSeq <= 32 && litRegen >= 8192) {
                    ++g.literalHeavyBlocks;
                }
                if (nbSeq == 0) {
                    ++g.zeroSeqBlocks;
                } else if (litSection + hdr < bsize) {
                    const uint8_t modes = s[hdr];
                    ++g.seqMode[modes >> 6];
                    ++g.seqMode[(modes >> 4) & 3];
                    ++g.seqMode[(modes >> 2) & 3];
                }
            }
            pos += bsize;
        } else {
            return false;
        }
        if (bh & 1) {
            break;
        }
    }
    g.multiBlockFrames = blocks > 1;
    g.maxBlocksInFrame = blocks;
    f.add(g);
    return true;
}

} // namespace openzl::gpu::test
