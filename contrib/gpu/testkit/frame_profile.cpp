// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/testkit/frame_profile.h"

#ifndef ZSTD_STATIC_LINKING_ONLY
#    define ZSTD_STATIC_LINKING_ONLY
#endif
#include <zstd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <iomanip>
#include <locale>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <unordered_set>
#include <vector>

#include "contrib/gpu/testkit/frame_verifier.h"
#include "contrib/gpu/testkit/graph_data.h"
#include "contrib/gpu/testkit/nimble_graph.h"
#include "contrib/gpu/testkit/profile_workload.h"
#include "openzl/common/wire_format.h"
#include "openzl/shared/bits.h"
#include "openzl/zl_decompress.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_reflection.h"

namespace openzl::gpu::testkit {

namespace {

// Byte totals of the codecs of one kind in a frame.
struct CodecTotals {
    uint64_t inBytes  = 0;
    uint64_t outBytes = 0;
    uint64_t elts     = 0;
    uint64_t distinct = 0;
};

// Match totals of the zstd codecs in a frame, from the stored streams
// (sequences, literal bytes) and from a re-parse (the match shape).
struct ZstdTotals {
    uint64_t sequences    = 0;
    uint64_t literals     = 0;
    uint64_t matches      = 0;
    uint64_t reps         = 0;
    uint64_t near         = 0;
    uint64_t shortMatches = 0;
    uint64_t longMatches  = 0;
    uint64_t matchBytes   = 0;
    uint64_t nearBytes    = 0;
    std::array<uint64_t, 256> literalBytes{};
};

// zstd matches from fewer than this many bytes back count as near.
constexpr uint64_t kNearOffset = 16;
// zstd matches of fewer than this many bytes count as short.
constexpr uint64_t kShortMatch = 8;
// zstd matches of this many bytes or more count as long.
constexpr uint64_t kLongMatch = 32;

uint64_t distinctValues(const ZL_DataInfo* data)
{
    const size_t n     = ZL_DataInfo_getNumElts(data);
    const size_t width = ZL_DataInfo_getEltWidth(data);
    const auto* p = static_cast<const uint8_t*>(ZL_DataInfo_getDataPtr(data));
    if (p == nullptr || width == 0 || width > 8) {
        return 0;
    }
    std::unordered_set<uint64_t> seen;
    for (size_t i = 0; i < n; ++i) {
        uint64_t v = 0;
        std::memcpy(&v, p + i * width, width);
        seen.insert(v);
    }
    return seen.size();
}

// The stored bitstream of an entropy codec. Reflection lists a codec's
// outputs in reverse slot order, so the bitstream is output 0 and the table
// (FSE counts, Huffman weights) output 1.
const ZL_DataInfo* storedOutput(const ZL_CodecInfo* codec)
{
    return ZL_CodecInfo_getNumOutputs(codec) == 0
            ? nullptr
            : ZL_CodecInfo_getOutput(codec, 0);
}

void addEntropyCodec(CodecTotals& t, const ZL_CodecInfo* codec)
{
    const ZL_DataInfo* in = ZL_CodecInfo_getInput(codec, 0);
    t.inBytes += ZL_DataInfo_getContentSize(in);
    t.elts += ZL_DataInfo_getNumElts(in);
    t.distinct += distinctValues(in);
    if (const ZL_DataInfo* out = storedOutput(codec)) {
        t.outBytes += ZL_DataInfo_getContentSize(out);
    }
}

// Reads the sequences and literal bytes of one zstd codec output: a varint
// element width, then a zstd frame (RFC 8878), magicless from OpenZL format
// 9 on. Skips skippable frames before it. Returns false, and leaves `t`
// alone, if the stream does not parse to its last block.
bool addStoredZstd(ZstdTotals& t, const uint8_t* p, size_t n, bool magicless)
{
    size_t i = 0;
    while (i < n && (p[i] & 0x80) != 0) {
        ++i;
    }
    ++i;
    const ZSTD_format_e zstdFormat =
            magicless ? ZSTD_f_zstd1_magicless : ZSTD_f_zstd1;
    for (;;) {
        if (i >= n) {
            return false;
        }
        ZSTD_frameHeader zfh{};
        if (ZSTD_getFrameHeader_advanced(&zfh, p + i, n - i, zstdFormat) != 0) {
            return false;
        }
        if (zfh.frameType == ZSTD_skippableFrame) {
            const uint64_t skip = zfh.headerSize + zfh.frameContentSize;
            if (skip > n - i) {
                return false;
            }
            i += skip;
            continue;
        }
        i += zfh.headerSize;
        break;
    }
    ZstdTotals got;
    while (i + 3 <= n) {
        const uint32_t header = p[i] | (p[i + 1] << 8) | (p[i + 2] << 16);
        i += 3;
        const bool last     = (header & 1) != 0;
        const unsigned type = (header >> 1) & 3;
        const size_t size   = header >> 3;
        if (type == 0 || type == 1) {
            // Raw and RLE blocks hold only literals.
            const size_t stored = type == 0 ? size : 1;
            if (stored > n - i) {
                return false;
            }
            got.literals += size;
            i += stored;
        } else if (type == 2 && size > 0 && size <= n - i) {
            const uint8_t* b      = p + i;
            const unsigned litTy  = b[0] & 3;
            const unsigned format = (b[0] >> 2) & 3;
            size_t headerBytes    = 0;
            size_t regenerated    = 0;
            size_t body           = 0;
            if (litTy <= 1) {
                headerBytes = (format & 1) == 0 ? 1 : format == 1 ? 2 : 3;
            } else {
                headerBytes = format <= 1 ? 3 : format == 2 ? 4 : 5;
            }
            if (headerBytes > size) {
                return false;
            }
            if (litTy <= 1) {
                if ((format & 1) == 0) {
                    regenerated = b[0] >> 3;
                } else if (format == 1) {
                    regenerated = (b[0] >> 4) + (size_t{ b[1] } << 4);
                } else {
                    regenerated = (b[0] >> 4) + (size_t{ b[1] } << 4)
                            + (size_t{ b[2] } << 12);
                }
                body = litTy == 0 ? regenerated : 1;
            } else {
                const unsigned bits = format <= 1 ? 10 : format == 2 ? 14 : 18;
                uint64_t h          = 0;
                for (size_t k = 0; k < headerBytes; ++k) {
                    h |= uint64_t{ b[k] } << (8 * k);
                }
                const uint64_t mask = (uint64_t{ 1 } << bits) - 1;
                regenerated         = (h >> 4) & mask;
                body                = (h >> (4 + bits)) & mask;
            }
            got.literals += regenerated;
            const size_t seqAt = headerBytes + body;
            if (seqAt < size) {
                const uint8_t* q = b + seqAt;
                if (q[0] < 128) {
                    got.sequences += q[0];
                } else if (q[0] < 255 && seqAt + 1 < size) {
                    got.sequences += ((q[0] - 128) << 8) + q[1];
                } else if (q[0] == 255 && seqAt + 2 < size) {
                    got.sequences += q[1] + (q[2] << 8) + 0x7F00;
                } else {
                    return false;
                }
            }
            i += size;
        } else {
            return false;
        }
        if (last) {
            t.literals += got.literals;
            t.sequences += got.sequences;
            return true;
        }
    }
    return false;
}

struct CCtxFree {
    void operator()(ZSTD_CCtx* cctx) const
    {
        ZSTD_freeCCtx(cctx);
    }
};

// Adds the match shape of one zstd input from a libzstd re-parse at
// compression level 4 (NimbleCompressParams), the level of testkit frames.
void addZstdReparse(
        ZstdTotals& t,
        std::unique_ptr<ZSTD_CCtx, CCtxFree>& cctx,
        std::vector<ZSTD_Sequence>& sequences,
        const uint8_t* p,
        size_t n)
{
    if (n < 16) {
        return;
    }
    if (!cctx) {
        cctx.reset(ZSTD_createCCtx());
        if (!cctx) {
            return;
        }
        ZSTD_CCtx_setParameter(
                cctx.get(),
                ZSTD_c_compressionLevel,
                NimbleCompressParams{}.compressionLevel);
    }
    sequences.resize(ZSTD_sequenceBound(n));
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    const size_t count = ZSTD_generateSequences(
            cctx.get(), sequences.data(), sequences.size(), p, n);
#pragma GCC diagnostic pop
    if (ZSTD_isError(count)) {
        return;
    }
    size_t at = 0;
    for (size_t i = 0; i < count; ++i) {
        const ZSTD_Sequence& s = sequences[i];
        for (size_t k = 0; k < s.litLength && at + k < n; ++k) {
            ++t.literalBytes[p[at + k]];
        }
        at += s.litLength + s.matchLength;
        if (s.matchLength == 0) {
            continue;
        }
        const bool near = s.rep == 0 && s.offset < kNearOffset;
        ++t.matches;
        t.reps += s.rep != 0;
        t.near += near;
        t.shortMatches += s.matchLength < kShortMatch;
        t.longMatches += s.matchLength >= kLongMatch;
        t.matchBytes += s.matchLength;
        t.nearBytes += near ? s.matchLength : 0;
    }
}

// The effective number of byte values in `counts`, 2 to the power of their
// entropy in bits, as a share of 256.
std::optional<double> literalAlphabetShare(
        const std::array<uint64_t, 256>& counts)
{
    double total = 0;
    for (const uint64_t c : counts) {
        total += static_cast<double>(c);
    }
    if (total == 0) {
        return std::nullopt;
    }
    double bits = 0;
    for (const uint64_t c : counts) {
        if (c != 0) {
            const double p = static_cast<double>(c) / total;
            bits -= p * std::log2(p);
        }
    }
    return std::min(1.0, std::exp2(bits) / 256);
}

std::optional<double> share(uint64_t part, uint64_t whole, double most = 1)
{
    if (whole == 0) {
        return std::nullopt;
    }
    return std::min(most, static_cast<double>(part) / whole);
}

// A share that must stay above 0, such as an alphabet share.
std::optional<double> positiveShare(uint64_t part, uint64_t whole, double most)
{
    if (whole == 0 || part == 0) {
        return std::nullopt;
    }
    return std::min(most, static_cast<double>(part) / whole);
}

void writeHint(std::ostream& out, const std::optional<double>& hint)
{
    out << '\t';
    if (hint) {
        out << *hint;
    }
}

} // namespace

ProfileRow measureProfileRow(const std::string& frame)
{
    // ZL_getDecompressedSize() does not reject every multi-output frame, so
    // the output count comes from the frame header.
    std::unique_ptr<ZL_FrameInfo, decltype(&ZL_FrameInfo_free)> info{
        ZL_FrameInfo_create(frame.data(), frame.size()), &ZL_FrameInfo_free
    };
    const bool oneOutput = info != nullptr
            && !ZL_isError(ZL_FrameInfo_getNumOutputs(info.get()))
            && ZL_validResult(ZL_FrameInfo_getNumOutputs(info.get())) == 1;
    const ZL_Report decoded =
            ZL_getDecompressedSize(frame.data(), frame.size());
    if (!oneOutput || ZL_isError(decoded)) {
        throw std::invalid_argument(
                "not a single-output OpenZL frame with standard codecs");
    }
    ProfileRow row;
    try {
        row.graph = decodeGraphShape(frame);
    } catch (const std::exception& e) {
        throw std::invalid_argument(e.what());
    }
    row.decodedBytes = ZL_validResult(decoded);
    row.frameBytes   = frame.size();

    uint64_t tokElts = 0, tokAlphabet = 0;
    CodecTotals fse, huf, zstd;
    ZstdTotals zs;
    std::unique_ptr<ZSTD_CCtx, CCtxFree> cctx;
    std::vector<ZSTD_Sequence> sequences;

    std::unique_ptr<ZL_ReflectionCtx, void (*)(ZL_ReflectionCtx*)> rctx{
        ZL_ReflectionCtx_create(), ZL_ReflectionCtx_free
    };
    if (!rctx
        || ZL_isError(ZL_ReflectionCtx_setCompressedFrame(
                rctx.get(), frame.data(), frame.size()))) {
        throw std::invalid_argument("reflection cannot read the frame");
    }
    // OpenZL writes magicless zstd frames from format 9 on.
    const bool magicless =
            ZL_ReflectionCtx_getFrameFormatVersion(rctx.get()) >= 9;
    bool zstdParsed = true;
    for (size_t i = 0; i < ZL_ReflectionCtx_getNumCodecs_lastChunk(rctx.get());
         ++i) {
        const ZL_CodecInfo* c =
                ZL_ReflectionCtx_getCodec_lastChunk(rctx.get(), i);
        if (!ZL_CodecInfo_isStandardCodec(c)
            || ZL_CodecInfo_getNumInputs(c) < 1) {
            continue;
        }
        const ZL_DataInfo* in = ZL_CodecInfo_getInput(c, 0);
        const size_t outs     = ZL_CodecInfo_getNumOutputs(c);
        switch (ZL_CodecInfo_getCodecID(c)) {
            case ZL_StandardTransformID_tokenize_fixed:
            case ZL_StandardTransformID_tokenize_numeric:
                // Indices at 0, the alphabet at 1.
                if (outs == 2) {
                    tokElts += ZL_DataInfo_getNumElts(in);
                    tokAlphabet += ZL_DataInfo_getNumElts(
                            ZL_CodecInfo_getOutput(c, 1));
                }
                break;
            case ZL_StandardTransformID_fse_v2:
                addEntropyCodec(fse, c);
                break;
            case ZL_StandardTransformID_huffman_v2:
            case ZL_StandardTransformID_huffman_struct_v2:
            case ZL_StandardTransformID_pivco_huffman:
                addEntropyCodec(huf, c);
                break;
            case ZL_StandardTransformID_zstd: {
                zstd.inBytes += ZL_DataInfo_getContentSize(in);
                if (outs > 0) {
                    const ZL_DataInfo* out = ZL_CodecInfo_getOutput(c, 0);
                    zstd.outBytes += ZL_DataInfo_getContentSize(out);
                    if (const auto* p = static_cast<const uint8_t*>(
                                ZL_DataInfo_getDataPtr(out))) {
                        zstdParsed &= addStoredZstd(
                                zs,
                                p,
                                ZL_DataInfo_getContentSize(out),
                                magicless);
                    }
                }
                if (const auto* p = static_cast<const uint8_t*>(
                            ZL_DataInfo_getDataPtr(in))) {
                    addZstdReparse(
                            zs,
                            cctx,
                            sequences,
                            p,
                            ZL_DataInfo_getContentSize(in));
                }
                break;
            }
            default:
                break;
        }
    }

    const FieldLzTotals lz   = fieldLzTotals(rctx.get());
    GraphHints& h            = row.hints;
    h.lzLiteralShare         = share(lz.literals, lz.elts);
    h.lzTokensPerElt         = positiveShare(lz.tokens, lz.elts, 1);
    h.lzOffsetShare          = share(lz.offsets, lz.tokens);
    h.lzLongMatchShare       = share(lz.longMatches, lz.tokens);
    h.lzAlphabetLiteralShare = share(lz.alphabetLiterals, lz.alphabetElts);
    if (lz.offsets > 0 && lz.offsetBitSum > 0) {
        h.lzOffsetBits = lz.offsetBitSum / static_cast<double>(lz.offsets);
    }
    h.tokenAlphabetShare = positiveShare(tokAlphabet, tokElts, 1);
    h.fseRatio = positiveShare(fse.outBytes, fse.inBytes, kMaxCodecRatio);
    h.fseAlphabetShare = positiveShare(fse.distinct, fse.elts, 1);
    h.hufRatio = positiveShare(huf.outBytes, huf.inBytes, kMaxCodecRatio);
    h.hufAlphabetShare = positiveShare(huf.distinct, huf.elts, 1);
    h.zstdRatio = positiveShare(zstd.outBytes, zstd.inBytes, kMaxCodecRatio);
    if (zstd.inBytes > 0 && zstdParsed) {
        h.zstdSeqsPerKb = std::min(
                1024.0,
                1024.0 * static_cast<double>(zs.sequences)
                        / static_cast<double>(zstd.inBytes));
        h.zstdLiteralShare = share(zs.literals, zstd.inBytes);
    }
    h.zstdRepShare             = share(zs.reps, zs.matches);
    h.zstdNearShare            = share(zs.near, zs.matches);
    h.zstdShortShare           = share(zs.shortMatches, zs.matches);
    h.zstdLongShare            = share(zs.longMatches, zs.matches);
    h.zstdNearByteShare        = share(zs.nearBytes, zs.matchBytes);
    h.zstdLiteralAlphabetShare = literalAlphabetShare(zs.literalBytes);
    return row;
}

std::string writeProfile(const std::vector<ProfileRow>& rows)
{
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(6);
    out << "graph\tdecoded_bytes\tframe_bytes\tcount\tworkload"
           "\tlz_literal_share\tlz_tokens_per_elt\tlz_offset_share"
           "\tlz_offset_bits\tlz_long_match_share\tlz_alphabet_literal_share"
           "\ttok_alphabet_share"
           "\tfse_ratio\tfse_alphabet_share\thuf_ratio\thuf_alphabet_share"
           "\tzstd_ratio\tzstd_seqs_per_kb\tzstd_literal_share"
           "\tzstd_rep_share\tzstd_near_share\tzstd_short_share"
           "\tzstd_long_share"
           "\tzstd_near_byte_share\tzstd_literal_alphabet_share\n";
    for (const ProfileRow& r : rows) {
        out << r.graph << '\t' << r.decodedBytes << '\t';
        if (r.frameBytes) {
            out << *r.frameBytes;
        }
        out << '\t' << r.count << '\t' << r.workload;
        const GraphHints& h = r.hints;
        for (const auto* hint :
             { &h.lzLiteralShare,     &h.lzTokensPerElt,
               &h.lzOffsetShare,      &h.lzOffsetBits,
               &h.lzLongMatchShare,   &h.lzAlphabetLiteralShare,
               &h.tokenAlphabetShare, &h.fseRatio,
               &h.fseAlphabetShare,   &h.hufRatio,
               &h.hufAlphabetShare,   &h.zstdRatio,
               &h.zstdSeqsPerKb,      &h.zstdLiteralShare,
               &h.zstdRepShare,       &h.zstdNearShare,
               &h.zstdShortShare,     &h.zstdLongShare,
               &h.zstdNearByteShare,  &h.zstdLiteralAlphabetShare }) {
            writeHint(out, *hint);
        }
        out << '\n';
    }
    return out.str();
}

} // namespace openzl::gpu::testkit
