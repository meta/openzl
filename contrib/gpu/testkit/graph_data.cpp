// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/testkit/graph_data.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "contrib/gpu/testkit/frame_factory.h"
#include "contrib/gpu/testkit/graph_builders.h"
#include "contrib/gpu/testkit/graph_from_text.h"
#include "contrib/gpu/testkit/graph_text.h"
#include "contrib/gpu/testkit/nimble_graph.h"
#include "contrib/gpu/testkit/parse_plan.h"
#include "openzl/codecs/bitpack/common_bitpack_kernel.h"
#include "openzl/codecs/partition/common_partition.h"
#include "openzl/codecs/zl_partition.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/CParam.hpp"
#include "openzl/openzl.hpp"
#include "openzl/shared/bits.h"
#include "openzl/shared/mem.h"

namespace openzl::gpu::testkit {

namespace {

// split() in graph_builders.cpp cuts blocks of this size and adds the rest of
// the input to the last block, as splitBlocks() does.
constexpr size_t kSplitBlockBytes = 32 * 1024;

// The one literal run length that a constant extra-literal-length codec gets:
// 15, which gives extra literal length 0, whose bytes are all zero, when the
// codec takes the lengths, and 39 when it takes their quantize_lengths codes.
// quantize_lengths gives extra lengths 16 to 31 one code, so a run of 39 (extra
// length 24) keeps that code when field_lz moves its ends by a few values.
constexpr size_t kConstantLiteralRun  = 15;
constexpr size_t kQuantizedLiteralRun = 39;
// The longest other literal run that such a parse keeps, a few values below
// 15. field_lz writes an extra literal length for a literal run of 15 values
// or more.
constexpr size_t kShortLiteralRun = 11;
// The fewest copies with new offsets that a field_lz with a coded offset
// stream gets.
constexpr double kCodedOffsets = 8;
// How many literal runs of that one length a parse gets, where the frame has
// room.
constexpr size_t kConstantLiteralRuns = 3;

// Long field_lz runs take lengths from the shortest one with an extra match
// length up to this many more, so that the extra match lengths take varied
// quantize_lengths codes.
constexpr uint32_t kLongRunSpread = 15;

// field_lz's match finders take offsets below 2^24 values, so copy distances
// stay in offset codes below 24.
constexpr uint32_t kMaxOffsetCodes = 24;

// The largest field_lz match length code in a token (4 bits); a longer match
// writes an extra match length.
constexpr uint32_t kMaxMatchLengthCode = 15;

// Bounds intermediate expansion from nested bitunpack nodes. Two levels of
// 1-bit unpacking expand 64x; frame_factory.cpp uses matching retry bounds.
constexpr size_t kMaxBitunpackExpansion = 64;
constexpr size_t kMaxBitunpackBytes     = size_t{ 256 } << 20;

[[noreturn]] void unsupported(const GraphNode& node, const std::string& why)
{
    throw std::invalid_argument(
            "cannot make data for \"" + graphText(node) + "\": " + why);
}

// For a size that depends on the draw, such as the literal count of a
// field_lz.
[[noreturn]] void rejectDraw(const GraphNode& node, const std::string& why)
{
    throw DrawRejected(
            "cannot make data for \"" + graphText(node) + "\": " + why);
}

uint64_t widthMask(size_t width)
{
    return width >= 8 ? ~uint64_t{ 0 } : (uint64_t{ 1 } << (8 * width)) - 1;
}

// Largest all-ones bitmask (2^k - 1) that does not exceed `limit`.
uint64_t bitMaskAtMost(uint64_t limit)
{
    if (limit == UINT64_MAX || ((limit + 1) & limit) == 0) {
        return limit;
    }
    uint64_t mask = 0;
    while (mask <= (limit - 1) / 2) {
        mask = (mask << 1) | 1;
    }
    return mask;
}

bool hasConstrainedCodec(const GraphNode& node)
{
    switch (node.codec) {
        case ZL_StandardTransformID_divide_by: {
            const auto divisor = codecParameters(node).divisor;
            if (divisor && *divisor > 1) {
                return true;
            }
            break;
        }
        case ZL_StandardTransformID_bitSplit: {
            const auto widths = codecParameters(node).widths;
            size_t totalBits  = 0;
            for (const uint8_t b : widths) {
                totalBits += b;
            }
            if (totalBits < 8 * node.width) {
                return true;
            }
            break;
        }
        case ZL_StandardTransformID_range_pack:
            if (node.children.size() == 1
                && (node.children[0].width > 1
                    || node.children[0].width < node.width)) {
                return true;
            }
            break;
        case ZL_StandardTransformID_partition:
        case ZL_StandardTransformID_quantize_offsets:
            return true;
        default:
            break;
    }
    for (const GraphNode& child : node.children) {
        if (hasConstrainedCodec(child)) {
            return true;
        }
    }
    return false;
}

bool hasBitunpack(const GraphNode& node)
{
    if (node.codec == ZL_StandardTransformID_bitunpack) {
        return true;
    }
    for (const GraphNode& child : node.children) {
        if (hasBitunpack(child)) {
            return true;
        }
    }
    return false;
}

uint64_t eltAt(const std::string& s, size_t i, size_t width)
{
    return ZL_readLE64_N(s.data() + i * width, width);
}

void setElt(std::string& s, size_t i, size_t width, uint64_t value)
{
    ZL_writeLE64_N(s.data() + i * width, value, width);
}

template <class T>
size_t packAligned(
        void* dst,
        size_t dstCapacity,
        const std::string& values,
        size_t n,
        uint8_t bits,
        uint64_t mask)
{
    std::vector<T> aligned(n);
    for (size_t i = 0; i < n; ++i) {
        aligned[i] = static_cast<T>(eltAt(values, i, sizeof(T)) & mask);
    }
    return ZS_bitpackEncode(
            dst, dstCapacity, aligned.data(), n, sizeof(T), bits);
}

size_t packAlignedValues(
        void* dst,
        size_t dstCapacity,
        const std::string& values,
        size_t n,
        size_t width,
        uint8_t bits,
        uint64_t mask)
{
    switch (width) {
        case 1:
            return packAligned<uint8_t>(
                    dst, dstCapacity, values, n, bits, mask);
        case 2:
            return packAligned<uint16_t>(
                    dst, dstCapacity, values, n, bits, mask);
        case 4:
            return packAligned<uint32_t>(
                    dst, dstCapacity, values, n, bits, mask);
        case 8:
            return packAligned<uint64_t>(
                    dst, dstCapacity, values, n, bits, mask);
        default:
            throw std::logic_error("invalid bitunpack element width");
    }
}

struct DepthScope {
    int& depth;
    explicit DepthScope(int& d) : depth(d)
    {
        ++depth;
    }
    ~DepthScope()
    {
        --depth;
    }
    DepthScope(const DepthScope&)            = delete;
    DepthScope& operator=(const DepthScope&) = delete;
};

// A count in [low, high] that grows with `entropy`.
size_t scaled(double entropy, size_t low, size_t high)
{
    return low
            + static_cast<size_t>(
                    std::lround(entropy * static_cast<double>(high - low)));
}

// A geometric distribution of draws with mean `mean`. Its probability stays
// inside (0, 1), which std::geometric_distribution requires.
std::geometric_distribution<size_t> geometricWithMean(double mean)
{
    const double p = 1 / (1 + std::max(mean, 0.0));
    return std::geometric_distribution<size_t>{ std::clamp(p, 1e-9, 1 - 1e-9) };
}

class Generator {
   public:
    Generator(
            double entropy,
            std::mt19937_64& rng,
            const GraphHints& hints,
            size_t maxIntermediateBytes)
            : entropy_{ entropy },
              maxIntermediateBytes_{ maxIntermediateBytes },
              rng_{ rng },
              hints_{ hints }
    {
    }

    // Returns `numElts` elements of the stream that `node` regenerates.
    // `valueLimit` bounds values for codecs that can preserve parent narrowing
    // without post-generation masking or modulo breaking child invariants.
    std::string make(
            const GraphNode& node,
            size_t numElts,
            uint64_t valueLimit = UINT64_MAX)
    {
        if (node.stored()) {
            return uniform(numElts * node.width);
        }
        const auto checkNarrowing = [&] {
            if (valueLimit < widthMask(node.width)
                && hasConstrainedCodec(node)) {
                unsupported(
                        node,
                        "narrowed parent cannot preserve constrained child "
                        "invariants");
            }
        };
        switch (node.codec) {
            case ZL_StandardTransformID_zigzag: {
                checkNarrowing();
                const auto encoded = make(node.children.at(0), numElts);
                std::string out(encoded.size(), '\0');
                for (size_t i = 0; i < numElts; ++i) {
                    const uint64_t z = eltAt(encoded, i, node.width);
                    const uint64_t v = (z >> 1) ^ (uint64_t{ 0 } - (z & 1));
                    setElt(out, i, node.width, v);
                }
                return out;
            }
            case ZL_StandardTransformID_divide_by:
                return multiplied(node, numElts, valueLimit);
            case ZL_StandardTransformID_float_deconstruct:
                checkNarrowing();
                return floatValues(node, numElts);
            case ZL_StandardTransformID_bitunpack:
                checkNarrowing();
                return packedBytes(node, numElts);
            case ZL_StandardTransformID_bitSplit:
                return joinedFields(node, numElts, valueLimit);
            case ZL_StandardTransformID_partition:
                return partitionValues(node, numElts, valueLimit);
            case ZL_StandardTransformID_lz4:
                return windowed(numElts, 1 - entropy_, rng_);
            case ZL_StandardTransformID_convert_struct_to_serial:
            case ZL_StandardTransformID_convert_struct_to_num_le:
            case ZL_StandardTransformID_convert_num_to_struct_le:
            case ZL_StandardTransformID_convert_serial_to_num_le:
            case ZL_StandardTransformID_convert_num_to_serial_le:
                checkNarrowing();
                return conversion(node, numElts);
            case ZL_StandardTransformID_delta_int:
                checkNarrowing();
                return delta(node, numElts);
            case ZL_StandardTransformID_transpose_split:
                checkNarrowing();
                return transpose(node, numElts);
            case ZL_StandardTransformID_splitn:
            case ZL_StandardTransformID_splitn_struct:
            case ZL_StandardTransformID_splitn_num:
                return splitBlocks(node, numElts, valueLimit);
            case ZL_StandardTransformID_tokenize_numeric:
                checkNarrowing();
                return tokenized(node, numElts, /* sorted */ true);
            case ZL_StandardTransformID_tokenize_fixed:
                checkNarrowing();
                return tokenized(node, numElts, /* sorted */ false);
            case ZL_StandardTransformID_field_lz:
                checkNarrowing();
                return fieldLz(node, numElts);
            case ZL_StandardTransformID_range_pack:
                if (valueLimit < widthMask(node.width)
                    && hasConstrainedCodec(node.children.at(0))) {
                    unsupported(
                            node,
                            "narrowed parent cannot preserve constrained child "
                            "invariants");
                }
                return rangePacked(node, numElts, valueLimit);
            case ZL_StandardTransformID_constant_serial:
            case ZL_StandardTransformID_constant_fixed:
                return constant(node, numElts);
            case ZL_StandardTransformID_zstd:
                if (hints_.zstdSeqsPerKb && hints_.zstdLiteralShare) {
                    return fittedSequences(numElts * node.width);
                }
                return hints_.zstdRatio
                        ? fittedWindowed(
                                  numElts * node.width, *hints_.zstdRatio)
                        : windowed(numElts * node.width, 1 - entropy_, rng_);
            case ZL_StandardTransformID_fse_v2:
                return entropyCoded(
                        numElts,
                        node.width,
                        scaled(entropy_, 2, 256),
                        hints_.fseRatio,
                        hints_.fseAlphabetShare);
            case ZL_StandardTransformID_huffman_v2:
            case ZL_StandardTransformID_pivco_huffman:
                return entropyCoded(
                        numElts,
                        node.width,
                        scaled(entropy_, 2, 256),
                        hints_.hufRatio,
                        hints_.hufAlphabetShare);
            case ZL_StandardTransformID_huffman_struct_v2:
                return entropyCoded(
                        numElts,
                        node.width,
                        scaled(entropy_, 256, 1024),
                        hints_.hufRatio,
                        hints_.hufAlphabetShare);
            case ZL_StandardTransformID_flatpack:
                return flat(numElts * node.width, scaled(entropy_, 2, 64));
            case ZL_StandardTransformID_quantize_offsets: {
                // quantize_offsets rejects an offset of 0.
                const uint64_t maxVal =
                        std::min(widthMask(node.width), valueLimit);
                if (maxVal == 0) {
                    unsupported(
                            node, "quantize_offsets requires nonzero values");
                }
                std::string out = narrow(numElts, node.width);
                for (size_t i = 0; i < numElts; ++i) {
                    uint64_t v = eltAt(out, i, node.width);
                    if (v > maxVal) {
                        v %= maxVal + 1;
                    }
                    if (v == 0) {
                        v = 1;
                    }
                    setElt(out, i, node.width, v);
                }
                return out;
            }
            case ZL_StandardTransformID_bitpack_serial:
            case ZL_StandardTransformID_bitpack_int:
            case ZL_StandardTransformID_quantize_lengths:
            case ZL_StandardTransformID_fse_ncount:
                return narrow(numElts, node.width);
            default:
                unsupported(
                        node, "unknown codec " + std::to_string(node.codec));
        }
    }

   private:
    std::string uniform(size_t bytes)
    {
        std::string out(bytes, '\0');
        for (char& c : out) {
            c = static_cast<char>(rng_());
        }
        return out;
    }

    std::string multiplied(const GraphNode& node, size_t n, uint64_t valueLimit)
    {
        // Bound the last quotient once. Reducing an intermediate product
        // modulo a limit can destroy divisibility by the next divisor.
        const GraphNode* child = &node;
        const uint64_t limit   = widthMask(node.width);
        uint64_t product       = 1;
        while (child->codec == ZL_StandardTransformID_divide_by) {
            const auto divisor = codecParameters(*child).divisor;
            if (!divisor) {
                if (child == &node) {
                    return make(child->children[0], n, valueLimit);
                }
                // Stop accumulating explicit divisors at a nested default GCD
                // node; the encoder computes the GCD of the outer quotient.
                break;
            }
            if (*divisor > limit / product) {
                unsupported(node, "divisor product exceeds element range");
            }
            product *= *divisor;
            child = child->children.data();
        }
        const uint64_t effectiveLimit = std::min(limit, valueLimit);
        const uint64_t maxQ           = effectiveLimit / product;
        std::string out               = make(*child, n, maxQ);
        for (size_t i = 0; i < n; ++i) {
            uint64_t q = eltAt(out, i, node.width);
            if (q > maxQ) {
                q %= maxQ + 1;
            }
            setElt(out, i, node.width, q * product);
        }
        return out;
    }

    std::string floatValues(const GraphNode& node, size_t n)
    {
        const size_t sfWidth    = node.children[0].width;
        const unsigned fracBits = sfWidth == 3 ? 23 : sfWidth == 2 ? 10 : 7;
        const unsigned expBits  = sfWidth == 2 ? 5 : 8;
        const uint64_t sfLimit  = (uint64_t{ 1 } << (fracBits + 1)) - 1;
        const uint64_t expLimit = (uint64_t{ 1 } << expBits) - 1;
        const auto signFrac     = make(node.children[0], n, sfLimit);
        const auto exponent     = make(node.children[1], n, expLimit);
        std::string out(n * node.width, '\0');
        for (size_t i = 0; i < n; ++i) {
            const uint64_t sf  = eltAt(signFrac, i, sfWidth);
            const uint64_t exp = eltAt(exponent, i, 1) & ((1u << expBits) - 1);
            const uint64_t fraction = (sf >> 1) & ((1u << fracBits) - 1);
            setElt(out,
                   i,
                   node.width,
                   ((sf & 1) << (8 * node.width - 1)) | (exp << fracBits)
                           | fraction);
        }
        return out;
    }

    std::string packedBytes(const GraphNode& node, size_t bytes)
    {
        const auto bits = codecParameters(node).bits;
        if (bytes > SIZE_MAX / 8) {
            unsupported(node, "bitunpack input size overflows");
        }
        if ((bytes * 8) % bits >= 8) {
            if (variableLengthDepth_ > 0) {
                rejectDraw(node, "packed size leaves a whole unused byte");
            }
            unsupported(node, "packed size leaves a whole unused byte");
        }
        const size_t n = bytes * 8 / bits;
        const size_t w = node.children[0].width;
        if (n > std::string{}.max_size() / w || n >= UINT64_MAX / 64) {
            unsupported(node, "bitunpack input size overflows");
        }
        // Full-width bitunpack (bits == 8 * w) does not expand; return the
        // child's little-endian bytes directly without extra copies.
        if (bits == 8 * w && ZL_isLittleEndian()) {
            return make(node.children[0], n);
        }
        // Nested unpacking can expand the intermediate stream by a factor
        // of eight at each step. Enforce both the relative and absolute memory
        // limits before allocating the child.
        if (n > maxIntermediateBytes_ / w) {
            if (variableLengthDepth_ > 0) {
                rejectDraw(
                        node,
                        "bitunpack intermediate stream exceeds memory limit");
            }
            unsupported(
                    node, "bitunpack intermediate stream exceeds memory limit");
        }
        const auto mask    = UINT64_MAX >> (64 - bits);
        std::string values = make(node.children[0], n, mask);
        // Reserve 16 bytes before dst so ZS_bitpackEncode's backward limit
        // pointer arithmetic stays inside the allocated array on short buffers.
        constexpr size_t kPackHeadroom = 16;
        const size_t bound             = ZS_bitpackEncodeBound(n, bits);
        std::vector<char> padded(kPackHeadroom + bound, '\0');
        if (packAlignedValues(
                    padded.data() + kPackHeadroom,
                    bound,
                    values,
                    n,
                    w,
                    bits,
                    mask)
            != bytes) {
            throw std::logic_error("bitunpack packed size mismatch");
        }
        std::string out(padded.data() + kPackHeadroom, bytes);
        const auto tail = (bytes * 8) % bits;
        if (tail) {
            out.back() |= static_cast<char>(rng_() << (8 - tail));
        }
        return out;
    }

    std::string
    joinedFields(const GraphNode& node, size_t n, uint64_t valueLimit)
    {
        const auto widths = codecParameters(node).widths;
        const uint64_t safeLimit =
                bitMaskAtMost(std::min(widthMask(node.width), valueLimit));
        std::string out(n * node.width, '\0');
        unsigned shift = 0;
        for (size_t k = 0; k < widths.size(); ++k) {
            const auto mask = UINT64_MAX >> (64 - widths[k]);
            const uint64_t fieldLimit =
                    shift < 64 ? ((safeLimit >> shift) & mask) : 0;
            const auto field = make(node.children[k], n, fieldLimit);
            for (size_t i = 0; i < n; ++i) {
                const auto v =
                        eltAt(field, i, node.children[k].width) & fieldLimit;
                setElt(out,
                       i,
                       node.width,
                       eltAt(out, i, node.width) | (v << shift));
            }
            shift += widths[k];
        }
        return out;
    }

    std::string
    partitionValues(const GraphNode& node, size_t n, uint64_t valueLimit)
    {
        const auto p = codecParameters(node);
        const ZL_PartitionParams custom{ p.start,
                                         p.sizes.size(),
                                         p.sizes.data() };
        const auto& params = p.preset
                ? *ZL_PartitionParams_getPreset(
                          static_cast<ZL_PartitionParamsPreset>(*p.preset))
                : custom;
        std::array<uint64_t, ZL_PARTITION_MAX_PARTITIONS> bases{};
        ZL_PartitionParams_computeBasesU64(&params, bases.data());
        const auto maxValue = std::min(widthMask(node.width), valueLimit);
        if (bases[0] > maxValue) {
            unsupported(node, "partition values exceed parent range");
        }
        size_t count = params.numPartitions;
        while (count > 1 && bases[count - 1] > maxValue) {
            --count;
        }
        const auto buckets = make(node.children[0], n, count - 1);
        std::string out(n * node.width, '\0');
        for (size_t i = 0; i < n; ++i) {
            const size_t bucket  = static_cast<uint8_t>(buckets[i]) % count;
            const uint64_t base  = bases[bucket];
            const auto maxOffset = std::min(
                    params.partitionSizes[bucket] - 1, maxValue - base);
            const uint64_t offset = rng_() % (maxOffset + 1);
            setElt(out, i, node.width, base + offset);
        }
        return out;
    }

    std::string conversion(const GraphNode& node, size_t numElts)
    {
        const GraphNode& child = node.children.at(0);
        const size_t bytes     = numElts * node.width;
        if (bytes % child.width != 0) {
            rejectDraw(node, "the stream does not fill the child elements");
        }
        return make(child, bytes / child.width);
    }

    std::string delta(const GraphNode& node, size_t numElts)
    {
        const size_t w    = node.width;
        const uint64_t mk = widthMask(w);
        if (hasBitunpack(node.children.at(0))) {
            // EI_delta_int stores element 0 in the header and emits numElts - 1
            // deltas, so a descendant bitunpack receives (numElts - 1) * w
            // bytes.
            if (numElts == 0) {
                return {};
            }
            const std::string diffs = make(node.children[0], numElts - 1);
            std::string out(numElts * w, '\0');
            uint64_t sum = rng_() & mk;
            setElt(out, 0, w, sum);
            for (size_t i = 1; i < numElts; ++i) {
                sum = (sum + eltAt(diffs, i - 1, w)) & mk;
                setElt(out, i, w, sum);
            }
            return out;
        }
        std::string out = make(node.children.at(0), numElts);
        uint64_t sum    = 0;
        for (size_t i = 0; i < numElts; ++i) {
            sum = (sum + eltAt(out, i, w)) & mk;
            setElt(out, i, w, sum);
        }
        return out;
    }

    std::string transpose(const GraphNode& node, size_t numElts)
    {
        const size_t w = node.width;
        if (node.children.size() != w) {
            unsupported(node, "transpose_split needs one lane per byte");
        }
        std::string out(numElts * w, '\0');
        for (size_t lane = 0; lane < w; ++lane) {
            const std::string bytes = make(node.children[lane], numElts);
            for (size_t i = 0; i < numElts; ++i) {
                out[i * w + lane] = bytes[i];
            }
        }
        return out;
    }

    std::string
    splitBlocks(const GraphNode& node, size_t numElts, uint64_t valueLimit)
    {
        if (node.children.size() != 1) {
            unsupported(node, "a split codec with several block graphs");
        }
        const size_t blockElts =
                std::max<size_t>(1, kSplitBlockBytes / node.width);
        const size_t numBlocks = std::max<size_t>(1, numElts / blockElts);
        std::string out;
        out.reserve(numElts * node.width);
        for (size_t b = 0; b < numBlocks; ++b) {
            const size_t elts =
                    b + 1 < numBlocks ? blockElts : numElts - b * blockElts;
            out += make(node.children[0], elts, valueLimit);
        }
        return out;
    }

    // The alphabet size that gives indices of `indexWidth` bytes.
    size_t
    alphabetSize(const GraphNode& node, size_t numElts, size_t indexWidth)
    {
        const size_t low  = indexWidth == 1 ? 1 : indexWidth == 2 ? 257 : 65537;
        const size_t high = indexWidth == 1 ? 256
                : indexWidth == 2           ? 65536
                                            : 1 << 24;
        if (numElts < low) {
            rejectDraw(
                    node,
                    std::to_string(indexWidth) + "-byte indices need at least "
                            + std::to_string(low) + " values");
        }
        const size_t most = std::max(low, std::min(high, numElts));
        // Indices that a constant codec codes take one value.
        if (endsConstant(node.children.at(1))) {
            return low;
        }
        if (hints_.tokenAlphabetShare) {
            const auto want = static_cast<size_t>(std::lround(
                    *hints_.tokenAlphabetShare * static_cast<double>(numElts)));
            return std::clamp(want, low, most);
        }
        const size_t least = std::min(std::max<size_t>(low, 2), most);
        return scaled(entropy_, least, most);
    }

    // Draws indices from the index subtree, maps them below `size`, and makes
    // sure that every index below `size` appears.
    std::vector<uint64_t>
    indices(const GraphNode& child, size_t numElts, size_t size)
    {
        const std::string raw = make(child, numElts);
        std::vector<uint64_t> out(numElts);
        for (size_t i = 0; i < numElts; ++i) {
            out[i] = eltAt(raw, i, child.width) % size;
        }
        // Every index below `size` must appear. A missing index replaces an
        // occurrence of an index that appears more than once, so no index
        // loses its last occurrence. `numElts >= size` leaves enough
        // repeats. A replacement prefers a value whose neighbor pairs occur
        // once, so that it lands on a literal and not inside a planned
        // field_lz match, which it would cut in two.
        std::vector<size_t> count(size, 0);
        for (const uint64_t v : out) {
            ++count[v];
        }
        std::unordered_map<uint64_t, uint32_t> pairs;
        const auto pairKey = [&](size_t i) {
            return out[i] * size + out[i + 1];
        };
        if (std::find(count.begin(), count.end(), size_t{ 0 }) == count.end()) {
            return out;
        }
        for (size_t i = 0; i + 1 < numElts; ++i) {
            ++pairs[pairKey(i)];
        }
        const auto lonely = [&](size_t at) {
            return (at == 0 || pairs[pairKey(at - 1)] == 1)
                    && (at + 1 >= numElts || pairs[pairKey(at)] == 1);
        };
        const auto replace = [&](size_t at, uint64_t v) {
            if (at > 0) {
                --pairs[pairKey(at - 1)];
            }
            if (at + 1 < numElts) {
                --pairs[pairKey(at)];
            }
            --count[out[at]];
            out[at] = v;
            ++count[v];
            if (at > 0) {
                ++pairs[pairKey(at - 1)];
            }
            if (at + 1 < numElts) {
                ++pairs[pairKey(at)];
            }
        };
        size_t next = 0;
        for (size_t v = 0; v < size; ++v) {
            if (count[v] != 0) {
                continue;
            }
            size_t at = uniformBelow(rng_, numElts);
            for (size_t tries = 0;
                 tries < 64 && (count[out[at]] < 2 || !lonely(at));
                 ++tries) {
                at = uniformBelow(rng_, numElts);
            }
            for (size_t tries = 0; tries < 64 && count[out[at]] < 2; ++tries) {
                at = uniformBelow(rng_, numElts);
            }
            while (count[out[at]] < 2) {
                if (next == numElts) {
                    throw std::logic_error("the alphabet exceeds the values");
                }
                at = next++;
            }
            replace(at, v);
        }
        return out;
    }

    // The transpose_split that field_lz literals or conversions from `node`
    // lead to, or nullptr.
    static const GraphNode* lanesOf(const GraphNode& node)
    {
        const GraphNode* at = &node;
        while (!at->stored()) {
            if (at->codec == ZL_StandardTransformID_transpose_split) {
                return at;
            }
            const bool passes = at->codec == ZL_StandardTransformID_field_lz
                    || at->codec
                            == ZL_StandardTransformID_convert_num_to_struct_le
                    || at->codec
                            == ZL_StandardTransformID_convert_struct_to_num_le;
            if (!passes || at->children.empty()) {
                return nullptr;
            }
            at = at->children.data();
        }
        return nullptr;
    }

    // Huffman and FSE reject a stream of one value.
    static bool rejectsConstant(const GraphNode& node)
    {
        return node.codec == ZL_StandardTransformID_huffman_v2
                || node.codec == ZL_StandardTransformID_fse_v2
                || node.codec == ZL_StandardTransformID_huffman_struct_v2
                || node.codec == ZL_StandardTransformID_pivco_huffman;
    }

    // The gaps that varyLanes() may raise, for each lane it varies.
    static constexpr size_t kVaryGaps = 4;

    // The lanes below `width` that `node` codes with a codec that rejects a
    // constant stream.
    static std::vector<size_t> varyingLanes(const GraphNode& node, size_t width)
    {
        std::vector<size_t> lanes;
        if (const GraphNode* t = lanesOf(node)) {
            for (size_t l = 0; l < t->children.size() && l < width; ++l) {
                if (rejectsConstant(t->children[l])) {
                    lanes.push_back(l);
                }
            }
        }
        return lanes;
    }

    // Room in the value space that varyLanes() may need for `lanes`.
    static uint64_t varyReserve(const std::vector<size_t>& lanes)
    {
        uint64_t reserve = 0;
        for (const size_t l : lanes) {
            reserve += kVaryGaps * (uint64_t{ 1 } << (8 * l));
        }
        return reserve;
    }

    // The scale in sumGaps() can leave one byte lane of every gap with the
    // same value. delta_int writes the first value to its header, so the
    // coded gaps are gaps 1 to count - 1. For each lane in `lanes` whose
    // byte is the same in all of them, changes that byte of up to kVaryGaps
    // distinct gaps by one, without a carry or borrow into the other lanes,
    // so the values stay sorted and distinct.
    void varyLanes(
            std::vector<uint64_t>& values,
            size_t width,
            const std::vector<size_t>& lanes)
    {
        const size_t count = values.size();
        if (count < 3) {
            return;
        }
        const uint64_t mk = widthMask(width);
        const auto gapAt  = [&](size_t i) { return values[i] - values[i - 1]; };
        for (const size_t l : lanes) {
            const unsigned shift = 8 * static_cast<unsigned>(l);
            const auto byteAt    = [&](size_t i) {
                return (gapAt(i) >> shift) & 0xff;
            };
            const uint64_t first = byteAt(1);
            bool constant        = true;
            for (size_t i = 2; i < count && constant; ++i) {
                constant = byteAt(i) == first;
            }
            if (!constant) {
                continue;
            }
            const uint64_t unit = uint64_t{ 1 } << shift;
            // At least one coded gap keeps its byte, so the lane varies.
            const size_t most = std::min(kVaryGaps, count - 2);
            std::unordered_set<size_t> picked;
            for (size_t tries = 0;
                 picked.size() < most && tries < 4 * kVaryGaps;
                 ++tries) {
                const size_t at = 1 + uniformBelow(rng_, count - 1);
                if (!picked.insert(at).second) {
                    continue;
                }
                const uint64_t b = byteAt(at);
                if (b < 255 && values.back() <= mk - unit) {
                    for (size_t i = at; i < count; ++i) {
                        values[i] += unit;
                    }
                } else if (b > 0 && gapAt(at) > unit) {
                    for (size_t i = at; i < count; ++i) {
                        values[i] -= unit;
                    }
                }
            }
        }
    }

    // The number of low byte lanes, from byte 0 up, that `node` writes with
    // constant_serial: lanes of a transpose_split that field_lz literals or
    // conversions lead to.
    static size_t lowConstantLanes(const GraphNode& node)
    {
        const GraphNode* split = lanesOf(node);
        size_t lanes           = 0;
        while (split != nullptr && lanes < split->children.size()
               && split->children[lanes].codec
                       == ZL_StandardTransformID_constant_serial) {
            ++lanes;
        }
        return lanes;
    }

    // Sets `values` to the running sums of `gaps`, each gap at least 1, and
    // keeps `reserve` of the value space free. If the sums overflow, first
    // clear up to 7 high bits of every gap. Then scale the bytes above the
    // `keptLanes` low lanes of every gap down by one factor. Both keep the
    // low lanes, such as constant lanes. The scale can leave a high lane of
    // every gap with one value; varyLanes() fixes the lanes that must vary.
    static bool sumGaps(
            const std::string& gaps,
            size_t width,
            size_t keptLanes,
            uint64_t reserve,
            std::vector<uint64_t>& values)
    {
        const uint64_t mk = widthMask(width);
        if (reserve >= mk || keptLanes > width) {
            return false;
        }
        const uint64_t limit   = mk - reserve;
        const size_t count     = values.size();
        const unsigned lowBits = 8 * static_cast<unsigned>(keptLanes);
        const uint64_t lowMask = widthMask(keptLanes);
        // A zero gap takes one unit above the kept lanes, so that a constant
        // low lane keeps its value.
        const uint64_t oneUp = keptLanes < width ? uint64_t{ 1 } << lowBits : 1;
        const auto sumWithin = [&](auto&& gapAt) {
            for (size_t i = 0; i < count; ++i) {
                uint64_t gap = gapAt(i);
                if (gap == 0) {
                    gap = oneUp;
                }
                if (i == 0) {
                    if (gap > limit) {
                        return false;
                    }
                    values[i] = gap;
                } else if (gap <= limit && values[i - 1] <= limit - gap) {
                    values[i] = values[i - 1] + gap;
                } else {
                    return false;
                }
            }
            return true;
        };
        for (size_t cleared = 0; cleared < 8; ++cleared) {
            const uint64_t keep = mk >> cleared;
            if (sumWithin([&](size_t i) {
                    return eltAt(gaps, i, width) & keep;
                })) {
                return true;
            }
        }
        if (keptLanes >= width) {
            return false;
        }
        if (count > (limit >> lowBits)) {
            return false;
        }
        long double total = 0;
        for (size_t i = 0; i < count; ++i) {
            total += static_cast<long double>(eltAt(gaps, i, width) >> lowBits)
                    + 1;
        }
        const long double factor =
                static_cast<long double>((limit >> lowBits) - count) / total;
        return sumWithin([&](size_t i) {
            const uint64_t gap = eltAt(gaps, i, width);
            const auto high    = static_cast<uint64_t>(
                    static_cast<long double>(gap >> lowBits) * factor);
            return (high << lowBits) | (gap & lowMask);
        });
    }

    // `count` distinct values of the alphabet subtree, in increasing order if
    // `sorted`.
    std::vector<uint64_t>
    alphabet(const GraphNode& child, size_t count, size_t width, bool sorted)
    {
        // The alphabet subtree regenerates distinct values, which rarely
        // repeat, so a field_lz under it finds few matches. Its length also
        // depends on the draw and entropy.
        DepthScope scope{ alphabetDepth_ };
        DepthScope varScope{ variableLengthDepth_ };
        const uint64_t mk = widthMask(width);
        std::vector<uint64_t> values(count);
        if (sorted && child.codec == ZL_StandardTransformID_delta_int
            && !hasBitunpack(child.children.at(0))) {
            // Sum positive gaps from the delta subtree, so that delta sees
            // gaps of that subtree's model.
            const std::string gaps = make(child.children.at(0), count);
            const std::vector<size_t> vary =
                    varyingLanes(child.children[0], width);
            if (sumGaps(gaps,
                        width,
                        lowConstantLanes(child.children[0]),
                        varyReserve(vary),
                        values)) {
                varyLanes(values, width, vary);
                return values;
            }
        }
        const std::string raw = make(child, count);
        for (size_t i = 0; i < count; ++i) {
            values[i] = eltAt(raw, i, width);
        }
        if (sorted) {
            std::sort(values.begin(), values.end());
        }
        std::unordered_set<uint64_t> used;
        used.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            uint64_t v = values[i];
            if (sorted && i > 0 && v <= values[i - 1]) {
                v = values[i - 1] + 1;
            }
            // A sorted alphabet steps to the next free value; an unsorted one
            // draws again, so an alphabet subtree that repeats one value
            // does not cost a scan per entry.
            while (used.count(v & mk) != 0) {
                v = sorted ? v + 1 : rng_();
            }
            values[i] = v & mk;
            used.insert(values[i]);
        }
        if (sorted && !std::is_sorted(values.begin(), values.end())) {
            std::iota(values.begin(), values.end(), uint64_t{ 0 });
        }
        return values;
    }

    std::string tokenized(const GraphNode& node, size_t numElts, bool sorted)
    {
        if (node.children.size() != 2) {
            unsupported(node, "tokenize has 2 outputs");
        }
        const GraphNode& indexNode = node.children[1];
        const size_t size = alphabetSize(node, numElts, indexNode.width);
        if (node.width < 8 && size > (size_t{ 1 } << (8 * node.width))) {
            rejectDraw(
                    node,
                    std::to_string(size) + " distinct values do not fit "
                            + std::to_string(node.width) + "-byte elements");
        }
        std::vector<uint64_t> idx = indices(indexNode, numElts, size);
        if (!sorted) {
            // tokenize_fixed numbers its alphabet in first-occurrence order,
            // so the indices must appear in that order too, or the encoder
            // reorders the alphabet that the alphabet subtree made.
            constexpr uint64_t kUnlabeled = ~uint64_t{ 0 };
            std::vector<uint64_t> label(size, kUnlabeled);
            uint64_t next = 0;
            for (uint64_t& v : idx) {
                if (label[v] == kUnlabeled) {
                    label[v] = next++;
                }
                v = label[v];
            }
        }
        const size_t distinct = 1 + *std::max_element(idx.begin(), idx.end());
        const std::vector<uint64_t> alpha =
                alphabet(node.children[0], distinct, node.width, sorted);
        std::string out(numElts * node.width, '\0');
        for (size_t i = 0; i < numElts; ++i) {
            setElt(out, i, node.width, alpha[idx[i]]);
        }
        return out;
    }

    // True if the stream of `node` reaches constant_serial or constant_fixed
    // through conversions and quantize codecs only, so that every value of
    // the stream must map to the same code.
    static bool endsConstant(const GraphNode& node)
    {
        const GraphNode* at = &node;
        while (!at->stored()) {
            switch (at->codec) {
                case ZL_StandardTransformID_constant_serial:
                case ZL_StandardTransformID_constant_fixed:
                    return true;
                case ZL_StandardTransformID_convert_struct_to_serial:
                case ZL_StandardTransformID_convert_struct_to_num_le:
                case ZL_StandardTransformID_convert_num_to_struct_le:
                case ZL_StandardTransformID_convert_serial_to_num_le:
                case ZL_StandardTransformID_convert_num_to_serial_le:
                case ZL_StandardTransformID_quantize_offsets:
                case ZL_StandardTransformID_quantize_lengths:
                    if (at->children.empty()) {
                        return false;
                    }
                    at = at->children.data();
                    break;
                default:
                    return false;
            }
        }
        return false;
    }

    // The first position where a copy of `plan` can start (see planParse()).
    static size_t earliestCopy(const ParsePlan& plan)
    {
        return plan.fitDistances ? 4
                                 : (size_t{ 2 } << plan.copyOffsetCodes) + 4;
    }

    // A parse whose token count stays below 256 distinct values when the
    // token subtree tokenizes them with 1-byte indices, and spreads over
    // many lengths and offsets for huffman_struct_v2.
    ParsePlan parsePlan(const GraphNode& node, size_t numElts)
    {
        const GraphNode* tokens = &node.children.at(1);
        while (tokens->split && tokens->children.size() == 1) {
            tokens = tokens->children.data();
        }
        ParsePlan plan;
        if (numElts < 64) {
            return plan;
        }
        const auto log2 = static_cast<uint32_t>(std::log2(numElts));
        const bool fewTokens =
                tokens->codec == ZL_StandardTransformID_tokenize_fixed
                && tokens->children.size() == 2
                && tokens->children[1].width == 1;
        const bool manyTokens =
                tokens->codec == ZL_StandardTransformID_huffman_struct_v2;
        // A match longer than the 4-bit length code of its token writes an
        // extra match length. FSE rejects fewer than 2 codes, so a graph that
        // codes the extra match lengths needs long copies.
        const bool longCopies = !storesDirectly(node.children.at(4));
        // Extra match lengths whose codes reach a constant codec need every
        // long copy to have the same length.
        const bool sameLongCopies =
                longCopies && endsConstant(node.children[4]);
        plan.runLength = 3;
        plan.copyLength =
                fewTokens || sameLongCopies ? (longCopies ? 24 : 4) : 2;
        plan.maxCopyLength = fewTokens || sameLongCopies ? 0
                : manyTokens || longCopies               ? 40
                                                         : 16;
        // Copies read from distances that are log-uniform over all that fit
        // before them, unless lz_offset_bits sets the distances.
        plan.copyOffsetCodes = std::min(kMaxOffsetCodes, log2 + 1);
        plan.fitDistances    = true;
        const double avgCopy = plan.maxCopyLength == 0
                ? plan.copyLength
                : (plan.copyLength + plan.maxCopyLength) / 2.0;
        // For 1-byte tokenize_fixed tokens, the hints set a parse of matches
        // of one length. Other token codecs need varied copy
        // lengths, so there the hints set the matched share and the match
        // count, and the copy lengths spread around their mean.
        // A field_lz under a tokenize alphabet takes only its literal share
        // from the hints; the other field_lz hints describe the other
        // field_lz codecs of the frame.
        const bool inAlphabet = alphabetDepth_ > 0;
        const bool hinted     = fewTokens && !inAlphabet;
        // The matched share of the values falls from 80% to 0 as the
        // entropy rises, unless the hints set the literal share: a field_lz
        // under a tokenize alphabet takes lz_alphabet_literal_share, and the
        // others lz_literal_share.
        const std::optional<double> literalShare = inAlphabet
                ? hints_.lzAlphabetLiteralShare
                : hints_.lzLiteralShare;
        const double matched                     = literalShare
                                    ? (1 - *literalShare) * static_cast<double>(numElts)
                                    : 0.8 * (1 - entropy_) * static_cast<double>(numElts);
        if (!hinted || !hints_.lzTokensPerElt) {
            plan.copies = static_cast<uint32_t>(0.8 * matched / avgCopy);
            plan.runs   = static_cast<uint32_t>(0.2 * matched / plan.runLength);
            if (!hinted && !inAlphabet && hints_.lzTokensPerElt
                && plan.maxCopyLength > 0) {
                const double matches = std::max(
                        1.0,
                        *hints_.lzTokensPerElt * static_cast<double>(numElts));
                // A few long copies can carry a large matched share when the
                // hints ask for almost no tokens.
                const size_t minCopyAt = earliestCopy(plan);
                // Copy lengths spread up to twice their mean, so the mean stays
                // at half of the room after the earliest source, and the
                // copies leave room for each other.
                const double room       = numElts > minCopyAt + 2
                              ? static_cast<double>(numElts - minCopyAt - 2)
                              : 0;
                const uint32_t minMatch = node.width == 1 ? 4
                        : node.width == 2                 ? 2
                                                          : 1;
                plan.copyLength         = minMatch;
                // At least 3, the shortest run, and above the minimum match.
                const double longestCopy =
                        std::max<double>({ minMatch + 1.0, 3.0, room / 8 });
                double rest       = matched;
                plan.runLength    = 3;
                plan.maxRunLength = 0;
                if (longCopies) {
                    // Coded extra match lengths need matches longer than the
                    // length code; long runs of varied length carry them, as
                    // for 1-byte tokenize tokens.
                    const auto longRun = static_cast<uint32_t>(
                            minMatch + kMaxMatchLengthCode);
                    plan.runLength    = longRun;
                    plan.maxRunLength = longRun + kLongRunSpread;
                    const double longMean =
                            (plan.runLength
                             + std::max(plan.runLength, plan.maxRunLength))
                            / 2.0;
                    plan.runs = numElts >= longRun + 20
                            ? longRuns(matches, matched, longMean, node)
                            : 0;
                    rest      = std::max(
                            0.0,
                            matched
                                    - static_cast<double>(plan.runs)
                                            * longMean);
                    if (hints_.lzLongMatchShare && plan.runs > 0) {
                        budgetLongMatches(
                                plan,
                                matches,
                                matched,
                                minMatch,
                                numElts,
                                false);
                        return plan;
                    }
                }
                const double copyMatches =
                        std::max(1.0, matches - (longCopies ? plan.runs : 0));
                const double mean = std::clamp(
                        rest
                                / std::max(
                                        1.0,
                                        longCopies ? copyMatches : matches),
                        static_cast<double>(plan.copyLength) + 0.5,
                        longestCopy);
                plan.maxCopyLength = std::max<uint32_t>(
                        plan.copyLength + 1,
                        static_cast<uint32_t>(
                                std::lround(2 * mean - plan.copyLength)));
                if (longCopies) {
                    plan.copies = static_cast<uint32_t>(rest / mean);
                } else {
                    plan.runLength = static_cast<uint32_t>(std::clamp<double>(
                            std::lround(mean), 3, longestCopy));
                    plan.copies    = static_cast<uint32_t>(0.8 * matches);
                    plan.runs      = static_cast<uint32_t>(0.2 * matches);
                }
            }
            // A short stream has no room for the longest copy after its
            // earliest source.
            const size_t minCopyAt = earliestCopy(plan);
            if (numElts < minCopyAt
                        + std::max(plan.copyLength, plan.maxCopyLength) + 2) {
                plan.copies = 0;
            }
            return plan;
        }
        // One field_lz sequence per match: the token count sets the number of
        // matches, and the matched share sets their mean length. A 1-byte
        // token alphabet keeps one match length, so that the tokens stay
        // below 256 distinct values. A match longer than the 4-bit length
        // code writes an extra match length, so the length stays within the
        // code unless the extra match lengths are stored. The length also
        // leaves room for one copy after its earliest source.
        const uint32_t minMatch = node.width == 1 ? 4 : node.width == 2 ? 2 : 1;
        const size_t minCopyAt  = earliestCopy(plan);
        size_t longest = numElts > minCopyAt + 2 ? numElts - minCopyAt - 2 : 0;
        if (!storesDirectly(node.children[4])) {
            longest = std::min<size_t>(
                    longest, minMatch + kMaxMatchLengthCode - 1);
        }
        if (longest < minMatch) {
            plan.copies = 0;
            plan.runs   = 0;
            return plan;
        }
        const double matches = std::max(
                1.0, *hints_.lzTokensPerElt * static_cast<double>(numElts));
        if (longCopies) {
            // Coded extra match lengths need matches longer than the 4-bit
            // length code. Long runs carry them (see longRuns()), and copies
            // of one short length carry the other matches, so that the
            // tokens keep 2 match length codes. The long runs vary their
            // lengths unless a constant codec takes the extra match lengths.
            // Short runs would sit next to each other between single
            // literals, which field_lz merges.
            const auto longRun =
                    static_cast<uint32_t>(minMatch + kMaxMatchLengthCode);
            plan.runLength    = longRun;
            plan.maxRunLength = sameLongCopies ? 0 : longRun + kLongRunSpread;
            const size_t longestRun =
                    std::max(plan.runLength, plan.maxRunLength);
            const double longMean = (plan.runLength + longestRun) / 2.0;
            plan.runs             = numElts >= longestRun + 4
                                ? longRuns(matches, matched, longMean, node)
                                : 0;
            if (hints_.lzLongMatchShare && plan.runs > 0) {
                budgetLongMatches(
                        plan, matches, matched, minMatch, numElts, true);
                return plan;
            }
            const double rest = std::max(
                    0.0, matched - static_cast<double>(plan.runs) * longMean);
            // Copy lengths take the two whole lengths around their mean.
            const double meanCopy = std::clamp<double>(
                    rest
                            / std::max(
                                    1.0,
                                    matches - static_cast<double>(plan.runs)),
                    minMatch,
                    static_cast<double>(std::min<size_t>(
                            longest, minMatch + kMaxMatchLengthCode - 1)));
            plan.copyLength       = static_cast<uint32_t>(meanCopy);
            plan.maxCopyLength    = meanCopy - plan.copyLength > 0.25
                            && plan.copyLength + 1 <= longest
                       ? plan.copyLength + 1
                       : 0;
            const double copyMean = plan.maxCopyLength == 0
                    ? plan.copyLength
                    : plan.copyLength + 0.5;
            plan.copies = static_cast<uint32_t>(std::lround(rest / copyMean));
            return plan;
        }
        const auto length  = static_cast<uint32_t>(std::clamp<double>(
                std::lround(matched / matches),
                minMatch,
                static_cast<double>(longest)));
        plan.runLength     = length;
        plan.copyLength    = length;
        plan.maxCopyLength = 0;
        // A capped length keeps the matched share and makes more matches
        // than the token hint asks for. One fifth of the matches are runs.
        const auto total = static_cast<uint32_t>(std::lround(matched / length));
        plan.runs        = total / 5;
        plan.copies      = total - plan.runs;
        return plan;
    }

    // Splits the token budget of `matches` field_lz matches between
    // `plan.runs` long runs, which write the extra match lengths, and copies,
    // which stay within the 4-bit match length code, so that the parse keeps
    // the hinted token count and long-match share. The copies take the mean
    // length that leaves each long run at least its shortest length, and the
    // long runs take the matched values that remain, as far as the stream
    // holds them. With `twoLengths`, the copies take the two whole lengths
    // around their mean, so that 1-byte token codes stay few; otherwise their
    // lengths spread evenly from minMatch.
    void budgetLongMatches(
            ParsePlan& plan,
            double matches,
            double matched,
            uint32_t minMatch,
            size_t numElts,
            bool twoLengths) const
    {
        const bool oneRunLength = plan.maxRunLength == 0;
        const double spread     = oneRunLength ? 0 : kLongRunSpread;
        const double shortest   = minMatch + kMaxMatchLengthCode + spread / 2;
        const double copies = std::max(0.0, std::round(matches) - plan.runs);
        // The longest copy without an extra match length.
        const double copyTop  = minMatch + kMaxMatchLengthCode - 1.0;
        const double copyMean = copies == 0
                ? 0
                : std::clamp(
                          (matched - plan.runs * shortest) / copies,
                          static_cast<double>(minMatch),
                          twoLengths ? copyTop : (minMatch + copyTop) / 2);
        // The longest run, twice the mean, must fit the stream.
        const double longestRun =
                std::max(shortest, static_cast<double>(numElts) / 4);
        const double runMean = std::clamp(
                (matched - copies * copyMean) / plan.runs,
                shortest,
                longestRun);
        // Varied run lengths spread evenly from the shortest one with an extra
        // match length, so that their extra match lengths take several
        // quantize_lengths codes; one code would leave FSE a constant stream.
        const auto longRun = minMatch + kMaxMatchLengthCode;
        plan.runLength     = oneRunLength
                    ? static_cast<uint32_t>(std::lround(runMean))
                    : longRun;
        plan.maxRunLength  = oneRunLength
                 ? 0
                 : static_cast<uint32_t>(std::lround(2 * runMean - longRun));
        plan.copies        = static_cast<uint32_t>(copies);
        if (twoLengths) {
            plan.copyLength    = static_cast<uint32_t>(copyMean);
            plan.maxCopyLength = copyMean - plan.copyLength > 0.25
                            && plan.copyLength + 1 <= copyTop
                    ? plan.copyLength + 1
                    : 0;
        } else {
            plan.copyLength    = minMatch;
            plan.maxCopyLength = static_cast<uint32_t>(std::clamp<double>(
                    std::lround(2 * copyMean - minMatch),
                    minMatch + 1,
                    copyTop));
        }
    }

    // How many long runs carry the extra match lengths of `node`: the share
    // of the matches that lz_long_match_share sets, no more than the matched
    // values hold, or without the hint, runs that take a fifth of the matched
    // values, as runs do in the default model. A coded stream gets at least 2
    // lengths, because FSE rejects one code, and a constant codec at least 1.
    uint32_t longRuns(
            double matches,
            double matched,
            double longMean,
            const GraphNode& node) const
    {
        double runs = hints_.lzLongMatchShare
                ? std::min(
                          std::round(*hints_.lzLongMatchShare * matches),
                          std::floor(matched / longMean))
                : std::round(0.2 * matched / longMean);
        runs = std::max(runs, endsConstant(node.children[4]) ? 1.0 : 2.0);
        return static_cast<uint32_t>(runs);
    }

    // The offset codes whose copies have about `bits` mean bits. A copy
    // distance in [2^c, 2^(c+1)) has c + 1 bits, c is uniform below the
    // codes that fit before the copy (see ParsePlan::fitDistances), and
    // copies start anywhere in the stream, so short streams cap the mean.
    uint32_t offsetCodesFor(double bits, size_t numElts)
    {
        const auto key = std::make_pair(std::lround(bits * 1000), numElts);
        if (const auto it = offsetCodes_.find(key); it != offsetCodes_.end()) {
            return it->second;
        }
        // The largest code that fits before each of up to 256 sampled
        // copy positions.
        std::vector<uint32_t> fits;
        for (size_t at = 4; at < numElts;
             at += std::max<size_t>(1, numElts / 256)) {
            uint32_t fit = 0;
            while (fit + 1 < kMaxOffsetCodes
                   && (size_t{ 2 } << (fit + 1)) - 1 <= at) {
                ++fit;
            }
            fits.push_back(fit);
        }
        const auto meanBits = [&](uint32_t codes) {
            double sum = 0;
            for (const uint32_t fit : fits) {
                sum += (std::min(codes, fit + 1) + 1) / 2.0;
            }
            return fits.empty() ? 1.0 : sum / static_cast<double>(fits.size());
        };
        // One code makes every distance 1, which repeats a value instead of
        // making a copy, so the search starts at 2.
        uint32_t best = 2;
        for (uint32_t codes = 3; codes <= kMaxOffsetCodes; ++codes) {
            if (std::abs(meanBits(codes) - bits)
                < std::abs(meanBits(best) - bits)) {
                best = codes;
            }
        }
        offsetCodes_.emplace(key, best);
        return best;
    }

    // True if field_lz writes the stream of `node` as it is: stored, or
    // converted to serial and stored.
    static bool storesDirectly(const GraphNode& node)
    {
        return node.stored()
                || (node.codec
                            == ZL_StandardTransformID_convert_num_to_serial_le
                    && node.children.size() == 1 && node.children[0].stored());
    }

    // True if the stream of `node` reaches its constant codec through
    // quantize_lengths.
    static bool quantizedLengths(const GraphNode& node)
    {
        for (const GraphNode* at = &node;
             !at->stored() && !at->children.empty();
             at = at->children.data()) {
            if (at->codec == ZL_StandardTransformID_quantize_lengths) {
                return true;
            }
        }
        return false;
    }

    // Rewrites `slots` so that every literal run that a match follows is
    // at most kShortLiteralRun long or exactly `runLength` long, and up to
    // kConstantLiteralRuns runs have that length, if the parse has matches at
    // runLength + breakLength + 1 or later. A run of
    // repeats breaks a longer literal run. field_lz then writes one
    // extra literal length value, as a constant codec needs. field_lz writes
    // the literals after the last match without a token, so that run can stay.
    std::vector<size_t> equalLongLiteralRuns(
            std::vector<ParseSlot>& slots,
            size_t width,
            size_t runLength)
    {
        // A parse with no site for a planted run keeps its slots.
        const std::vector<ParseSlot> original = slots;
        const size_t breakLength = std::max<size_t>(2, (4 + width - 1) / width);
        const size_t n           = slots.size();
        size_t start             = 0;
        for (size_t i = 0; i <= n; ++i) {
            if (i < n && slots[i] == ParseSlot::literal) {
                continue;
            }
            // Repeats after at most kShortLiteralRun literals, ending before
            // the match at i. field_lz can shift a run boundary by a value or
            // two when it misses or finds a match, so the pieces stay well
            // below 15.
            size_t s = start;
            while (i < n && i - s > kShortLiteralRun) {
                const size_t at =
                        std::min(s + kShortLiteralRun, i - breakLength);
                std::fill_n(slots.begin() + at, breakLength, ParseSlot::repeat);
                s = at + breakLength;
            }
            start = i + 1;
        }
        // Before up to kConstantLiteralRuns random matches, a run of repeats
        // and then exactly runLength literals. The run of repeats
        // starts where a literal or a span starts, after a slot that is not a
        // repeat, so no copy or run shrinks below field_lz's minimum match and
        // no run grows long enough to write an extra match length. More than
        // one planted run keeps a value when field_lz finds a match inside one
        // of them.
        const size_t span     = runLength + breakLength;
        const auto cleanStart = [&](size_t at) {
            const ParseSlot s    = slots[at];
            const bool spanStart = s == ParseSlot::literal
                    || s == ParseSlot::copyStart
                    || (s == ParseSlot::repeat
                        && slots[at - 1] != ParseSlot::repeat);
            return spanStart && slots[at - 1] != ParseSlot::repeat;
        };
        std::vector<size_t> starts;
        for (size_t i = span + 1; i < n; ++i) {
            if (slots[i] != ParseSlot::literal
                && slots[i] != ParseSlot::copyRest
                && (slots[i] != ParseSlot::repeat
                    || slots[i - 1] != ParseSlot::repeat)
                && cleanStart(i - span)) {
                starts.push_back(i);
            }
        }
        if (starts.empty()) {
            slots = original;
            return {};
        }
        std::shuffle(starts.begin(), starts.end(), rng_);
        std::vector<size_t> planted;
        for (const size_t at : starts) {
            if (planted.size() == kConstantLiteralRuns) {
                break;
            }
            const bool apart =
                    std::all_of(planted.begin(), planted.end(), [&](size_t p) {
                        return (at > p ? at - p : p - at) > 4 * span;
                    });
            if (!apart) {
                continue;
            }
            std::fill(
                    slots.begin() + (at - span),
                    slots.begin() + (at - runLength),
                    ParseSlot::repeat);
            std::fill(
                    slots.begin() + (at - runLength),
                    slots.begin() + at,
                    ParseSlot::literal);
            planted.push_back(at);
        }
        return planted;
    }

    // Makes slots [at, at + length) literal. A copy that the range cuts
    // turns literal as a whole, so that no copy loses its start or its
    // length.
    static void
    literalRun(std::vector<ParseSlot>& slots, size_t at, size_t length)
    {
        size_t begin = at;
        size_t end   = std::min(slots.size(), at + length);
        while (begin > 0 && slots[begin] == ParseSlot::copyRest) {
            --begin;
        }
        while (end < slots.size() && slots[end] == ParseSlot::copyRest) {
            ++end;
        }
        std::fill(
                slots.begin() + begin, slots.begin() + end, ParseSlot::literal);
    }

    std::string fieldLz(const GraphNode& node, size_t numElts)
    {
        if (node.children.size() != 5) {
            unsupported(node, "field_lz has 5 outputs");
        }
        const size_t w = node.width;
        ParsePlan plan = parsePlan(node, numElts);
        // A hinted literal share can ask for denser matches than random
        // placement reaches.
        plan.packed = hints_.lzLiteralShare.has_value() && alphabetDepth_ == 0;
        plan.trackOffsets =
                hints_.lzOffsetShare.has_value() && alphabetDepth_ == 0;
        if (hints_.lzOffsetBits && plan.copyOffsetCodes > 0
            && alphabetDepth_ == 0) {
            plan.copyOffsetCodes =
                    offsetCodesFor(*hints_.lzOffsetBits, numElts);
            plan.fitDistances = true;
        }
        if (hints_.lzOffsetShare && plan.copies > 0 && alphabetDepth_ == 0) {
            // Runs repeat the previous value, so field_lz codes them with a
            // repeat offset. Copies that reuse the previous copy's distance
            // add repeat offsets until new offsets make up the hinted share
            // of the matches.
            // field_lz finds some planned matches at other distances, which
            // adds new offsets; the profile corrects the hint for that per
            // row (see makeProfileFrames()).
            const double target  = *hints_.lzOffsetShare;
            const double matches = static_cast<double>(plan.runs) + plan.copies;
            plan.reuseShare =
                    std::clamp(1 - target * matches / plan.copies, 0.0, 1.0);
            // A coded offset stream needs a few new offsets: FSE rejects
            // fewer than 2 symbols, and Huffman a constant stream.
            if (!storesDirectly(node.children[2])) {
                plan.reuseShare = std::min(
                        plan.reuseShare,
                        1 - std::min(1.0, kCodedOffsets / plan.copies));
            }
        }
        std::vector<ParseSlot> slots = planParse(plan, numElts, rng_);
        // Coded extra literal lengths need literal runs longer than the 4-bit
        // literal length code, of at least 2 lengths, because FSE rejects one
        // code. A dense parse leaves few such runs, so 8 runs of varied
        // length replace planned matches.
        const GraphNode& extraLiterals = node.children[3];
        // Literals of planted literal runs, which must not repeat earlier
        // values, or field_lz finds a match inside the run.
        std::vector<bool> fresh(numElts, false);
        if (!storesDirectly(extraLiterals) && !endsConstant(extraLiterals)
            && numElts >= 4096) {
            for (size_t k = 0; k < 8; ++k) {
                const size_t length = 16 + 8 * k + uniformBelow(rng_, 8);
                literalRun(slots, uniformBelow(rng_, numElts - length), length);
            }
        }
        if (!storesDirectly(extraLiterals) && endsConstant(extraLiterals)
            && numElts >= 64) {
            const size_t runLength = quantizedLengths(extraLiterals)
                    ? kQuantizedLiteralRun
                    : kConstantLiteralRun;
            for (const size_t at : equalLongLiteralRuns(slots, w, runLength)) {
                std::fill_n(fresh.begin() + (at - runLength), runLength, true);
            }
        }
        const size_t numLiterals = static_cast<size_t>(
                std::count(slots.begin(), slots.end(), ParseSlot::literal));
        std::string literals;
        if (numElts >= 64) {
            DepthScope varScope{ variableLengthDepth_ };
            literals = make(node.children[0], numLiterals);
        } else {
            literals = make(node.children[0], numLiterals);
        }
        size_t next = 0;
        // field_lz's minimum match, in values.
        const size_t gram = w == 1 ? 4 : w == 2 ? 2 : 1;
        std::unordered_set<uint64_t> grams;
        size_t indexed = 0;
        const auto gramKey =
                [&](const std::vector<uint64_t>& v, size_t end, uint64_t last) {
                    uint64_t h = last;
                    for (size_t k = 1; k < gram; ++k) {
                        h = h * 0x9E3779B97F4A7C15ULL + v[end - k];
                    }
                    return h;
                };
        const auto nextLiteral = [&](const std::vector<uint64_t>& sofar) {
            const size_t i = sofar.size();
            if (fresh[i] && i + 1 >= gram) {
                for (; indexed < i; ++indexed) {
                    if (indexed + 1 >= gram) {
                        grams.insert(gramKey(sofar, indexed, sofar[indexed]));
                    }
                }
                // The first of the next 16 literals that makes no earlier
                // n-gram moves to the front.
                const size_t last = std::min(next + 16, numLiterals);
                for (size_t k = next; k < last; ++k) {
                    if (grams.count(gramKey(sofar, i, eltAt(literals, k, w)))
                        == 0) {
                        if (k != next) {
                            std::swap_ranges(
                                    literals.begin() + next * w,
                                    literals.begin() + (next + 1) * w,
                                    literals.begin() + k * w);
                        }
                        break;
                    }
                }
            }
            return eltAt(literals, next++, w);
        };
        const std::vector<uint64_t> values =
                fillParse<uint64_t>(plan, slots, rng_, nextLiteral);
        std::string out(numElts * w, '\0');
        for (size_t i = 0; i < numElts; ++i) {
            setElt(out, i, w, values[i]);
        }
        return out;
    }

    // range_pack subtracts the minimum, so the input is the child's values
    // plus a base that keeps them inside the element width.
    std::string
    rangePacked(const GraphNode& node, size_t numElts, uint64_t valueLimit)
    {
        const GraphNode& child = node.children.at(0);
        if (child.width > node.width) {
            unsupported(node, "range_pack cannot widen its values");
        }
        const uint64_t limit = std::min(widthMask(node.width), valueLimit);
        const uint64_t packedLimit = std::min(widthMask(child.width), limit);
        if (child.width > 1 && packedLimit < widthMask(child.width / 2) + 1) {
            unsupported(node, "range_pack width exceeds parent range");
        }
        std::string packed = make(child, numElts, packedLimit);
        if (packedLimit < widthMask(child.width)) {
            for (size_t i = 0; i < numElts; ++i) {
                const uint64_t v = eltAt(packed, i, child.width);
                if (v > packedLimit) {
                    setElt(packed, i, child.width, v % (packedLimit + 1));
                }
            }
        }
        // range_pack picks its output width from the range of the values,
        // so the range must need more than half of the child width. One
        // value that is not the minimum moves up, or one that is not the
        // maximum moves down, so that the range reaches that size.
        if (child.width > 1 && numElts > 1) {
            uint64_t low = packedLimit, high = 0;
            size_t lowAt = 0, highAt = 0;
            for (size_t i = 0; i < numElts; ++i) {
                const uint64_t v = eltAt(packed, i, child.width);
                if (v < low) {
                    low   = v;
                    lowAt = i;
                }
                if (v >= high) {
                    high   = v;
                    highAt = i;
                }
            }
            const uint64_t need = widthMask(child.width / 2) + 1;
            if (high - low < need) {
                if (low <= packedLimit - need) {
                    setElt(packed, lowAt == 0 ? 1 : 0, child.width, low + need);
                } else if (high >= need) {
                    setElt(packed,
                           highAt == 0 ? 1 : 0,
                           child.width,
                           high - need);
                } else {
                    setElt(packed, 0, child.width, 0);
                    setElt(packed, 1, child.width, need);
                }
            }
        }
        const uint64_t room = limit - packedLimit;
        const uint64_t base = room == 0 ? 0 : rng_() % (room + 1);
        std::string out(numElts * node.width, '\0');
        for (size_t i = 0; i < numElts; ++i) {
            setElt(out, i, node.width, base + eltAt(packed, i, child.width));
        }
        return out;
    }

    std::string constant(const GraphNode& node, size_t numElts)
    {
        const uint64_t value = rng_() & widthMask(node.width);
        std::string out(numElts * node.width, '\0');
        for (size_t i = 0; i < numElts; ++i) {
            setElt(out, i, node.width, value);
        }
        return out;
    }

    // Bytes in 8-byte windows that zstd can find (see WindowBytes), with
    // `patternShare` of the windows from repeated patterns.
    static std::string
    windowed(size_t bytes, double patternShare, std::mt19937_64& rng)
    {
        WindowBytes window;
        window.drawCommon(rng);
        window.drawPatterns(rng, 0.5);
        std::string out(bytes, '\0');
        for (char& c : out) {
            c = static_cast<char>(window.next(rng, patternShare, 0.5));
        }
        return out;
    }

    // zstd's output bytes for `bytes`, at the compression level of the
    // frames. The OpenZL frame around the zstd stream is not counted.
    static double zstdBytes(const std::string& bytes)
    {
        const NimbleCompressParams params;
        const auto frameBytes = [&](bool zstdCodec) {
            openzl::Compressor compressor;
            compressor.setParameter(
                    openzl::CParam::CompressionLevel, params.compressionLevel);
            const openzl::GraphID graph =
                    zstdCodec ? zstd(compressor) : store();
            return static_cast<double>(
                    makeFrameWithGraph(
                            compressor,
                            graph,
                            openzl::Input::refSerial(
                                    bytes.data(), bytes.size()),
                            params.formatVersion)
                            .size());
        };
        return frameBytes(true) - (frameBytes(false) - bytes.size());
    }

    // Windowed bytes whose zstd ratio on the first 128 KiB is about `ratio`.
    // The pattern share falls as the ratio rises, so a bisection finds it.
    std::string fittedWindowed(size_t bytes, double ratio)
    {
        const size_t sample = std::min<size_t>(bytes, 128 * 1024);
        const auto key      = std::make_pair(sample, ratio);
        if (const auto it = patternShareFit_.find(key);
            it != patternShareFit_.end()) {
            return windowed(bytes, it->second, rng_);
        }
        double low  = 0;
        double high = 1;
        for (int step = 0; step < 7 && sample > 0; ++step) {
            const double mid = (low + high) / 2;
            std::mt19937_64 trial{ rng_ };
            const std::string data = windowed(sample, mid, trial);
            if (zstdBytes(data) / static_cast<double>(sample) > ratio) {
                low = mid;
            } else {
                high = mid;
            }
        }
        patternShareFit_[key] = (low + high) / 2;
        return windowed(bytes, (low + high) / 2, rng_);
    }

    // The shape of a zstd stream that sequences() makes.
    struct SequenceShape {
        // Copies per KiB, and the share of bytes in literals.
        double seqsPerKb    = 0;
        double literalShare = 0;
        // Shares of copies that reuse the previous offset, and that read from
        // fewer than 16 bytes back.
        double repShare  = 0;
        double nearShare = 0;
        // Shares of copies of 4 to 7 bytes (below 0: not set) and of 32
        // bytes or more, and share of copied bytes in the near copies.
        double shortShare    = -1;
        double longShare     = -1;
        double nearByteShare = 0;
        // The chance that a literal byte is one of `commonValues` common
        // values, and how many there are.
        double commonShare  = 0.5;
        size_t commonValues = 256;
    };

    // Literals and copies of earlier bytes in `shape`. Copies take 4 to 7
    // bytes, 8 to 31, or 32 or more with a geometric tail. The shape's short
    // and long shares set the first and last, and the rest take 8 to 31.
    // Without them, the shares follow from the mean copy length. Mid copies
    // take 8 to 15 bytes twice as often as 16 to 31, a chosen split. A near
    // copy stretches its length so that the near copies take their share of the
    // copied bytes. A copy that is neither repeated nor near reads from a
    // log-uniform distance back. The GPU zstd decoder takes slower paths for
    // near offsets and long copies, so these shares set much of its time.
    static std::string
    sequences(size_t bytes, const SequenceShape& shape, std::mt19937_64& rng)
    {
        constexpr size_t kMinMatch    = 4;
        constexpr size_t kNearOffsets = 15;
        constexpr double kShortMean   = 5.5;
        constexpr double kMidMean     = 15.5;
        // The common values are distinct: a random subset of the 256 byte
        // values.
        std::vector<uint8_t> common(256);
        std::iota(common.begin(), common.end(), uint8_t{ 0 });
        std::shuffle(common.begin(), common.end(), rng);
        common.resize(std::clamp<size_t>(shape.commonValues, 1, 256));
        // A stream with no sequences is literals only; one copy per 64 KiB
        // keeps it close.
        const double seqsPerKb    = std::max(shape.seqsPerKb, 1.0 / 64);
        const double meanLiterals = shape.literalShare * 1024 / seqsPerKb;
        const double meanMatch    = std::max<double>(
                kMinMatch, (1 - shape.literalShare) * 1024 / seqsPerKb);
        // The shares follow the hints that are set. Without a long share,
        // copies longer than the mid band carry the part of the mean that mid
        // copies cannot, at twice the mean length. A hinted long share keeps
        // its copies at 32 bytes or more and takes the bytes that short and
        // mid copies leave. Without a short share, the short and mid shares
        // give the rest of the mean. Hinted shares win over the mean when
        // both cannot hold.
        const bool hintedLong  = shape.longShare >= 0;
        const bool hintedShort = shape.shortShare >= 0;
        double longShare       = hintedLong ? std::min(shape.longShare, 1.0)
                      : meanMatch > kMidMean
                      ? (meanMatch - kMidMean) / (2 * meanMatch - kMidMean)
                      : 0;
        double longMean   = hintedLong ? 32.0 : std::max(32.0, 2 * meanMatch);
        double shortShare = 0;
        if (hintedShort) {
            shortShare = std::min(shape.shortShare, 1 - longShare);
        } else if (longShare < 1) {
            const double target = std::clamp(
                    (meanMatch - longShare * longMean) / (1 - longShare),
                    kShortMean,
                    kMidMean);
            shortShare = (1 - longShare) * (kMidMean - target)
                    / (kMidMean - kShortMean);
        }
        const double midShare = std::max(0.0, 1 - shortShare - longShare);
        if (longShare > 0) {
            longMean = std::max(
                    32.0,
                    (meanMatch - shortShare * kShortMean - midShare * kMidMean)
                            / longShare);
        }
        const double nearStretch =
                shape.nearShare > 0 && shape.nearByteShare > 0
                ? std::clamp(shape.nearByteShare / shape.nearShare, 1.0, 16.0)
                : 1;
        std::discrete_distribution<int> lengthClass{ shortShare,
                                                     midShare,
                                                     longShare };
        auto longTail         = geometricWithMean(longMean - 32);
        const auto drawLength = [&] {
            switch (lengthClass(rng)) {
                case 0:
                    return kMinMatch + uniformBelow(rng, 4);
                case 1:
                    return chance(rng, 2.0 / 3) ? 8 + uniformBelow(rng, 8)
                                                : 16 + uniformBelow(rng, 16);
                default:
                    return size_t{ 32 } + longTail(rng);
            }
        };
        auto literalRun = geometricWithMean(meanLiterals);
        std::bernoulli_distribution isCommon{ shape.commonShare };
        std::uniform_real_distribution<double> unit{ 0, 1 };
        std::string out;
        out.reserve(bytes);
        size_t lastOffset = 0;
        while (out.size() < bytes) {
            for (size_t n = literalRun(rng); n > 0 && out.size() < bytes; --n) {
                out.push_back(
                        static_cast<char>(
                                isCommon(rng) ? common[rng() % common.size()]
                                              : static_cast<uint8_t>(rng())));
            }
            if (out.size() >= bytes) {
                break;
            }
            if (out.size() < 2 * kNearOffsets) {
                out.push_back(static_cast<char>(rng()));
                continue;
            }
            const double kind = unit(rng);
            size_t offset     = 0;
            if (kind < shape.repShare && lastOffset != 0
                && lastOffset <= out.size()) {
                offset = lastOffset;
            } else if (kind < shape.repShare + shape.nearShare) {
                offset = 1 + uniformBelow(rng, kNearOffsets);
            } else {
                const double lo = std::log(16.0);
                const double hi = std::log(static_cast<double>(out.size()));
                offset          = std::min(
                        out.size(),
                        static_cast<size_t>(
                                std::exp(lo + (hi - lo) * unit(rng))));
            }
            const bool near = offset < 16 && offset != lastOffset;
            lastOffset      = offset;
            size_t length   = drawLength();
            if (near) {
                length = static_cast<size_t>(
                        std::lround(static_cast<double>(length) * nearStretch));
            }
            for (size_t n = length; n > 0 && out.size() < bytes; --n) {
                out.push_back(out[out.size() - offset]);
            }
        }
        return out;
    }

    // sequences() at the hinted shape, with the literal skew whose zstd ratio
    // on the first 128 KiB is about the hinted ratio. With
    // zstd_literal_alphabet_share, the skew is the share of literals that
    // come from the common values; without it, every literal is common and
    // the skew is how many common values there are. A larger skew compresses
    // better, so a bisection finds it.
    std::string fittedSequences(size_t bytes)
    {
        SequenceShape shape{ .seqsPerKb    = *hints_.zstdSeqsPerKb,
                             .literalShare = *hints_.zstdLiteralShare,
                             .repShare     = hints_.zstdRepShare.value_or(0),
                             .nearShare    = hints_.zstdNearShare.value_or(0),
                             .shortShare   = hints_.zstdShortShare.value_or(-1),
                             .longShare    = hints_.zstdLongShare.value_or(-1),
                             .nearByteShare =
                                     hints_.zstdNearByteShare.value_or(0) };
        const bool hintedAlphabet = hints_.zstdLiteralAlphabetShare.has_value();
        if (hintedAlphabet) {
            shape.commonValues = static_cast<size_t>(std::clamp<long>(
                    std::lround(*hints_.zstdLiteralAlphabetShare * 256),
                    1,
                    256));
        }
        const auto setSkew = [&](double skew) {
            if (hintedAlphabet) {
                shape.commonShare = skew;
            } else {
                shape.commonShare  = 1;
                shape.commonValues = static_cast<size_t>(std::clamp<long>(
                        std::lround(std::exp2(8 * (1 - skew))), 1, 256));
            }
        };
        // Without a ratio to fit, every literal comes from the hinted
        // alphabet, or from all 256 values.
        if (!hints_.zstdRatio) {
            shape.commonShare = 1;
            return sequences(bytes, shape, rng_);
        }
        const size_t sample = std::min<size_t>(bytes, 128 * 1024);
        // The streams of one frame with one sample size share the fit, such
        // as the 32 KiB blocks of a split.
        if (const auto it = skewFit_.find(sample); it != skewFit_.end()) {
            setSkew(it->second);
        } else {
            double low  = 0;
            double high = 1;
            for (int step = 0; step < 7 && sample > 0; ++step) {
                setSkew((low + high) / 2);
                std::mt19937_64 trial{ rng_ };
                const std::string data = sequences(sample, shape, trial);
                (zstdBytes(data) / static_cast<double>(sample)
                                 > *hints_.zstdRatio
                         ? low
                         : high)       = (low + high) / 2;
            }
            setSkew((low + high) / 2);
            skewFit_[sample] = (low + high) / 2;
        }
        return sequences(bytes, shape, rng_);
    }

    // Shannon entropy in bits of `symbols` values with Zipf weights.
    static double zipfBits(size_t symbols, double exponent)
    {
        double total = 0;
        for (size_t k = 1; k <= symbols; ++k) {
            total += std::pow(static_cast<double>(k), -exponent);
        }
        double bits = 0;
        for (size_t k = 1; k <= symbols; ++k) {
            const double p =
                    std::pow(static_cast<double>(k), -exponent) / total;
            bits -= p * std::log2(p);
        }
        return bits;
    }

    // Symbols for an FSE or Huffman codec. A hinted alphabet share sets the
    // number of distinct values, and a hinted ratio sets the Zipf skew whose
    // entropy is that share of the input bits. Without hints, `symbols`
    // values take weight 1/k.
    std::string entropyCoded(
            size_t numElts,
            size_t width,
            size_t symbols,
            const std::optional<double>& ratio,
            const std::optional<double>& alphabetShare)
    {
        const uint64_t values =
                width >= 8 ? ~uint64_t{ 0 } : widthMask(width) + 1;
        const size_t most =
                std::min<uint64_t>(values, std::max<size_t>(numElts, 2));
        if (alphabetShare) {
            symbols = std::clamp<size_t>(
                    static_cast<size_t>(std::lround(
                            *alphabetShare * static_cast<double>(numElts))),
                    2,
                    std::max<size_t>(2, most));
        }
        double exponent = 1;
        if (ratio) {
            const double bits = *ratio * 8.0 * static_cast<double>(width);
            const size_t n    = std::min<size_t>(symbols, most);
            const auto key    = std::make_pair(n, bits);
            if (const auto it = exponentFit_.find(key);
                it != exponentFit_.end()) {
                exponent = it->second;
            } else {
                double low  = 0;
                double high = 8;
                for (int step = 0; step < 30; ++step) {
                    const double mid                       = (low + high) / 2;
                    (zipfBits(n, mid) > bits ? low : high) = mid;
                }
                exponent          = (low + high) / 2;
                exponentFit_[key] = exponent;
            }
        }
        return skewed(
                numElts, width, std::min<size_t>(symbols, most), exponent);
    }

    // Elements from `symbols` distinct values, with weight 1/k^exponent for
    // the k-th.
    std::string
    skewed(size_t numElts, size_t width, size_t symbols, double exponent = 1)
    {
        const uint64_t mk = widthMask(width);
        symbols           = static_cast<size_t>(
                std::min<uint64_t>(symbols, width >= 8 ? mk : mk + 1));
        std::vector<uint64_t> table(symbols);
        std::unordered_set<uint64_t> used;
        for (uint64_t& v : table) {
            do {
                v = rng_() & mk;
            } while (used.count(v) != 0);
            used.insert(v);
        }
        auto zipf = zipfDistribution<size_t>(symbols, exponent);
        std::string out(numElts * width, '\0');
        bool varies        = false;
        size_t firstSymbol = 0;
        for (size_t i = 0; i < numElts; ++i) {
            const size_t k = zipf(rng_);
            if (i == 0) {
                firstSymbol = k;
            }
            varies |= k != firstSymbol;
            setElt(out, i, width, table[k]);
        }
        // FSE and Huffman reject a stream of one value, which a steep skew
        // can draw.
        if (!varies && numElts > 1 && symbols > 1) {
            setElt(out,
                   uniformBelow(rng_, numElts),
                   width,
                   table[firstSymbol == 0 ? 1 : 0]);
        }
        return out;
    }

    // Bytes drawn uniformly from `symbols` distinct values.
    std::string flat(size_t bytes, size_t symbols)
    {
        std::vector<uint8_t> all(256);
        std::iota(all.begin(), all.end(), uint8_t{ 0 });
        std::shuffle(all.begin(), all.end(), rng_);
        std::string out(bytes, '\0');
        for (char& c : out) {
            c = static_cast<char>(all[uniformBelow(rng_, symbols)]);
        }
        return out;
    }

    // Values below 2^bits, where the bit count grows with the entropy.
    std::string narrow(size_t numElts, size_t width)
    {
        const size_t bits = scaled(entropy_, 1, 8 * width);
        const uint64_t mk =
                bits >= 64 ? ~uint64_t{ 0 } : (uint64_t{ 1 } << bits) - 1;
        std::string out(numElts * width, '\0');
        for (size_t i = 0; i < numElts; ++i) {
            setElt(out, i, width, rng_() & mk);
        }
        return out;
    }

    // Fits that the streams of one frame share (see fittedSequences(),
    // fittedWindowed() and entropyCoded()).
    std::map<size_t, double> skewFit_;
    std::map<std::pair<size_t, double>, double> patternShareFit_;
    std::map<std::pair<size_t, double>, double> exponentFit_;
    double entropy_;
    size_t maxIntermediateBytes_;
    // How many alphabet() calls the current subtree is inside.
    int alphabetDepth_ = 0;
    // How many draw-dependent-length producers (tokenize alphabet, field_lz)
    // the current subtree is inside.
    int variableLengthDepth_ = 0;
    // offsetCodesFor() results by (1000 * bits, stream length).
    std::map<std::pair<long, size_t>, uint32_t> offsetCodes_;
    std::mt19937_64& rng_;
    const GraphHints& hints_;
};

bool isLeafModelCodec(uint32_t codec)
{
    switch (codec) {
        case ZL_StandardTransformID_lz4:
        case ZL_StandardTransformID_zstd:
        case ZL_StandardTransformID_fse_v2:
        case ZL_StandardTransformID_huffman_v2:
        case ZL_StandardTransformID_pivco_huffman:
        case ZL_StandardTransformID_huffman_struct_v2:
        case ZL_StandardTransformID_flatpack:
        case ZL_StandardTransformID_quantize_offsets:
        case ZL_StandardTransformID_quantize_lengths:
        case ZL_StandardTransformID_bitpack_serial:
        case ZL_StandardTransformID_bitpack_int:
        case ZL_StandardTransformID_fse_ncount:
        case ZL_StandardTransformID_constant_serial:
        case ZL_StandardTransformID_constant_fixed:
            return true;
        default:
            return false;
    }
}

// Element widths that the generator reads and writes with ZL_readLE64_N(),
// and the widths that a codec's inputs and outputs must share. Graph text that
// breaks them would make a codec read past the stream of its child. Also
// enforces conservative preflight bitunpack expansion and memory ceilings
// before any allocation, including beneath leaf-model codecs whose generator
// skips child recursion.
void checkWidths(
        const GraphNode& node,
        size_t rootBytes,
        double bitunpackFactor   = 1.0,
        bool underVariableLength = false,
        bool inLeafModel         = false)
{
    if (node.width == 0 || node.width > 8) {
        unsupported(node, "element widths must be 1 to 8 bytes");
    }
    const auto params = codecParameters(node);
    if (node.codec == ZL_StandardTransformID_bitunpack) {
        const size_t childWidth = node.children[0].width;
        bitunpackFactor *= static_cast<double>(8 * childWidth)
                / static_cast<double>(params.bits);
        if (bitunpackFactor
            > static_cast<double>(kMaxBitunpackExpansion) + 1e-9) {
            unsupported(node, "bitunpack expansion exceeds limit");
        }
        if (params.bits < 8 * childWidth
            && (!underVariableLength || inLeafModel)
            && static_cast<double>(rootBytes) * bitunpackFactor
                    > static_cast<double>(kMaxBitunpackBytes) + 1e-9) {
            unsupported(
                    node, "bitunpack intermediate stream exceeds memory limit");
        }
    }
    if (node.codec == ZL_StandardTransformID_divide_by && !params.divisor
        && hasConstrainedCodec(node.children[0])) {
        unsupported(
                node,
                "auto-GCD divide_by does not support constrained child codecs");
    }
    const auto sameWidth = [&](size_t child) {
        if (child < node.children.size()
            && node.children[child].width != node.width) {
            unsupported(node, "a child has another element width");
        }
    };
    switch (node.codec) {
        case ZL_StandardTransformID_delta_int:
        case ZL_StandardTransformID_tokenize_numeric:
        case ZL_StandardTransformID_tokenize_fixed:
        case ZL_StandardTransformID_field_lz:
        case ZL_StandardTransformID_splitn:
        case ZL_StandardTransformID_splitn_struct:
        case ZL_StandardTransformID_splitn_num:
            sameWidth(0);
            break;
        case ZL_StandardTransformID_transpose_split:
            for (const GraphNode& lane : node.children) {
                if (lane.width != 1) {
                    unsupported(node, "transpose_split lanes are 1 byte wide");
                }
            }
            break;
        default:
            break;
    }
    const double childFactor =
            node.codec == ZL_StandardTransformID_transpose_split
            ? bitunpackFactor / static_cast<double>(node.width)
            : bitunpackFactor;
    const bool nodeIsLeaf = inLeafModel || isLeafModelCodec(node.codec);
    for (size_t i = 0; i < node.children.size(); ++i) {
        const bool childVarLen = underVariableLength
                || (i == 0
                    && (node.codec == ZL_StandardTransformID_tokenize_numeric
                        || node.codec == ZL_StandardTransformID_tokenize_fixed
                        || node.codec == ZL_StandardTransformID_field_lz));
        // fieldLz() recurses into child 0 (literals) only; children 1..4 are
        // skipped by the generator just like leaf-model codecs.
        const bool childInLeaf = nodeIsLeaf
                || (node.codec == ZL_StandardTransformID_field_lz && i > 0);
        checkWidths(
                node.children[i],
                rootBytes,
                childFactor,
                childVarLen,
                childInLeaf);
    }
}

} // namespace

std::string makeGraphInput(
        const GraphNode& node,
        size_t bytes,
        double entropy,
        std::mt19937_64& rng,
        const GraphHints& hints)
{
    if (!(entropy >= 0 && entropy <= 1)) {
        throw std::invalid_argument("entropy must be in [0, 1]");
    }
    const auto check = [](const std::optional<double>& v,
                          bool zeroOk,
                          const char* name,
                          double most = 1) {
        if (v && !((zeroOk ? *v >= 0 : *v > 0) && *v <= most)) {
            throw std::invalid_argument(
                    std::string{ name }
                    + " is out of range: " + std::to_string(*v));
        }
    };
    check(hints.lzLiteralShare, true, "lz_literal_share");
    check(hints.lzTokensPerElt, false, "lz_tokens_per_elt");
    check(hints.lzOffsetShare, true, "lz_offset_share");
    check(hints.lzOffsetBits, false, "lz_offset_bits", 32);
    check(hints.lzLongMatchShare, true, "lz_long_match_share");
    check(hints.lzAlphabetLiteralShare, true, "lz_alphabet_literal_share");
    check(hints.tokenAlphabetShare, false, "tok_alphabet_share");
    check(hints.fseRatio, false, "fse_ratio", kMaxCodecRatio);
    check(hints.fseAlphabetShare, false, "fse_alphabet_share");
    check(hints.hufRatio, false, "huf_ratio", kMaxCodecRatio);
    check(hints.hufAlphabetShare, false, "huf_alphabet_share");
    check(hints.zstdRatio, false, "zstd_ratio", kMaxCodecRatio);
    check(hints.zstdSeqsPerKb, true, "zstd_seqs_per_kb", 1024);
    check(hints.zstdLiteralShare, true, "zstd_literal_share");
    check(hints.zstdRepShare, true, "zstd_rep_share");
    check(hints.zstdNearShare, true, "zstd_near_share");
    check(hints.zstdShortShare, true, "zstd_short_share");
    check(hints.zstdLiteralAlphabetShare, false, "zstd_literal_alphabet_share");
    check(hints.zstdLongShare, true, "zstd_long_share");
    check(hints.zstdNearByteShare, true, "zstd_near_byte_share");
    // Profiles round each share, so the sum of two complementary shares can
    // pass 1 by a rounding step.
    constexpr double kShareRounding = 1e-3;
    if (hints.zstdRepShare && hints.zstdNearShare
        && *hints.zstdRepShare + *hints.zstdNearShare > 1 + kShareRounding) {
        throw std::invalid_argument(
                "zstd_rep_share and zstd_near_share add up to more than 1");
    }
    checkWidths(node, bytes);
    if (bytes % node.width != 0) {
        throw std::invalid_argument(
                std::to_string(bytes) + " bytes do not fill elements of "
                + std::to_string(node.width) + " bytes");
    }
    const size_t maxIntermediateBytes =
            bytes > kMaxBitunpackBytes / kMaxBitunpackExpansion
            ? kMaxBitunpackBytes
            : bytes * kMaxBitunpackExpansion;
    return Generator{ entropy, rng, hints, maxIntermediateBytes }.make(
            node, bytes / node.width);
}

} // namespace openzl::gpu::testkit
