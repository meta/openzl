// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/testkit/graph_from_text.h"

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "contrib/gpu/testkit/graph_builders.h"
#include "contrib/gpu/testkit/graph_text.h"
#include "openzl/codecs/bitSplit/encode_bitSplit_binding.h"
#include "openzl/codecs/partition/common_partition.h"
#include "openzl/codecs/zl_conversion.h"
#include "openzl/codecs/zl_partition.h"
#include "openzl/common/wire_format.h"
#include "openzl/compress/private_nodes.h"
#include "openzl/cpp/Compressor.hpp"
#include "openzl/cpp/codecs/Bitunpack.hpp"
#include "openzl/cpp/codecs/DivideBy.hpp"
#include "openzl/cpp/codecs/FloatDeconstruct.hpp"
#include "openzl/cpp/codecs/Lz4.hpp"
#include "openzl/cpp/codecs/Partition.hpp"
#include "openzl/cpp/codecs/Zigzag.hpp"
#include "openzl/zl_data.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_public_nodes.h"

namespace openzl::gpu::testkit {

using openzl::Compressor;
using openzl::GraphID;
using openzl::NodeID;

namespace {

[[noreturn]] void unsupported(const GraphNode& node, const std::string& why)
{
    throw std::invalid_argument(
            "cannot build \"" + graphText(node) + "\": " + why);
}

void expectChildren(const GraphNode& node, size_t count)
{
    if (node.children.size() != count) {
        unsupported(
                node,
                "codec " + std::to_string(node.codec) + " has "
                        + std::to_string(count) + " outputs");
    }
}

template <class T>
T integer(const GraphNode& node, std::string_view text)
{
    T value{};
    const auto* end   = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end) {
        unsupported(node, "invalid integer parameter");
    }
    return value;
}

std::vector<uint64_t>
numbers(const GraphNode& node, std::string_view text, size_t limit)
{
    std::vector<uint64_t> values;
    for (;;) {
        if (values.size() == limit) {
            unsupported(node, "too many parameter values");
        }
        const size_t end = text.find('+');
        values.push_back(integer<uint64_t>(node, text.substr(0, end)));
        if (end == std::string_view::npos) {
            return values;
        }
        text.remove_prefix(end + 1);
    }
}

size_t numericWidth(uint64_t bits)
{
    return bits <= 8 ? 1 : bits <= 16 ? 2 : bits <= 32 ? 4 : 8;
}

bool isSplitCodecId(uint32_t codec)
{
    return codec == ZL_StandardTransformID_splitn
            || codec == ZL_StandardTransformID_splitn_struct
            || codec == ZL_StandardTransformID_splitn_num;
}

bool isWidthPolymorphic(uint32_t codec)
{
    switch (codec) {
        case 0: // stored stream
        case ZL_StandardTransformID_convert_num_to_serial_le:
        case ZL_StandardTransformID_convert_num_to_struct_le:
        case ZL_StandardTransformID_convert_struct_to_serial:
        case ZL_StandardTransformID_convert_struct_to_num_le:
        case ZL_StandardTransformID_bitpack_int:
        case ZL_StandardTransformID_delta_int:
        case ZL_StandardTransformID_zigzag:
        case ZL_StandardTransformID_divide_by:
        case ZL_StandardTransformID_bitSplit:
        case ZL_StandardTransformID_partition:
        case ZL_StandardTransformID_range_pack:
        case ZL_StandardTransformID_tokenize_numeric:
        case ZL_StandardTransformID_tokenize_fixed:
        case ZL_StandardTransformID_field_lz:
        case ZL_StandardTransformID_constant_fixed:
        case ZL_StandardTransformID_splitn_num:
        case ZL_StandardTransformID_splitn_struct:
            return true;
        default:
            return false;
    }
}

// Returns true when `a` and `b` build the same OpenZL GraphID, comparing
// parsed codec parameters and allowing differing widths only on codecs whose
// built node is width-polymorphic.
bool sameBitSplitSuccessor(const GraphNode& a, const GraphNode& b)
{
    if (a.codec != b.codec || a.type != b.type || a.split != b.split
        || a.children.size() != b.children.size()) {
        return false;
    }
    if (a.width != b.width && !isWidthPolymorphic(a.codec)) {
        return false;
    }
    if (codecParameters(a) != codecParameters(b)) {
        return false;
    }
    // These codecs pick distinct OpenZL nodes from children[0].width.
    if ((a.codec == ZL_StandardTransformID_float_deconstruct
         || a.codec == ZL_StandardTransformID_convert_serial_to_num_le)
        && !a.children.empty() && a.children[0].width != b.children[0].width) {
        return false;
    }
    for (size_t i = 0; i < a.children.size(); ++i) {
        if (!sameBitSplitSuccessor(a.children[i], b.children[i])) {
            return false;
        }
    }
    return true;
}

} // namespace

CodecParameters codecParameters(const GraphNode& node)
{
    CodecParameters p;
    const bool splitCodec = isSplitCodecId(node.codec);
    if (node.split && !splitCodec) {
        unsupported(node, "only split codecs take '*'");
    }
    if (!node.split && splitCodec) {
        unsupported(node, "split codecs require '*'");
    }
    const std::string_view arg = node.parameter;
    const auto value           = [&](std::string_view key) {
        if (arg.substr(0, key.size()) != key) {
            unsupported(node, "expected " + std::string(key));
        }
        return arg.substr(key.size());
    };
    const auto numeric = [&] {
        if (node.type != 'n'
            || (node.width != 1 && node.width != 2 && node.width != 4
                && node.width != 8)) {
            unsupported(node, "expected n1, n2, n4 or n8");
        }
    };
    const auto child = [&](size_t i, char type, size_t width) {
        if (node.children.at(i).type != type
            || node.children[i].width != width) {
            unsupported(
                    node,
                    "wrong stream type or width at child " + std::to_string(i));
        }
    };
    switch (node.codec) {
        case ZL_StandardTransformID_convert_num_to_serial_le:
            numeric();
            expectChildren(node, 1);
            child(0, 'b', 1);
            break;
        case ZL_StandardTransformID_zigzag:
        case ZL_StandardTransformID_divide_by:
            numeric();
            expectChildren(node, 1);
            child(0, 'n', node.width);
            if (node.codec == ZL_StandardTransformID_divide_by
                && !arg.empty()) {
                p.divisor = integer<uint64_t>(node, value("divisor="));
                if (*p.divisor == 0
                    || *p.divisor > (UINT64_MAX >> (64 - 8 * node.width))) {
                    unsupported(node, "divisor does not fit the stream");
                }
                return p;
            }
            break;
        case ZL_StandardTransformID_float_deconstruct: {
            numeric();
            expectChildren(node, 2);
            const auto sf = node.children[0].width;
            if (node.children[0].type != 's'
                || !((node.width == 2 && (sf == 1 || sf == 2))
                     || (node.width == 4 && sf == 3))) {
                unsupported(node, "invalid float sign and fraction stream");
            }
            child(1, 'b', 1);
            break;
        }
        case ZL_StandardTransformID_lz4:
        case ZL_StandardTransformID_bitunpack:
            if (node.type != 'b' || node.width != 1) {
                unsupported(node, "expected a byte stream");
            }
            expectChildren(node, 1);
            if (node.codec == ZL_StandardTransformID_lz4) {
                child(0, 'b', 1);
                if (!node.children[0].stored()) {
                    unsupported(node, "LZ4 requires stored compressed bytes");
                }
                if (!arg.empty()) {
                    p.level = integer<int>(node, value("level="));
                }
            } else {
                const uint64_t bits = arg.empty()
                        ? 8ull * node.children[0].width
                        : integer<uint64_t>(node, value("bits="));
                if (bits == 0 || bits > 64) {
                    unsupported(node, "bit width must be 1 to 64");
                }
                child(0, 'n', numericWidth(bits));
                p.bits = static_cast<uint8_t>(bits);
            }
            return p;
        case ZL_StandardTransformID_bitSplit: {
            numeric();
            const auto widths = numbers(node, value("widths="), 64);
            expectChildren(node, widths.size());
            uint64_t remaining = 8 * node.width;
            for (const auto bits : widths) {
                if (bits == 0 || bits > remaining) {
                    unsupported(node, "invalid bitSplit widths");
                }
                child(p.widths.size(), 'n', numericWidth(bits));
                p.widths.push_back(static_cast<uint8_t>(bits));
                remaining -= bits;
            }
            return p;
        }
        case ZL_StandardTransformID_partition: {
            numeric();
            expectChildren(node, 2);
            child(0, 'n', 1);
            child(1, 'b', 1);
            if (!node.children[1].stored()) {
                unsupported(node, "partition requires stored offset bytes");
            }
            if (arg.substr(0, 7) == "preset=") {
                p.preset = integer<uint32_t>(node, value("preset="));
                if (*p.preset >= ZL_PartitionParamsPreset_custom) {
                    unsupported(node, "invalid partition preset");
                }
            } else {
                auto parts =
                        numbers(node,
                                value("custom="),
                                ZL_PARTITION_MAX_PARTITIONS + 1);
                p.start = parts.front();
                p.sizes.assign(parts.begin() + 1, parts.end());
                const ZL_PartitionParams params{ p.start,
                                                 p.sizes.size(),
                                                 p.sizes.data() };
                if (!ZL_PartitionParams_validate(&params)
                    || p.start > (UINT64_MAX >> (64 - 8 * node.width))) {
                    unsupported(node, "invalid partition range");
                }
            }
            return p;
        }
        default:
            break;
    }
    if (!arg.empty()) {
        unsupported(node, "unexpected codec parameter");
    }
    return p;
}

namespace {

ZL_Type zlType(const GraphNode& node)
{
    switch (node.type) {
        case 'b':
            return ZL_Type_serial;
        case 's':
            return ZL_Type_struct;
        case 'n':
            return ZL_Type_numeric;
        default:
            unsupported(node, "a split codec on strings");
    }
}

NodeID serialToNum(const GraphNode& node)
{
    expectChildren(node, 1);
    switch (node.children[0].width) {
        case 1:
            return ZL_NODE_CONVERT_SERIAL_TO_NUM8;
        case 2:
            return ZL_NODE_CONVERT_SERIAL_TO_NUM_LE16;
        case 4:
            return ZL_NODE_CONVERT_SERIAL_TO_NUM_LE32;
        case 8:
            return ZL_NODE_CONVERT_SERIAL_TO_NUM_LE64;
        default:
            unsupported(node, "numbers of this width");
    }
}

// The node and output count of each codec that a plain static graph builds.
struct PlainCodec {
    NodeID node;
    size_t outputs;
};

PlainCodec plainCodec(const GraphNode& node)
{
    switch (node.codec) {
        case ZL_StandardTransformID_delta_int:
            return { ZL_NODE_DELTA_INT, 1 };
        case ZL_StandardTransformID_convert_struct_to_serial:
            return { ZL_NODE_CONVERT_STRUCT_TO_SERIAL, 1 };
        case ZL_StandardTransformID_convert_struct_to_num_le:
            return { ZL_NODE_CONVERT_STRUCT_TO_NUM_LE, 1 };
        case ZL_StandardTransformID_convert_num_to_struct_le:
            return { ZL_NODE_CONVERT_NUM_TO_STRUCT_LE, 1 };
        case ZL_StandardTransformID_convert_serial_to_num_le:
            return { serialToNum(node), 1 };
        case ZL_StandardTransformID_convert_num_to_serial_le:
            return { ZL_NODE_CONVERT_NUM_TO_SERIAL_LE, 1 };
        case ZL_StandardTransformID_zstd:
            return { ZL_NODE_ZSTD, 1 };
        case ZL_StandardTransformID_field_lz:
            return { ZL_NODE_FIELD_LZ, 5 };
        case ZL_StandardTransformID_quantize_offsets:
            return { ZL_NODE_QUANTIZE_OFFSETS, 2 };
        case ZL_StandardTransformID_quantize_lengths:
            return { ZL_NODE_QUANTIZE_LENGTHS, 2 };
        case ZL_StandardTransformID_bitpack_serial:
            return { ZL_NODE_BITPACK_SERIAL, 1 };
        case ZL_StandardTransformID_bitpack_int:
            return { ZL_NODE_BITPACK_INT, 1 };
        case ZL_StandardTransformID_flatpack:
            return { ZL_NODE_FLATPACK, 2 };
        case ZL_StandardTransformID_range_pack:
            return { ZL_NODE_RANGE_PACK, 1 };
        case ZL_StandardTransformID_tokenize_fixed:
            return { ZL_NODE_TOKENIZE_STRUCT, 2 };
        case ZL_StandardTransformID_constant_serial:
            if (node.type != 'b') {
                unsupported(
                        node, "constant_serial on a stream that is not serial");
            }
            return { ZL_NODE_CONSTANT_SERIAL, 1 };
        case ZL_StandardTransformID_constant_fixed:
            if (node.type != 's') {
                unsupported(
                        node, "constant_fixed on a stream that is not struct");
            }
            return { ZL_NODE_CONSTANT_FIXED, 1 };
        case ZL_StandardTransformID_fse_v2:
            return { NodeID{ ZL_PrivateStandardNodeID_fse_v2 }, 2 };
        case ZL_StandardTransformID_huffman_v2:
            return { NodeID{ ZL_PrivateStandardNodeID_huffman_v2 }, 2 };
        case ZL_StandardTransformID_huffman_struct_v2:
            return { NodeID{ ZL_PrivateStandardNodeID_huffman_struct_v2 }, 2 };
        case ZL_StandardTransformID_fse_ncount:
            return { NodeID{ ZL_PrivateStandardNodeID_fse_ncount }, 1 };
        case ZL_StandardTransformID_pivco_huffman:
            return { NodeID{ ZL_PrivateStandardNodeID_pivco_huffman }, 2 };
        default:
            unsupported(node, "unknown codec " + std::to_string(node.codec));
    }
}

GraphID build(Compressor& c, const GraphNode& node);

std::vector<GraphID> buildChildren(Compressor& c, const GraphNode& node)
{
    std::vector<GraphID> graphs;
    graphs.reserve(node.children.size());
    for (const GraphNode& child : node.children) {
        graphs.push_back(build(c, child));
    }
    return graphs;
}

GraphID build(Compressor& c, const GraphNode& node)
{
    if (node.stored()) {
        return store();
    }
    const auto params = codecParameters(node);
    switch (node.codec) {
        case ZL_StandardTransformID_zigzag:
            return testkit::node(
                    c, nodes::Zigzag::node, buildChildren(c, node));
        case ZL_StandardTransformID_divide_by: {
            const auto div = params.divisor ? nodes::DivideBy{ *params.divisor }
                                            : nodes::DivideBy{};
            return testkit::node(
                    c, div.parameterize(c), buildChildren(c, node));
        }
        case ZL_StandardTransformID_float_deconstruct: {
            const auto sf      = node.children[0].width;
            const NodeID codec = sf == 1 ? nodes::BFloat16Deconstruct::node
                    : sf == 2            ? nodes::Float16Deconstruct::node
                                         : nodes::Float32Deconstruct::node;
            return testkit::node(c, codec, buildChildren(c, node));
        }
        case ZL_StandardTransformID_bitunpack:
            return nodes::Bitunpack{ params.bits }(
                    c, build(c, node.children[0]));
        case ZL_StandardTransformID_lz4:
            return params.level ? graphs::Lz4{ *params.level }(c)
                                : graphs::Lz4{}(c);
        case ZL_StandardTransformID_partition: {
            const auto partition = params.preset
                    ? nodes::Partition{ static_cast<ZL_PartitionParamsPreset>(
                              *params.preset) }
                    : nodes::Partition{ params.start, params.sizes };
            return testkit::node(
                    c, partition.parameterize(c), buildChildren(c, node));
        }
        case ZL_StandardTransformID_bitSplit: {
            // A variable-output node has one successor for all its fields.
            // STORE inserts the width-specific conversion to serial itself.
            const auto& first = node.children.front();
            bool allStored    = true;
            bool allEqual     = true;
            for (const auto& child : node.children) {
                allStored &= !child.split
                        && child.codec
                                == ZL_StandardTransformID_convert_num_to_serial_le
                        && child.parameter.empty() && child.children.size() == 1
                        && child.children.front().stored()
                        && child.children.front().type == 'b';
                allEqual &= sameBitSplitSuccessor(child, first);
            }
            if (!allEqual) {
                unsupported(node, "bitSplit fields need one shared successor");
            }
            const auto id = ZL_Compressor_buildBitSplitNode(
                    c.get(), params.widths.data(), params.widths.size());
            if (ZL_RES_isError(id)) {
                unsupported(node, "cannot configure bitSplit");
            }
            return testkit::node(
                    c,
                    ZL_RES_value(id),
                    { allStored ? store() : build(c, first) });
        }
        case ZL_StandardTransformID_transpose_split:
            expectChildren(node, node.width);
            return transposeSplit(c, buildChildren(c, node));
        case ZL_StandardTransformID_splitn:
        case ZL_StandardTransformID_splitn_struct:
        case ZL_StandardTransformID_splitn_num: {
            // split() picks the codec from the stream type.
            const char type = node.codec == ZL_StandardTransformID_splitn ? 'b'
                    : node.codec == ZL_StandardTransformID_splitn_struct  ? 's'
                                                                          : 'n';
            if (node.type != type) {
                unsupported(
                        node, "the split codec does not match the stream type");
            }
            if (node.children.size() != 1) {
                unsupported(node, "a split codec with several block graphs");
            }
            return split(c, zlType(node), build(c, node.children[0]));
        }
        case ZL_StandardTransformID_tokenize_numeric:
            expectChildren(node, 2);
            return tokenize(
                    c, build(c, node.children[0]), build(c, node.children[1]));
        default:
            break;
    }
    const PlainCodec codec = plainCodec(node);
    expectChildren(node, codec.outputs);
    return testkit::node(c, codec.node, buildChildren(c, node));
}

GraphNode pivcoSubtree()
{
    return parseGraphText("67:b(28:n1(b),b)");
}

} // namespace

GraphNode withEntropyCodecs(GraphNode node, const EntropyCodecs& codecs)
{
    if (codecs.pivcoForFse && node.codec == ZL_StandardTransformID_fse_v2) {
        return pivcoSubtree();
    }
    if (codecs.pivcoForHuffman
        && node.codec == ZL_StandardTransformID_huffman_v2) {
        node.codec = ZL_StandardTransformID_pivco_huffman;
    }
    for (GraphNode& child : node.children) {
        child = withEntropyCodecs(std::move(child), codecs);
    }
    return node;
}

GraphID buildGraphFromText(
        Compressor& compressor,
        const GraphNode& node,
        const EntropyCodecs& codecs)
{
    return build(compressor, withEntropyCodecs(node, codecs));
}

} // namespace openzl::gpu::testkit
