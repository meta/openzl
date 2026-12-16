// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/testkit/graph_from_text.h"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "contrib/gpu/testkit/graph_builders.h"
#include "contrib/gpu/testkit/graph_text.h"
#include "openzl/codecs/zl_conversion.h"
#include "openzl/common/wire_format.h"
#include "openzl/compress/private_nodes.h"
#include "openzl/cpp/Compressor.hpp"
#include "openzl/zl_data.h"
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
    switch (node.codec) {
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
