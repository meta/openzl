// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

// The decode graph text of decodeGraphShape() (see frame_verifier.h) as a
// tree, so that tools can build a graph from the text and make data for it.

namespace openzl::gpu::testkit {

struct GraphNode {
    // The standard codec ID, or 0 for a stored stream.
    uint32_t codec = 0;
    // The type of the stream that the codec regenerates: 'b' (serial), 's'
    // (struct), 'n' (numeric), or 'v' (string).
    char type = 'b';
    // The element width in bytes. 1 for a serial stream.
    uint32_t width = 1;
    // A split codec, written "ID:type(child|child)*". Its children are the
    // distinct graphs of its blocks.
    bool split = false;
    // The codec's outputs in slot order.
    std::vector<GraphNode> children;

    bool stored() const
    {
        return codec == 0;
    }

    bool operator==(const GraphNode& other) const
    {
        return codec == other.codec && type == other.type
                && width == other.width && split == other.split
                && children == other.children;
    }

    bool operator!=(const GraphNode& other) const
    {
        return !(*this == other);
    }
};

// Parses the text of one root stream. Throws std::invalid_argument if the
// text is not valid, or if it has several root streams (';') or a custom
// codec ("c" prefix).
GraphNode parseGraphText(std::string_view text);

// Writes `node` as decodeGraphShape() does: the children of a split codec
// are sorted and joined with '|'.
std::string graphText(const GraphNode& node);

} // namespace openzl::gpu::testkit
