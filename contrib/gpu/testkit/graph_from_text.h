// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "contrib/gpu/testkit/graph_builders.h"
#include "contrib/gpu/testkit/graph_text.h"
#include "openzl/openzl.hpp"

// Static graphs built from decode graph text (see graph_text.h). A frame that
// such a graph writes has the decode graph of the text, because no selector
// runs.

namespace openzl::gpu::testkit {

// Returns `node` with pivco_huffman (67) in place of the codecs that `codecs`
// selects. With pivcoForHuffman, each huffman_v2 (50) becomes pivco_huffman
// with the same children. With pivcoForFse, each fse_v2 subtree (49) becomes
// "67:b(28:n1(b),b)", as fse() in graph_builders.h builds it.
GraphNode withEntropyCodecs(GraphNode node, const EntropyCodecs& codecs);

// Builds the graph of `node` on `compressor`, after withEntropyCodecs().
// Each split codec cuts blocks of 32 KiB (see split() in graph_builders.h),
// so its block count follows from the size of its input. Throws
// std::invalid_argument for a codec that the builder does not know, for a
// split codec with more than one distinct block graph, and for a codec whose
// children do not fit it.
openzl::GraphID buildGraphFromText(
        openzl::Compressor& compressor,
        const GraphNode& node,
        const EntropyCodecs& codecs = {});

} // namespace openzl::gpu::testkit
