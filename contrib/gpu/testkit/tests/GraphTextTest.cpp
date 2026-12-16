// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

#include "contrib/gpu/testkit/f32_ladder.h"
#include "contrib/gpu/testkit/graph_text.h"
#include "contrib/gpu/testkit/mixed_workload.h"

namespace openzl::gpu::testkit {
namespace {

// Profiles hold the text that decodeGraphShape() writes. If the parser or the
// printer drops or reorders any part of that text, a workload's graph does not
// come back unchanged.
TEST(GraphTextTest, workloadGraphsRoundTrip)
{
    for (const LadderStep& s : allWorkloads()) {
        EXPECT_EQ(graphText(parseGraphText(s.graph)), s.graph) << s.name;
    }
}

// decodeGraphShape() sorts the block graphs of a split codec, so a profile
// can list them in any order and still match the frame.
TEST(GraphTextTest, splitBlocksPrintSorted)
{
    EXPECT_EQ(
            graphText(parseGraphText("40:b(50:b(28:n1(b),b)|27:b(b))*")),
            "40:b(27:b(b)|50:b(28:n1(b),b))*");
}

// The parser must reject text that is not one valid root stream: unclosed
// or extra parentheses, unknown stream types, custom codecs, several roots,
// '|' outside a split codec or ',' inside one, codec 0, and missing or zero
// widths. A zero width would divide by zero when a profile row sizes its
// root elements. The test fails if any of these texts parses.
TEST(GraphTextTest, rejectsInvalidText)
{
    for (const char* text : { "",
                              "9:b(",
                              "9:x(b)",
                              "c3:b(b)",
                              "22:b(b);22:b(b)",
                              "4:s2(b|b)",
                              "22:b(b))",
                              "0:b(b)",
                              "4:s(b)",
                              "10:n0(b)",
                              "40:b(b,b)*" }) {
        EXPECT_THROW(parseGraphText(text), std::invalid_argument) << text;
    }
}

} // namespace
} // namespace openzl::gpu::testkit
