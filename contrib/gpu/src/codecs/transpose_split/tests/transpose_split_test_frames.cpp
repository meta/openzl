// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/transpose_split/tests/transpose_split_test_frames.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <random>

#include "contrib/gpu/testkit/frame_factory.h"
#include "openzl/cpp/Type.hpp"
#include "openzl/openzl.hpp"
#include "openzl/zl_version.h"

namespace openzl::gpu::test {
namespace {

// Preserve the encoder's plane order.
class CapturePlanes final : public FunctionGraph {
   public:
    explicit CapturePlanes(EncodedTransposeSplit& data) : data_(data) {}

    FunctionGraphDescription functionGraphDescription() const override
    {
        return {
            .name           = "capture_transpose_split_planes",
            .inputTypeMasks = { TypeMask::Struct },
            .customNodes    = { nodes::TransposeSplit::node },
        };
    }

    void graph(GraphState& state) const override
    {
        auto planes =
                state.edges().front().runNode(state.customNodes().front());
        ASSERT_EQ(planes.size(), data_.eltWidth);
        data_.planes.clear();
        data_.planes.reserve(planes.size());
        for (auto& plane : planes) {
            const auto& in = plane.getInput();
            EXPECT_EQ(in.type(), Type::Serial);
            EXPECT_EQ(in.eltWidth(), 1u);
            EXPECT_EQ(in.numElts(), data_.numElts);
            if (in.contentSize() == 0) {
                data_.planes.emplace_back();
            } else {
                const auto* begin_h = static_cast<const uint8_t*>(in.ptr());
                data_.planes.emplace_back(begin_h, begin_h + in.contentSize());
            }
            plane.setDestination(graphs::Store{}());
        }
    }

   private:
    EncodedTransposeSplit& data_;
};

} // namespace

EncodedTransposeSplit encodeTransposeSplit(
        size_t eltWidth,
        size_t numElts,
        uint32_t formatVersion,
        uint32_t seed)
{
    EncodedTransposeSplit data{ eltWidth, numElts, formatVersion, {}, {} };
    data.original.resize(eltWidth * numElts);
    std::mt19937 rng(seed);
    for (auto& byte : data.original) {
        byte = static_cast<uint8_t>(rng());
    }
    const uint8_t empty = 0;
    const auto* const src_h =
            data.original.empty() ? &empty : data.original.data();
    const bool useSerial = formatVersion < ZL_TYPED_INPUT_VERSION_MIN;
    const auto input = useSerial ? Input::refSerial(src_h, data.original.size())
                                 : Input::refStruct(src_h, eltWidth, numElts);
    Compressor compressor;
    auto graph = compressor.registerFunctionGraph(
            std::make_shared<CapturePlanes>(data));
    if (useSerial) {
        graph = nodes::ConvertSerialToStruct(static_cast<int>(eltWidth))(
                compressor, graph);
    }
    (void)testkit::makeFrameWithGraph(
            compressor, graph, input, static_cast<int>(formatVersion));
    return data;
}

} // namespace openzl::gpu::test
