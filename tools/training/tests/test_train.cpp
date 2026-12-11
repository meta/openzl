// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <climits>
#include <memory>
#include <string>
#include <vector>

#include "openzl/codecs/zl_lz.h"
#include "openzl/codecs/zl_segmenters.h"
#include "openzl/cpp/Compressor.hpp"
#include "openzl/zl_compress.h"
#include "openzl/zl_reflection.h"
#include "openzl/zl_version.h"
#include "tools/training/train.h"

namespace openzl::tests {
namespace {

/// Trains a compressor that starts at @p startingGraph, chunked by
/// @p chunkSize.
std::vector<training::TrainedCandidate> trainChunked(
        GraphID startingGraph,
        size_t chunkSize,
        int formatVersion                               = ZL_MAX_FORMAT_VERSION,
        const std::vector<training::MultiInput>& inputs = {})
{
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, formatVersion);
    compressor.selectStartingGraph(startingGraph);
    const training::TrainParams trainParams = {
        .compressorGenFunc =
                [](poly::string_view serialized, poly::string_view bundle) {
                    auto c = std::make_unique<Compressor>();
                    c->deserialize(serialized, bundle);
                    return c;
                },
        .threads     = 1,
        .maxTimeSecs = 1,
        .chunkSize   = chunkSize,
    };
    return training::train(inputs, compressor, trainParams);
}

TEST(TrainTest, ThrowsTypedErrorWithoutTrainableGraph)
{
    const std::vector<training::MultiInput> inputs;
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    compressor.selectStartingGraph(ZL_GRAPH_STORE);
    const training::TrainParams trainParams = {
        .compressorGenFunc =
                [](poly::string_view, poly::string_view) {
                    return std::make_unique<Compressor>();
                },
    };

    // This verifies train() exposes a typed signal for a compressor with no
    // trainable graph; it fails if that condition becomes a generic exception.
    EXPECT_THROW(
            training::train(inputs, compressor, trainParams),
            training::NoTrainableGraphError);
}

TEST(TrainTest, ThrowsWhenCompressorFormatVersionIsNotSet)
{
    const std::vector<training::MultiInput> inputs;
    Compressor compressor;
    compressor.selectStartingGraph(ZL_GRAPH_STORE);
    const training::TrainParams trainParams = {
        .compressorGenFunc =
                [](poly::string_view, poly::string_view) {
                    return std::make_unique<Compressor>();
                },
    };

    try {
        training::train(inputs, compressor, trainParams);
        FAIL() << "Expected unset compressor format version to throw";
    } catch (const training::FormatVersionUnsupportedError& e) {
        EXPECT_EQ(e.msg(), "Compressor format version is not set.");
    }
}

TEST(TrainTest, ChunkingAddsSegmenterBeforeStartingGraph)
{
    const std::string data(64 << 10, 'a');
    training::MultiInput multiInput;
    multiInput.add(Input::refSerial(data));
    std::vector<training::MultiInput> inputs;
    inputs.push_back(std::move(multiInput));

    const auto candidates = trainChunked(
            ZL_GRAPH_LZ, ZL_MIN_CHUNK_SIZE, ZL_MAX_FORMAT_VERSION, inputs);

    Compressor trained;
    trained.deserialize(candidates.at(0).serializedCompressor);
    const auto segmenter = trained.getStartingGraph();
    EXPECT_EQ(
            ZL_Compressor_Graph_getBaseGraphID(trained.get(), segmenter),
            ZL_SEGMENT_SERIAL);
    const auto intParams =
            ZL_Compressor_Graph_getLocalParams(trained.get(), segmenter)
                    .intParams;
    ASSERT_EQ(intParams.nbIntParams, 1);
    EXPECT_EQ(
            intParams.intParams[0].paramId,
            ZL_SEGMENT_SERIAL_CHUNK_BYTE_SIZE_PARAM);
    EXPECT_EQ(intParams.intParams[0].paramValue, ZL_MIN_CHUNK_SIZE);
    const auto successors =
            ZL_Compressor_Graph_getCustomGraphs(trained.get(), segmenter);
    ASSERT_EQ(successors.nbGraphIDs, 1);
    EXPECT_EQ(
            ZL_Compressor_Graph_getBaseGraphID(
                    trained.get(), successors.graphids[0]),
            ZL_GRAPH_LZ);
}

TEST(TrainTest, ChunkingRejectsInvalidSetups)
{
    const struct {
        GraphID startingGraph;
        int formatVersion;
        size_t chunkSize;
        std::string error;
    } cases[] = {
        // The segmenter would silently replace 0 with its default.
        { ZL_GRAPH_LZ, ZL_MAX_FORMAT_VERSION, 0, "must not be 0" },
        // Below the segmenter's minimum chunk size.
        { ZL_GRAPH_LZ,
          ZL_MAX_FORMAT_VERSION,
          size_t(ZL_MIN_CHUNK_SIZE) - 1,
          "Parameter is invalid" },
        // Doesn't fit in the segmenter's int chunk-size param.
        { ZL_GRAPH_LZ,
          ZL_MAX_FORMAT_VERSION,
          size_t(INT_MAX) + 1,
          "Parameter is invalid" },
        // Only LZ graphs can be chunked.
        { ZL_GRAPH_STORE,
          ZL_MAX_FORMAT_VERSION,
          ZL_MIN_CHUNK_SIZE,
          "does not support chunking" },
        // The segmenter would silently emit a single chunk.
        { ZL_GRAPH_LZ,
          ZL_CHUNK_VERSION_MIN - 1,
          ZL_MIN_CHUNK_SIZE,
          "format version" },
    };
    for (const auto& c : cases) {
        try {
            trainChunked(c.startingGraph, c.chunkSize, c.formatVersion);
            ADD_FAILURE() << "Expected to throw: " << c.error;
        } catch (const Exception& e) {
            EXPECT_NE(std::string(e.what()).find(c.error), std::string::npos)
                    << e.what();
        }
    }
}

} // namespace
} // namespace openzl::tests
