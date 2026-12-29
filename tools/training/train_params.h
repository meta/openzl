// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include "openzl/cpp/Compressor.hpp"
#include "openzl/cpp/Exception.hpp"
#include "openzl/cpp/poly/Optional.hpp"

namespace openzl::training {

enum ClusteringTrainer {
    Greedy,
    BottomUp,
    FullSplit,
};

using CompressorGenFn = std::function<
        std::unique_ptr<Compressor>(poly::string_view, poly::string_view)>;

struct TrainParams {
    /**
     * The function the trainer uses to create the compressor. Must handle
     * dependency registration. This function must be defined.
     */
    CompressorGenFn compressorGenFunc;
    poly::optional<uint32_t> threads;
    poly::optional<ClusteringTrainer> clusteringTrainer;
    poly::optional<size_t> numSamples;
    bool noAceSuccessors{ false };
    bool noClustering{ false };
    bool dictTraining{ false };
    /// Maximum size in bytes of each trained dictionary. Defaults to each
    /// trainer's built-in cap.
    poly::optional<size_t> maxDictSize;
    /// Target ratio of total training bytes to dictionary size (0 disables
    /// input-size downscaling). Defaults to each trainer's built-in heuristic.
    poly::optional<size_t> dictSampleToDictRatio;
    poly::optional<size_t> maxTimeSecs;
    poly::optional<size_t> maxFileSizeMb;
    poly::optional<size_t> maxTotalSizeMb;
    bool paretoFrontier{ false };
    bool saveAceState{ false };
    /// Existing bundle required by compressors supplied to the trainer.
    std::shared_ptr<const std::string> dictBundleData;
    /// Prune down to to this number of candidates.
    /// NOTE: This currently only prunes per-trainer, because we don't currently
    /// have a final pareto-optimal filtering step for all candidates.
    poly::optional<size_t> maxNumCandidates;
    /// Compress, and train on, the input in independent chunks of this many
    /// bytes, in [ZL_MIN_CHUNK_SIZE, INT_MAX]. The starting graph must support
    /// chunking, and moves behind a serial segmenter. Requires format
    /// version >= ZL_CHUNK_VERSION_MIN.
    poly::optional<size_t> chunkSize;
};

} // namespace openzl::training
