// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <zdict.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "tools/training/dict/base_dict_trainer.h"

namespace openzl::training {

struct ZstdDictTrainerConfig {
    /// Maximum trained dictionary size in bytes (must be >= minDictSize).
    size_t maxDictSize{ 112 * 1024 };
    /// Minimum trained dictionary size in bytes (must be >=
    /// ZDICT_DICTSIZE_MIN).
    size_t minDictSize{ ZDICT_DICTSIZE_MIN };
    /// Target ratio of total training bytes to dictionary size. Effective dict
    /// capacity is min(maxDictSize, max(totalSize / sampleToDictRatio,
    /// minDictSize)). Set to 0 to disable input-size downscaling and always
    /// train up to maxDictSize.
    size_t sampleToDictRatio{ 100 };
    /// Number of threads for libzstd's COVER optimizer (0 uses libzstd
    /// default).
    unsigned nbThreads{ 16 };
};

/**
 * Trainer for zstd dictionaries.
 */
class ZstdDictTrainer : public DictTrainer {
   public:
    explicit ZstdDictTrainer(ZstdDictTrainerConfig config = {});
    ~ZstdDictTrainer() override = default;

    std::vector<DictNodeInfo> findDictNodes(
            const Compressor& compressor) override;

    poly::optional<std::string> trainDict(
            const std::vector<MultiInput>& inputs,
            const Compressor& compressor,
            ZL_LocalParams localParams) override;

   private:
    /// Train a raw zstd dictionary from byte spans.
    /// @returns Raw trained dictionary bytes (before content envelope packing),
    ///          or nullopt if training cannot produce a dictionary for the
    ///          given samples.
    poly::optional<std::string> trainRawDict(
            const std::vector<poly::span<const uint8_t>>& samples);

    ZstdDictTrainerConfig config_;
    static constexpr ZDICT_cover_params_t coverParams_{
        .d         = 0,
        .steps     = 256,
        .nbThreads = 16,
    };
};

} // namespace openzl::training
