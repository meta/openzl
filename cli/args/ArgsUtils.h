// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <string>

#include "cli/utils/compress_profiles.h"
#include "openzl/cpp/Compressor.hpp"

namespace openzl {
namespace cli {
/**
 * Check that the output file does not exist or that --force is specified.
 */
void checkOutput(const std::string& path, bool force);

/**
 * Check that the --trace path names neither the input nor the output file.
 * The trace is written after them and would replace or corrupt them.
 */
void checkTraceOutput(
        const std::string& tracePath,
        const std::string& inputPath,
        const std::string& outputPath);

/**
 * Validates the provided arguments to create a compressor and then returns the
 * created compressor.
 */
std::unique_ptr<Compressor> createCompressorFromArgs(
        const ProfileArgs& profileArgs,
        const std::optional<std::string>& compressorPath,
        poly::string_view bundleData = "");

} // namespace cli
} // namespace openzl
