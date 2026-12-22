// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <optional>

#include "contrib/gpu/src/codecs/bitunpack/bitunpack.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"

namespace openzl::gpu {

/**
 * Whether @p run is a valid bitunpack decode run with consistent header,
 * numeric input width, packed serial output size, and backing storage.
 */
bool isBitunpackCodecRun(const CodecRunInfo& run);

/**
 * Builds the kernel descriptor for @p run.
 *
 * @returns The descriptor, or std::nullopt if @p run fails
 * @c isBitunpackCodecRun, or produces non-zero output bytes with a null input
 * or output address.
 */
std::optional<BitunpackRange> asBitunpackCodecRun(const BoundCodecRun& run);

} // namespace openzl::gpu
