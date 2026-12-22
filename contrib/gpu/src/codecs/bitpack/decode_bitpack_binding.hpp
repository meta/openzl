// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <optional>

#include "contrib/gpu/src/codecs/bitpack/bitpack.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"

namespace openzl::gpu {

/**
 * Whether @p run is a valid bitpack_int decode run with consistent format
 * version, header, packed serial input, numeric output shape, and storage.
 */
bool isBitpackIntCodecRun(const CodecRunInfo& run) noexcept;

/**
 * Builds the kernel descriptor for a bound bitpack_int @p run.
 *
 * @returns The descriptor, or std::nullopt if @p run fails
 * @c isBitpackIntCodecRun or has elements with a null input or output address.
 * Both input and output addresses may start at any byte offset.
 */
std::optional<BitpackRange> asBitpackIntCodecRun(
        const BoundCodecRun& run) noexcept;

/**
 * Whether @p run is a valid bitpack_serial decode run with consistent format
 * version, 1-byte element width header, packed serial input, serial output
 * shape, and storage.
 */
bool isBitpackSerialCodecRun(const CodecRunInfo& run) noexcept;

/**
 * Builds the kernel descriptor for a bound bitpack_serial @p run.
 *
 * @returns The descriptor, or std::nullopt if @p run fails
 * @c isBitpackSerialCodecRun or has elements with a null input or output
 * address. Both input and output addresses may start at any byte offset.
 */
std::optional<BitpackRange> asBitpackSerialCodecRun(
        const BoundCodecRun& run) noexcept;

} // namespace openzl::gpu
