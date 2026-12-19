// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace openzl::gpu::test {

/// Encoded quotient stream and codec header reflected from a real divide_by
/// OpenZL frame.
struct DivideByStreams {
    std::vector<uint8_t> quotients;
    std::vector<std::byte> codecHeader;
    size_t eltWidth = 0;
    size_t numElts  = 0;
};

/// Generates @p numElts deterministic unsigned values of type @p T that are all
/// exact multiples of @p divisor, placing 0, @p divisor, and the maximum
/// representable multiple at indices 0, 1, and 2 when those indices exist.
template <typename T>
std::vector<T> makeDivisibleValues(size_t numElts, T divisor, unsigned seed);

/// Encodes @p values into a real OpenZL frame with ConvertSerialToNumLE ->
/// DivideBy -> Store so the final output is serial and GPU-decodable.
/// Passing @c std::nullopt selects GCD divisor discovery.
template <typename T>
std::string encodeDivideBySerialFrame(
        const std::vector<T>& values,
        std::optional<uint64_t> explicitDivisor,
        bool compressedChecksum = true,
        bool contentChecksum    = true);

/// Reflects the encoded quotient stream and private codec header from the last
/// divide_by (ID 53) node in the final chunk of @p frame. Returns empty fields
/// if the final chunk does not contain divide_by.
DivideByStreams reflectDivideByRun(const std::string& frame);

} // namespace openzl::gpu::test
