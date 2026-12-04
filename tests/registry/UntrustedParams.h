// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <vector>

#include "openzl/cpp/Compressor.hpp"
#include "tests/datagen/DataGen.h"
#include "tests/registry/OpenZLComponent.h"

namespace openzl::tests {

/**
 * @returns At most @p num graphs, each headed by one of @p component's
 * `paramTargets()` carrying untrusted parameters drawn by @p gen: int and copy
 * parameters, mostly under the target's IDs, with arbitrary values and sizes.
 * Only targets a serialized compressor can contain are used, and their
 * reference parameters are kept, so the graphs stay serializable.
 *
 * Compression with these graphs may fail, but must not crash, and a frame it
 * produces must round trip.
 */
std::vector<GraphID> generateUntrustedParamGraphs(
        const OpenZLComponent& component,
        Compressor& compressor,
        datagen::DataGen& gen,
        size_t num);

/**
 * @returns For every ID of every `paramTargets()` entry of @p component, graphs
 * headed by the target carrying, under that ID, a copy parameter of 1, 16 or
 * 64 bytes drawn by @p gen, or an int parameter.
 */
std::vector<GraphID> enumerateUntrustedParamGraphs(
        const OpenZLComponent& component,
        Compressor& compressor,
        datagen::DataGen& gen);

} // namespace openzl::tests
