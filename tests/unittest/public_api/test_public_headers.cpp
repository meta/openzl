// Copyright (c) Meta Platforms, Inc. and affiliates.

// Must stay the first include: this test checks the umbrella header compiles
// on its own.
#include "openzl/openzl.h" // IWYU pragma: keep

#include <gtest/gtest.h>

namespace openzl::tests {

TEST(PublicHeadersTest, UmbrellaHeaderIsSelfContained) {}

} // namespace openzl::tests
