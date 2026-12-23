// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/testkit/jump_table_frame.h"

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "contrib/gpu/src/common/result.hpp"
#include "contrib/gpu/src/decompress/jump_table.hpp"

namespace openzl::gpu::testkit {

std::string withJumpTable(const std::string& frame)
{
    Result<JumpTable> table = buildJumpTable(
            { reinterpret_cast<const std::byte*>(frame.data()), frame.size() });
    if (table.isError()) {
        throw std::runtime_error("cannot write the jump table of the frame");
    }
    Result<std::vector<std::byte>> const trailer =
            encodeJumpTable(table.value());
    if (trailer.isError()) {
        throw std::runtime_error("cannot write the jump table of the frame");
    }
    const std::vector<std::byte>& bytes = trailer.value();
    return frame
            + std::string(
                    reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

} // namespace openzl::gpu::testkit
