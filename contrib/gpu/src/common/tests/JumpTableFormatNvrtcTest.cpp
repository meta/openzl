// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <nvrtc.h>

// The trailer format header, as a caller that compiles it with NVRTC gets it.
// #embed does not search header maps, so the path is relative to this file.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
namespace {
const unsigned char kJumpTableFormat[] = {
#embed "../jump_table_format.hpp"
    ,
    0
};
} // namespace
#pragma clang diagnostic pop

namespace {

// NVRTC has no C or C++ library headers. A run-time compiler such as jitify
// gives these definitions, which are all that the header uses.
constexpr const char* kStdint = R"(
#pragma once
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
namespace std {
using ::uint8_t; using ::uint16_t; using ::uint32_t; using ::uint64_t;
}
)";

// NVRTC declares size_t itself.
constexpr const char* kStddef = R"(
#pragma once
namespace std { using ::size_t; }
)";

// A kernel that calls every device helper of the header: the format gate,
// the removal rule, the framing of the records, the chunk directory decoder,
// and the plan of a gather.
constexpr const char* kSource = R"(
#include "contrib/gpu/src/common/jump_table_format.hpp"

namespace jt = openzl::gpu::jump_table;

extern "C" __global__ void findTrailers(
        const uint8_t* const* srcs,
        const uint64_t* srcSizes,
        uint32_t numSources,
        uint64_t* frameSizes,
        uint32_t* statuses)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numSources) {
        return;
    }
    const jt::TrailerLocation location = jt::findJumpTable(srcs[i], srcSizes[i]);
    frameSizes[i] = jt::frameEnd(srcs[i], srcSizes[i]);
    jt::Record directory{};
    statuses[i] = location.status == jt::TrailerStatus::Found
            ? static_cast<uint32_t>(jt::findRecord(
                      srcs[i] + location.recordsOffset,
                      location.tail.recordsSize,
                      jt::Tag::ChunkDirectory,
                      directory))
            : static_cast<uint32_t>(location.status);
    jt::ChunkDirectory chunks;
    jt::DirectoryChunk chunk{};
    if (chunks.open(directory.payload, directory.size, frameSizes[i])
        && chunks.chunk(chunks.numChunks() - 1, chunk)) {
        frameSizes[i] += chunks.frameHeaderSize() + chunk.size
                + chunk.formalHeaderSize + chunk.transformHeadersSize;
    }
    const jt::HeadsGather gather = jt::planHeadsGather(srcs[i], srcSizes[i]);
    statuses[i] += static_cast<uint32_t>(gather.status) << 8;
    statuses[i] += static_cast<uint32_t>(
                           jt::locateHeads(srcs[i], srcSizes[i]).status)
            << 16;
    const jt::GatherRange range{ 0, srcSizes[i] };
    statuses[i] += jt::rangeFits(range, srcSizes[i]) ? 1U << 24 : 0U;
}
)";

/// Compiles @p source with the header for @p arch, and returns NVRTC's log;
/// @p ok receives whether the compile succeeded.
std::string compile(const char* source, const char* arch, bool& ok)
{
    const char* const names[] = {
        "contrib/gpu/src/common/jump_table_format.hpp",
        "cstdint",
        "cstddef",
    };
    const char* const texts[] = {
        reinterpret_cast<const char*>(kJumpTableFormat), kStdint, kStddef
    };
    nvrtcProgram program = nullptr;
    ok                   = false;
    if (nvrtcCreateProgram(&program, source, "trailer.cu", 3, texts, names)
        != NVRTC_SUCCESS) {
        ADD_FAILURE() << "NVRTC cannot create the program";
        return {};
    }
    // Destroys the program also if an allocation below throws.
    const std::unique_ptr<nvrtcProgram, void (*)(nvrtcProgram*)> owner{
        &program,
        [](nvrtcProgram* p) {
            EXPECT_EQ(nvrtcDestroyProgram(p), NVRTC_SUCCESS);
        }
    };
    const std::string archOption = std::string("--gpu-architecture=") + arch;
    const char* const options[]  = { archOption.c_str(), "-std=c++17" };
    ok             = nvrtcCompileProgram(program, 2, options) == NVRTC_SUCCESS;
    size_t logSize = 0;
    EXPECT_EQ(nvrtcGetProgramLogSize(program, &logSize), NVRTC_SUCCESS);
    std::string log(logSize, '\0');
    EXPECT_EQ(nvrtcGetProgramLog(program, log.data()), NVRTC_SUCCESS);
    return log;
}

// A caller can compile this header with NVRTC as C++17 with no C or C++
// library headers. This test compiles it for compute_75. This fails if the
// header includes another header, or uses a feature that NVRTC or compute_75
// lacks.
TEST(JumpTableFormatNvrtcTest, CompilesWithNvrtcForSm75)
{
    bool ok               = false;
    const std::string log = compile(kSource, "compute_75", ok);
    EXPECT_TRUE(ok) << log;
}

} // namespace
