// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>

#include "contrib/gpu/src/codecs/transpose/decode_transpose_cuda.hpp"
#include "contrib/gpu/src/decompress/tests/decompress_on_gpu.h"
#include "contrib/gpu/testkit/frame_factory.h"
#include "openzl/compress/private_nodes.h"
#include "openzl/openzl.hpp"
#include "tests/utils.h"

namespace openzl::gpu {
namespace {

using testkit::decompressOnGpu;

/// A frame that transposes @p data into @p width stored streams. GPU decoding
/// supports only a serial output, so the graph converts serial to struct.
std::string transposeFrame(const std::string& data, size_t width)
{
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID transpose =
            tests::buildTrivialGraph(compressor.get(), ZL_NODE_TRANSPOSE_SPLIT);
    return testkit::makeFrameWithGraph(
            compressor,
            nodes::ConvertSerialToStruct{ static_cast<int>(width) }(
                    compressor, transpose),
            Input::refSerial(data.data(), data.size()));
}

std::string randomBytes(size_t n, uint64_t seed)
{
    std::mt19937_64 rng{ seed };
    std::string out(n, '\0');
    for (char& c : out) {
        c = static_cast<char>(rng());
    }
    return out;
}

TEST(TransposeSplitEndToEndTest, DecodesEveryWidth)
{
    // Widths 2, 4, and 8 have a vector step, which an aligned output takes,
    // and width 1 aliases its input. The odd element count leaves a tail
    // after the vector steps.
    for (const size_t width : { 1, 2, 3, 4, 5, 6, 7, 8 }) {
        const std::string data  = randomBytes(width * 100003, width);
        const std::string frame = transposeFrame(data, width);
        ZL_ErrorCode code       = ZL_ErrorCode_no_error;

        const std::string decoded = decompressOnGpu(frame, data.size(), code);

        ASSERT_EQ(code, ZL_ErrorCode_no_error)
                << "width " << width << ": " << ZL_ErrorCode_toString(code);
        EXPECT_EQ(decoded, data) << "width " << width;
    }
}

TEST(TransposeSplitEndToEndTest, RejectsARunOverTheSliceLimitInMeasure)
{
    // One launch indexes slices with 32 bits. A run that needs more slices
    // must fail while its planning task plans, with the code that sends its
    // frame to the CPU. A real run of that size is impractical, so the run
    // has only a shape. This fails if measure accepts the run, so that the
    // launch fails the whole call later.
    const DecodeKernel& kernel = transposeSplitCudaKernels().front();
    std::array<InputStreamInfo, 1> inputs{};
    inputs[0].shape.numElts = std::numeric_limits<size_t>::max() / 2;
    const CodecRunInfo run{ .inputs = inputs };
    ShardMeasure measure;

    ZL_Report const result = kernel.measure({ &run, 1 }, measure);

    EXPECT_EQ(ZL_errorCode(result), ZL_ErrorCode_temporaryLibraryLimitation);
}

} // namespace
} // namespace openzl::gpu
