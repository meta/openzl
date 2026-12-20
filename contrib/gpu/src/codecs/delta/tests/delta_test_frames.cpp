// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/delta/tests/delta_test_frames.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <memory>
#include <string>
#include <string_view>

#include "contrib/gpu/testkit/frame_factory.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/FrameInfo.hpp"
#include "openzl/decompress/dctx2.h"
#include "openzl/openzl.hpp"
#include "openzl/zl_reflection.h"

namespace openzl::gpu::test {
namespace {

template <typename T>
void copyBytes(std::vector<T>& dst, const void* src_h, size_t bytes)
{
    dst.clear();
    if (bytes != 0) {
        const auto* begin_h = static_cast<const T*>(src_h);
        dst.assign(begin_h, begin_h + bytes);
    }
}

void readHeader(
        DeltaTestRun& run,
        const std::string& frame,
        size_t chunkOffset,
        size_t codecIndex)
{
    // Get the codec header from the actual chunk; the frame header size
    // alone does not include the formal chunk header.
    DCtx dctx;
    const FrameInfo info{ std::string_view{ frame } };
    ASSERT_FALSE(ZL_isError(DCTX_initFromFrameInfo(dctx.get(), info.get())));
    const auto chunk = DCTX_prepareFrameChunk(
            dctx.get(), frame.data(), frame.size(), chunkOffset);
    ASSERT_FALSE(ZL_RES_isError(chunk));
    const auto* header = DCtx_getFrameHeader(dctx.get());
    ASSERT_NE(header, nullptr);
    ASSERT_LT(codecIndex, header->nbDTransforms);
    const auto& node = VECTOR_AT(header->nodes, codecIndex);
    const size_t offset =
            chunkOffset + ZL_RES_value(chunk).chunkHeaderSize + node.trhStart;
    ASSERT_LE(offset, frame.size());
    ASSERT_LE(node.trhSize, frame.size() - offset);
    copyBytes(run.header, frame.data() + offset, node.trhSize);
}

} // namespace

void encodeDeltaTestRun(DeltaTestRun& run, size_t count)
{
    run.original.resize(count * run.width);
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t nearMax  = kMax - 2 - ((count + run.version) % 32);
    for (size_t i = 0; i < count; ++i) {
        // Cross both ends of every element width and vary the carries
        // between CUDA scan tiles. The source is serialized little-endian.
        const uint64_t value = i % 5 == 0 ? nearMax
                : i % 5 == 1              ? 3
                : i % 5 == 2              ? kMax - 7
                                          : i * uint64_t{ 0x9e3779b97f4a7c15 };
        for (size_t byte = 0; byte < run.width; ++byte) {
            run.original[i * run.width + byte] =
                    static_cast<uint8_t>(value >> (byte * 8));
        }
    }

    // Versions before 14 require a serial frame input. The conversion node
    // supplies numeric input to the real delta encoder at either version.
    Compressor compressor;
    const GraphID delta = compressor.buildStaticGraph(
            nodes::DeltaInt::node, { graphs::Store{}() });
    const GraphID graph =
            nodes::ConvertSerialToNumLE{ static_cast<int>(run.width) }(
                    compressor, delta);
    const auto input =
            Input::refSerial(run.original.data(), run.original.size());
    const std::string frame =
            testkit::makeFrameWithGraph(compressor, graph, input, run.version);
    ASSERT_TRUE(testkit::decompressedEquals(frame, input));
    const std::unique_ptr<ZL_ReflectionCtx, decltype(&ZL_ReflectionCtx_free)>
            ctx(ZL_ReflectionCtx_create(), ZL_ReflectionCtx_free);
    ASSERT_NE(ctx, nullptr);
    const ZL_Report result = ZL_ReflectionCtx_setCompressedFrame(
            ctx.get(), frame.data(), frame.size());
    ASSERT_FALSE(ZL_isError(result))
            << ZL_ErrorCode_toString(ZL_errorCode(result));
    ASSERT_EQ(ZL_ReflectionCtx_getFrameFormatVersion(ctx.get()), run.version);

    for (size_t i = 0; i < ZL_ReflectionCtx_getNumCodecs_lastChunk(ctx.get());
         ++i) {
        const auto* codec = ZL_ReflectionCtx_getCodec_lastChunk(ctx.get(), i);
        if (!ZL_CodecInfo_isStandardCodec(codec)
            || ZL_CodecInfo_getCodecID(codec)
                    != ZL_StandardTransformID_delta_int) {
            continue;
        }
        ASSERT_EQ(ZL_CodecInfo_getNumOutputs(codec), 1);
        const auto* data = ZL_CodecInfo_getOutput(codec, 0);
        ASSERT_EQ(ZL_DataInfo_getType(data), ZL_Type_numeric);
        ASSERT_EQ(ZL_DataInfo_getEltWidth(data), run.width);
        copyBytes(
                run.encoded,
                ZL_DataInfo_getDataPtr(data),
                ZL_DataInfo_getContentSize(data));
        ASSERT_NO_FATAL_FAILURE(readHeader(
                run, frame, ZL_ReflectionCtx_getFrameHeaderSize(ctx.get()), i));
        return;
    }
    FAIL() << "missing delta node in CPU frame";
}

} // namespace openzl::gpu::test
