// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/partition/tests/partition_test_frames.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "contrib/gpu/src/planning/decode_planner.hpp"
#include "contrib/gpu/testkit/frame_factory.h"
#include "contrib/gpu/testkit/staged_host_frame.h"
#include "openzl/common/vector.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/CParam.hpp"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/decompress/dctx2.h"
#include "openzl/decompress/decode_frameheader.h"
#include "openzl/openzl.hpp"
#include "openzl/zl_common_types.h"
#include "openzl/zl_data.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_reflection.h"
#include "openzl/zl_version.h"

namespace openzl::gpu::test {

template <typename T>
std::vector<T> makePartitionValues(
        size_t numElts,
        uint64_t minVal,
        uint64_t maxVal,
        unsigned seed)
{
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<uint64_t> dist(minVal, maxVal);
    std::vector<T> values(numElts);
    for (T& v : values) {
        v = static_cast<T>(dist(rng));
    }
    return values;
}

template <typename T>
PartitionStreams encodePartition(
        const std::vector<T>& values,
        const nodes::Partition& partitionNode)
{
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    const GraphID graph =
            partitionNode(compressor, graphs::Store{}(), graphs::Store{}());
    const std::string frame = testkit::makeFrameWithGraph(
            compressor,
            graph,
            Input::refNumeric<T>(values.data(), values.size()));

    const std::unique_ptr<ZL_ReflectionCtx, void (*)(ZL_ReflectionCtx*)> rctx{
        ZL_ReflectionCtx_create(), ZL_ReflectionCtx_free
    };
    if (rctx == nullptr
        || ZL_isError(ZL_ReflectionCtx_setCompressedFrame(
                rctx.get(), frame.data(), frame.size()))) {
        throw std::runtime_error("cannot reflect partition frame");
    }

    PartitionStreams streams;
    streams.eltWidth = sizeof(T);
    bool found       = false;
    for (size_t i = 0; i < ZL_ReflectionCtx_getNumCodecs_lastChunk(rctx.get());
         ++i) {
        const ZL_CodecInfo* const codec =
                ZL_ReflectionCtx_getCodec_lastChunk(rctx.get(), i);
        if (!ZL_CodecInfo_isStandardCodec(codec)
            || ZL_CodecInfo_getCodecID(codec)
                    != ZL_StandardTransformID_partition) {
            continue;
        }
        found = true;
        for (size_t o = 0; o < ZL_CodecInfo_getNumOutputs(codec); ++o) {
            const ZL_DataInfo* const data = ZL_CodecInfo_getOutput(codec, o);
            const auto* const begin =
                    static_cast<const uint8_t*>(ZL_DataInfo_getDataPtr(data));
            const size_t bytes = ZL_DataInfo_getContentSize(data);
            if (ZL_DataInfo_getType(data) == ZL_Type_numeric) {
                EXPECT_EQ(ZL_DataInfo_getEltWidth(data), size_t{ 1 });
                streams.buckets.assign(begin, begin + bytes);
            } else if (ZL_DataInfo_getType(data) == ZL_Type_serial) {
                streams.offsets.assign(begin, begin + bytes);
            }
        }
        break;
    }

    // Extract the wire codec header via the GPU chunk stager because
    // ZL_ReflectionCtx offsets transform headers from frameHeaderSize rather
    // than chunkHeaderSize on v21+ chunked frames.
    testkit::StagedHostFrame staged{ frame };
    bool foundHeader = false;
    for (const PreparedGpuChunkView& view : staged.views()) {
        const DFH_Struct* const dfh = DCtx_getFrameHeader(view.dctx);
        if (dfh == nullptr) {
            continue;
        }
        const size_t numNodes = VECTOR_SIZE(dfh->nodes);
        for (size_t n = 0; n < numNodes; ++n) {
            const DFH_NodeInfo& node = VECTOR_AT(dfh->nodes, n);
            if (node.trpid.trt == trt_standard
                && node.trpid.trid == ZL_StandardTransformID_partition) {
                const poly::span<const std::byte> hdr =
                        view.transformHeaders_h.subspan(
                                node.trhStart, node.trhSize);
                streams.codecHeader_h.assign(hdr.begin(), hdr.end());
                foundHeader = true;
                break;
            }
        }
        if (foundHeader) {
            break;
        }
    }
    if (!found) {
        throw std::runtime_error("partition codec did not land in frame");
    }
    if (!foundHeader) {
        throw std::runtime_error("partition codec header not found in frame");
    }
    if (streams.buckets.size() != values.size()) {
        throw std::runtime_error(
                "reflected partition bucket count differs from input size");
    }
    return streams;
}

template <typename T>
std::string makePartitionSerialFrame(
        const std::vector<T>& values,
        const nodes::Partition& partitionNode,
        bool enableChecksums)
{
    Compressor compressor;
    compressor.setParameter(CParam::FormatVersion, ZL_MAX_FORMAT_VERSION);
    compressor.setParameter(
            CParam::CompressedChecksum,
            enableChecksums ? ZL_TernaryParam_enable : ZL_TernaryParam_disable);
    compressor.setParameter(
            CParam::ContentChecksum,
            enableChecksums ? ZL_TernaryParam_enable : ZL_TernaryParam_disable);
    const GraphID partGraph =
            partitionNode(compressor, graphs::Store{}(), graphs::Store{}());
    const GraphID graph = nodes::ConvertSerialToNumLE(
            static_cast<int>(sizeof(T)))(compressor, partGraph);
    return testkit::makeFrameWithGraph(
            compressor,
            graph,
            Input::refSerial(values.data(), values.size() * sizeof(T)));
}

template <typename T>
std::string bytesOfValues(const std::vector<T>& values)
{
    return { reinterpret_cast<const char*>(values.data()),
             values.size() * sizeof(T) };
}

#define INSTANTIATE_PARTITION_TEST_FRAMES(T)                       \
    template std::vector<T> makePartitionValues<T>(                \
            size_t, uint64_t, uint64_t, unsigned);                 \
    template PartitionStreams encodePartition<T>(                  \
            const std::vector<T>&, const nodes::Partition&);       \
    template std::string makePartitionSerialFrame<T>(              \
            const std::vector<T>&, const nodes::Partition&, bool); \
    template std::string bytesOfValues<T>(const std::vector<T>&);

INSTANTIATE_PARTITION_TEST_FRAMES(uint8_t)
INSTANTIATE_PARTITION_TEST_FRAMES(uint16_t)
INSTANTIATE_PARTITION_TEST_FRAMES(uint32_t)
INSTANTIATE_PARTITION_TEST_FRAMES(uint64_t)

#undef INSTANTIATE_PARTITION_TEST_FRAMES

} // namespace openzl::gpu::test
