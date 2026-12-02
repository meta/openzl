// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/codecs/zstd/decode_zstd_binding.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>

#include "openzl/codecs/zstd/decode_zstd_binding.h"
#include "openzl/common/errors_internal.h"
#include "openzl/common/wire_format.h"

namespace openzl::gpu {
namespace {

bool isSerialBytes(const StreamShape& shape)
{
    return shape.type == ZL_Type_serial && shape.eltWidth == 1;
}

} // namespace

std::optional<ZstdFrameInfo> zstdFrameInfoOf(const CodecRunInfo& run)
{
    if (run.transform.trt != trt_standard
        || run.transform.trid != ZL_StandardTransformID_zstd
        || run.inputs.size() != 1 || run.outputs.size() != 1) {
        return std::nullopt;
    }
    const InputStreamInfo& input   = run.inputs.front();
    const OutputStreamInfo& output = run.outputs.front();
    if (!isSerialBytes(input.shape) || !isSerialBytes(output.shape)
        || input.planningPrefix_h.empty()
        || input.planningPrefix_h.size() > input.availableStorage.dataBytes) {
        return std::nullopt;
    }
    ZL_RESULT_OF(DI_ZstdInputInfo)
    const info = DI_zstd_readInputInfo(
            input.planningPrefix_h.data(),
            input.planningPrefix_h.size(),
            run.frameFormatVersion,
            nullptr);
    if (ZL_RES_isError(info)) {
        return std::nullopt;
    }
    const DI_ZstdInputInfo& inputInfo = ZL_RES_value(info);
    if (inputInfo.dictID != 0 || inputInfo.dstEltWidth != 1
        || inputInfo.dstSize != output.shape.numElts
        || output.storageSize.dataBytes < output.shape.numElts) {
        return std::nullopt;
    }
    return ZstdFrameInfo{
        .frameOffset = inputInfo.frameOffset,
        .srcSize     = input.availableStorage.dataBytes - inputInfo.frameOffset,
        .dstSize     = static_cast<size_t>(inputInfo.dstSize),
        .magicless   = inputInfo.magicless,
    };
}

std::optional<ZstdFrame> asZstdFrame(const BoundCodecRun& run)
{
    const std::optional<ZstdFrameInfo> frameInfo = zstdFrameInfoOf(run.info);
    if (!frameInfo.has_value() || run.inputs.size() != 1
        || run.outputs.size() != 1) {
        return std::nullopt;
    }
    const BoundInputStream& input   = run.inputs.front();
    const BoundOutputStream& output = run.outputs.front();
    if (input.data_d == nullptr
        || (frameInfo->dstSize != 0 && output.data_d == nullptr)) {
        return std::nullopt;
    }
    return ZstdFrame{
        .src_d = static_cast<const uint8_t*>(input.data_d)
                + frameInfo->frameOffset,
        .srcSize   = frameInfo->srcSize,
        .dst_d     = static_cast<uint8_t*>(output.data_d),
        .dstSize   = frameInfo->dstSize,
        .magicless = frameInfo->magicless,
    };
}

} // namespace openzl::gpu
