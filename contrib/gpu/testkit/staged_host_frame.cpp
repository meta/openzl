// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/testkit/staged_host_frame.h"

#include <cstddef>
#include <stdexcept>
#include <utility>

#include "contrib/gpu/testkit/host_memory_device.h"

namespace openzl::gpu::testkit {

StagedHostFrame::StagedHostFrame(std::string frame)
        : frame_(std::move(frame)), device_(makeHostMemoryDevice())
{
    const poly::span<const std::byte> frame_d = StagedHostFrame::frame();
    if (ZL_isError(
                parseDeviceFrame(device_->defaultStream(), frame_d, parsed_))) {
        throw std::runtime_error("cannot parse the frame");
    }
    Result<std::vector<PreparedGPUChunk>> prepared =
            prepareChunksForPlanning(parsed_);
    if (prepared.isError()) {
        throw std::runtime_error("cannot prepare chunks for planning");
    }
    prepared_ = std::move(prepared).value();
    views_.reserve(prepared_.size());
    chunks_d_.reserve(prepared_.size());
    for (PreparedGPUChunk& chunk : prepared_) {
        views_.push_back(viewOf(chunk));
        chunks_d_.push_back(
                parsed_.frames[chunk.chunk.frameIdx].src_d
                + chunk.chunk.chunkOffset);
    }
}

StagedHostFrame::~StagedHostFrame() = default;

} // namespace openzl::gpu::testkit
