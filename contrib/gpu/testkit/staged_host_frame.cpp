// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/testkit/staged_host_frame.h"

#include <cstddef>
#include <stdexcept>
#include <utility>

#include "contrib/gpu/testkit/host_frame.h"
#include "contrib/gpu/testkit/host_memory_backend.h"

namespace openzl::gpu::testkit {

StagedHostFrame::StagedHostFrame(std::string frame)
        : frame_(std::move(frame)), device_(makeHostMemoryDevice())
{
    const poly::span<const std::byte> frame_h = StagedHostFrame::frame();
    if (ZL_isError(
                appendHostFrame(device_->unboundStream(), frame_h, parsed_))) {
        throw std::runtime_error("cannot parse the frame");
    }
    DCtxPool pool;
    Result<std::vector<PreparedGPUChunk>> prepared =
            prepareChunksForPlanning(parsed_, pool);
    if (prepared.isError()) {
        throw std::runtime_error("cannot prepare chunks for planning");
    }
    prepared_ = std::move(prepared).value();
    views_.reserve(prepared_.size());
    chunks_d_.reserve(prepared_.size());
    for (PreparedGPUChunk& chunk : prepared_) {
        views_.push_back(viewOf(chunk));
        chunks_d_.push_back(frame_h.data() + chunk.chunk.chunkOffset);
    }
}

StagedHostFrame::~StagedHostFrame() = default;

} // namespace openzl::gpu::testkit
