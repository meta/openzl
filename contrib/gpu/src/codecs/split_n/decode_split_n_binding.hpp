// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#pragma once

namespace openzl::gpu {

struct BoundCodecRun;
struct CodecRunInfo;

bool isSplitNRun(const CodecRunInfo& run);
bool isBoundSplitNRun(const BoundCodecRun& run);

} // namespace openzl::gpu
