// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include "contrib/gpu/src/codecs/bitpack/decode_bitpack.cuh"

namespace openzl::gpu {

// All nonempty runs must be 3-bit fields with byte output.
void launchDirectBytePackets(
        const BitpackRange* runs_d,
        uint32_t count,
        cudaStream_t stream,
        bool blockChunks);

// Every tile uses the same eligible compressed U8, U32, or U64 format.
void launchStagedBitpackPackets(
        const BitpackPacketTile* chunks_d,
        uint32_t count,
        unsigned width,
        unsigned bits,
        cudaStream_t stream);

// Small byte-output waves can pass host descriptors as launch parameters.
bool tryLaunchInlineStagedBitpackBytes(
        const std::byte* chunks_h,
        uint32_t count,
        unsigned bits,
        cudaStream_t stream);

enum class StagedU32BitpackMode {
    Aligned,
    Realigned,
    SplitStore,
    ShiftedStore
};

// A warp owns a whole short range; a CTA stages and decodes one long
// chunk. Packet stores have an exact-byte fallback for other output skews.
void launchStagedU32BitpackRuns(
        const BitpackRange* runs_d,
        uint32_t count,
        cudaStream_t stream,
        StagedU32BitpackMode mode,
        bool blockChunks);

} // namespace openzl::gpu
