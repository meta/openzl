// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/device/cuda_gather_jump_tables.cuh"

#include "contrib/gpu/src/common/cuda_launch.cuh"

namespace openzl::gpu {
namespace {

namespace jt = jump_table;

constexpr unsigned kWarpSize      = 32;
constexpr unsigned kWarpsPerBlock = 4;
constexpr unsigned kFullMask      = 0xFFFFFFFFU;
/// Pieces that the warp decodes, one per lane, before it copies them.
constexpr unsigned kPiecesPerBatch = kWarpSize;

__device__ void warpCopy(
        std::byte* __restrict__ dst,
        const uint8_t* __restrict__ src,
        uint64_t size,
        unsigned lane)
{
    for (uint64_t i = lane; i < size; i += kWarpSize) {
        dst[i] = static_cast<std::byte>(src[i]);
    }
}

__device__ unsigned long long broadcast(unsigned long long value)
{
    return __shfl_sync(kFullMask, value, 0);
}

__device__ uint64_t broadcast64(uint64_t value)
{
    return static_cast<uint64_t>(
            broadcast(static_cast<unsigned long long>(value)));
}

/// The sum of @p value over the lanes of the warp, in every lane.
__device__ uint64_t warpSum(uint64_t value)
{
    for (unsigned delta = kWarpSize / 2; delta > 0; delta /= 2) {
        value += __shfl_xor_sync(kFullMask, value, delta);
    }
    return value;
}

/**
 * The pieces of one batch, one per lane: chunk headers or ranges of the frame.
 */
struct PieceBatch {
    uint64_t offset[kPiecesPerBatch];
    /// Bytes of the batch before each piece. Each lane first stores the size
    /// of its piece at its index plus 1, and lane 0 turns the sizes into
    /// these sums.
    uint64_t start[kPiecesPerBatch + 1];
};

/**
 * Copies the @p count pieces of @p batch to @p dst, back to back. The lanes
 * walk the bytes of the whole batch, so many small pieces copy in parallel and
 * the writes to @p dst stay contiguous across the warp.
 */
__device__ void copyBatch(
        std::byte* __restrict__ dst,
        const uint8_t* __restrict__ src,
        const PieceBatch& batch,
        unsigned count,
        unsigned lane)
{
    const uint64_t total = batch.start[count];
    unsigned piece       = 0;
    for (uint64_t i = lane; i < total; i += kWarpSize) {
        // i only grows, so the piece of byte i is at or after the last one.
        while (i >= batch.start[piece + 1]) {
            ++piece;
        }
        dst[i] = static_cast<std::byte>(
                src[batch.offset[piece] + (i - batch.start[piece])]);
    }
}

/**
 * Copies the pieces that @p next decodes, @p count in all, to @p out at
 * @p pos, in batches. In each batch, lane i calls @p next(first + i, offset,
 * size) for one piece; it returns false for a piece that it rejects. Lane 0
 * then checks that each piece fits in the @p limit bytes after @p out.
 *
 * @returns Whether every piece was read and copied. @p pos ends after the
 * last copied byte.
 */
template <typename Next>
__device__ bool copyPieces(
        std::byte* out,
        const uint8_t* src,
        uint64_t count,
        uint64_t limit,
        uint64_t& pos,
        PieceBatch& batch,
        unsigned lane,
        Next&& next)
{
    for (uint64_t first = 0; first < count; first += kPiecesPerBatch) {
        const auto inBatch = static_cast<unsigned>(
                min(uint64_t{ kPiecesPerBatch }, count - first));
        bool readOk = true;
        if (lane < inBatch) {
            uint64_t size = 0;
            readOk        = next(first + lane, batch.offset[lane], size);
            batch.start[lane + 1] = size;
        }
        if (!__all_sync(kFullMask, readOk)) {
            return false;
        }
        __syncwarp();
        bool fits = true;
        if (lane == 0) {
            batch.start[0] = 0;
            for (unsigned i = 0; fits && i < inBatch; ++i) {
                const uint64_t size = batch.start[i + 1];
                fits = pos <= limit && size <= limit - pos - batch.start[i];
                batch.start[i + 1] = batch.start[i] + size;
            }
        }
        __syncwarp();
        if (broadcast(fits ? 1ULL : 0ULL) == 0) {
            return false;
        }
        copyBatch(out + pos, src, batch, inBatch, lane);
        pos += batch.start[inBatch];
        // The lanes must not overwrite the batch while other lanes read it.
        __syncwarp();
    }
    return true;
}

/**
 * The sums of the checks of one frame's chunks, which the lanes of a warp make
 * one chunk per lane at a time. Each lane makes the checks of
 * @c jump_table::planHeadsGather for its chunks.
 */
struct GatherSums {
    bool chunksOk;
    uint64_t headersBytes;
};

/// Checks the chunks of @p gather, one chunk per lane at a time, and gives the
/// sums of the warp in every lane.
__device__ GatherSums sumGather(const jt::HeadsGather& gather, unsigned lane)
{
    GatherSums sums{ true, 0 };
    if (gather.status == jt::GatherStatus::Ok) {
        for (uint64_t i = lane;
             sums.chunksOk && i < gather.directory.numChunks();
             i += kWarpSize) {
            jt::DirectoryChunk chunk{};
            sums.chunksOk = gather.directory.chunk(i, chunk);
            sums.headersBytes += sums.chunksOk
                    ? chunk.formalHeaderSize + chunk.transformHeadersSize
                    : 0;
        }
    }
    sums.chunksOk = __all_sync(kFullMask, sums.chunksOk);
    // The chunks lie apart inside the frame, so the sum is at most the frame
    // size.
    sums.headersBytes = warpSum(sums.headersBytes);
    return sums;
}

/**
 * Sets the status and the size of @p gather from the sums of the warp, as
 * @c jump_table::planHeadsGather does, and the slot of a frame that the warp
 * does not copy. Lane 0 calls it.
 */
__device__ void finishGather(
        const jt::GatherFrame& frame,
        const GatherSums& sums,
        jt::HeadsGather& gather,
        jt::GatherSlot& slot)
{
    if (gather.status == jt::GatherStatus::Ok && !sums.chunksOk) {
        gather.status = jt::GatherStatus::Corrupt;
    }
    if (gather.status == jt::GatherStatus::Ok) {
        // The marker is the last byte of the frame.
        gather.size += sums.headersBytes + 1;
        if (gather.size > frame.capacity) {
            gather.status = jt::GatherStatus::Overflow;
        }
    }
    if (gather.status != jt::GatherStatus::Ok) {
        // An overflowed frame reports the capacity that it needs.
        slot = { static_cast<uint32_t>(gather.status),
                 0,
                 gather.status == jt::GatherStatus::Overflow ? gather.size : 0,
                 0 };
    }
}

/**
 * One warp gathers the heads of one frame. Each lane locates the trailer and
 * opens the chunk directory, so every lane reads the same few bytes. The lanes
 * check the chunks of the directory and sum their headers sizes (see
 * @c sumGather). The warp copies the trailer (lead-in, records, and tail), the
 * frame head, each batch of chunk headers, and the end-of-frame marker, with
 * the sizes of lane 0.
 */
__device__ void gatherHeads(
        const jt::GatherFrame& frame,
        jt::GatherSlot& slot,
        std::byte* data,
        PieceBatch& batch,
        unsigned lane)
{
    jt::HeadsGather gather = jt::locateHeads(frame.src_d, frame.srcSize);
    const GatherSums sums  = sumGather(gather, lane);
    if (lane == 0) {
        finishGather(frame, sums, gather, slot);
    }
    const auto status = static_cast<jt::GatherStatus>(
            broadcast(static_cast<unsigned long long>(gather.status)));
    if (status != jt::GatherStatus::Ok) {
        return;
    }
    const uint64_t trailerSize =
            jt::kLeadInSize + broadcast64(gather.recordsSize) + jt::kTailSize;
    const uint64_t trailerOffset = broadcast64(gather.trailerOffset);
    const uint64_t frameHeadSize = broadcast64(gather.frameHeadSize);
    const uint64_t size          = broadcast64(gather.size);
    std::byte* const out         = data + frame.base;
    // locateHeads sized these copies within size, which fits the capacity.
    warpCopy(out, frame.src_d + trailerOffset, trailerSize, lane);
    uint64_t pos = trailerSize;
    warpCopy(out + pos, frame.src_d, frameHeadSize, lane);
    pos += frameHeadSize;

    // The lanes read the directory again from device memory, so they check
    // each chunk again: each store must stay within the size of lane 0.
    bool copied = copyPieces(
            out,
            frame.src_d,
            broadcast64(gather.directory.numChunks()),
            size,
            pos,
            batch,
            lane,
            [&](uint64_t i, uint64_t& offset, uint64_t& headersSize) {
                jt::DirectoryChunk chunk{};
                if (i >= gather.directory.numChunks()
                    || !gather.directory.chunk(i, chunk)) {
                    return false;
                }
                offset = chunk.offset;
                headersSize =
                        chunk.formalHeaderSize + chunk.transformHeadersSize;
                return true;
            });
    copied = copied && pos + 1 == size;
    if (copied && lane == 0) {
        out[pos] = static_cast<std::byte>(frame.src_d[gather.frameSize - 1]);
    }
    if (lane == 0) {
        slot = copied
                ? jt::GatherSlot{ static_cast<uint32_t>(jt::GatherStatus::Ok),
                                  gather.recordsSize,
                                  size,
                                  gather.frameSize }
                : jt::GatherSlot{
                      static_cast<uint32_t>(jt::GatherStatus::Corrupt), 0, 0, 0
                  };
    }
}

/**
 * One warp copies the ranges of one frame. The lanes read the ranges in
 * batches, one range per lane, and check each against the frame. Lane 0
 * checks each batch against the capacity, and the warp copies it.
 */
__device__ void gatherRanges(
        const jt::GatherFrame& frame,
        const jt::GatherRange* ranges,
        uint64_t numRanges,
        jt::GatherSlot& slot,
        std::byte* data,
        PieceBatch& batch,
        unsigned lane)
{
    const bool listed = frame.firstRange <= numRanges
            && frame.numRanges <= numRanges - frame.firstRange;
    uint64_t pos      = 0;
    const bool copied = listed
            && copyPieces(data + frame.base,
                          frame.src_d,
                          frame.numRanges,
                          frame.capacity,
                          pos,
                          batch,
                          lane,
                          [&](uint64_t i, uint64_t& offset, uint64_t& size) {
                              const jt::GatherRange range =
                                      ranges[frame.firstRange + i];
                              offset = range.offset;
                              size   = range.size;
                              return jt::rangeFits(range, frame.srcSize);
                          });
    if (lane == 0) {
        slot = copied
                ? jt::GatherSlot{ static_cast<uint32_t>(jt::GatherStatus::Ok),
                                  0,
                                  pos,
                                  0 }
                : jt::GatherSlot{
                      static_cast<uint32_t>(jt::GatherStatus::Corrupt), 0, 0, 0
                  };
    }
}

/** One warp gathers one frame, in the mode of the launch. */
__global__ void gatherJumpTablesKernel(
        jt::GatherMode mode,
        const jt::GatherFrame* frames,
        uint32_t numFrames,
        const jt::GatherRange* ranges,
        uint64_t numRanges,
        jt::GatherSlot* slots,
        std::byte* data)
{
    __shared__ PieceBatch batches[kWarpsPerBlock];
    const unsigned warp     = threadIdx.x / kWarpSize;
    const unsigned lane     = threadIdx.x % kWarpSize;
    const uint64_t frameIdx = uint64_t{ blockIdx.x } * kWarpsPerBlock + warp;
    if (frameIdx >= numFrames) {
        return;
    }
    const jt::GatherFrame frame = frames[frameIdx];
    if (mode == jt::GatherMode::Heads) {
        gatherHeads(frame, slots[frameIdx], data, batches[warp], lane);
    } else {
        gatherRanges(
                frame,
                ranges,
                numRanges,
                slots[frameIdx],
                data,
                batches[warp],
                lane);
    }
}

} // namespace

cudaError_t launchGatherJumpTables(
        jt::GatherMode mode,
        const jt::GatherFrame* frames_d,
        uint32_t numFrames,
        const jt::GatherRange* ranges_d,
        uint64_t numRanges,
        jt::GatherSlot* slots_d,
        std::byte* data_d,
        cudaStream_t stream)
{
    if (numFrames == 0) {
        return cudaSuccess;
    }
    const auto blocks = static_cast<unsigned>(
            (uint64_t{ numFrames } + kWarpsPerBlock - 1) / kWarpsPerBlock);
    return launchKernel(
            gatherJumpTablesKernel,
            dim3{ blocks },
            dim3{ kWarpsPerBlock * kWarpSize },
            0,
            stream,
            mode,
            frames_d,
            numFrames,
            ranges_d,
            numRanges,
            slots_d,
            data_d);
}

} // namespace openzl::gpu
