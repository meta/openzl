// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <stddef.h>

#include "openzl/zl_errors.h" // ZL_Report

#ifdef __cplusplus
extern "C" {
#endif

/**
 * EXPERIMENTAL: jump tables for GPU decompression.
 *
 * A jump table is a trailer that a producer appends to a finished frame of
 * more than one chunk, right after its end-of-frame marker. It holds the
 * frame's chunk directory: the frame header size, and for each chunk its
 * size, the size of its formal header, and the size of its transform headers.
 * With it, the GPU decoder finds the chunks of a frame in device memory, and
 * copies their headers to the host, without a walk of the chunk headers. A
 * frame has at most one trailer, and only a frame of format 21 or later can
 * have one. A reader checks what it uses against the frame. The GPU decoder
 * removes the trailer, and plans a frame without a host copy from its table.
 * `ZL_GPU_Frame` says what the GPU decoder does with a frame whose table it
 * cannot use or whose table does not match the frame. Core does not know the
 * trailer, so a CPU decoder must pass the size from
 * `ZL_GPU_getFrameSizeWithoutJumpTable`. The format is not stable.
 */

/**
 * @brief Gets the size of the jump table of a frame.
 *
 * @param frame_h One complete frame in host memory, without a jump table.
 * @return The size in bytes, 0 for a frame of one chunk, which gets no table,
 * `formatVersion_unsupported` for a frame older than format 21, or an error if
 * the frame does not parse, such as a frame that already has a trailer.
 */
ZL_Report ZL_GPU_jumpTableSize(const void* frame_h, size_t frameSize);

/**
 * @brief Writes the jump table of a frame.
 *
 * Append the written bytes right after the frame. The frame and its table then
 * form one GPU frame of `frameSize` plus the returned size.
 *
 * @param frame_h One complete frame in host memory, without a jump table.
 * @return The size written, 0 for a frame of one chunk, which gets no table,
 * `dstCapacity_tooSmall` if `dst_h` cannot hold the table (see
 * `ZL_GPU_jumpTableSize`), or an error of `ZL_GPU_jumpTableSize`.
 */
ZL_Report ZL_GPU_writeJumpTable(
        void* dst_h,
        size_t dstCapacity,
        const void* frame_h,
        size_t frameSize);

/**
 * @brief Gets the size of a frame without its trailer, which core can decode.
 *
 * It reads the format version at the start of the frame and the trailer from
 * the end. A trailer starts with a 12-byte lead-in and ends with a 20-byte
 * tail, and both hold the trailer magic and the size of the records between
 * them. The frame ends right before the lead-in, and its last byte must be the
 * 0 of an end-of-frame marker. It removes a trailer of every version, also
 * one whose records the GPU decoder cannot use. A frame older than format 21
 * has no trailer.
 *
 * @param src_h A frame in host memory, with or without a trailer.
 * @return The size without the trailer, or `parameter_invalid` if `src_h` is
 * NULL and `srcSize` is not 0. It returns `srcSize` if the source has no
 * trailer, and also if the source ends with the trailer magic but the lead-in
 * or the byte before it does not match. Core then rejects the source.
 */
ZL_Report ZL_GPU_getFrameSizeWithoutJumpTable(
        const void* src_h,
        size_t srcSize);

#ifdef __cplusplus
}
#endif
