// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <memory>

#include "contrib/gpu/src/checksum/checksum_check.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "contrib/gpu/src/device/backend.hpp"
#include "openzl/zl_errors_types.h"

namespace openzl::gpu::testkit {

/**
 * Creates a stateless test backend whose memory is host memory.
 *
 * CPU tests use it to run the host code that reads device memory, such as
 * chunk discovery and header staging, without a GPU. "Device" addresses are
 * host addresses, copies are synchronous, and streams are ignored. @c Stream
 * rejects a copy with a null address, so tests catch callers that break the
 * contract.
 *
 * It gathers jump tables, their heads, and ranges of frames on the host with
 * the same steps for each frame as the CUDA gather kernel.
 *
 * @param roundTrips If not null, counts the calls of
 * @c Stream::gatherJumpTables, so a test can check how many host round trips a
 * call takes.
 * @param bytesToHost If not null, counts the bytes that gather calls deliver
 * to host memory for each frame. A test can check that a frame did not come to
 * the host whole.
 * @returns The backend, or nullptr if allocation fails. The counts are not
 * thread-safe, so a backend with a count must serve one thread at a time.
 */
std::unique_ptr<Backend> makeHostMemoryBackend(
        size_t* roundTrips  = nullptr,
        size_t* bytesToHost = nullptr);

/**
 * Creates an immutable test @c Device backed by @c makeHostMemoryBackend with
 * an unbound @c DeviceId, an empty codec table (so @c chooseDecodeShards
 * returns @c temporaryLibraryLimitation for every run), and host utility
 * checksum kernels (@c hostChecksumKernel).
 */
std::unique_ptr<Device> makeHostMemoryDevice(
        size_t* roundTrips  = nullptr,
        size_t* bytesToHost = nullptr);

/**
 * The utility kernel of the checks that report @p code, for a test device
 * whose device memory is host memory: each check of a batch (see
 * @c ChecksumDescriptor) hashes its bytes with core's `XXH3_64bits` and
 * reports a mismatch as the CUDA kernel does, in the failure word only if it
 * holds 0, and in the frame's entry only if it holds 0.
 *
 * @p code must be @c compressedChecksumWrong or @c contentChecksumWrong.
 */
const DecodeKernel& hostChecksumKernel(ZL_ErrorCode code);

} // namespace openzl::gpu::testkit
