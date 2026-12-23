// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <memory>

#include "contrib/gpu/src/checksum/checksum_check.hpp"
#include "contrib/gpu/src/device/device.hpp"

namespace openzl::gpu::testkit {

/**
 * Creates a test device whose memory is host memory.
 *
 * CPU tests use it to run the host code that reads device memory, such as
 * chunk discovery and header staging, without a GPU. "Device" addresses are
 * host addresses, copies are synchronous, and streams are ignored. @c Stream
 * rejects a copy with a null address, so tests catch callers that break the
 * contract.
 *
 * It decodes nothing: its codec table is empty, so
 * @c Device::chooseDecodeShards returns @c temporaryLibraryLimitation for
 * every run. Tests that check decoded bytes run on a GPU and compare with
 * core. Its utility kernels are the @c hostChecksumKernel of each checksum.
 *
 * It gathers jump tables, their heads, and ranges of frames on the host with
 * the same steps for each frame as the CUDA gather kernel.
 *
 * @param roundTrips If not null, counts the calls of
 * @c Stream::copyToHostAndSynchronize and @c Stream::gatherJumpTables, so a
 * test can check how many host round trips a call takes.
 * @param bytesToHost If not null, counts the bytes that those calls deliver
 * to host memory: each copy, and each frame that a gather copies. A test can
 * so check that a frame did not come to the host whole.
 * @returns The device, or nullptr if allocation fails. The counts are not
 * thread-safe, so a device with a count must serve one thread at a time.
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
