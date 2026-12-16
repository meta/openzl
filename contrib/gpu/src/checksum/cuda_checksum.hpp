// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "contrib/gpu/src/checksum/checksum_check.hpp"
#include "contrib/gpu/src/common/codec_decode_execution.hpp"
#include "openzl/zl_errors.h"

namespace openzl::gpu {

/**
 * The decode-engine kernel of the checks that report @p code: one of
 * @c ZL_ErrorCode_compressedChecksumWrong and
 * @c ZL_ErrorCode_contentChecksumWrong. Each run of a batch is one check (see
 * @c ChecksumDescriptor), and one launch checks the whole batch. The kernel
 * lives as long as the process.
 *
 * The work reads only the bytes of each check's two ranges and the batch's
 * scratch, and writes only the scratch and the failure outputs. Inputs below
 * 241 bytes take one thread each. A longer input splits into 1 KiB blocks:
 * XXH3 adds the contribution of each block into its accumulators and
 * scrambles them only between blocks, so the threads compute the sums of the
 * blocks at the same time, and one warp then applies the scrambles in order.
 */
const DecodeKernel& cudaChecksumKernel(ZL_ErrorCode code);

} // namespace openzl::gpu
