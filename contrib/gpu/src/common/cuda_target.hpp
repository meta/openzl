// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>

namespace openzl::gpu {

/**
 * Hardware and CUDA runtime facts used by CUDA codec selectors.
 *
 * The default value (all zeros) represents an unknown target and always selects
 * portable baseline kernels.
 */
struct CudaTarget {
    int computeCapabilityMajor = 0;
    int computeCapabilityMinor = 0;
    int runtimeVersion         = 0;

    constexpr bool operator==(const CudaTarget& other) const noexcept
    {
        return computeCapabilityMajor == other.computeCapabilityMajor
                && computeCapabilityMinor == other.computeCapabilityMinor
                && runtimeVersion == other.runtimeVersion;
    }

    constexpr bool operator!=(const CudaTarget& other) const noexcept
    {
        return !(*this == other);
    }
};

namespace detail {

/// Returns true when @p arches contains a virtual architecture `>= minArch` and
/// `<= major * 100 + minor * 10`. Returns false for non-positive @p minArch or
/// invalid compute-capability digits.
template <size_t N>
constexpr bool cudaArchListSupportsMinArch(
        const int (&arches)[N],
        int minArch,
        int major,
        int minor) noexcept
{
    if (minArch <= 0 || major < 0 || major > 1000 || minor < 0 || minor >= 10) {
        return false;
    }
    const int targetArch = major * 100 + minor * 10;
    for (size_t i = 0; i < N; ++i) {
        if (arches[i] >= minArch && arches[i] <= targetArch) {
            return true;
        }
    }
    return false;
}

/// Missing architecture metadata conservatively disables specialization.
constexpr bool
cudaArchListSupportsMinArch(int minArch, int major, int minor) noexcept
{
    (void)minArch;
    (void)major;
    (void)minor;
    return false;
}

} // namespace detail

/**
 * Whether the current CUDA translation unit compiled a qualifying virtual
 * architecture (`>= minArch` and `<= major * 100 + minor * 10`) in
 * @c __CUDA_ARCH_LIST__.
 *
 * Returns @c false when @c __CUDA_ARCH_LIST__ is undefined (including host C++
 * translation units), when @p minArch is non-positive, or for invalid
 * compute-capability digits. Internal linkage avoids ODR violations across
 * translation units compiled with different architecture flags.
 */
namespace {

constexpr bool
cudaBuildSupportsMinArch(int minArch, int major, int minor) noexcept
{
#if defined(__CUDA_ARCH_LIST__)
    constexpr int kArches[] = { __CUDA_ARCH_LIST__, 0 };
    return detail::cudaArchListSupportsMinArch(kArches, minArch, major, minor);
#else
    return detail::cudaArchListSupportsMinArch(minArch, major, minor);
#endif
}

} // namespace

} // namespace openzl::gpu
