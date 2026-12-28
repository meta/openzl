<!-- Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. -->

# CUDA transpose_split

The decoder interleaves byte planes into fixed-width records. CUDA device
creation queries the device's compute capability and CUDA runtime version once,
and `transposeSplitCudaKernels(target)` selects portable or wide-store
callbacks for the device's immutable kernel table from that target and this
translation unit's compile-time build architecture list (`__CUDA_ARCH_LIST__`,
CUDA 12.9+). Stream binding and decode launches do not query that capability.

Each dependency wave can launch a width-8 batch and a general-width batch.
Short runs and tiles of longer runs share the same descriptor upload per
batch. A width-8 range can supply pointers to multiple CTAs, so scaling
parallelism in a long run does not require copying those pointers per CTA.
Vectorized paths handle complete packets; partial records and alignment
edges are handled without reading past a plane or writing past the output.

The descriptor upload uses `cudaMemcpyAsync` to copy the framework's
pageable host descriptors into the supplied device scratch before decode
on the same stream. The codec owns no staging pool and enqueues no host
callback.

Pageable copies can wait for earlier stream work before returning to the
submitting thread. If profiling shows that this limits submission or
overlap, revisit descriptor staging in the shared CUDA backend. Any
replacement must preserve host-descriptor reuse and device stream order.
