# CUDA transpose_split

The decoder interleaves byte planes into fixed-width records. The CUDA
backend binds the portable or wide-store kernel table to the caller's
stream and caches the wide-store capability per CUDA device ordinal.
Device creation and decode launches do not query that capability.

The descriptor upload uses `cudaMemcpyAsync` to copy the framework's
pageable host descriptors into the supplied device scratch before decode
on the same stream. The codec owns no staging pool and enqueues no host
callback.

Pageable copies can wait for earlier stream work before returning to the
submitting thread. If profiling shows that this limits submission or
overlap, revisit descriptor staging in the shared CUDA backend. Any
replacement must preserve host-descriptor reuse and device stream order.
