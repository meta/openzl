# GPU decode kernels

Use this guide for changes under `contrib/gpu/src/codecs/`. Start with a
nearby codec such as [`zigzag`](zigzag/). Trace one run from the CPU decoder
through planning, binding, launch and the tests before changing a kernel.

## Match the CPU decoder

- Use `src/openzl/codecs/` at the repository root for wire semantics. Check
  format versions, input order, output types and sizes, empty inputs, and
  which error the decoder reports first. Follow `cpp/` for C++ ownership,
  naming and API conventions.
- Match what the decoder accepts, not just what the current encoder emits.
  For example, if the CPU ignores the codec header, neither the planner nor
  the binding may reject a run solely because that header is nonempty.
- Keep planning and binding independent of the GPU runtime. Register the
  planner in `../planning/codec_decode_registry.cpp` and CUDA kernels in
  `../device/cuda_kernel_table.cpp`. Keep device computation separate from
  host dispatch and launch geometry.
- Follow [the planning contract](../common/codec_decode_planning.hpp). Use
  only the supplied metadata and planning bytes. Check stream counts before
  indexing. Check sizes, conversions, offsets and alignment rounding for
  overflow before writing outputs. Check available storage, not just shape.
- Return `ZL_Report` or `Result<T>` across host decoder boundaries. Do not
  let exceptions escape. Pass the operation context to
  `ZL_RESULT_DECLARE_SCOPE_REPORT` when available. Use `ZL_ERR_IF` and its
  variants. Reserve `logicError` and assertions for internal invariants,
  not malformed input or invalid arguments.

## Implement the batch contract

Read [`DecodeKernel`](../common/codec_decode_execution.hpp). A shard holds
one planning task's runs for a kernel in a wave. A batch combines those
shards. One call to `launch` can enqueue several GPU kernels.

1. `accepts`: The first matching kernel wins. Decide from `CodecRunInfo`,
   without device addresses. Cover every accepted alignment with a safe path.
2. `measure`: Count descriptors and extra scratch per shard without touching
   device memory. Return `temporaryLibraryLimitation` if the kernel cannot
   size a supported input and needs CPU fallback. Do not defer this check to
   `choose` or `launch`: they cannot fall back for an individual frame.
3. `choose`: Combine the shard measurements. Pick a power-of-two alignment
   and a nonzero descriptor stride divisible by it. For variable input counts,
   size the stride for the largest descriptor. Check the total size, including
   padding before the extra scratch region at `extraScratchOffset`.
4. `describe`: Write exactly the measured records into the supplied host span.
   Shards can run in parallel. Preserve the mapping from each record to its
   run when splitting or regrouping work.
5. `launch`: Validate descriptor sizes before deriving counts. Enqueue work
   on the supplied stream and return without waiting. Use `scratch_d` for
   descriptors and temporary device storage. Do not allocate device memory or
   add a private upload pool. The caller can reuse the host descriptors as
   soon as `launch` returns. Do not retain a pointer to them for later use.

For device-detected errors, carry `frameIndex` and `reportRank` from each run
into its descriptors. Use `reportDecodeFailure` in
[`failure_word.cuh`](../common/failure_word.cuh). Do not clear, read back or
wait on the status buffers in the codec. Report order must not depend on
which block finishes first.

## Select and implement fast paths

- Creating or destroying a [CUDA device](../device/cuda_device.hpp) must not
  access the CUDA runtime. Use the GPU current on the calling thread when
  the operation starts. Do not switch devices or consume a caller's pending
  error. Use [`launchKernel`](../common/cuda_launch.cuh) in library code.
- Check both hardware support and the code compiled into the loaded image.
  Keep a portable path. Use the same eligibility decision for launch sizing,
  kernel selection and benchmark reporting. A newer GPU can run an image
  compiled for an older architecture.
- Check each input and output independently. A stored stream can start at an
  odd byte offset. Keep vector loads, lookahead and tail stores inside the
  permitted ranges. Check a staged copy's alignment separately from the
  original pointer. Do not assume padding before or after the input.
- In host code and launchers, use `_d` for device pointers, spans and buffers,
  and `_h` for host ones, including pinned memory. Suffix pointer members by
  the memory they address. Leave aggregates, `__global__` parameters and
  device-only helper parameters unsuffixed. For a host array of device
  pointers, use a bare name and document where the elements point.

## Test the path, not only the result

- Use deterministic synthetic data. Compare bytes and errors with the CPU
  decoder. Include a real frame through planning and execution. Check that the
  GPU decoded it, not a CPU fallback. Use the [testkit](../../testkit/) for
  frame construction, verification and single-shard launches.
- Test empty and single-element runs, exact ends, misaligned inputs and
  outputs, and counts just below, at and above each dispatch boundary.
  Include a long run among short runs, multiple shards and a partially filled
  last block. For a grid-stride loop, force a second iteration that actually
  reuses the storage under test.
- Test each optimized path in an eligible batch, then test mixed widths and
  alignments. A mixed batch can select a different kernel. Check the selected
  path or launch count when that is the behavior under test.
- Supply valid failure buffers. Initialize output to a value different from
  the expected result and check guard bytes. For an unchanged-on-error test,
  use a sentinel distinct from the possible wrapped value. Use Compute
  Sanitizer `memcheck` for exact-end reads; output equality cannot detect a
  discarded out-of-bounds load.

## Format and lint before submitting

Run these commands from the repository root. Use **clang-format 21**, as in
[the code quality workflow](../../../../.github/workflows/dev-ci.yml). If your
executable is named `clang-format-21`, use that name below. The repository's
[`.clang-format`](../../../../.clang-format) sets four-space indentation,
an 80-column limit and include ordering.

Replace the example paths with all C, C++ and CUDA files you changed,
including new headers, `.cu` and `.cuh` files, tests and benchmarks.

```sh
clang-format --version
set -- contrib/gpu/src/codecs/zigzag/plan_zigzag_output.cpp \
       contrib/gpu/src/codecs/zigzag/decode_zigzag_cuda.cu
clang-format --style=file -i "$@"
clang-format --style=file --dry-run --Werror "$@"
```

- `-i` rewrites the listed files. Omit that step for a read-only check.
  Review the diff for unrelated changes.
- If you change Python files, use the Ruff version pinned in the workflow and
  run `make check-python-format`. Fix only the affected files with
  `ruff format path/to/file.py`, then rerun the check.
- For an additional host C++ check, configure the build below with
  `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON` using Ninja or Unix Makefiles. Run
  `clang-tidy -p build-gpu contrib/gpu/src/codecs/zigzag/plan_zigzag_output.cpp`
  on the changed `.cpp` files, substituting their paths. This optional check
  does not replace compiling and testing the CUDA code.

## Build and benchmark

From the repository root, with a CUDA toolkit and a compatible GPU:

```sh
cmake -S . -B build-gpu -DOPENZL_BUILD_GPU=ON -DOPENZL_GPU_CUDA=ON -DOPENZL_BUILD_TESTS=ON
cmake --build build-gpu --target test_openzl_gpu test_openzl_gpu_cuda
ctest --test-dir build-gpu/contrib/gpu --output-on-failure
```

- Keep C++17 compatibility. The CUDA build requires CUDA 12.8 or newer.
  CMake puts `.cu`, `cuda_*.cpp` and `*_cuda.cpp` sources in the CUDA backend.
  In a separate build directory, set `OPENZL_GPU_CUDA=OFF` and build just
  `test_openzl_gpu` to check the host path. Use `ctest -LE cuda` to skip
  GPU tests. For a specialized kernel, also build with
  `CMAKE_CUDA_ARCHITECTURES` set to the intended target. Test the portable
  image on the same GPU when possible.
- Use project-relative includes and declare direct dependencies. A library
  must provide the functions its headers declare or link their provider.
  Keep benchmark targets optional. Check that each commit builds on its own.
- Benchmark the normal dispatch path. Verify each variant outside the timed
  region. Order buffer initialization before launch, including across streams.
  Reuse or release buffers between cases. Vary sizes, widths, alignments and
  batch composition independently. Sweep both sides of routing thresholds.
- Separate kernel time from time including descriptor uploads. Report the
  GPU, toolkit, compiled architectures, input generator, warmups, sample count
  and timing method. State what the benchmark excludes. Keep the change
  description and test claims consistent with the paths actually exercised.
