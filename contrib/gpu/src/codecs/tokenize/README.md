<!-- Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. -->

# CUDA tokenize routing

`tokenize_numeric` and `tokenize_fixed` each register one `tokenize.cuda`
decoder. The variants below are CUDA launch choices within that decoder, not
separate codecs. All paths produce `output[i] = alphabet[indices[i]]`; an
out-of-range index selects entry zero, matching the CPU decoder.

The CPU first decides **how to describe each run**, then decides **how to launch
the combined work**. A run is one tokenize operation, with its own alphabet,
index stream and destination. A descriptor represents either a whole run or
one tile of a split run. A whole-run descriptor can go to either a warp or a
block, depending on the launch decision.

## 1. Per shard: warp runs or block ranges

[`measureRuns()` and `describeRuns()`](decode_tokenize_cuda.cpp) both use the
shape rules in [`decode_tokenize.cuh`](decode_tokenize.cuh). For each planning
shard, the CPU sums the **number of indices** across its runs and computes:

```text
T = round_up_to_multiple_of_4(clamp(ceil(total_indices / 512), 4096, 16384))
```

`T` is the default cutoff in elements, not bytes. Empty runs emit no
descriptor. Most other runs at or below `T` emit one warp-run descriptor,
and runs above `T` split into block ranges. Two shapes use blocks even
when the run fits below the cutoff:

- **8-byte values, 2-byte indices, and an alphabet larger than 2 KiB**
  (more than 256 entries) always use block ranges. An aligned range can use the
  block's direct gather instead of staging a 2 KiB prefix in each warp.
- **2-byte values, 1-byte indices, at most 256 alphabet entries, and at
  least 2,048 elements** use the block gather. That is enough for a full
  16-index packet per thread. At or below `T` the run becomes one block
  range; above `T` it splits like any other long run.

When a run splits, its tiles share an alphabet and the last tile can be
shorter. `tokenizeTileElements()` uses `T` in this order:

1. For 2-byte values, 1-byte indices and at most 256 alphabet entries, use
   2,048 elements if `T <= 4096`, or 4,096 if `4096 < T <= 8192`.
2. Otherwise, use 2,048 if `T <= 8192`, or for 3-byte values with 1-byte
   indices and at most 256 entries if `T < 16384`.
3. Otherwise, use 4,096 for 8-byte values with 2-byte indices and exactly
   256 entries, or for 4-byte values with 2-byte indices and an alphabet
   of at least 32 KiB.
4. Otherwise, use 8,192 if `T < 16384`, or 16,384.

These decisions use stream shapes, not the contents of the index stream.
`measureRuns()` counts descriptors and records launch statistics.
`describeRuns()` emits the measured descriptors into the supplied host
workspace, with warp runs first and block ranges second within each shard.
The descriptor's `tiled` flag marks the block group, including ranges that
cover an entire run.

## 2. Per merged batch: which CUDA kernel launches?

The [executor](../../execution/decode_executor.cpp) merges shards for the same
registered kernel in the same dependency wave. Numeric and fixed tokenize
have separate registrations, so their shards are not merged together.
`chooseLaunch()` combines the shard statistics. The shortcuts below use
**merged-batch counts**, even though tile sizing was done per shard.

Let `S` be the number of warp-run descriptors and `R` the total number of
descriptors, including block ranges. An empty batch launches nothing.

### One low-latency launch: `decodeTokenizeTilesLatency`

[`useTokenizeLatencyTiles()`](decode_tokenize.cuh) selects this path only if
`S > 0` and `R <= 2048`. Of the warp runs, call a run **non-tiny** if it has
more than 128 elements.

- **Warp runs only (`S == R`):** use this path if `S < 512` **and** there
  is a non-tiny run.
- **Warp runs and block ranges (`S < R`):** use this path if `S < 512` **or**
  there is a non-tiny run.

[`launchRuns()`](decode_tokenize_cuda.cpp) uploads the descriptors once and
launches `decodeTokenizeTilesLatency` on the caller's stream. A **128-thread
block** decodes each descriptor, whether it describes a whole run or a tile.
This does not split the whole runs again or change existing tile sizes. For
example, **12 warp runs plus 161 tiles** become 173 block work items in one
launch. A separate warp launch would use only three blocks for the 12 runs.
The limits only decide whether the groups share a launch. They never send
the wide numeric or ordinary fixed2 block ranges back to the warp group.

### Separate throughput paths for the nonempty groups

If the low-latency rule does not match, the launcher groups the descriptors
into warp runs and block ranges in caller-owned device scratch. It enqueues
the nonempty groups on the same caller stream, warp group first.

The warp group normally uses
`decodeTokenizeRuns<SectorStores, TokenizeShortPath::generic>`, with one warp
per run (four runs per block). With sector stores enabled, **compact fixed2**
uses eight lanes per run if there are at least 262,144 warp runs and every
run has exactly 128 elements, 2-byte values, 1-byte indices and at most
32 alphabet entries. If any of the four runs in a warp has a destination
that is not 32-byte aligned, that warp uses the ordinary per-run decoder.
The **sector fixed2** variant keeps one warp per run and uses packets when
all warp runs have the fixed2 shape with at least 512 elements. A fixed2
shape is defined by widths and counts, not by the transform name.

In the block group, each block handles one range at a time:

- **Small fixed2 block ranges** → `decodeTokenizeTilesFixed2` when sector
  stores are enabled and every block range has 2-byte values, 1-byte indices,
  at most 256 alphabet entries and a planned size of at most 4,096 elements.
- **All other block ranges** → `decodeTokenizeTiles<SectorStores>`.

`tokenizeCudaKernels(const CudaTarget&)` selects `SectorStores` once when CUDA
device creation builds the immutable kernel table. `launchTokenizeRuns` and
`launchTokenizeTiles` launch the preselected variant without probing the
device. Sector-store selection prefers `SectorStores = true` when the target
reports SM 100 or newer, CUDA runtime 13 or newer, and the tokenize CUDA
translation unit compiled with NVCC 13 or newer and a qualifying SM 100+
virtual architecture (`<=` target SM) in `__CUDA_ARCH_LIST__`. Selection does
not inspect which cubin or PTX image the CUDA driver loads; if a mixed-arch
build JIT-compiles an older PTX image, the `SectorStores = true` instantiation
executes its portable device fallback and produces identical decoded bytes.
Because the default CMake configuration targets only `sm_80`, pass
`-DCMAKE_CUDA_ARCHITECTURES=100` (or a list containing `100`, such as
`"80;100"`) to include the Blackwell sector-store kernels; otherwise setup
selects the portable path. The low-latency block launch is available on the
portable path as well.

## 3. Inside the launch: aligned and fallback gathers

The selected [CUDA kernel](decode_tokenize.cu) checks actual addresses on the
device. Alignment does not decide the host route.

- With a 32-byte-aligned destination, both the fixed2 block and sector
  warp gathers can use 16-index packets. Aligned inputs can use a packed
  direct gather; offset inputs stage the alphabet and use shifted loads
  with bounded tails. Other destination alignments use the generic gather.
- `decodeTokenizeTilesLatency` first tries a direct gather for 2-, 4- or
  8-byte values when the alphabet and destination are naturally aligned.
  With 2-byte indices, the index stream must also be 2-byte aligned.
  With 1-byte indices, the range must have at most 512 elements. For
  2- or 4-byte values, `decodeTinyByteKeys()` can pack groups of four with
  a 4-byte-aligned index stream and an 8- or 16-byte-aligned destination,
  respectively. If the packet alignment fails, it can still gather one
  byte index at a time without staging the alphabet.
- `decodeRange()` handles the remaining layouts. It can select fixed3
  packing, sector stores, or cached 64-bit gathers within a launch.
  Wide 64-bit block ranges with naturally aligned destinations gather
  directly from aligned or offset inputs. The offset path assembles an
  unaligned alphabet value from containing words only when both words fit
  in the alphabet. It unrolls independent lookups to hide load latency.
  The 4-byte direct gather requires an alphabet of at least 32 KiB.
- The general fallback caches up to **2 KiB of complete alphabet entries**
  per warp or block and reads entries outside that prefix from global
  memory. The cache size is not a limit on the supported alphabet size.

For routed and misaligned correctness cases, see
[`DecodeTokenizeCudaTest.cu`](tests/DecodeTokenizeCudaTest.cu).
