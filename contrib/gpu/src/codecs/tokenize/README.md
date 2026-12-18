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

## 1. Per shard: whole runs or tiles

[`measureRuns()` and `describeRuns()`](decode_tokenize_cuda.cpp) both use the
shape rules in [`decode_tokenize.cuh`](decode_tokenize.cuh). For each planning
shard, the CPU sums the **number of indices** across its runs and computes:

```text
T = round_up_to_multiple_of_4(clamp(ceil(total_indices / 512), 4096, 16384))
```

`T` is the default cutoff in elements, not bytes. For **8-byte values, 2-byte
indices, and an alphabet of at least 32 KiB** (4,096 entries), the whole-run
cutoff is lowered to **1,024 elements**. Apply the chosen cutoff to each run:

- An empty run emits no descriptor.
- A run at or below the cutoff emits one whole-run descriptor.
- A run above the cutoff emits contiguous tile descriptors, all sharing the same
  alphabet. The last tile can be shorter.

For tiled runs, `tokenizeTileElements()` chooses the tile size using the
original `T`, even when the whole-run cutoff was lowered. It applies these
rules in order:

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
workspace, with whole runs first and tiles second within each shard.

## 2. Per merged batch: which CUDA kernel launches?

The [executor](../../execution/decode_executor.cpp) merges shards for the same
registered kernel in the same dependency wave. Numeric and fixed tokenize
have separate registrations, so their shards are not merged together.
`chooseLaunch()` combines the shard statistics. The shortcuts below use
**merged-batch counts**, even though tile sizing was done per shard.

Let `S` be the number of whole-run descriptors and `R` the total number of
descriptors, including tiles. An empty batch launches nothing.

### One low-latency launch: `decodeTokenizeTilesLatency`

[`useTokenizeLatencyTiles()`](decode_tokenize.cuh) selects this path only if
`S > 0` and `R <= 2048`. Of the whole runs, call a run **non-tiny** if it has
more than 128 elements.

- **Whole runs only (`S == R`):** use this path if `S < 512` **and** there
  is a non-tiny run.
- **Whole runs and tiles (`S < R`):** use this path if `S < 512` **or**
  there is a non-tiny run.

[`launchRuns()`](decode_tokenize_cuda.cpp) uploads the descriptors once and
launches `decodeTokenizeTilesLatency` on the caller's stream. A **128-thread
block** decodes each descriptor, whether it describes a whole run or a tile.
This does not split the whole runs again or change existing tile sizes. For
example, **12 whole runs plus 161 tiles** become 173 block work items in one
launch. A separate warp launch would use only three blocks for the 12 runs.

### Separate throughput paths for the nonempty groups

If the low-latency rule does not match, the launcher groups the descriptors
into whole runs and tiles in caller-owned device scratch. It enqueues the
whole-run kernel first, then the tiled kernel if there are tiles. Both use
the same caller stream.

On devices with sector stores enabled, the whole-run group uses the first
matching choice:

1. **Compact fixed2** → `decodeTokenizeRuns<true, TokenizeShortPath::compactFixed2>` if there
   are at least 262,144 whole runs and every run has exactly 128 elements,
   2-byte values, 1-byte indices and at most 32 alphabet entries. Eight
   lanes handle each run, so four runs share a warp. If any of those runs
   has a destination that is not 32-byte aligned, that warp uses the
   ordinary per-run decoder.
2. **Sector fixed2** → `decodeTokenizeRuns<true, TokenizeShortPath::sectorFixed2>` if every
   whole run has at least 512 elements, 2-byte values, 1-byte indices
   and at most 256 alphabet entries. One warp handles each run. The
   aligned packet path requires a 2-byte-aligned alphabet, 16-byte-aligned
   indices and a 32-byte-aligned destination.

Otherwise it uses `decodeTokenizeRuns<SectorStores, TokenizeShortPath::generic>`,
with one warp per run (four runs per block at a time). A fixed2 shape is
defined by widths and counts, not by the transform name.

For the tiled group, each block handles one tile at a time:

- **Small fixed2 tiles** → `decodeTokenizeTilesFixed2` when sector stores are
  enabled and every tiled run has 2-byte values, 1-byte indices, at most 256
  alphabet entries and a **planned** tile size of at most 4,096 elements.
- **All other tiles** → `decodeTokenizeTiles<SectorStores>`.

The [CUDA device](../../device/cuda_device.cpp) selects `SectorStores` at
creation. Sector-store instructions require SM 100 or newer and NVCC 13 or
later. The low-latency block launch is available on the portable path as
well.

## 3. Inside the launch: aligned and fallback gathers

The selected [CUDA kernel](decode_tokenize.cu) checks actual addresses on the
device. Alignment does not decide the host route. For example, a fixed2
sector launch can fall back inside the kernel if some runs are unaligned.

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
  Eligible throughput tiles with 4- or 8-byte values, 2-byte indices and
  alphabets of at least 32 KiB also have a direct gather.
- The general fallback caches up to **2 KiB of complete alphabet entries**
  per warp or block and reads entries outside that prefix from global
  memory. The cache size is not a limit on the supported alphabet size.

For routed and misaligned correctness cases, see
[`DecodeTokenizeCudaTest.cu`](tests/DecodeTokenizeCudaTest.cu).
