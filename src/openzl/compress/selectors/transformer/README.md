# Compression Transformer selector

OpenZL uses the numeric Transformer at compression levels 7 and above.
The four models share the V2 feature contract. Training, model JSON files
and the scorer generator live in the upstream Transformer repository.

## Model snapshot

The files in `generated/` come from Transformer revision
`4ec3ff66debfa432f965fa53661a7ab5a0da1483`, trained against the OpenZL
baseline `2219fe756eca6440d9defc3e9c0b90f8f46ddbcb`.
The export used clang-format 21.1.2 and experimental feature contract 0.

To reproduce the snapshot, run `python3 training/export_openzl_bundle.py
--output-dir <new-directory>` from a clean Transformer checkout with its
pinned OpenZL submodule. Choose a staging directory outside both checkouts.
Review the manifest, including operation order and model hashes, and import
the generated C sources and headers unchanged.

The export covers the scorers only. Check the upstream extraction and
decision code separately whenever updating a model.

## Runtime contract

- The sub-64 V2 scans use signed delta extrema from actual transitions,
  floating-point means and ratios, and deviations from the real mean.
  The legacy Q32 APIs remain available for comparison.
- The bitmap counts are exact for byte values, byte pairs and 16-bit values.
  Only exact value counts can rule out sorted tokenization on a gapless
  domain. Sparse encoding requires at least one zero.
- Recursive selectors carry an operation mask for one output of the parent
  transform. An unsorted dictionary can still use sorted tokenization.
  Both index streams exclude both tokenizers, range packing and GCD division.
- The selector ranks the remaining supported operations by logit. Missing
  scratch, exhausted depth or no eligible operation triggers static fallback.

Check the full and decision paths in `test_transformer_features.cpp` and
`test_transformer_decide.cpp`. Compare V2 features, logits, guarded scores
and recursive selections with the upstream candidate. Verify round trips
across supported format versions and measure size and speed on held-out
inputs before promotion.
