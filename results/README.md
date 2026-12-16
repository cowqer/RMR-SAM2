# Results

The Markdown tables and documentation use percentages.  The JSON files store
metrics as fractions in `[0, 1]`.  The raw JSON files were copied from the
archived experiments; only descriptive documentation and grouped summaries
were added, and the archived `fixed_episodes` field was rebased to the
repository manifest path.  The repository does not ship checkpoints or dataset
images.

## Files

| File | Content |
| --- | --- |
| `isaid_1shot_summary.json` | grouped iSAID-5^i legacy and fixed-protocol results |
| `dlrsd_1shot_summary.json` | DLRSD-Mining-6^i legacy 1,000-episode result |
| `raw/isaid_legacy_fold*.json` | original iSAID validation results |
| `raw/isaid_fixed_fold*.json` | original iSAID fixed-episode evaluator results |
| `raw/dlrsd_legacy_fold0.json` | original DLRSD 1,000-episode test result |
| `raw/isaid_fixed_clean_fold0.json` | full fold-0 rerun with this repository's evaluator |

## Protocol differences

- iSAID legacy validation uses shuffled episodes and an iteration-indexed prior
  cache.  Counts are 3,010 / 2,024 / 3,122.
- iSAID fixed episodes use the deterministic manifests in `lists/isaid/val`.
  Counts are 2,809 / 2,184 / 3,123.
- The archived fixed evaluator did not write `FBIoU`; the legacy validation and
  the clean rerun do.
- The DLRSD result is 1,000 episodes from the original test protocol.  It is
  not a trained-model result on the 2,684-episode fixed fold-0 manifest.
- No RMR-SAM2 5-shot checkpoints/results were archived.

## Reproduction check

`raw/isaid_fixed_clean_fold0.json` is a full fixed-episode rerun of the fold-0
checkpoint with the reorganized evaluator.  It reports category mIoU 64.82,
FBIoU 76.86, and pIoU 64.43 over 2,809 episodes; the archived fixed fold-0
values are 64.73 and 64.39 for category mIoU and pIoU.  Its episode count and
query/support ordering match the archived fixed run.  Absolute host paths were
removed from the clean result and `config_file` points to the repository YAML.  The remaining difference
is at the third decimal place and comes from bf16 numerics in the DINO prior;
the downstream SAM 2 pipeline matches bit-for-bit when the same priors are
supplied.  See [docs/reproducibility.md](../docs/reproducibility.md) for the
experiment boundary and [docs/experiments.md](../docs/experiments.md) for the
table.

## Raw field names

The archived JSON uses the original field names (`category_miou`, `fbiou`,
`pooled_foreground_iou`, `mIoU_array`, and so on).  The grouped summaries map
these to the metrics used in the documentation:

- `category_miou` is the mean per-class IoU over novel classes.
- `fbiou` is the mean of pooled foreground and background IoU.
- `pooled_foreground_iou` / `piou` / `pIoU` is pooled foreground IoU.
