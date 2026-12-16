# Episode manifests

The files in this directory are the released dataset manifests, with absolute
workspace prefixes removed and paths rewritten relative to each dataset root.

## Training

- `isaid/train/images_<fold>.txt`, `dlrsdmining/train/images_<fold>.txt`:
  image/label pairs, one pair per line.
- `isaid/train/class_index_<fold>.txt`,
  `dlrsdmining/train/class_index_<fold>.txt`: Python literal dictionaries that
  map each class id to a list of image/label pairs for support sampling.

## Evaluation

- `isaid/val/fixed_<shot>shot_fold<fold>.txt`
- `dlrsdmining/val/fixed_<shot>shot_fold<fold>.txt`

Each line is:

```text
class_id|query_image|query_label|support_image,support_label[;...]
```

Paths are relative to `RMR_DATA_ROOT` (iSAID) or `RMR_DLRSD_ROOT`
(DLRSD-Mining).

## Counts

| Dataset | Fold 0 | Fold 1 | Fold 2 |
| --- | ---: | ---: | ---: |
| iSAID fixed 1-shot / 5-shot | 2,809 | 2,184 | 3,123 |
| DLRSD-Mining fixed 1-shot / 5-shot | 2,684 | 2,903 | 1,608 |

The manifests are text files and can be inspected or diffed directly.  The
fixed iSAID manifests have the same episode content and ordering as the
archived fixed evaluator after rebasing paths; see
[docs/data.md](../docs/data.md) for the episode format.
