# Experiments and results

## Protocols

RMR-SAM2 results were archived under two iSAID-5^i validation protocols and one
DLRSD-Mining-6^i test protocol.  They are not interchangeable.  The exact
counts, checkpoints, and raw JSON are kept in `results/`.

### Legacy iSAID validation (`train.py` validation path)

- Shuffled episodes over the validation images, seed 321.
- Iteration-indexed prior cache.
- Reports category mIoU, FBIoU, and pooled foreground IoU.
- Episode counts: 3,010 / 2,024 / 3,122 for folds 0 / 1 / 2.

### Fixed iSAID episodes (`lists/isaid/val/fixed_1shot_fold*.txt`)

- Deterministic episodes; one explicit query/support pairing per line.
- Episode counts: 2,809 / 2,184 / 3,123 for folds 0 / 1 / 2.
- This is the protocol implemented by `rmr_sam2.evaluate`.
- Archived results report category mIoU and pooled foreground IoU.  There is no
  saved FBIoU field for this protocol because the archived evaluator did not
  write it.

### Legacy DLRSD-Mining evaluation (`test.py` protocol)

- 1,000 episodes, seed 321.
- Reports category mIoU, FBIoU, pooled foreground IoU, and per-class mIoU.
- This is **not** the 2,684-episode fixed manifest in
  `lists/dlrsdmining/val/fixed_1shot_fold0.txt`.  No trained RMR-SAM2 result on
  those fixed DLRSD manifests was archived.

## Main results

All values are percentages.  `FBIoU` is the mean of pooled foreground and
pooled background IoU; `pIoU` is pooled foreground intersection over union.
See [Metrics](#metrics) for exact definitions.

### iSAID-5^i, 1-shot, legacy validation

| Fold | Episodes | Category mIoU | FBIoU | pIoU |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 3,010 | 62.13 | 75.73 | 62.09 |
| 1 | 2,024 | 52.29 | 68.76 | 51.06 |
| 2 | 3,122 | 60.05 | 70.51 | 57.76 |
| **Mean** | | **58.16** | **71.67** | **56.97** |

Checkpoints: `train_epoch_2_0.6213.pth` (fold 0),
`train_epoch_16.5_0.5229.pth` (fold 1),
`train_epoch_23_0.6005.pth` (fold 2).

### iSAID-5^i, 1-shot, fixed episodes

| Fold | Episodes | Category mIoU | pIoU |
| ---: | ---: | ---: | ---: |
| 0 | 2,809 | 64.73 | 64.39 |
| 1 | 2,184 | 51.53 | 52.99 |
| 2 | 3,123 | 55.61 | 57.26 |
| **Mean** | | **57.29** | **58.21** |

The same three checkpoints were used.  The per-class fixed results are in
`results/raw/isaid_fixed_fold*.json`.

### DLRSD-Mining-6^i, 1-shot, legacy test protocol

| Fold | Episodes | Category mIoU | FBIoU | pIoU |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1,000 | 45.61 | 55.84 | 38.35 |

Per-class mIoU: 56.21, 30.17, 46.82, 31.32, 50.26, 58.88.  Checkpoint:
`train_epoch_21_0.5203.pth`.  No trained RMR-SAM2 DLRSD result was archived for
folds 1 and 2 or for the fixed DLRSD manifests.

## Training recipes

| Setting | iSAID-5^i 1-shot | iSAID-5^i 5-shot | DLRSD-Mining-6^i 1-shot |
| --- | --- | --- | --- |
| Semantic prior | DINOv3 ViT-L/16 | DINOv3 ViT-L/16 | DINOv2 ViT-B/14 |
| Prior input | 640 | 640 | 560 |
| SAM 2 | Hiera-Small | Hiera-Small | Hiera-Small |
| Evaluation image size | 512 | 512 | 512 |
| Batch size | 8 | 2 (memory-safe default) | 8 |
| Learning rate | 5e-4 | 5e-4 | 1e-4 |
| LR schedule | polynomial, power 0.9 | polynomial, power 0.9 | polynomial, power 0.9 |
| Weight decay | 0.05 | 0.0 | 0.0 |
| Epochs | 100 | 100 | 80 |
| Early-stop patience | 20 | 20 | 15 |
| Scale range | 0.5–1.5 | 0.9–1.1 | 0.8–1.2 |
| Rotation range | ±45° | ±10° | ±45° |
| Refinement iterations | 3 | 3 | 3 |
| HBM top-k | 0.3 | 0.3 | 0.3 |
| CAMG top-k | 0.2 | 0.2 | 0.2 |
| Training loss | legacy Dice | legacy Dice | legacy Dice |
| Frozen refiner gates | yes | yes | yes |

The 5-shot configuration is included to support the multi-shot path.  No
RMR-SAM2 5-shot checkpoint/result was available for this release; the row is a
recipe, not a reported result.  The batch size of 2 is a conservative default
because `shot` multiplies the number of DINO forward passes.

## Metrics

For each novel class `c` and each episode:

- `category mIoU`: mean over novel classes of the per-class IoU accumulated over
  all episodes.
- `FBIoU`: mean of pooled foreground IoU and pooled background IoU, where each
  is computed from intersections and unions accumulated over all episodes.
- `pIoU`: pooled foreground IoU, i.e. total foreground intersection divided by
  total foreground union over all episodes.

Pixels labeled `255` are excluded from evaluation.  The accumulator and exact
implementations are in `rmr_sam2/metrics.py`.

## Reproduction notes

The archived iSAID fixed fold-0 result was checked against the reorganized
implementation in this repository's full fixed-episode CLI.  The clean run
reports category mIoU 64.82, FBIoU 76.86, and pIoU 64.43 over 2,809 episodes,
against archived fixed fold-0 values of 64.73 and 64.39 for category mIoU and
pIoU.  The comparison and the result JSON are in
`results/raw/isaid_fixed_clean_fold0.json` and `results/README.md`.  Small
differences at the third decimal place are expected because the released runs
use bf16 autocast for the DINO prior.  The downstream SAM 2 pipeline was
verified to be bit-identical when both implementations were given the same
priors; the remaining difference is numerical, not a change in the
architecture.

The repository's fixed manifests use the same query/support ordering and counts
as the archived fixed evaluator.  For iSAID the archived manifests were rebased
onto dataset-relative paths; the ordering and episode content were verified
against the originals.

Training from scratch with the supplied configs should reproduce the structure
of the archived training runs, but the released checkpoints are the source of
the reported metrics.  In particular, the two refiner gates are frozen at their
zero initialization in those checkpoints; retraining with
`training.train_refiner_gates: true` is a new experiment, not a reproduction.
