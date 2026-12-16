# Reproducibility

## Environment

The reference environment was Python 3.12.7, PyTorch 2.5.1, torchvision 0.20.1,
CUDA 12.x, NumPy 2.0.1, OpenCV 4.10, einops 0.8, timm 0.4.12, hydra-core 1.3.2,
and omegaconf 2.3.0.  CPU tests and evaluation were run on one NVIDIA GPU.

```bash
conda env create -f environment.yml
conda activate rmr-sam2
# or:
# pip install -r requirements-dev.txt
pytest -q tests
```

Run commands from the repository root.  The vendored `sam2` and `dinov3`
packages are imported from that root; an editable install is optional.

## Assets

```bash
export RMR_DATA_ROOT=/path/to/iSAID
export RMR_DLRSD_ROOT=/path/to/DLRSD-Mining
export RMR_DINOV3_WEIGHTS=/path/to/dinov3_vitl16_pretrain_lvd1689m_from_timm-30c11095.pth
export RMR_SAM2_WEIGHTS=/path/to/sam2_hiera_small.pt
```

- iSAID images/labels: see [data.md](data.md).
- DLRSD-Mining images/labels: see [data.md](data.md).
- DINOv3 ViT-L/16 weights are not redistributed.  The expected filename is the
  LVD1689M checkpoint named above.
- DINOv2 ViT-B/14 is loaded through `torch.hub` and may be downloaded on first
  use or served from the local torch hub cache.
- SAM 2 Hiera-Small checkpoint is not redistributed.

The released RMR-SAM2 checkpoints are not included.  The archived results refer
to the checkpoint filenames listed in [experiments.md](experiments.md).

## Evaluate the archived checkpoints

For iSAID fixed fold 0:

```bash
python -m rmr_sam2.evaluate \
  --config configs/isaid_dinov3_small_1shot.yaml \
  --checkpoint /path/to/train_epoch_2_0.6213.pth \
  --split 0 --shot 1 \
  --output runs/eval_isaid_fixed_fold0.json
```

Repeat with `--split 1` / `train_epoch_16.5_0.5229.pth` and `--split 2` /
`train_epoch_23_0.6005.pth`.  The shell wrapper in
`scripts/evaluate_isaid_folds.sh` expects checkpoints named
`fold0.pth`, `fold1.pth`, and `fold2.pth`.

To evaluate the DLRSD checkpoint on this repository's fixed fold-0 manifest
(the archived 1,000-episode legacy result cannot be reproduced by this CLI),
use `configs/dlrsd_dinov2_small_1shot.yaml` and the checkpoint
`train_epoch_21_0.5203.pth`.

```bash
python -m rmr_sam2.evaluate \
  --config configs/dlrsd_dinov2_small_1shot.yaml \
  --checkpoint /path/to/train_epoch_21_0.5203.pth \
  --split 0 --shot 1 \
  --output runs/eval_dlrsd_fixed_fold0.json
```

The clean evaluator reads `lists/<dataset>/val/fixed_<shot>shot_fold<fold>.txt`.
It does not reproduce the legacy shuffled validation path; the legacy numbers
are retained as archived results under the legacy protocol.

## Train from scratch

```bash
python -m rmr_sam2.train \
  --config configs/isaid_dinov3_small_1shot.yaml \
  --set data.split=0

python -m rmr_sam2.train \
  --config configs/dlrsd_dinov2_small_1shot.yaml \
  --set data.split=0
```

The training configs use `runs/` as the default output directory, validate on
the fixed manifests after each epoch, save a best checkpoint by category mIoU,
and stop after the configured patience.  The training loader shuffles, uses
`drop_last=True`, and applies the original polynomial learning-rate schedule
once per iteration over `epochs * len(loader)`.  The 5-shot configs set batch
size 2 as a memory-safe starting point; no RMR-SAM2 5-shot results are claimed.

The legacy training loss treats label 255 as background.  `training.loss_ignore_index:
255` switches the loss to ignore those pixels; it is an opt-in change from the
released recipe.  Likewise, `training.train_refiner_gates: true` is a new
experiment because the released gates were not optimized.

## Verification of the fixed iSAID fold-0 run

`results/raw/isaid_fixed_clean_fold0.json` is a full fixed-episode evaluation
of the fold-0 checkpoint using this repository's CLI.  It is the end-to-end
check that the data path, DINO prior, SAM 2 pipeline, metrics, and fixed
manifests agree with the archived implementation.

The following numerical boundary was established while packaging the code:

- query/support images, labels, and episode order were identical;
- DINO and SAM 2 weights were identical;
- the DINO feature extractor used bf16 autocast, which can choose different
  cuDNN kernels in a different process;
- with the same DINO priors, the downstream SAM 2 + refinement + decoder path
  produced bit-identical logits;
- the fixed fold-0 clean rerun therefore differs from the archived bf16 run
  only through the DINO prior's numerics.

For a deterministic numerical reference, set `training.amp_dtype: float32` (or
run with float32 prior inference).  This changes the speed/memory profile and
is not the recipe used for the archived bf16 metrics.

## Determinism and shared GPUs

Within one process, the forward pass is deterministic.  Across processes or GPU
driver changes, bf16 kernels may reorder accumulation, so exact logits are not
portable.  Use the fixed manifests and compare aggregate metrics.  When sharing
a GPU, the 1-shot evaluation path uses a small number of gigabytes; training and
5-shot evaluation need more.  Do not run duplicate full evaluations on the same
device.

## Training smoke test

The training loop can be checked on one GPU in under a minute without running
the full validation split:

```bash
python -m rmr_sam2.train \
  --config configs/isaid_dinov3_small_1shot.yaml \
  --set training.batch_size=1 training.max_steps=1 training.epochs=1 \
  --set training.evaluate_every=100 training.save_every=100 \
  --set evaluation.limit=1 data.workers=0 data.eval_workers=0 \
  --set experiment.output_dir=runs/smoke
```

`max_steps` is a total optimizer-step limit.  The run validates one episode,
writes `last.pth`, and stops.  The repository's test suite is CPU-only:

```bash
python -m pytest -q tests
```

## Visualization smoke test

```bash
python tools/visualize.py \
  --config configs/isaid_dinov3_small_1shot.yaml \
  --checkpoint /path/to/train_epoch_2_0.6213.pth \
  --split 0 --index 0 \
  --output visualizations/isaid_fold0_000.png
```
