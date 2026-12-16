# RMR-SAM2

**Reliable Memory Refinement SAM2 for Few-Shot Remote Sensing Segmentation**

RMR-SAM2 is a few-shot segmentation framework that combines a frozen DINOv2 /
DINOv3 semantic prior with SAM 2's memory-based decoder.  It adds hard
background mining, confidence-aware memory gating, and iterative memory
refinement so that support-query memory transfer is less sensitive to visually
similar backgrounds.

This repository packages the model, data pipeline, training/evaluation CLIs,
fixed episode manifests, tests, and the archived experimental results into a
single reproducible project.

## Highlights

- Frozen DINOv2/DINOv3 and SAM 2 image encoders; only SAM 2's decoder and
  memory modules are trained.
- Hard Background Mining (HBM) for a cleaner background prototype.
- Confidence-Aware Memory Gating (CAMG) with high-prior anchors.
- Iterative memory refinement with early stopping.
- Deterministic fixed-episode manifests for all folds, plus the original
  validation protocol for comparison.
- Environment-driven, validated YAML configuration and strict checkpoint
  loading.

## Results

The primary metric is **category mIoU**: mean per-class IoU over the novel
classes.  All numbers are percentages.  `FBIoU` and pooled foreground `pIoU` are
reported in [docs/experiments.md](docs/experiments.md).

| Dataset / prior | Protocol | Fold 0 | Fold 1 | Fold 2 | Mean |
| --- | --- | ---: | ---: | ---: | ---: |
| iSAID-5^i, DINOv3 ViT-L/16 | legacy validation | 62.13 | 52.29 | 60.05 | 58.16 |
| iSAID-5^i, DINOv3 ViT-L/16 | fixed episodes | 64.73 | 51.53 | 55.61 | 57.29 |
| DLRSD-Mining-6^i, DINOv2 ViT-B/14 | legacy test, 1,000 episodes | 45.61 | — | — | — |

Protocol notes:

- **Legacy validation** is the original `train.py` validation path, which uses
  shuffled episodes and an iteration-indexed prior cache.  Its episode counts
  differ from the fixed manifests.
- **Fixed episodes** use the deterministic manifests in `lists/` and are the
  protocol implemented by this repository's evaluator.
- The archived DLRSD-Mining result is a 1,000-episode legacy test-protocol
  result.  The repository includes 2,684 / 2,903 / 1,608-episode fixed
  manifests for that dataset, but no trained RMR-SAM2 checkpoint result on those
  manifests was archived.
- No trained RMR-SAM2 5-shot results were archived.  The 5-shot path and
  manifests are included for future experiments.

See [docs/experiments.md](docs/experiments.md) and
[results/README.md](results/README.md) for the exact counts, provenance, and
limitations.

## Installation

Tested with Python 3.12, PyTorch 2.5.1, and one NVIDIA GPU.

```bash
conda env create -f environment.yml
conda activate rmr-sam2
# or:
# pip install -r requirements.txt
```

The Python package can be installed in editable mode:

```bash
pip install -e . --no-deps
```

The repository vendors SAM 2 and DINOv3 and expects to locate them from the
repository root (or from an editable install).  No dataset images, DINO
weights, SAM 2 checkpoints, or trained RMR-SAM2 checkpoints are redistributed.

### Assets

Set these environment variables, or pass the equivalent CLI flags:

```bash
export RMR_DATA_ROOT=/path/to/iSAID
export RMR_DLRSD_ROOT=/path/to/DLRSD-Mining
export RMR_DINOV3_WEIGHTS=/path/to/dinov3_vitl16_pretrain_lvd1689m_from_timm-30c11095.pth
export RMR_SAM2_WEIGHTS=/path/to/sam2_hiera_small.pt
```

The DINOv3 weight filename is the LVD1689M ViT-L/16 checkpoint.  DINOv2
metadata is fetched through `torch.hub` and is not shipped here.  The sam2
checkpoint is the Hiera-Small checkpoint.  The dataset layouts and manifest
formats are documented in [docs/data.md](docs/data.md).

## Quick start

Train one fold:

```bash
python -m rmr_sam2.train \
  --config configs/isaid_dinov3_small_1shot.yaml \
  --set data.split=0
```

Evaluate a checkpoint on the fixed fold-0 episodes:

```bash
python -m rmr_sam2.evaluate \
  --config configs/isaid_dinov3_small_1shot.yaml \
  --checkpoint /path/to/checkpoint.pth \
  --split 0 --shot 1 \
  --output runs/eval_isaid_fold0.json
```

The same entry points are exposed as `rmr-sam2-train` and `rmr-sam2-eval` after
installation.  The shell wrappers in `scripts/` show the same commands for all
three folds.

Run the CPU tests:

```bash
pytest -q tests
```

## Repository map

```text
rmr_sam2/            Python package: data, model, loss, training, evaluation
configs/             YAML configurations for iSAID and DLRSD-Mining
lists/               fixed episodes and training class indexes
sam2/                vendored SAM 2 inference code (Apache-2.0)
sam2_configs/        SAM 2 Hydra configurations
dinov3/              vendored DINOv3 package (weights external)
tools/               visualization helper
scripts/             training and evaluation wrappers
tests/               CPU unit tests
results/             archived metrics with provenance
docs/                method, data, experiments, reproducibility, engineering
third_party_licenses/ license texts for SAM 2, DINOv2, and DINOv3
```

## Documentation

- [Method](docs/method.md): pipeline, HBM, CAMG, refinement, training objective.
- [Data](docs/data.md): datasets, split definitions, manifest format, augmentations.
- [Experiments](docs/experiments.md): protocols, hyperparameters, metrics, caveats.
- [Reproducibility](docs/reproducibility.md): commands and numerical notes.
- [Engineering](docs/engineering.md): configuration, checkpoint compatibility,
  tests, and limitations.

## License and acknowledgements

The original RMR-SAM2 code is released under the **S-Lab License 1.0**, which is
for non-commercial use.  Third-party licenses and attribution are in `NOTICE`
and `third_party_licenses/`.  SAM 2 is by Meta; DINOv2 and DINOv3 are by their
respective authors.  This project is not affiliated with or endorsed by those
projects.
