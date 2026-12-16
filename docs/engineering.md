# Engineering notes

This document describes the repository structure, configuration system,
checkpoint compatibility, and the reproducibility choices made while packaging
the research code.

## Layout

| Path | Purpose |
| --- | --- |
| `rmr_sam2/` | installable package: data, model, training, evaluation, metrics |
| `configs/` | dataset/backbone configurations with environment placeholders |
| `lists/` | fixed episode manifests and training class indexes |
| `sam2/`, `sam2_configs/` | vendored SAM 2 inference code and Hydra configs |
| `dinov3/` | vendored DINOv3 package (weights are external) |
| `tools/` | visualization and inspection helpers |
| `scripts/` | shell wrappers for training/evaluation |
| `tests/` | CPU unit tests |
| `results/` | archived metrics and provenance |
| `docs/` | method, data, experiment, and reproducibility documentation |
| `third_party_licenses/` | SAM 2, DINOv2, and DINOv3 license texts |

The code is intended to be run from the repository root.  An editable install
(`pip install -e . --no-deps`) is supported for the Python package; the
vendored SAM 2 config package and DINOv3 package are included in the package
discovery rules, but keeping the repository root on `PYTHONPATH` is the
simplest way to run the provided scripts.

## Configuration

`rmr_sam2.config.load_config` parses YAML into frozen dataclasses, expands
`${VAR}` and `${VAR:-default}` placeholders, and rejects unknown keys.  CLI
overrides use dotted paths:

```bash
python -m rmr_sam2.evaluate \
  --config configs/isaid_dinov3_small_1shot.yaml \
  --checkpoint checkpoints/rmr_sam2_isaid_fold0.pth \
  --split 0 --shot 1 \
  --set data.workers=8 data.eval_workers=4
```

Asset paths have first-class flags (`--data-root`, `--prior-weights`,
`--sam2-checkpoint`, ...) and are resolved relative to the working directory
when the run starts.  Configuration validation checks split indices, shot
counts, ranges, scheduler names, and other invariants before model construction.

The DINOv3 weight path is mandatory for DINOv3 configurations.  DINOv2 is loaded
through `torch.hub` unless `prior.repo` points to a local checkout.

## Checkpoint compatibility

The archived checkpoints are plain dictionaries:

```text
sam2.*
dino.*
memory_refiner.*
```

`rmr_sam2.checkpoint.load_checkpoint` accepts that layout, `{"state_dict": ...}`
and `{"model": ...}`, and strips `module.` / `_orig_mod.` prefixes.  Loading is
strict by default, so missing or unexpected parameters are reported instead of
silently leaving random weights.  The DINO backbone, SAM 2 variant, and memory
module structure must match the state dict.  Hyperparameters that do not appear
in the state dict (input size, top-k ratios, number of refinement iterations)
must also be taken from the matching configuration; the loader cannot infer
them.

New checkpoints written by `rmr_sam2.train` additionally contain:

- `format_version`
- `epoch`
- `metrics`
- `config`
- optional `optimizer` and `scheduler` state

The two gate parameters (`hard_bg.mining_scale`, `conf_gate.anchor_scale`) are
part of the state dict.  The released training optimizer did not include them,
so they remain at their zero initialization.  The default loader preserves that
behavior; `training.train_refiner_gates: true` opts into optimizing them.

## Loss compatibility

The original training routine used a Dice loss whose implementation converted
the target to `target == 1`.  Pixels marked `255` were therefore treated as
background during training, even though evaluation ignores them.
`WeightedDiceLoss` preserves that behavior by default.  Setting
`training.loss_ignore_index: 255` excludes those pixels.  Changing the default
would alter training and would not be comparable with the archived checkpoints.

## Numerical behavior

The model runs the DINO prior under bf16 autocast when
`training.amp_dtype: bfloat16`.  On the reference GPU, DINO features and the
resulting metrics are stable within one process, but bf16 convolution and
attention kernels can select different algorithms in a different process or
after a GPU/driver change.  The observed consequence was a small difference in
the DINO features while the downstream SAM 2 pipeline was bit-identical when
given the same priors.  Treat metric values, not individual logits, as the
reproducibility target.  Use `training.amp_dtype: float32` when numerical
debugging requires a deterministic reference.

The evaluation path never computes gradients and ignores label value 255.
Predictions are thresholded at 0.5 for IoU accounting; the reported foreground
probability is used for the loss.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q tests
```

The CPU suite covers configuration parsing/validation, split definitions,
transforms, episode datasets, memory equations, the legacy loss, metrics,
and checkpoint loading.  GPU/model smoke tests require the external weights
and are kept out of the default CPU suite.

A minimal GPU smoke test can be run with:

```bash
python tools/visualize.py \
  --config configs/isaid_dinov3_small_1shot.yaml \
  --checkpoint /path/to/checkpoint.pth \
  --split 0 --index 0 \
  --output visualizations/isaid_fold0_000.png
```

## Memory and hardware

The frozen DINOv3 ViT-L/16 and SAM 2 Hiera-Small backbones dominate memory.
The 1-shot evaluation path used a few gigabytes of GPU memory on the reference
machine.  Training batch 8 is the released recipe for 1-shot iSAID; the 5-shot
configs default to batch 2 because 5 supports multiply the number of DINO
forward passes.  Lower `training.batch_size` or use gradient-free evaluation
when sharing a GPU.

## Known limitations

- Training is single-process/single-GPU; no distributed launcher is included.
- Full-model inference and training require CUDA.  The vendored SAM 2 batch
  memory path uses CUDA-specific offload/device calls; the CPU test suite covers
  the configuration, dataset, loss, metric, memory, and checkpoint components
  but not a full CPU forward pass.
- The 5-shot training/evaluation path is implemented and covered by dataset
  tests, but no trained RMR-SAM2 5-shot checkpoints/results were available.
- DINOv3 weights and the original dataset images are not redistributed.
- The fixed DLRSD manifests contain 2,684 / 2,903 / 1,608 episodes; the archived
  1,000-episode DLRSD result was produced by the original test protocol, not by
  a trained model on this fixed manifest.
- The released gates are frozen at zero; the refiner's learned-gate behavior is
  not represented in the archived results.
