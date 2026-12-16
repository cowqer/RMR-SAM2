# Scripts

Run these from the repository root with the required environment variables
set.  They are convenience wrappers; every script calls the Python entry points
directly.

| Script | Purpose |
| --- | --- |
| `train.sh` | `python -m rmr_sam2.train --config <config> ...` |
| `evaluate_isaid_folds.sh` | evaluate `<checkpoint-dir>/fold0.pth`, `fold1.pth`, `fold2.pth`, with `RMR_CKPT_FOLD{0,1,2}` overrides |
| `evaluate_dlrsd.sh` | evaluate one DLRSD-Mining checkpoint |

Environment variables used by the configs:

```bash
export RMR_DATA_ROOT=/path/to/iSAID
export RMR_DLRSD_ROOT=/path/to/DLRSD-Mining
export RMR_DINOV3_WEIGHTS=/path/to/dinov3_vitl16_pretrain_lvd1689m_from_timm-30c11095.pth
export RMR_SAM2_WEIGHTS=/path/to/sam2_hiera_small.pt
```

The evaluation wrappers write one JSON per fold.  Checkpoints in the archived
experiments use different filenames, so the iSAID wrapper accepts explicit
paths without renaming files:

```bash
RMR_CKPT_FOLD0=/path/train_epoch_2_0.6213.pth \
RMR_CKPT_FOLD1=/path/train_epoch_16.5_0.5229.pth \
RMR_CKPT_FOLD2=/path/train_epoch_23_0.6005.pth \
  bash scripts/evaluate_isaid_folds.sh /path/to/checkpoints runs/eval_isaid_1shot
```
