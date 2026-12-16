# Configurations

| Config | Dataset | Prior | Shot |
| --- | --- | --- | --- |
| `isaid_dinov3_small_1shot.yaml` | iSAID-5^i | DINOv3 ViT-L/16 | 1 |
| `isaid_dinov3_small_5shot.yaml` | iSAID-5^i | DINOv3 ViT-L/16 | 5 |
| `dlrsd_dinov2_small_1shot.yaml` | DLRSD-Mining-6^i | DINOv2 ViT-B/14 | 1 |
| `dlrsd_dinov2_small_5shot.yaml` | DLRSD-Mining-6^i | DINOv2 ViT-B/14 | 5 |

## Environment placeholders

- `${RMR_DATA_ROOT:-data/iSAID}`: iSAID root.
- `${RMR_DLRSD_ROOT:-data/DLRSD-Mining}`: DLRSD-Mining root.
- `${RMR_DINOV3_WEIGHTS:-checkpoints/dinov3_vitl16_pretrain_lvd1689m_from_timm-30c11095.pth}`:
  DINOv3 ViT-L/16 LVD1689M weights.
- `${RMR_SAM2_WEIGHTS:-checkpoints/sam2_hiera_small.pt}`: SAM 2 Hiera-Small
  checkpoint.

`--set KEY=VALUE [KEY=VALUE ...]` overrides any leaf; the flag is repeatable, for example:

```bash
python -m rmr_sam2.evaluate \
  --config configs/isaid_dinov3_small_1shot.yaml \
  --checkpoint /path/to/checkpoint.pth \
  --split 0 \
  --set data.eval_workers=2 memory.num_iterations=3
```

## Important fields

- `prior.backbone`: supported values are `dinov2_vits14`, `dinov2_vitb14`,
  `dinov2_vitl14`, `dinov2_vitg14`, `dinov3_vitl16`, and the other
  `DINOV3_BACKBONES` entries in `rmr_sam2/models/model.py`.
- `prior.input_size`: 640 for the DINOv3 ViT-L/16 runs, 560 for DINOv2.
- `memory.hbm_top_k` (/ `k1` in the original CLI): HBM ratio, default 0.3.
- `memory.camg_top_k` (/ `k2`): CAMG ratio, default 0.2.
- `memory.num_iterations`: refinement iterations, default 3.
- `training.lr_scheduler`: `poly` (released recipe, power 0.9), `constant`, or
  `cosine`.  The polynomial schedule is applied per iteration over the full
  training epoch count and matches the original trainer.
- `training.fix_bn`: `true` keeps BatchNorm layers in evaluation mode, matching
  the original trainer.  The current architecture contains no BatchNorm layers
  in the trainable SAM 2 path, so this is mainly compatibility.
- `training.max_steps`: total optimizer-step limit across epochs; `null` disables
  it.  When reached, the trainer runs one validation (use `evaluation.limit` to
  keep this short), saves `last.pth`, and stops.
- `evaluation.limit`: maximum validation episodes; `null` evaluates all fixed
  episodes.
- `training.loss_ignore_index`: `null` reproduces the legacy loss; `255` excludes
  ignore pixels from the Dice loss.
- `training.train_refiner_gates`: `false` for the released checkpoints; `true`
  optimizes the two scalar gates.

The 5-shot configs use batch size 2 to limit DINO forward activation memory.
No trained 5-shot RMR-SAM2 results are included.
