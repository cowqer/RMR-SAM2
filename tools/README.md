# Tools

## Visualization

`visualize.py` loads one fixed evaluation episode, runs the full pipeline, and
writes a six-panel figure: query, query ground truth, DINO foreground prior,
prediction, first support, and first support mask.

```bash
python tools/visualize.py \
  --config configs/isaid_dinov3_small_1shot.yaml \
  --checkpoint /path/to/train_epoch_2_0.6213.pth \
  --split 0 --index 0 --output visualizations/isaid_fold0_000.png
```

The script uses the same environment variables and CLI overrides as
`rmr_sam2.evaluate`.  Ground-truth ignore pixels (255) are shown in gray.
