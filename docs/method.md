# Method

RMR-SAM2 (Reliable Memory Refinement SAM 2) targets few-shot remote-sensing
segmentation with a frozen foundation backbone and a small trainable SAM 2
memory/decoder head.  The code in `rmr_sam2/models` is a reorganized version of
the model used for the archived results in `results/`.

## Pipeline

```text
support image(s) + support mask(s)        query image
              |                                |
              +-------------+------------------+
                            |
                   frozen DINOv2 / DINOv3
                            |
          foreground prior + appearance-consistency prior
                            |
      frozen SAM 2 image encoder -> support memory bank
                            |
          query foreground memory + query auxiliary memory
                            |
       Hard Background Mining (HBM) -> CAMG anchors -> iterative refinement
                            |
       frozen SAM 2 decoder over support + refined query memory
                            |
                     query logits
```

### 1. Frozen semantic prior

The query and every support image are resized to the prior input size
(`640` for the DINOv3 ViT-L/16 runs and `560` for DINOv2 ViT-B/14), normalized
with ImageNet statistics, and passed through a frozen DINO backbone.  Two
prototypes are built from the support features:

- a foreground prototype from masked global average pooling; and
- a background prototype, optionally replaced by a hard-background prototype
  from HBM (see below).

Per-pixel cosine similarity to the two prototypes, min-max normalized within
each image, gives the foreground prior.  The difference between foreground and
background similarity, clamped and renormalized, gives the appearance
consistency prior.  Multi-shot priors are averaged over the support set.

### 2. SAM 2 memories

The frozen SAM 2 image encoder embeds the query and support images.  SAM 2's
mask-to-memory path is used to create:

- a support memory bank from the support image and its mask;
- a query foreground memory from the foreground prior; and
- a query auxiliary memory from the appearance-consistency prior.

The state dict keeps the original parameter names (`sam2.*`, `dino.*`, and
`memory_refiner.*`) so released checkpoints load strictly.

### 3. Hard Background Mining (HBM)

Hard background pixels are the background pixels whose normalized feature is
most similar to the support foreground prototype.  The top `hbm_top_k` fraction
of background pixels is pooled into a hard-background prototype, and the
background prototype is a convex mixture of the ordinary and hard prototypes.
The mixture gate `mining_scale` is a scalar parameter initialized at zero.  In
the released checkpoints it is frozen, so the mixture weight is `sigmoid(0) =
0.5`; `memory.use_hbm` can disable the module entirely.

### 4. Confidence-Aware Memory Gating (CAMG)

CAMG selects the top `camg_top_k` fraction of pixels by the current prior,
pools their query-memory features into an anchor prototype, computes normalized
cosine similarity between the anchor and every position, and mixes it with the
prior through the scalar `anchor_scale`.  This gate is also zero-initialized
and frozen in the released checkpoints.

### 5. Iterative memory refinement

For `num_iterations` rounds (three in the reported runs), the refiner combines
the support prior and query auxiliary prior, applies CAMG, and blends the
foreground and auxiliary query memories.  The `v1` mode is the reported mode.
The optional `v2` mode additionally min-max normalizes the intermediate gate.
Refinement can stop early when both the memory feature and prior change below
`early_stop_eps`.  The refined query memory is fed to the SAM 2 decoder together
with the support memory.

## Training objective and trainable parameters

The released training recipe uses the weighted Dice loss in
`rmr_sam2/losses.py`.  The original loss compares `target == 1` and therefore
treats the 255 ignore marker as background; this legacy behavior is the default
for checkpoint reproducibility.  `training.loss_ignore_index: 255` switches to
ignoring those pixels.  Evaluation always ignores 255.

Only the SAM 2 mask decoder, memory encoder, and memory attention are optimized.
The SAM 2 image encoder, prompt encoder, object-pointer projection, mask
downsampling, and both DINO backbones stay frozen.  The two refiner gates stay
frozen unless `training.train_refiner_gates: true` is set.

## Checkpoint layout

Released checkpoints are plain state dictionaries with `sam2.*`, `dino.*`, and
`memory_refiner.*` keys.  The loader also accepts `{"state_dict": ...}` and
strips `module.` / `_orig_mod.` prefixes.  New training checkpoints add epoch,
metric, config, and optimizer metadata.  See
[engineering.md](engineering.md#checkpoint-compatibility) for the compatibility
details.
