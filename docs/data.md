# Data

RMR-SAM2 is evaluated on two remote-sensing few-shot segmentation benchmarks.
Both use class-disjoint base/novel splits: training episodes only sample base
classes; evaluation episodes only query novel classes.

| Dataset | Classes | Base / novel | Folds |
| --- | ---: | --- | --- |
| iSAID-5^i | 15 | 10 / 5 | 0, 1, 2 |
| DLRSD-Mining-6^i | 18 | 12 / 6 | 0, 1, 2 |

The class id sets are defined in `rmr_sam2/data/specs.py`.

## Directory layout

Set `RMR_DATA_ROOT` to the folder that contains the relative paths used by the
manifests.  The expected layout is:

```text
iSAID root/
  train/images/*.png
  train/semantic_png/*_instance_color_RGB.png
  val/images/*.png
  val/semantic_png/*_instance_color_RGB.png

DLRSD-Mining root/
  Images/*.tif
  Labels_cls_id/*.png
```

Images and labels are not redistributed.  The repository ships the manifests
under `lists/` (paths are relative to the data root).

## Manifest formats

### Training image list — `lists/<dataset>/train/images_<fold>.txt`

One image/label pair per line, separated by whitespace:

```text
train/images/P1466_4326_4582_1854_2110.png train/semantic_png/P1466_4326_4582_1854_2110_instance_color_RGB.png
```

DLRSD-Mining uses:

```text
Images/agricultural00.tif Labels_cls_id/agricultural00.png
```

### Class index — `lists/<dataset>/train/class_index_<fold>.txt`

A Python literal dictionary mapping numeric class id to a list of image/label
pairs.  It is parsed with `ast.literal_eval`.  The training dataset uses the
entries for base classes to sample supports.

### Fixed evaluation episodes — `lists/<dataset>/val/fixed_<shot>shot_fold<fold>.txt`

One episode per line:

```text
class_id|query_image|query_label|support_image,support_label[;support_image,support_label...]
```

Example from iSAID:

```text
1|val/images/P0053_0_256_1030_1286.png|val/semantic_png/P0053_0_256_1030_1286_instance_color_RGB.png|val/images/P0795_1854_2110_824_1080.png,val/semantic_png/P0795_1854_2110_824_1080_instance_color_RGB.png
```

The repository contains both 1-shot and 5-shot manifests:

| Dataset | 1-shot episodes (fold 0 / 1 / 2) | 5-shot episodes (fold 0 / 1 / 2) |
| --- | --- | --- |
| iSAID-5^i | 2,809 / 2,184 / 3,123 | 2,809 / 2,184 / 3,123 |
| DLRSD-Mining-6^i | 2,684 / 2,903 / 1,608 | 2,684 / 2,903 / 1,608 |

The same query episode is reused across shots for a given fold; the 5-shot list
adds four support pairs.

## Labels and episode construction

Labels use the dataset's class ids, `0` for background, and `255` for ignore.
`_binary_mask` converts a class id to a binary mask: selected class `1`, other
classes `0`, ignore `255`.

Training (`RandomEpisodeDataset`):

1. sample a query image from `images_<fold>.txt`;
2. choose a base class present in that image;
3. sample `shot` support images of that class from `class_index_<fold>.txt`,
   excluding the query image when alternatives exist;
4. apply the same geometric augmentation to query and all supports.

Evaluation (`FixedEpisodeDataset`) reads the fixed manifests above and never
samples.

## Preprocessing and augmentation

Images are converted to RGB and `float32` on read, with pixel values in
`[0, 255]`.  Images are normalized inside the model with ImageNet
mean/std scaled by 255.

Training augmentation (released recipe):

1. random scale (`0.5–1.5` for iSAID 1-shot; `0.9–1.1` for iSAID 5-shot;
   `0.8–1.2` for DLRSD);
2. random rotation (`±45°` for 1-shot iSAID and DLRSD, `±10°` for iSAID
   5-shot), padding with the ImageNet mean and ignoring 255;
3. Gaussian blur (5×5 kernel, probability 0.5);
4. horizontal flip (probability 0.5);
5. random crop to 512, padding with the ImageNet mean and ignoring 255;
   random crops are retried up to 30 times until at least 85% of the original
   foreground pixels are retained, then resized as a fallback;
6. tensor conversion.

Evaluation resizes the image to 512 and converts it to a tensor.  The fixed
manifests provide the query/support pairing, so no augmentation is used.

The crop/rotation code preserves the ignore label (`255`) in masks.  See
`rmr_sam2/data/transforms.py`.
