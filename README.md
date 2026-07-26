# Reliable Memory Refinement SAM2 for Few-Shot Remote Sensing Segmentation

This repository contains the implementation of RMR-SAM2, a framework for few-shot remote sensing segmentation that improves memory reliability in SAM 2-based support-query interaction.

## Abstract

Few-shot remote sensing segmentation (FSS-RS) aims to segment novel categories using limited annotated support samples. Segment Anything Model 2 (SAM2) offers a powerful memory-based paradigm for dense support-query interaction, but semantic confusion hinders its direct application to remote sensing imagery: visually similar backgrounds trigger false foreground activations, and memory propagation progressively amplifies these errors, causing severe performance degradation. To address this, we propose Reliable Memory Refinement SAM2 (RMR-SAM2), a framework that enhances memory reliability while leveraging frozen foundation backbones. RMR-SAM2 first applies a hard background mining strategy to identify distracting regions and generate purified foreground priors, ensuring reliable memory initialization. An anchor-gated memory refinement decoder then iteratively calibrates the query memory during decoding: by exploiting cross-view consistency and self-history consensus, it selects high-confidence foreground anchors to suppress accumulated memory noise. By actively verifying and correcting memory content rather than relying on sparse support annotations alone, RMR-SAM2 ensures robust generalization to unseen categories even under limited supervision. Extensive experiments on the DLRSD-Mining-6i and iSAID-5i benchmarks show that RMR-SAM2 achieves state-of-the-art performance. Qualitative results further confirm its superiority in preserving segmentation completeness and object discreteness in complex remote sensing environments.

## Highlights

- Reliable memory initialization using hard background mining
- Iterative memory refinement with anchor-gated calibration
- Uses frozen foundation backbones to avoid overfitting
- Designed for few-shot remote sensing segmentation
- Compatible with SAM 2-based memory propagation pipelines

## Environment

The code is tested under:

- Python 3.10+
- PyTorch 2.x
- CUDA-enabled GPU

Create the environment from the provided file:

```bash
conda env create -f env.yaml
```

## Repository Structure

The current project root is the RMR-SAM2 directory. The main files and folders are:

```text
RMR-SAM2/
├── model/                # model definitions, including RMR_SAM2.py and FSSAMPE2.py
├── util/                 # data loading, transforms, and helpers
├── config/               # dataset-specific config files
├── lists/                # data list files
├── sam2/                 # SAM 2 implementation
├── sam2_configs/         # SAM 2 config YAML files
├── train.py              # training entry point
├── test.py               # testing entry point
├── train.sh              # training script
├── test.sh               # testing script
├── my_train.sh           # example training wrapper
├── env.yaml              # environment specification
└── README.md             # this file
```

## Datasets

This repository supports remote sensing few-shot segmentation benchmarks such as:

- DLRSD-Mining-6i
- iSAID-5i

Please prepare your dataset according to the config files under `config/` and the list files under `lists/`.

## Training

Run training from the project root:

```bash
sh train.sh <gpu> <port> <dataset> <split> <shot> <arch> <net>
```

Example:

```bash
sh train.sh 1 1234 isaid 2 1 RMR_SAM2 small
```

The arguments are:

- `gpu`: number of GPUs
- `port`: distributed training port
- `dataset`: dataset name, e.g. `isaid` or `dlrsdmining`
- `split`: split index
- `shot`: `1` or `5`
- `arch`: model name, e.g. `RMR_SAM2`
- `net`: SAM 2 variant, e.g. `small`

## Testing

Run testing from the project root:

```bash
sh test.sh <dataset> <split> <shot> <arch> <net> <k1> <k2>
```

Example:

```bash
sh test.sh dlrsdmining 0 1 RMR_SAM2 small 0.3 0.2
```

The testing script evaluates the trained model using the configuration file selected from `config/`.

## Notes

- The training and testing commands above are the ones used by this release version.
- The implementation is inspired by the FSSAM line of work and adapted for reliable memory refinement in remote sensing segmentation.

## Acknowledgements

This repo is mainly built based on [FSSAM](https://github.com/Sam1224/FSSAM) and [SAM 2](https://github.com/facebookresearch/sam2). Thanks for their great work!

