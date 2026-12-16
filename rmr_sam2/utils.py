"""Shared runtime utilities for training, evaluation, and tests."""

from __future__ import annotations

import logging
import random
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .config import Config, ConfigError
from .data.specs import DatasetSpec
from .data.transforms import (
    Compose,
    Crop,
    RandScale,
    RandomGaussianBlur,
    RandomHorizontalFlip,
    RandomRotate,
    Resize,
    ToTensor,
)

IMAGE_MEAN = [0.485 * 255.0, 0.456 * 255.0, 0.406 * 255.0]
IMAGE_STD = [0.229 * 255.0, 0.224 * 255.0, 0.225 * 255.0]
AMP_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def resolve_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_path(value: str | Path, base: Path | None = None) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    if base is None:
        base = Path.cwd()
    return base / path


def optional_path(value: str | None, base: Path | None = None) -> Path | None:
    return None if value is None else resolve_path(value, base)


def build_train_transform(config: Config, spec: DatasetSpec) -> Compose:
    augmentation = config.data.augmentation
    scale_min = spec.scale_range[0] if augmentation.scale_min is None else augmentation.scale_min
    scale_max = spec.scale_range[1] if augmentation.scale_max is None else augmentation.scale_max
    rotation_min = (
        spec.rotation_range[0]
        if augmentation.rotation_min is None
        else augmentation.rotation_min
    )
    rotation_max = (
        spec.rotation_range[1]
        if augmentation.rotation_max is None
        else augmentation.rotation_max
    )
    if scale_min > scale_max:
        raise ConfigError("data.augmentation.scale_min must not exceed scale_max")
    if rotation_min > rotation_max:
        raise ConfigError("data.augmentation.rotation_min must not exceed rotation_max")
    return Compose(
        [
            RandScale((scale_min, scale_max)),
            RandomRotate(
                (rotation_min, rotation_max),
                padding=IMAGE_MEAN,
                ignore_label=255,
            ),
            RandomGaussianBlur(p=augmentation.gaussian_blur_prob),
            RandomHorizontalFlip(p=augmentation.horizontal_flip_prob),
            Crop(
                config.data.input_size,
                crop_type="rand",
                padding=IMAGE_MEAN,
                ignore_label=255,
            ),
            ToTensor(),
        ]
    )


def build_eval_transform(config: Config) -> Compose:
    return Compose([Resize(config.data.input_size), ToTensor()])


def autocast_context(device: torch.device, dtype: torch.dtype):
    enabled = device.type == "cuda" and dtype is not torch.float32
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled)


def make_scaler(device: torch.device, dtype: torch.dtype):
    enabled = device.type == "cuda" and dtype is torch.float16
    return torch.amp.GradScaler("cuda", enabled=enabled)


def poly_learning_rate(
    optimizer: torch.optim.Optimizer,
    base_lr: float,
    current_iter: int,
    max_iter: int,
    power: float = 0.9,
) -> float:
    """Set the original polynomial schedule on every parameter group.

    The archived training loop used
    ``base_lr * (1 - current_iter / max_iter) ** power`` once per iteration,
    before the forward pass.  ``current_iter`` is one-based.
    """
    if max_iter < 1:
        raise ValueError("max_iter must be positive")
    if power <= 0:
        raise ValueError("power must be positive")
    progress = max(0.0, 1.0 - float(current_iter) / float(max_iter))
    lr = float(base_lr) * (progress ** float(power))
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def freeze_batchnorm(module: torch.nn.Module) -> None:
    """Put BatchNorm layers in eval mode, matching the original ``fix_bn``."""
    for child in module.modules():
        if isinstance(child, torch.nn.modules.batchnorm._BatchNorm):
            child.eval()


def configure_logging(log_path: Path | None = None) -> logging.Logger:
    logger = logging.getLogger("rmr_sam2")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    logger.addHandler(stream)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def git_revision() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def count_parameters(module: torch.nn.Module, trainable_only: bool = True) -> int:
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if not trainable_only or parameter.requires_grad
    )


def resolve_runtime_config(config: Config, base: Path | None = None) -> Config:
    """Make filesystem paths absolute for model construction and data loading."""
    data = replace(
        config.data,
        root=str(resolve_path(config.data.root, base)),
        lists_root=str(resolve_path(config.data.lists_root, base)),
    )
    prior = replace(
        config.prior,
        weights=(
            None
            if config.prior.weights is None
            else str(resolve_path(config.prior.weights, base))
        ),
        repo=(
            None
            if config.prior.repo is None
            else str(resolve_path(config.prior.repo, base))
        ),
    )
    sam2 = replace(
        config.sam2,
        checkpoint=str(resolve_path(config.sam2.checkpoint, base)),
    )
    training = replace(
        config.training,
        resume=(
            None
            if config.training.resume is None
            else str(resolve_path(config.training.resume, base))
        ),
    )
    experiment = replace(
        config.experiment,
        output_dir=str(resolve_path(config.experiment.output_dir, base)),
    )
    return replace(
        config,
        data=data,
        prior=prior,
        sam2=sam2,
        training=training,
        experiment=experiment,
    )
