"""Typed experiment configuration with strict key checking and CLI overrides."""

from __future__ import annotations

import os
import re
import types
from dataclasses import MISSING, dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

import yaml


class ConfigError(ValueError):
    """Raised for malformed or incomplete experiment configuration."""


_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "rmr_sam2"
    output_dir: str = "runs"
    seed: int = 321


@dataclass(frozen=True)
class AugmentationConfig:
    scale_min: float | None = None
    scale_max: float | None = None
    rotation_min: float | None = None
    rotation_max: float | None = None
    gaussian_blur_prob: float = 0.5
    horizontal_flip_prob: float = 0.5


@dataclass(frozen=True)
class DataConfig:
    name: str = "isaid"
    root: str = "data/iSAID"
    lists_root: str = "lists"
    split: int = 0
    shot: int = 1
    input_size: int = 512
    workers: int = 8
    eval_workers: int = 4
    augmentation: AugmentationConfig = AugmentationConfig()


@dataclass(frozen=True)
class PriorConfig:
    backbone: str = "dinov2_vitb14"
    input_size: int = 560
    weights: str | None = None
    repo: str | None = None


@dataclass(frozen=True)
class SAM2Config:
    config: str = "sam2_hiera_s.yaml"
    checkpoint: str = "checkpoints/sam2_hiera_small.pt"


@dataclass(frozen=True)
class MemoryConfig:
    num_iterations: int = 3
    refine_mode: str = "v1"
    hbm_top_k: float = 0.3
    camg_top_k: float = 0.2
    use_hbm: bool = True
    use_camg: bool = True
    early_stop_eps: float = 1e-4


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 100
    batch_size: int = 8
    lr: float = 1e-4
    weight_decay: float = 0.0
    amp_dtype: str = "bfloat16"
    lr_scheduler: str = "constant"
    lr_power: float = 0.9
    fix_bn: bool = True
    gradient_clip_norm: float = 0.0
    train_refiner_gates: bool = False
    log_every: int = 20
    save_every: int = 10
    evaluate_every: int = 1
    early_stop_patience: int = 15
    max_steps: int | None = None
    resume: str | None = None
    loss_ignore_index: int | None = None


@dataclass(frozen=True)
class EvaluationConfig:
    limit: int | None = None


@dataclass(frozen=True)
class Config:
    experiment: ExperimentConfig = ExperimentConfig()
    data: DataConfig = DataConfig()
    prior: PriorConfig = PriorConfig()
    sam2: SAM2Config = SAM2Config()
    memory: MemoryConfig = MemoryConfig()
    training: TrainingConfig = TrainingConfig()
    evaluation: EvaluationConfig = EvaluationConfig()


def _expand_env(value: Any, path: str = "") -> Any:
    if isinstance(value, str):
        def replace(match: re.Match) -> str:
            name, default = match.group(1), match.group(2)
            if name in os.environ:
                return os.environ[name]
            if default is not None:
                return default
            raise ConfigError(
                f"Environment variable {name!r} is not set (referenced at {path})"
            )

        return _ENV_RE.sub(replace, value)
    if isinstance(value, list):
        return [_expand_env(item, f"{path}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, dict):
        return {
            key: _expand_env(item, f"{path}.{key}" if path else key)
            for key, item in value.items()
        }
    return value


def _unwrap_optional(target: Any) -> Any:
    origin = get_origin(target)
    if origin in (Union, types.UnionType):
        args = [arg for arg in get_args(target) if arg is not type(None)]
        if len(args) == 1:
            return args[0]
    return target


def _coerce(value: Any, target: Any, path: str):
    target = _unwrap_optional(target)
    if value is None:
        return None
    if target is Any:
        return value
    if is_dataclass(target):
        if not isinstance(value, dict):
            raise ConfigError(f"{path} must be a mapping, got {type(value).__name__}")
        return _build(target, value, path)
    origin = get_origin(target)
    args = get_args(target)
    if origin in (list, tuple):
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{path} must be a list, got {type(value).__name__}")
        if origin is tuple and args:
            if len(args) == 2 and args[1] is Ellipsis:
                return tuple(_coerce(item, args[0], path) for item in value)
            if len(value) != len(args):
                raise ConfigError(f"{path} must contain {len(args)} items")
            return tuple(
                _coerce(item, item_type, f"{path}[{index}]")
                for index, (item, item_type) in enumerate(zip(value, args))
            )
        item_type = args[0] if args else Any
        return [_coerce(item, item_type, f"{path}[{index}]") for index, item in enumerate(value)]
    if origin is not None:
        raise ConfigError(f"Unsupported configuration type at {path}: {target}")
    if target is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in {"true", "false"}:
            return value.lower() == "true"
        raise ConfigError(f"{path} must be a boolean")
    if target is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{path} must be an integer")
        return value
    if target is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{path} must be a number")
        return float(value)
    if target is str:
        if not isinstance(value, str):
            raise ConfigError(f"{path} must be a string")
        return value
    if target is Path:
        if not isinstance(value, str):
            raise ConfigError(f"{path} must be a path string")
        return Path(value)
    return value


def _build(cls, values: dict, path: str = ""):
    if not isinstance(values, dict):
        raise ConfigError(f"{path or '<root>'} must be a mapping")
    hints = get_type_hints(cls)
    known = {field.name: field for field in fields(cls)}
    unknown = sorted(set(values) - set(known))
    if unknown:
        raise ConfigError(
            f"Unknown configuration key(s) at {path or '<root>'}: {', '.join(unknown)}"
        )
    kwargs = {}
    for name, field in known.items():
        field_path = f"{path}.{name}" if path else name
        if name in values:
            kwargs[name] = _coerce(values[name], hints[name], field_path)
        elif field.default is MISSING and field.default_factory is MISSING:
            raise ConfigError(f"Missing required configuration key: {field_path}")
    return cls(**kwargs)


def apply_override(config: dict, override: str) -> None:
    """Apply a dotted-path override such as ``data.split=2`` in place."""
    if "=" not in override:
        raise ConfigError(f"Override must be key=value, got {override!r}")
    key, raw_value = override.split("=", 1)
    keys = [part for part in key.split(".") if part]
    if not keys:
        raise ConfigError("Override key must not be empty")
    value = yaml.safe_load(raw_value)
    target = config
    for part in keys[:-1]:
        if part not in target:
            target[part] = {}
        if not isinstance(target[part], dict):
            raise ConfigError(f"Cannot traverse through non-mapping key {part!r}")
        target = target[part]
    target[keys[-1]] = value


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ConfigError(f"Could not parse YAML {path}: {exc}") from exc
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError(f"Top-level configuration in {path} must be a mapping")
    for override in overrides or []:
        apply_override(raw, override)
    raw = _expand_env(raw)
    try:
        return _build(Config, raw)
    except ConfigError:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        raise ConfigError(f"Invalid configuration {path}: {exc}") from exc


def validate_config(config: Config) -> None:
    if config.experiment.name.strip() == "":
        raise ConfigError("experiment.name must not be empty")
    if config.data.input_size <= 0:
        raise ConfigError("data.input_size must be positive")
    if config.data.shot <= 0:
        raise ConfigError("data.shot must be positive")
    if config.data.workers < 0 or config.data.eval_workers < 0:
        raise ConfigError("worker counts must not be negative")
    augmentation = config.data.augmentation
    if not 0.0 <= augmentation.gaussian_blur_prob <= 1.0:
        raise ConfigError("data.augmentation.gaussian_blur_prob must be in [0, 1]")
    if not 0.0 <= augmentation.horizontal_flip_prob <= 1.0:
        raise ConfigError("data.augmentation.horizontal_flip_prob must be in [0, 1]")
    if config.prior.input_size <= 0:
        raise ConfigError("prior.input_size must be positive")
    if config.memory.num_iterations < 1:
        raise ConfigError("memory.num_iterations must be at least 1")
    if not 0 < config.memory.hbm_top_k <= 1:
        raise ConfigError("memory.hbm_top_k must be in (0, 1]")
    if not 0 < config.memory.camg_top_k <= 1:
        raise ConfigError("memory.camg_top_k must be in (0, 1]")
    if config.memory.refine_mode not in {"v1", "v2"}:
        raise ConfigError("memory.refine_mode must be 'v1' or 'v2'")
    if config.training.epochs < 1:
        raise ConfigError("training.epochs must be at least 1")
    if config.training.batch_size < 1:
        raise ConfigError("training.batch_size must be at least 1")
    if config.training.amp_dtype not in {"bfloat16", "float16", "float32"}:
        raise ConfigError("training.amp_dtype must be bfloat16, float16, or float32")
    if config.training.lr_scheduler not in {"constant", "cosine", "poly"}:
        raise ConfigError("training.lr_scheduler must be 'constant', 'cosine', or 'poly'")
    if config.training.lr_power <= 0:
        raise ConfigError("training.lr_power must be positive")
    if config.training.evaluate_every < 1:
        raise ConfigError("training.evaluate_every must be at least 1")
    if config.training.early_stop_patience < 1:
        raise ConfigError("training.early_stop_patience must be at least 1")
    if config.training.max_steps is not None and config.training.max_steps < 1:
        raise ConfigError("training.max_steps must be positive")
    if config.training.loss_ignore_index is not None and not (
        0 <= config.training.loss_ignore_index <= 255
    ):
        raise ConfigError("training.loss_ignore_index must be between 0 and 255")
    if config.evaluation.limit is not None and config.evaluation.limit < 1:
        raise ConfigError("evaluation.limit must be positive")
