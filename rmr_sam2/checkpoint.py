"""Checkpoint compatibility helpers.

Released checkpoints are plain ``{"state_dict": ...}`` objects whose keys are
``sam2.*``, ``dino.*``, and ``memory_refiner.*``.  New checkpoints use the same
state-dict keys plus metadata.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn


def _extract_state_dict(checkpoint) -> dict:
    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            return checkpoint["state_dict"]
        if "model" in checkpoint and isinstance(checkpoint["model"], dict):
            return checkpoint["model"]
        if any(
            key.startswith(("sam2.", "dino.", "memory_refiner.", "module.", "_orig_mod."))
            for key in checkpoint
        ):
            return checkpoint
    raise ValueError("Checkpoint does not contain a recognizable state_dict")


def strip_compiled_prefix(state_dict: dict) -> dict:
    cleaned = {}
    for key, value in state_dict.items():
        for prefix in ("module.", "_orig_mod."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
        cleaned[key] = value
    return cleaned


def load_checkpoint(
    model: nn.Module,
    path: str | Path,
    *,
    strict: bool = True,
    map_location: str | torch.device = "cpu",
) -> dict:
    """Load a state dictionary and return metadata from the checkpoint."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    state_dict = strip_compiled_prefix(_extract_state_dict(checkpoint))
    if strict:
        try:
            model.load_state_dict(state_dict, strict=True)
        except RuntimeError as exc:
            raise RuntimeError(
                f"Checkpoint {path} is not strictly compatible with this model. "
                "Use the matching SAM 2 and DINO backbone configuration; see "
                "docs/engineering.md for checkpoint compatibility."
            ) from exc
    else:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected checkpoint keys in {path}: {unexpected[:5]}")
    metadata = checkpoint if isinstance(checkpoint, dict) else {}
    return {
        "epoch": metadata.get("epoch"),
        "metrics": metadata.get("metrics"),
        "config": metadata.get("config"),
        "optimizer": metadata.get("optimizer"),
        "scheduler": metadata.get("scheduler"),
        "format_version": metadata.get("format_version"),
        "path": str(path),
    }


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    *,
    epoch: int | None = None,
    metrics: dict | None = None,
    optimizer=None,
    scheduler=None,
    config=None,
    extra: dict | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "state_dict": model.state_dict(),
        "epoch": epoch,
        "metrics": metrics,
        "config": asdict(config) if config is not None else None,
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    if extra:
        payload.update(extra)
    torch.save(payload, path)
