"""Segmentation metrics and validation-time loss helpers."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class BinaryIoUAccumulator:
    """Accumulate intersections/unions for novel classes and pooled masks."""

    num_classes: int
    intersections: np.ndarray = field(init=False)
    unions: np.ndarray = field(init=False)
    totals: np.ndarray = field(init=False)
    episodes: int = 0

    def __post_init__(self):
        self.intersections = np.zeros(self.num_classes, dtype=np.int64)
        self.unions = np.zeros(self.num_classes, dtype=np.int64)
        self.totals = np.zeros(4, dtype=np.int64)

    def update(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        class_index: int | torch.Tensor,
    ) -> None:
        prediction = prediction.bool()
        target = target.to(prediction.device)
        valid = target != 255
        foreground = target == 1
        true_positive = int((prediction & foreground & valid).sum().item())
        false_positive = int((prediction & ~foreground & valid).sum().item())
        true_negative = int((~prediction & ~foreground & valid).sum().item())
        false_negative = int((~prediction & foreground & valid).sum().item())
        index = int(class_index.item() if torch.is_tensor(class_index) else class_index)
        self.intersections[index] += true_positive
        self.unions[index] += true_positive + false_positive + false_negative
        self.totals += np.array(
            [true_positive, false_positive, true_negative, false_negative], dtype=np.int64
        )
        self.episodes += 1

    def compute(self) -> dict:
        per_class = self.intersections / np.maximum(self.unions, 1)
        tp, fp, tn, fn = (int(value) for value in self.totals)
        foreground_iou = tp / max(1, tp + fp + fn)
        background_iou = tn / max(1, tn + fp + fn)
        return {
            "episodes": self.episodes,
            "per_class_iou": per_class.tolist(),
            "intersections": self.intersections.tolist(),
            "unions": self.unions.tolist(),
            "category_miou": float(per_class.mean()),
            "foreground_iou": float(foreground_iou),
            "background_iou": float(background_iou),
            "fbiou": float((foreground_iou + background_iou) / 2.0),
            "piou": float(foreground_iou),
        }


def resize_logits(logits: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Resize H-W or B-H-W logits to the original label resolution."""
    if logits.ndim == 2:
        resized = F.interpolate(
            logits.float()[None, None], size=size, mode="bilinear", align_corners=True
        )
        return resized[0, 0]
    if logits.ndim == 3:
        resized = F.interpolate(
            logits.float().unsqueeze(1), size=size, mode="bilinear", align_corners=True
        )
        return resized.squeeze(1)
    raise ValueError(f"Expected logits [H,W] or [B,H,W], got {tuple(logits.shape)}")


def masked_bce_with_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int = 255,
    pos_weight: float = 2.0,
) -> torch.Tensor:
    """BCE-with-logits that excludes ignored pixels and weights foreground."""
    valid = target != ignore_index
    if not bool(valid.any()):
        return logits.new_zeros(())
    binary = (target == 1).float()
    return F.binary_cross_entropy_with_logits(
        logits, binary, reduction="none", pos_weight=torch.tensor(pos_weight, device=logits.device)
    ).masked_select(valid).mean()
