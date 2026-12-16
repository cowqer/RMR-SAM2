"""Binary segmentation losses."""

from __future__ import annotations

import torch
from torch import nn


class WeightedDiceLoss(nn.Module):
    """Weighted Dice loss for binary masks.

    The released training recipes compare ``target == 1`` and treat every other
    label (including the 255 ignore marker) as background.  That legacy behavior
    is preserved by default so that the published training runs remain
    reproducible.  Set ``ignore_index`` to exclude those pixels instead; the
    evaluation code ignores 255 regardless of this training setting.
    """

    def __init__(
        self,
        weighted_val: float = 1.0,
        reduction: str = "sum",
        eps: float = 1e-8,
        ignore_index: int | None = None,
    ):
        super().__init__()
        if reduction not in {"mean", "sum"}:
            raise ValueError("reduction must be 'mean' or 'sum'")
        self.weighted_val = float(weighted_val)
        self.reduction = reduction
        self.eps = float(eps)
        if ignore_index is not None and not 0 <= int(ignore_index) <= 255:
            raise ValueError("ignore_index must be between 0 and 255 or None")
        self.ignore_index = None if ignore_index is None else int(ignore_index)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.shape != target.shape:
            raise ValueError(
                f"Logits and target must have the same shape, got "
                f"{tuple(logits.shape)} and {tuple(target.shape)}"
            )
        batch = logits.shape[0]
        valid = target != self.ignore_index if self.ignore_index is not None else None
        foreground = (target == 1).float()
        probability = torch.sigmoid(logits)

        if valid is not None:
            probability = probability * valid.float()
            foreground = foreground * valid.float()
        numerator = (probability * foreground).sum(dim=(-2, -1))
        probability_square = (probability**2).sum(dim=(-2, -1))
        target_square = foreground.pow(2).sum(dim=(-2, -1))
        per_sample = 1.0 - (2.0 * numerator) / torch.clamp(
            probability_square + target_square, min=self.eps
        )
        per_sample = per_sample * self.weighted_val
        if valid is not None:
            has_valid = valid.any(dim=(-2, -1))
            per_sample = torch.where(has_valid, per_sample, torch.zeros_like(per_sample))
        if self.reduction == "sum":
            return per_sample.sum() / batch
        return per_sample.mean()
