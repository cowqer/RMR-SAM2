import pytest
import torch

from rmr_sam2.losses import WeightedDiceLoss
from rmr_sam2.metrics import BinaryIoUAccumulator, masked_bce_with_logits, resize_logits


def test_dice_loss_default_matches_legacy_ignore_as_background():
    target = torch.ones(1, 8, 8, dtype=torch.long)
    target[:, 0, 0] = 255
    logits = torch.full((1, 8, 8), 20.0)
    legacy = WeightedDiceLoss()(logits, target)
    ignored = WeightedDiceLoss(ignore_index=255)(logits, target)
    # The released recipes treated 255 as background; the optional mode
    # excludes it.  A perfect foreground prediction cannot be perfect under
    # the legacy interpretation.
    assert ignored.item() < 1e-3
    assert legacy.item() == pytest.approx(1.0 - (2 * 63) / (64 + 63), rel=1e-5)


def test_dice_loss_perfect_prediction_without_ignore_is_small():
    logits = torch.full((1, 8, 8), 20.0)
    target = torch.ones(1, 8, 8, dtype=torch.long)
    assert WeightedDiceLoss()(logits, target).item() < 1e-3


def test_dice_loss_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        WeightedDiceLoss()(torch.zeros(1, 8, 8), torch.zeros(1, 7, 7))


def test_accumulator_uses_valid_pixels_and_background_iou():
    accumulator = BinaryIoUAccumulator(num_classes=2)
    target = torch.tensor([[1, 0, 255], [1, 0, 0]])
    prediction = torch.tensor([[True, False, True], [True, False, True]])
    accumulator.update(prediction, target, 0)
    metrics = accumulator.compute()
    assert metrics["episodes"] == 1
    assert metrics["per_class_iou"][0] == pytest.approx(2 / 3)
    assert metrics["foreground_iou"] == pytest.approx(2 / 3)
    assert metrics["background_iou"] == pytest.approx(2 / 3)
    assert metrics["fbiou"] == pytest.approx(2 / 3)


def test_resize_logits_and_masked_bce():
    logits = torch.zeros(1, 4, 4)
    resized = resize_logits(logits[0], (8, 8))
    assert resized.shape == (8, 8)
    target = torch.zeros(1, 8, 8, dtype=torch.long)
    target[0, 0, 0] = 255
    loss = masked_bce_with_logits(resized, target[0])
    assert torch.isfinite(loss)
