import pytest
import torch

from rmr_sam2.utils import freeze_batchnorm, poly_learning_rate


def _optimizer():
    parameter = torch.nn.Parameter(torch.zeros(1))
    return torch.optim.SGD([parameter], lr=0.1)


def test_poly_learning_rate_matches_released_schedule():
    optimizer = _optimizer()
    lr = poly_learning_rate(optimizer, 0.1, current_iter=1, max_iter=10, power=0.9)
    expected = 0.1 * (0.9 ** 0.9)
    assert lr == pytest.approx(expected)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(expected)


def test_poly_learning_rate_reaches_zero_at_end():
    optimizer = _optimizer()
    lr = poly_learning_rate(optimizer, 0.1, current_iter=10, max_iter=10, power=0.9)
    assert lr == 0.0
    assert optimizer.param_groups[0]["lr"] == 0.0


def test_poly_learning_rate_validates_inputs():
    optimizer = _optimizer()
    with pytest.raises(ValueError):
        poly_learning_rate(optimizer, 0.1, current_iter=1, max_iter=0)
    with pytest.raises(ValueError):
        poly_learning_rate(optimizer, 0.1, current_iter=1, max_iter=10, power=0)


def test_freeze_batchnorm_sets_eval_mode():
    module = torch.nn.BatchNorm2d(3)
    module.train()
    freeze_batchnorm(module)
    assert module.training is False
