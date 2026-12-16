import torch
from torch import nn

from rmr_sam2.checkpoint import load_checkpoint, save_checkpoint


def test_load_plain_state_dict(tmp_path):
    model = nn.Linear(2, 2)
    torch.save({"model": model.state_dict()}, tmp_path / "plain.pth")
    metadata = load_checkpoint(model, tmp_path / "plain.pth", strict=False)
    assert metadata["path"].endswith("plain.pth")


def test_save_and_load_metadata(tmp_path):
    model = nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    path = tmp_path / "checkpoint.pth"
    save_checkpoint(path, model, epoch=4, optimizer=optimizer, extra={"source": "test"})
    loaded = load_checkpoint(model, path)
    assert loaded["epoch"] == 4
    assert loaded["optimizer"] is not None
