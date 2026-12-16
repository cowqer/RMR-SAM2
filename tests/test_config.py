from pathlib import Path

import pytest

from rmr_sam2.config import ConfigError, load_config, validate_config


def _write_config(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return path


def test_partial_config_uses_defaults(tmp_path):
    path = _write_config(tmp_path, "data:\n  name: isaid\n  split: 2\n")
    config = load_config(path)
    assert config.data.name == "isaid"
    assert config.data.split == 2
    assert config.prior.backbone == "dinov2_vitb14"


def test_env_placeholder_with_default(tmp_path, monkeypatch):
    monkeypatch.delenv("RMR_TEST_ROOT", raising=False)
    path = _write_config(
        tmp_path,
        "data:\n  root: ${RMR_TEST_ROOT:-data/default}\n  shot: 5\n",
    )
    config = load_config(path)
    assert config.data.root == "data/default"
    assert config.data.shot == 5


def test_env_placeholder_missing_is_an_error(tmp_path, monkeypatch):
    monkeypatch.delenv("RMR_TEST_MISSING", raising=False)
    path = _write_config(tmp_path, "data:\n  root: ${RMR_TEST_MISSING}\n")
    with pytest.raises(ConfigError, match="RMR_TEST_MISSING"):
        load_config(path)


def test_cli_override_is_typed(tmp_path):
    path = _write_config(tmp_path, "data:\n  split: 0\n")
    config = load_config(path, ["data.split=1", "training.epochs=3", "training.train_refiner_gates=true"])
    assert config.data.split == 1
    assert config.training.epochs == 3
    assert config.training.train_refiner_gates is True


def test_unknown_key_is_rejected(tmp_path):
    path = _write_config(tmp_path, "data:\n  nmae: isaid\n")
    with pytest.raises(ConfigError, match="nmae"):
        load_config(path)


def test_validation_rejects_bad_memory_setting(tmp_path):
    path = _write_config(tmp_path, "memory:\n  hbm_top_k: 1.5\n")
    with pytest.raises(ConfigError, match="hbm_top_k"):
        validate_config(load_config(path))


def test_validation_rejects_bad_scheduler(tmp_path):
    path = _write_config(tmp_path, "training:\n  lr_scheduler: exponential\n")
    with pytest.raises(ConfigError, match="lr_scheduler"):
        validate_config(load_config(path))


def test_validation_rejects_bad_loss_ignore_index(tmp_path):
    path = _write_config(tmp_path, "training:\n  loss_ignore_index: 300\n")
    with pytest.raises(ConfigError, match="loss_ignore_index"):
        validate_config(load_config(path))


def test_shipped_configs_load():
    config_root = Path(__file__).resolve().parents[1] / "configs"
    paths = sorted(config_root.glob("*.yaml"))
    assert paths, "no shipped configs found"
    for path in paths:
        config = load_config(path)
        validate_config(config)
        assert config.data.shot in {1, 5}

