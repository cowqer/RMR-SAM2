from pathlib import Path

import pytest

from rmr_sam2.data.specs import get_dataset_spec


def test_isaid_splits_are_disjoint_and_complete():
    spec = get_dataset_spec("iSAID")
    all_classes = set(range(1, spec.num_classes + 1))
    for fold in (0, 1, 2):
        split = spec.split(fold)
        assert set(split.base).isdisjoint(split.novel)
        assert set(split.base) | set(split.novel) == all_classes
        assert len(split.novel) == 5


def test_dlrsd_splits_are_disjoint_and_complete():
    spec = get_dataset_spec("dlrsdmining")
    all_classes = set(range(1, spec.num_classes + 1))
    for fold in (0, 1, 2):
        split = spec.split(fold)
        assert set(split.base).isdisjoint(split.novel)
        assert set(split.base) | set(split.novel) == all_classes
        assert len(split.novel) == 6


def test_unknown_dataset():
    with pytest.raises(ValueError):
        get_dataset_spec("unknown")


def test_manifest_paths():
    spec = get_dataset_spec("isaid")
    path = spec.fixed_manifest(Path("/tmp/lists"), 1, 5)
    assert path.as_posix().endswith("lists/isaid/val/fixed_5shot_fold1.txt")
