from pathlib import Path

import cv2
import numpy as np

from rmr_sam2.data import FixedEpisodeDataset, RandomEpisodeDataset, get_dataset_spec
from rmr_sam2.data.transforms import Compose, Resize, ToTensor


def _write_pair(root: Path, relative_image: str, relative_label: str, value: int = 1):
    image_path = root / relative_image
    label_path = root / relative_label
    image_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((32, 40, 3), 120, dtype=np.uint8)
    label = np.zeros((32, 40), dtype=np.uint8)
    label[:16] = value
    cv2.imwrite(str(image_path), image)
    cv2.imwrite(str(label_path), label)
    return relative_image, relative_label


def _build_fixture(tmp_path: Path):
    root = tmp_path / "data"
    lists = tmp_path / "lists" / "isaid"
    train_pairs = [
        _write_pair(
            root,
            f"train/images/{name}.png",
            f"train/semantic_png/{name}.png",
            value=6,
        )
        for name in ("a", "b", "c")
    ]
    (lists / "train").mkdir(parents=True, exist_ok=True)
    (lists / "val").mkdir(parents=True, exist_ok=True)
    (lists / "train" / "images_0.txt").write_text(
        "\n".join(f"{image} {label}" for image, label in train_pairs)
    )
    (lists / "train" / "class_index_0.txt").write_text(
        repr({class_id: train_pairs for class_id in range(6, 16)})
    )
    _write_pair(root, "val/images/q.png", "val/semantic_png/q.png")
    _write_pair(root, "val/images/s.png", "val/semantic_png/s.png")
    (lists / "val" / "fixed_1shot_fold0.txt").write_text(
        "1|val/images/q.png|val/semantic_png/q.png|val/images/s.png,val/semantic_png/s.png"
    )
    return root, tmp_path / "lists"


def test_training_episode_has_query_and_support(tmp_path):
    root, lists = _build_fixture(tmp_path)
    spec = get_dataset_spec("isaid")
    dataset = RandomEpisodeDataset(
        spec,
        root,
        lists,
        fold=0,
        shot=1,
        transform=Compose([Resize(64), ToTensor()]),
    )
    item = dataset[0]
    assert item["query"].shape == (3, 64, 64)
    assert item["support"].shape == (1, 3, 64, 64)
    assert item["query_mask"].shape == (64, 64)
    assert item["support_mask"].shape == (1, 64, 64)
    assert item["class_id"] == 6


def test_fixed_episode_has_original_gt(tmp_path):
    root, lists = _build_fixture(tmp_path)
    spec = get_dataset_spec("isaid")
    dataset = FixedEpisodeDataset(
        spec,
        root,
        lists,
        fold=0,
        shot=1,
        transform=Compose([Resize(64), ToTensor()]),
    )
    item = dataset[0]
    assert len(dataset) == 1
    assert item["query"].shape == (3, 64, 64)
    assert item["support"].shape == (1, 3, 64, 64)
    assert item["query_gt"].shape == (32, 40)
    assert item["novel_index"] == 0
    assert int(item["query_gt"].sum()) == 32 * 40 // 2
