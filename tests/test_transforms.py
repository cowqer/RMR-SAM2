import numpy as np
import torch

from rmr_sam2.data.transforms import (
    Compose,
    Crop,
    RandScale,
    RandomGaussianBlur,
    RandomHorizontalFlip,
    RandomRotate,
    Resize,
    ToTensor,
)


def _sample():
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    image[..., 0] = 120
    image[..., 1] = 80
    image[..., 2] = 30
    label = np.zeros((80, 100), dtype=np.uint8)
    label[:, :50] = 1
    label[5:10, 5:10] = 255
    return image, label


def test_compose_to_tensor_shapes():
    image, label = Compose([Resize(64), ToTensor()])(*_sample())
    assert image.shape == (3, 64, 64)
    assert label.shape == (64, 64)
    assert image.dtype == torch.float32
    assert label.dtype == torch.int64


def test_resize_uses_nearest_for_labels():
    image, label = Compose([Resize(32), ToTensor()])(*_sample())
    assert set(torch.unique(label).tolist()) <= {0, 1, 255}
    assert image.dtype == torch.float32


def test_random_transforms_preserve_alignment_and_dtype():
    image, label = _sample()
    transforms = Compose(
        [
            RandScale((0.8, 1.2)),
            RandomRotate((-10, 10), padding=(0, 0, 0)),
            RandomGaussianBlur(),
            RandomHorizontalFlip(),
            ToTensor(),
        ]
    )
    image, label = transforms(image, label)
    assert image.shape[1:] == label.shape
    assert set(torch.unique(label).tolist()) <= {0, 1, 255}


def test_crop_output_shape_and_foreground():
    image, label = _sample()
    cropped_image, cropped_label = Crop(64, crop_type="rand", padding=(0, 0, 0))(
        image, label
    )
    assert cropped_image.shape == (64, 64, 3)
    assert cropped_label.shape == (64, 64)
    assert (cropped_label == 1).any()
