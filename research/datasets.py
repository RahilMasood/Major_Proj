"""
fedsec/datasets.py
------------------
Dataset loading for arbitrary data.

Nothing downstream assumes 28x28 greyscale or 10 classes any more. A dataset
reports its own DataSpec (channels, image size, class count) and the model is
built to fit it, so a config can point at CIFAR-10, your own .npz, or a folder
of images without touching any algorithm code.

Built-in names come from torchvision. Two escape hatches for your own data:

  dataset: "npz",          custom_path: "/path/to/data.npz"
      Arrays x_train, y_train, x_test, y_test. Images may be
      (N, H, W), (N, H, W, C) or (N, C, H, W); values in 0-255 or 0-1.

  dataset: "image_folder", custom_path: "/path/to/root"
      root/train/<class_name>/*.png and root/test/<class_name>/*.png

Normalisation statistics are computed from the training split when the config
does not supply them, so a new dataset needs no hand-tuned constants.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, TensorDataset
from torchvision import datasets as tv_datasets
from torchvision import transforms

from .config import DataConfig


@dataclass
class DataSpec:
    """Everything the rest of the system needs to know about a dataset."""
    name: str
    channels: int
    image_size: int
    num_classes: int


# name -> (torchvision class, channels, image_size, num_classes)
REGISTRY = {
    "mnist":         (tv_datasets.MNIST,        1, 28, 10),
    "fashion_mnist": (tv_datasets.FashionMNIST, 1, 28, 10),
    "kmnist":        (tv_datasets.KMNIST,       1, 28, 10),
    "cifar10":       (tv_datasets.CIFAR10,      3, 32, 10),
    "cifar100":      (tv_datasets.CIFAR100,     3, 32, 100),
}

CUSTOM_LOADERS = ("npz", "image_folder")


def available() -> List[str]:
    return sorted(REGISTRY) + list(CUSTOM_LOADERS)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _as_nchw(images: np.ndarray) -> np.ndarray:
    """Accept (N,H,W), (N,H,W,C) or (N,C,H,W); return float32 (N,C,H,W) in 0-1."""
    array = np.asarray(images)

    if array.ndim == 3:
        array = array[:, None, :, :]
    elif array.ndim == 4:
        # Channels-last if the last axis is small and the second is not.
        if array.shape[-1] in (1, 3, 4) and array.shape[1] not in (1, 3, 4):
            array = array.transpose(0, 3, 1, 2)
    else:
        raise ValueError(
            f"expected image array with 3 or 4 dimensions, got shape {array.shape}"
        )

    array = array.astype(np.float32)
    if array.max() > 1.5:          # looks like 0-255
        array /= 255.0
    return array


def _channel_stats(images: np.ndarray) -> Tuple[List[float], List[float]]:
    mean = images.mean(axis=(0, 2, 3)).tolist()
    std = images.std(axis=(0, 2, 3)).tolist()
    return mean, [max(s, 1e-6) for s in std]


class _ArrayDataset(Dataset):
    """Tensor-backed dataset that exposes `.targets`, which the splitter needs."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor):
        self.data = images
        self.targets = labels

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, index):
        return self.data[index], self.targets[index]


# ---------------------------------------------------------------------------
# loaders
# ---------------------------------------------------------------------------

def _load_npz(cfg: DataConfig):
    if not cfg.custom_path:
        raise ValueError('dataset "npz" requires data.custom_path')

    path = Path(cfg.custom_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"no .npz file at {path}")

    with np.load(path, allow_pickle=False) as blob:
        missing = [
            k for k in ("x_train", "y_train", "x_test", "y_test") if k not in blob
        ]
        if missing:
            raise ValueError(
                f"{path.name} is missing {missing}; expected x_train, y_train, "
                "x_test, y_test"
            )
        x_train = _as_nchw(blob["x_train"])
        x_test = _as_nchw(blob["x_test"])
        y_train = np.asarray(blob["y_train"]).astype(np.int64).ravel()
        y_test = np.asarray(blob["y_test"]).astype(np.int64).ravel()

    if x_train.shape[0] != y_train.shape[0]:
        raise ValueError(
            f"x_train has {x_train.shape[0]} rows but y_train has {y_train.shape[0]}"
        )
    if x_train.shape[2] != x_train.shape[3]:
        raise ValueError(
            f"images must be square, got {x_train.shape[2]}x{x_train.shape[3]}"
        )

    mean = cfg.mean or _channel_stats(x_train)[0]
    std = cfg.std or _channel_stats(x_train)[1]
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, -1, 1, 1)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, -1, 1, 1)

    train = _ArrayDataset(
        torch.from_numpy((x_train - mean_arr) / std_arr), torch.from_numpy(y_train)
    )
    test = _ArrayDataset(
        torch.from_numpy((x_test - mean_arr) / std_arr), torch.from_numpy(y_test)
    )

    spec = DataSpec(
        name="npz",
        channels=x_train.shape[1],
        image_size=x_train.shape[2],
        num_classes=cfg.num_classes or int(y_train.max()) + 1,
    )
    return train, test, spec


def _load_image_folder(cfg: DataConfig):
    if not cfg.custom_path:
        raise ValueError('dataset "image_folder" requires data.custom_path')

    root = Path(cfg.custom_path).expanduser()
    train_dir, test_dir = root / "train", root / "test"
    for directory in (train_dir, test_dir):
        if not directory.is_dir():
            raise FileNotFoundError(f"expected a directory at {directory}")

    size = 32
    probe = tv_datasets.ImageFolder(str(train_dir), transform=transforms.ToTensor())
    if len(probe) == 0:
        raise ValueError(f"no images found under {train_dir}")
    sample, _ = probe[0]
    channels = sample.shape[0]
    size = sample.shape[1]

    if cfg.mean and cfg.std:
        mean, std = cfg.mean, cfg.std
    else:
        # Estimate from a bounded sample so a large corpus stays cheap.
        limit = min(len(probe), 2000)
        stack = torch.stack([probe[i][0] for i in range(limit)]).numpy()
        mean, std = _channel_stats(stack)

    tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    train = tv_datasets.ImageFolder(str(train_dir), transform=tf)
    test = tv_datasets.ImageFolder(str(test_dir), transform=tf)

    # ImageFolder exposes `.targets` already, which the splitter relies on.
    spec = DataSpec(
        name="image_folder",
        channels=channels,
        image_size=size,
        num_classes=cfg.num_classes or len(train.classes),
    )
    return train, test, spec


def load(cfg: DataConfig):
    """Returns (train_set, test_set, spec)."""
    if cfg.dataset == "npz":
        return _load_npz(cfg)
    if cfg.dataset == "image_folder":
        return _load_image_folder(cfg)

    # Accept reviewer alias "Sifaton" (= CIFAR-10 / see-far-ten).
    from .dataset_info import normalize_dataset_name

    dataset_key = normalize_dataset_name(cfg.dataset)
    if dataset_key not in REGISTRY:
        raise ValueError(
            f"unknown dataset {cfg.dataset!r}. Available: {', '.join(available())} "
            "(alias: sifaton → cifar10)"
        )

    ctor, channels, size, num_classes = REGISTRY[dataset_key]

    if cfg.mean and cfg.std:
        mean, std = cfg.mean, cfg.std
    else:
        plain = ctor(cfg.data_dir, train=True, download=True,
                     transform=transforms.ToTensor())
        limit = min(len(plain), 5000)
        stack = torch.stack([plain[i][0] for i in range(limit)]).numpy()
        mean, std = _channel_stats(stack)

    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    train = ctor(cfg.data_dir, train=True, download=True, transform=tf)
    test = ctor(cfg.data_dir, train=False, download=True, transform=tf)

    spec = DataSpec(
        name=dataset_key,
        channels=channels,
        image_size=size,
        num_classes=cfg.num_classes or num_classes,
    )
    return train, test, spec
