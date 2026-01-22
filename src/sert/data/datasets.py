"""Dataset utilities."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from torchvision import datasets, transforms


@dataclass
class DatasetConfig:
    name: str
    data_root: str
    img_size: int
    num_classes: int


def build_transforms(img_size: int, train: bool) -> transforms.Compose:
    """Build standard transforms."""
    if train:
        return transforms.Compose(
            [
                transforms.Resize(img_size),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(img_size),
            transforms.ToTensor(),
        ]
    )


def get_dataset(cfg: DatasetConfig, split: str):
    """Create dataset by name and split."""
    train = split == "train"
    tfm = build_transforms(cfg.img_size, train=train)
    if cfg.name.lower() == "cifar10":
        return datasets.CIFAR10(root=cfg.data_root, train=train, transform=tfm, download=True)
    if cfg.name.lower() == "imagenet100":
        split_dir = "train" if train else "val"
        return datasets.ImageFolder(root=f"{cfg.data_root}/{split_dir}", transform=tfm)
    raise ValueError(f"Unknown dataset: {cfg.name}")

