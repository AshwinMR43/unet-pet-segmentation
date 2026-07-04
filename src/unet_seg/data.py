"""Dataset and dataloader helpers for Oxford-IIIT Pet segmentation."""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import functional as TF


@dataclass
class DataConfig:
    data_dir: str = "data"
    image_size: int = 256
    batch_size: int = 8
    num_workers: int = 4
    val_fraction: float = 0.15
    seed: int = 42


class PetSegmentationDataset(Dataset):
    """Oxford-IIIT Pet segmentation wrapper.

    The original mask is a trimap:
        1 = pet, 2 = border, 3 = background.
    This project maps it to binary segmentation:
        0 = background, 1 = pet or border.
    """

    def __init__(self, root: str | Path, split: str, image_size: int, train: bool, download: bool = True) -> None:
        self.dataset = OxfordIIITPet(
            root=str(root),
            split=split,
            target_types="segmentation",
            download=download,
        )
        self.image_size = image_size
        self.train = train

    def __len__(self) -> int:
        return len(self.dataset)

    def _transform(self, image: Image.Image, mask: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        image = image.convert("RGB")
        image = TF.resize(image, [self.image_size, self.image_size], interpolation=TF.InterpolationMode.BILINEAR)
        mask = TF.resize(mask, [self.image_size, self.image_size], interpolation=TF.InterpolationMode.NEAREST)

        if self.train:
            if random.random() < 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
            if random.random() < 0.3:
                # Light image-only augmentation. Masks must not be color-jittered.
                image = TF.adjust_brightness(image, 0.8 + 0.4 * random.random())
                image = TF.adjust_contrast(image, 0.8 + 0.4 * random.random())

        image_tensor = TF.to_tensor(image)
        image_tensor = TF.normalize(image_tensor, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

        mask_array = np.array(mask, dtype=np.uint8)
        mask_binary = (mask_array != 3).astype(np.int64)  # foreground = pet + outline
        mask_tensor = torch.from_numpy(mask_binary).long()
        return image_tensor, mask_tensor

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, mask = self.dataset[index]
        return self._transform(image, mask)


def make_dataloaders(config: DataConfig) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build train/val/test dataloaders.

    Torchvision provides trainval and test splits. We split trainval into train and val.
    """
    trainval_train = PetSegmentationDataset(config.data_dir, split="trainval", image_size=config.image_size, train=True)
    trainval_val = PetSegmentationDataset(config.data_dir, split="trainval", image_size=config.image_size, train=False)
    test_dataset = PetSegmentationDataset(config.data_dir, split="test", image_size=config.image_size, train=False)

    n_total = len(trainval_train)
    n_val = max(1, int(round(n_total * config.val_fraction)))
    n_train = n_total - n_val

    generator = torch.Generator().manual_seed(config.seed)
    indices = torch.randperm(n_total, generator=generator).tolist()
    train_indices = indices[:n_train]
    val_indices = indices[n_train:]

    train_dataset = Subset(trainval_train, train_indices)
    val_dataset = Subset(trainval_val, val_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader
