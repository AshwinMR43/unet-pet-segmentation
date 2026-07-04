"""Save a small grid of dataset samples to check image/mask preprocessing.

Example:
    python visualize_dataset.py --out samples.png
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import torch

from src.unet_seg.data import PetSegmentationDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize dataset samples")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--out", type=str, default="sample_batch.png")
    return parser.parse_args()


def unnormalize(x: torch.Tensor) -> torch.Tensor:
    return x * 0.5 + 0.5


def main() -> None:
    args = parse_args()
    dataset = PetSegmentationDataset(args.data_dir, split="trainval", image_size=args.image_size, train=False)
    n = min(args.num_samples, len(dataset))
    fig, axes = plt.subplots(n, 2, figsize=(6, 3 * n))
    if n == 1:
        axes = [axes]

    for i in range(n):
        image, mask = dataset[i]
        axes[i][0].imshow(unnormalize(image).permute(1, 2, 0).numpy())
        axes[i][0].set_title("Image")
        axes[i][0].axis("off")
        axes[i][1].imshow(mask.numpy(), cmap="gray")
        axes[i][1].set_title("Binary mask")
        axes[i][1].axis("off")

    plt.tight_layout()
    plt.savefig(args.out, dpi=160)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
