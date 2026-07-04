"""Evaluate a trained U-Net checkpoint on the Oxford-IIIT Pet test split.

Example:
    python evaluate.py --checkpoint runs/unet_pet/best.pt
"""
from __future__ import annotations

import argparse

import torch
from tqdm import tqdm

from src.unet_seg.data import DataConfig, make_dataloaders
from src.unet_seg.losses import segmentation_loss
from src.unet_seg.metrics import MetricAverager, batch_metrics
from src.unet_seg.model import UNet
from src.unet_seg.utils import get_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate U-Net checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default=None, help="Override data directory from checkpoint")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size from checkpoint")
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


@torch.no_grad()
def evaluate_model(model: torch.nn.Module, loader: torch.utils.data.DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    metrics_avg = MetricAverager()
    loss_total = 0.0
    n_seen = 0
    for images, masks in tqdm(loader, desc="test"):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits = model(images)
        loss = segmentation_loss(logits, masks)
        batch_size = images.size(0)
        loss_total += loss.item() * batch_size
        n_seen += batch_size
        metrics_avg.update(batch_metrics(logits, masks), batch_size)
    out = metrics_avg.compute()
    out["loss"] = loss_total / max(n_seen, 1)
    return out


def main() -> None:
    args = parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    config = ckpt.get("config", {})
    set_seed(int(config.get("seed", 42)))

    data_dir = args.data_dir or config.get("data_dir", "data")
    batch_size = args.batch_size or int(config.get("batch_size", 8))
    image_size = int(config.get("image_size", 256))
    base_channels = int(config.get("base_channels", 32))

    data_config = DataConfig(
        data_dir=data_dir,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=args.num_workers,
        seed=int(config.get("seed", 42)),
    )
    _, _, test_loader = make_dataloaders(data_config)

    device = get_device()
    model = UNet(in_channels=3, num_classes=2, base_channels=base_channels).to(device)
    model.load_state_dict(ckpt["model_state"])

    metrics = evaluate_model(model, test_loader, device)
    print("Test metrics")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
