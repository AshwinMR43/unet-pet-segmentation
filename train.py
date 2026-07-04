"""Train a U-Net on Oxford-IIIT Pet segmentation.

Example:
    python train.py --epochs 25 --batch-size 8 --amp
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from src.unet_seg.data import DataConfig, make_dataloaders
from src.unet_seg.losses import segmentation_loss
from src.unet_seg.metrics import MetricAverager, batch_metrics
from src.unet_seg.model import UNet
from src.unet_seg.utils import append_metrics_csv, ensure_dir, get_device, save_checkpoint, save_json, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train U-Net for pet segmentation")
    parser.add_argument("--data-dir", type=str, default="data", help="Where the dataset will be downloaded/stored")
    parser.add_argument("--out-dir", type=str, default="runs/unet_pet", help="Directory for checkpoints and logs")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", help="Use mixed precision on CUDA")
    return parser.parse_args()


def train_one_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    dice_weight: float,
) -> dict[str, float]:
    model.train()
    metrics_avg = MetricAverager()
    loss_total = 0.0
    n_seen = 0

    pbar = tqdm(loader, desc="train", leave=False)
    for images, masks in pbar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
            logits = model(images)
            loss = segmentation_loss(logits, masks, dice_weight=dice_weight)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = images.size(0)
        loss_total += loss.item() * batch_size
        n_seen += batch_size
        metrics_avg.update(batch_metrics(logits.detach(), masks), batch_size)
        pbar.set_postfix(loss=f"{loss_total / max(n_seen, 1):.4f}")

    out = metrics_avg.compute()
    out["loss"] = loss_total / max(n_seen, 1)
    return out


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    dice_weight: float,
) -> dict[str, float]:
    model.eval()
    metrics_avg = MetricAverager()
    loss_total = 0.0
    n_seen = 0

    for images, masks in tqdm(loader, desc="eval", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits = model(images)
        loss = segmentation_loss(logits, masks, dice_weight=dice_weight)

        batch_size = images.size(0)
        loss_total += loss.item() * batch_size
        n_seen += batch_size
        metrics_avg.update(batch_metrics(logits, masks), batch_size)

    out = metrics_avg.compute()
    out["loss"] = loss_total / max(n_seen, 1)
    return out


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    out_dir = ensure_dir(args.out_dir)
    save_json(vars(args), out_dir / "config.json")

    device = get_device()
    print(f"Device: {device}")

    data_config = DataConfig(
        data_dir=args.data_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    train_loader, val_loader, _ = make_dataloaders(data_config)
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    model = UNet(in_channels=3, num_classes=2, base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    best_iou = -1.0
    metrics_csv = out_dir / "metrics.csv"

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, scaler, device, args.dice_weight)
        val_metrics = evaluate(model, val_loader, device, args.dice_weight)
        scheduler.step()

        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_metrics["loss"],
            "train_iou": train_metrics["iou"],
            "train_dice": train_metrics["dice"],
            "train_pixel_acc": train_metrics["pixel_acc"],
            "val_loss": val_metrics["loss"],
            "val_iou": val_metrics["iou"],
            "val_dice": val_metrics["dice"],
            "val_pixel_acc": val_metrics["pixel_acc"],
        }
        append_metrics_csv(metrics_csv, row)

        state = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_iou": best_iou,
            "config": vars(args),
        }
        save_checkpoint(out_dir / "last.pt", state)

        if val_metrics["iou"] > best_iou:
            best_iou = val_metrics["iou"]
            state["best_iou"] = best_iou
            save_checkpoint(out_dir / "best.pt", state)

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train loss {train_metrics['loss']:.4f}, IoU {train_metrics['iou']:.4f}, Dice {train_metrics['dice']:.4f} | "
            f"val loss {val_metrics['loss']:.4f}, IoU {val_metrics['iou']:.4f}, Dice {val_metrics['dice']:.4f}"
        )

    print(f"Best validation IoU: {best_iou:.4f}")
    print(f"Saved checkpoints to: {Path(args.out_dir).resolve()}")


if __name__ == "__main__":
    main()
