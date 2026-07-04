"""Metrics for binary segmentation."""
from __future__ import annotations

import torch


@torch.no_grad()
def batch_metrics(logits: torch.Tensor, targets: torch.Tensor, foreground_class: int = 1, eps: float = 1e-6) -> dict[str, float]:
    """Compute pixel accuracy, foreground IoU, and foreground Dice for a batch."""
    preds = torch.argmax(logits, dim=1)
    correct = (preds == targets).sum().item()
    total = targets.numel()

    pred_fg = preds == foreground_class
    target_fg = targets == foreground_class
    intersection = (pred_fg & target_fg).sum().item()
    union = (pred_fg | target_fg).sum().item()
    pred_sum = pred_fg.sum().item()
    target_sum = target_fg.sum().item()

    return {
        "pixel_acc": correct / max(total, 1),
        "iou": (intersection + eps) / (union + eps),
        "dice": (2.0 * intersection + eps) / (pred_sum + target_sum + eps),
    }


class MetricAverager:
    """Keeps weighted averages of metric dictionaries."""

    def __init__(self) -> None:
        self.totals: dict[str, float] = {}
        self.count = 0

    def update(self, metrics: dict[str, float], n: int) -> None:
        for key, value in metrics.items():
            self.totals[key] = self.totals.get(key, 0.0) + value * n
        self.count += n

    def compute(self) -> dict[str, float]:
        if self.count == 0:
            return {key: 0.0 for key in self.totals}
        return {key: value / self.count for key, value in self.totals.items()}
