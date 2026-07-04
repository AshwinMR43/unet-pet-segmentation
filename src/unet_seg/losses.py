"""Loss functions for segmentation."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, foreground_class: int = 1, eps: float = 1e-6) -> torch.Tensor:
    """Soft Dice loss for one foreground class.

    Args:
        logits: Tensor of shape [B, C, H, W].
        targets: Long tensor of shape [B, H, W].
    """
    probs = torch.softmax(logits, dim=1)[:, foreground_class]
    target_fg = (targets == foreground_class).float()
    dims = (1, 2)
    intersection = torch.sum(probs * target_fg, dims)
    denominator = torch.sum(probs, dims) + torch.sum(target_fg, dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def segmentation_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ce_weight: float = 1.0,
    dice_weight: float = 1.0,
) -> torch.Tensor:
    """Cross-entropy plus Dice loss."""
    ce = F.cross_entropy(logits, targets)
    dl = dice_loss(logits, targets)
    return ce_weight * ce + dice_weight * dl
