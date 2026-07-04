"""Visualization helpers for masks and overlays."""
from __future__ import annotations

import numpy as np
from PIL import Image


def binary_mask_to_pil(mask: np.ndarray) -> Image.Image:
    """Convert a binary mask array to a black/white PIL image."""
    mask = (mask.astype(np.uint8) * 255)
    return Image.fromarray(mask, mode="L")


def overlay_mask(image: Image.Image, mask: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Overlay a binary foreground mask on an RGB image."""
    image = image.convert("RGB")
    image_np = np.array(image).astype(np.float32)
    mask_bool = mask.astype(bool)

    overlay = image_np.copy()
    overlay[mask_bool, 0] = 255
    overlay[mask_bool, 1] = overlay[mask_bool, 1] * 0.25
    overlay[mask_bool, 2] = overlay[mask_bool, 2] * 0.25

    blended = image_np * (1.0 - alpha) + overlay * alpha
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))
