"""Run inference on one image or a directory of images.

Examples:
    python predict.py --checkpoint runs/unet_pet/best.pt --image path/to/cat.jpg
    python predict.py --checkpoint runs/unet_pet/best.pt --image-dir path/to/images --out-dir predictions
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from src.unet_seg.model import UNet
from src.unet_seg.utils import ensure_dir, get_device
from src.unet_seg.visualization import binary_mask_to_pil, overlay_mask

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict segmentation masks")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image", type=str, default=None, help="Path to one image")
    parser.add_argument("--image-dir", type=str, default=None, help="Path to a folder of images")
    parser.add_argument("--out-dir", type=str, default="predictions")
    return parser.parse_args()


def collect_images(image: str | None, image_dir: str | None) -> list[Path]:
    paths: list[Path] = []
    if image:
        paths.append(Path(image))
    if image_dir:
        folder = Path(image_dir)
        paths.extend([p for p in sorted(folder.iterdir()) if p.suffix.lower() in VALID_EXTENSIONS])
    if not paths:
        raise ValueError("Pass --image or --image-dir")
    return paths


def preprocess(image: Image.Image, image_size: int) -> torch.Tensor:
    image = image.convert("RGB")
    image = TF.resize(image, [image_size, image_size], interpolation=TF.InterpolationMode.BILINEAR)
    tensor = TF.to_tensor(image)
    tensor = TF.normalize(tensor, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    return tensor.unsqueeze(0)


@torch.no_grad()
def predict_mask(model: torch.nn.Module, image: Image.Image, image_size: int, device: torch.device) -> np.ndarray:
    x = preprocess(image, image_size).to(device)
    logits = model(x)
    pred = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)
    return pred


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.out_dir)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    config = ckpt.get("config", {})
    image_size = int(config.get("image_size", 256))
    base_channels = int(config.get("base_channels", 32))

    device = get_device()
    model = UNet(in_channels=3, num_classes=2, base_channels=base_channels).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    for image_path in collect_images(args.image, args.image_dir):
        image = Image.open(image_path).convert("RGB")
        resized_image = image.resize((image_size, image_size), Image.BILINEAR)
        mask = predict_mask(model, image, image_size, device)

        mask_img = binary_mask_to_pil(mask)
        overlay_img = overlay_mask(resized_image, mask)

        stem = image_path.stem
        mask_img.save(out_dir / f"{stem}_mask.png")
        overlay_img.save(out_dir / f"{stem}_overlay.png")
        print(f"Saved: {out_dir / f'{stem}_mask.png'} and {out_dir / f'{stem}_overlay.png'}")


if __name__ == "__main__":
    main()
