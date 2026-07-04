#!/usr/bin/env bash
set -euo pipefail
python train.py \
  --epochs 25 \
  --batch-size 8 \
  --image-size 256 \
  --base-channels 32 \
  --amp \
  --out-dir runs/unet_pet
