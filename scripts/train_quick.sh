#!/usr/bin/env bash
set -euo pipefail
python train.py \
  --epochs 5 \
  --batch-size 4 \
  --image-size 128 \
  --base-channels 16 \
  --out-dir runs/unet_pet_quick
