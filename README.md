# U-Net Pet Segmentation Project

This is a complete PyTorch project for training a U-Net segmentation model on the public Oxford-IIIT Pet dataset. The code uses the segmentation masks provided through `torchvision.datasets.OxfordIIITPet` and downloads the dataset automatically.

The project trains a **binary segmentation model**:

- `0` = background
- `1` = pet foreground, including the original trimap border region

## Project structure

```text
unet_pet_segmentation_project/
├── README.md
├── requirements.txt
├── train.py
├── evaluate.py
├── predict.py
├── visualize_dataset.py
├── configs/
│   └── default_args.txt
├── scripts/
│   ├── train_quick.sh
│   └── train_full.sh
└── src/
    └── unet_seg/
        ├── data.py
        ├── losses.py
        ├── metrics.py
        ├── model.py
        ├── utils.py
        └── visualization.py
```

## 1. Create environment

```bash
python -m venv .venv
source .venv/bin/activate      # Linux/macOS
# .venv\Scripts\activate       # Windows PowerShell

pip install --upgrade pip
pip install -r requirements.txt
```

For CUDA, install the PyTorch build that matches your GPU from the official PyTorch installation selector, then install the remaining packages from `requirements.txt`.

## 2. Check dataset loading

```bash
python visualize_dataset.py --out sample_batch.png
```

This downloads the dataset into `data/` and saves a small image/mask preview.

## 3. Quick smoke test

Use this first on a laptop or CPU machine:

```bash
bash scripts/train_quick.sh
```

Equivalent command:

```bash
python train.py --epochs 5 --batch-size 4 --image-size 128 --base-channels 16 --out-dir runs/unet_pet_quick
```

## 4. Full training

```bash
bash scripts/train_full.sh
```

Equivalent command:

```bash
python train.py --epochs 25 --batch-size 8 --image-size 256 --base-channels 32 --amp --out-dir runs/unet_pet
```

The training script saves:

```text
runs/unet_pet/best.pt
runs/unet_pet/last.pt
runs/unet_pet/metrics.csv
runs/unet_pet/config.json
```

## 5. Evaluate on the test split

```bash
python evaluate.py --checkpoint runs/unet_pet/best.pt
```

The script reports:

- loss
- pixel accuracy
- foreground IoU
- foreground Dice score

## 6. Predict masks for your own images

Single image:

```bash
python predict.py --checkpoint runs/unet_pet/best.pt --image path/to/image.jpg --out-dir predictions
```

Folder of images:

```bash
python predict.py --checkpoint runs/unet_pet/best.pt --image-dir path/to/images --out-dir predictions
```

The output folder will contain:

```text
*_mask.png
*_overlay.png
```

## Notes

- The original Oxford-IIIT Pet mask is a trimap with pet, border, and background. This project maps it to binary segmentation by treating pet and border as foreground.
- To make the model larger, increase `--base-channels` from `32` to `64`.
- To train faster during debugging, use `--image-size 128 --base-channels 16`.
- To avoid multiprocessing issues on Windows, add `--num-workers 0`.

## Dataset citation

If you use this dataset in a report or paper, cite the original Oxford-IIIT Pet dataset:

```bibtex
@inproceedings{parkhi2012cats,
  title={Cats and Dogs},
  author={Parkhi, Omkar M. and Vedaldi, Andrea and Zisserman, Andrew and Jawahar, C. V.},
  booktitle={IEEE Conference on Computer Vision and Pattern Recognition},
  year={2012}
}
```
