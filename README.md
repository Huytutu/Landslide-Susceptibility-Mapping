<h1 align="center">MU-Net: Multi-Scale Skip Connections for Landslide Segmentation</h1>

<p align="center">
  <a href="https://github.com/Huytutu/Landslide-Susceptibility-Mapping"><img src="https://img.shields.io/badge/GitHub-Code-black" alt="GitHub Code"></a>
  <img src="https://img.shields.io/badge/Python-3.10+-blue" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-ee4c2c" alt="PyTorch">
  <img src="https://img.shields.io/badge/Benchmark-Landslide4Sense-brightgreen" alt="Landslide4Sense">
</p>

<p align="center"><b>Huy Nguyen</b></p>

## Overview

### Abstract

Pixel-wise landslide segmentation from multispectral satellite patches. This repository compares four U-Net
variants on the [Landslide4Sense](https://github.com/iarai/Landslide4Sense-2022) benchmark: **UNet**, **ResUNet**,
**MUNet** and **ResMUNet**. They share one encoder-decoder and differ in two switches:

- `residual`: add a 1×1-projected identity shortcut to every conv block;
- `multiscale`: pass each skip connection through a **Multi-Scale Connection (MSC)** module before the decoder
  concatenation. MSC has four parallel branches of C/4 channels: 1×1 pixel level, 3×3 local context,
  3×3 dilated (d=3) wide context, and 3×3 max-pool + 1×1 salient features.

Inputs are 6 channels built from each 14-band patch: Red, Green, Blue, NDVI, Slope, Elevation.

The accompanying write-up is `MU-Net Multi-Scale for Enhanced Landslide Susceptibility Mapping.pdf`.

## Highlights

- **One implementation, four models** via two switches (`models/unet_family.py`); models return logits.
- **Honest evaluation:** the decision threshold is chosen on the validation split, never on test.
- **Multi-seed protocol:** all models × seeds 0–4, mean ± std, and a Welch t-test between two models.
- **Released checkpoints** in `models/<Model>_best_model.pth`.

## Usage

### Install

```bash
git clone https://github.com/Huytutu/Landslide-Susceptibility-Mapping.git && cd Landslide-Susceptibility-Mapping
pip install -r requirements.txt
```

### Data

Put the data under `datasets/` so that images `image_N.h5` and masks `mask_N.h5` live in:

```text
datasets/images/{train,test}/
datasets/annotations/{train,test}/
```

### Evaluate, train, predict

```bash
# Evaluate a released checkpoint; the threshold is chosen on the validation split
python evaluate.py --model ResMUNet

# Train one run -> runs/ResMUNet/seed0/{best.pth,history.json,results.json}
python train.py --model ResMUNet --seed 0

# Full multi-seed comparison, then summary
bash scripts/run_experiments.sh
python summarize.py --compare ResMUNet ResUNet

# Predict on new patches
python predict.py --model ResMUNet --threshold <from evaluate.py> --png datasets/images/test/
```

## Metrics

A pixel is labelled landslide when `sigmoid(logit) >= threshold`. Metrics are computed over all pixels of the
split. `iou_landslide` is the IoU of the landslide class; `miou` averages landslide and background IoU. Overall
accuracy is reported but is uninformative (~98% of pixels are background).

> **Reproducibility note.** The numbers in the accompanying PDF came from an earlier evaluator that applied the
> sigmoid twice. Its `threshold=0.6` therefore meant a probability threshold of about 0.405, and that threshold was
> not chosen on validation data. Re-run the scripts above to get numbers from the current pipeline.

## Repository Layout

```text
.
├── models/unet_family.py   # UNet / ResUNet / MUNet / ResMUNet (two switches)
├── data.py                 # features, normalisation, dataset, fixed 80/20 train/val split
├── losses.py               # BCE + Dice on logits
├── evaluator.py            # confusion-matrix metrics, validation-based threshold selection
├── train.py  evaluate.py  predict.py  summarize.py
├── scripts/run_experiments.sh
├── Landslide4Sense.ipynb   # exploratory notebook
└── requirements.txt
```
