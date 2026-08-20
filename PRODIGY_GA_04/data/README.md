# Dataset Directory — CMP Facades

This directory holds the paired image-to-image dataset used for training and evaluating the Pix2Pix Conditional GAN.

## Dataset Overview

- **Name**: CMP Facades Dataset
- **Source**: Center for Machine Perception (CMP), Czech Technical University & Berkeley Pix2Pix Benchmark
- **Paper**: *Image-to-Image Translation with Conditional Adversarial Networks* (Isola et al., CVPR 2017)
- **Direct Download URL**: `http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/facades.tar.gz`

## Structure & Splits

The dataset contains paired architectural images formatted side-by-side ($512 \times 256$ pixels):
- **Domain A (Right half, $256 \times 256$)**: Semantic segmentation label maps representing architectural components (doors, windows, molding, background, etc.).
- **Domain B (Left half, $256 \times 256$)**: Real-world building facade photographs.

```
data/
└── facades/
    ├── train/      (400 paired images)
    ├── val/        (100 paired images)
    └── test/       (106 paired images)
```

## Automatic Download

You do not need to manually download this dataset. Running `python src/train.py` or executing the Google Colab notebook will automatically download and extract `facades.tar.gz` into this directory.
