# Outputs Directory

This directory stores generated evaluation images and trained model checkpoints produced during training.

## Directory Structure

```
outputs/
├── samples/
│   ├── epoch_005.png       (Visual comparison grid at epoch 5)
│   ├── epoch_010.png
│   └── ...
└── checkpoints/
    ├── pix2pix_epoch_010.pth
    ├── pix2pix_epoch_020.pth
    └── pix2pix_latest.pth   (Most recent checkpoint)
```

## Sample Comparison Format

Each sample image contains a side-by-side comparison across 3 columns:
1. **Input Image (x)**: Condition input (e.g. semantic segmentation mask)
2. **Generated Output G(x)**: Synthetic photo created by the U-Net Generator
3. **Ground Truth Target (y)**: Real target photo from the dataset

## Checkpoint Contents

Each `.pth` file is a dictionary containing:
- `epoch`: Epoch number
- `generator_state_dict`: U-Net Generator weights
- `discriminator_state_dict`: PatchGAN Discriminator weights
- `optimizer_g_state_dict`: Generator Adam optimizer state
- `optimizer_d_state_dict`: Discriminator Adam optimizer state
