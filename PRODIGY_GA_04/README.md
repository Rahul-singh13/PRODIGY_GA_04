# PRODIGY_GA_04: Image-to-Image Translation with cGAN (Pix2Pix)

**Internship:** Prodigy InfoTech  
**Track:** Generative AI (`GA`)  
**Task Number:** 04  
**Repository:** `PRODIGY_GA_04`  
**Author:** Generative AI Intern (3rd Year B.Tech Computer Science & Engineering)

---

## Table of Contents
1. [Task Overview](#task-overview)
2. [Objective](#objective)
3. [Core Theory & Educational Concepts](#core-theory--educational-concepts)
   - [What is a GAN?](#what-is-a-gan)
   - [What is a Conditional GAN (cGAN)?](#what-is-a-conditional-gan-cgan)
   - [Why Pix2Pix is Conditional](#why-pix2pix-is-conditional)
   - [Why Paired Data is Required](#why-paired-data-is-required)
   - [U-Net Architecture & Skip Connections](#u-net-architecture--skip-connections)
   - [PatchGAN Discriminator & Local Receptive Fields](#patchgan-discriminator--local-receptive-fields)
   - [Loss Functions: Adversarial Loss + L1 Loss](#loss-functions-adversarial-loss--l1-loss)
   - [Why GPU Acceleration is Crucial](#why-gpu-acceleration-is-crucial)
4. [Architecture Breakdown](#architecture-breakdown)
5. [Dataset Information](#dataset-information)
6. [Technologies Used](#technologies-used)
7. [Project Structure](#project-structure)
8. [How to Run Locally](#how-to-run-locally)
9. [How to Run in Google Colab (Recommended)](#how-to-run-in-google-colab-recommended)
10. [Training & Hyperparameters](#training--hyperparameters)
11. [Visualizing Results](#visualizing-results)
12. [What I Learned](#what-i-learned)
13. [Limitations](#limitations)
14. [Future Improvements](#future-improvements)

---

## Task Overview

Implementation of an **Image-to-Image Translation** model using a **Conditional Generative Adversarial Network (cGAN)** known as **Pix2Pix** (*Image-to-Image Translation with Conditional Adversarial Networks*, Isola et al., CVPR 2017).

Given an input condition image $x$ (e.g. an architectural semantic segmentation map), the network translates it into a corresponding realistic output image $y$ (e.g. a photographic building facade).

---

## Objective

- Build a clean, modular, and reproducible PyTorch implementation of the Pix2Pix framework.
- Implement a **U-Net 256** Generator with encoder-decoder skip connections to preserve spatial structure and fine details.
- Implement a **70x70 PatchGAN** Discriminator that penalizes structural artifacts at the scale of local image patches.
- Combine **Adversarial Loss** with **L1 Pixel-Reconstruction Loss** ($\lambda = 100$) to generate sharp, realistic outputs.
- Provide a ready-to-run **Google Colab Notebook** (`notebooks/pix2pix_colab.ipynb`) for GPU-accelerated training.

---

## Core Theory & Educational Concepts

### What is a GAN?
A standard Generative Adversarial Network (Goodfellow et al., 2014) consists of two neural networks trained simultaneously in a zero-sum minimax game:
1. **Generator ($G$)**: Takes random noise $z \sim p_z(z)$ and attempts to generate realistic synthetic images $G(z)$.
2. **Discriminator ($D$)**: Evaluates images and predicts whether they are real (from training set, label 1) or fake (from Generator, label 0).

$$\min_G \max_D \mathcal{L}_{GAN}(D, G) = \mathbb{E}_{y \sim p_{data}(y)}[\log D(y)] + \mathbb{E}_{z \sim p_z(z)}[\log(1 - D(G(z)))]$$

### What is a Conditional GAN (cGAN)?
In an unconditional GAN, there is no control over *which* image is generated from noise $z$. A **Conditional GAN (cGAN)** extends this framework by conditioning both the generator and discriminator on additional information $x$ (such as class labels, text descriptions, or input images):
- Generator produces: $G(x, z) \rightarrow y$
- Discriminator evaluates: $D(x, y) \rightarrow [0, 1]$

$$\mathcal{L}_{cGAN}(G, D) = \mathbb{E}_{x, y}[\log D(x, y)] + \mathbb{E}_{x, z}[\log(1 - D(x, G(x, z)))]$$

### Why Pix2Pix is Conditional
In Pix2Pix:
- The condition $x$ is an **input image** (e.g. semantic label map).
- The target $y$ is the **corresponding ground truth image** (e.g. realistic building photo).
- The Discriminator receives the concatenated pair $(x, y)$ or $(x, G(x))$. It must judge not only whether the output looks like a real photo, but specifically whether it is a **plausible translation of input $x$**.

### Why Paired Data is Required
Pix2Pix is a **supervised image-to-image translation** method. It requires 1-to-1 matching pairs $(x_i, y_i)$ where both images depict the exact same scene, geometry, and layout (e.g., facade photo aligned with its semantic segmentation).
*(Note: Unpaired translation, where datasets are collections of photos from two styles without 1-to-1 matches, requires CycleGAN).*

### U-Net Architecture & Skip Connections
In image-to-image translation, the input and output share significant low-level information (edges, outlines, geometric coordinates).
- In a standard **Encoder-Decoder**, all information is forced through a low-dimensional bottleneck layer, which inevitably loses high-frequency details (thin lines, crisp boundaries).
- A **U-Net** introduces **skip connections** that shuttle feature activations directly from encoder layer $i$ to decoder layer $n - i$. This allows the decoder to reconstruct sharp high-resolution textures while still leveraging the high-level semantic context learned at the bottleneck.

### PatchGAN Discriminator & Local Receptive Fields
Instead of outputting a single global scalar classifying the entire image as real or fake, a **PatchGAN** discriminator outputs an $N \times 1 \times 30 \times 30$ grid of predictions.
- Each prediction cell corresponds to a $70 \times 70$ pixel receptive field in the input image.
- This forces the discriminator to evaluate local high-frequency textures (sharpness, style, material consistency) rather than global color averages.
- The average score across all patches forms the final discriminator output.

### Loss Functions: Adversarial Loss + L1 Loss
If we only train with **L1 Loss** ($\|y - G(x)\|_1$), the generator produces blurry, washed-out images because L1 averages all plausible pixel values.
If we only train with **Adversarial Loss**, the generator might produce sharp textures that hallucinate details unrelated to the input.

Pix2Pix combines both:
$$\mathcal{L}_{Total} = \mathcal{L}_{cGAN}(G, D) + \lambda \cdot \mathcal{L}_{L1}(G)$$
- **Adversarial Loss ($\mathcal{L}_{cGAN}$)**: Drives the generator to produce sharp, realistic high-frequency textures that fool the discriminator.
- **L1 Loss ($\mathcal{L}_{L1}$)**: Enforces low-frequency structural correctness by minimizing absolute pixel differences between $G(x)$ and target $y$.
- **$\lambda = 100$**: Weights the L1 loss heavily to anchor the generator to the correct geometry.

### Why GPU Acceleration is Crucial
Training Pix2Pix involves backpropagating through 16 convolutional layers in U-Net and 5 layers in PatchGAN for hundreds of epochs. GPUs (via CUDA and Tensor Cores) perform massive matrix multiplications in parallel, speeding up training from days on a CPU to ~15–30 minutes on a Google Colab T4 GPU.

---

## Architecture Breakdown

### U-Net Generator (256x256)

```
Input (3, 256, 256)
  │
  ├──► Down1: Conv(3->64, k4, s2, p1) + LeakyReLU                  ──► Skip to Up7 (64 channels)
  │      └──► Down2: Conv(64->128) + BN + LeakyReLU                ──► Skip to Up6 (128 channels)
  │             └──► Down3: Conv(128->256) + BN + LeakyReLU        ──► Skip to Up5 (256 channels)
  │                    └──► Down4: Conv(256->512) + BN + LeakyReLU  ──► Skip to Up4 (512 channels)
  │                           └──► Down5: Conv(512->512) + BN + LeakyReLU  ──► Skip to Up3 (512 channels)
  │                                  └──► Down6: Conv(512->512) + BN + LeakyReLU  ──► Skip to Up2 (512 channels)
  │                                         └──► Down7: Conv(512->512) + BN + LeakyReLU  ──► Skip to Up1 (512 channels)
  │                                                └──► Down8 (Bottleneck): Conv(512->512) + ReLU
  │                                                            │
  │                                                ┌───────────┘
  │                                                ▼
  │                                          Up1: ConvT(512->512) + BN + Dropout + ReLU + Concat(Down7)
  │                                                └──► Up2: ConvT(1024->512) + BN + Dropout + ReLU + Concat(Down6)
  │                                                       └──► Up3: ConvT(1024->512) + BN + Dropout + ReLU + Concat(Down5)
  │                                                              └──► Up4: ConvT(1024->512) + BN + ReLU + Concat(Down4)
  │                                                                     └──► Up5: ConvT(1024->256) + BN + ReLU + Concat(Down3)
  │                                                                            └──► Up6: ConvT(512->128) + BN + ReLU + Concat(Down2)
  │                                                                                   └──► Up7: ConvT(256->64) + BN + ReLU + Concat(Down1)
  │                                                                                          └──► Final: ConvT(128->3) + Tanh
  ▼
Generated Image G(x) (3, 256, 256) in range [-1, 1]
```

### PatchGAN Discriminator (70x70)

```
Input Pair: Concatenate [x, y] (6, 256, 256)
  │
  ├──► Layer 1: Conv(6->64, k4, s2, p1) + LeakyReLU(0.2)             -> (64, 128, 128)
  ├──► Layer 2: Conv(64->128, k4, s2, p1) + BatchNorm + LeakyReLU   -> (128, 64, 64)
  ├──► Layer 3: Conv(128->256, k4, s2, p1) + BatchNorm + LeakyReLU  -> (256, 32, 32)
  ├──► Layer 4: Conv(256->512, k4, s1, p1) + BatchNorm + LeakyReLU  -> (512, 31, 31)
  └──► Layer 5: Conv(512->1, k4, s1, p1)                            -> (1, 30, 30) Patch Logits
```

---

## Dataset Information

- **Dataset**: CMP Facades Dataset
- **Source**: Center for Machine Perception, Czech Technical University & UC Berkeley Pix2Pix Benchmark
- **URL**: `http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/facades.tar.gz`
- **Format**: Paired images of dimension $512 \times 256$ pixels
  - **Domain A**: Architectural semantic label masks (doors, windows, sills, facade walls)
  - **Domain B**: Real photographic building facades
- **Splits**:
  - `train`: 400 image pairs
  - `val`: 100 image pairs
  - `test`: 106 image pairs
- **Data Augmentation**:
  - Random Jitter: resize to $286 \times 286$, then randomly crop to $256 \times 256$
  - Random Horizontal Flip ($p = 0.5$)
  - Normalization to $[-1, 1]$

---

## Technologies Used

- **Python 3.10+ / 3.12**
- **PyTorch**: Deep learning framework, custom `nn.Module` classes, autograd engine.
- **torchvision**: Image transformation and augmentation pipelines (`transforms`, `functional`).
- **Pillow (PIL)**: Image loading and paired cropping.
- **NumPy**: Array manipulations.
- **Matplotlib**: Visual comparison plotting (Input | Generated | Ground Truth).
- **Google Colab**: Cloud GPU environment for training.

---

## Project Structure

```
PRODIGY_GA_04/
│
├── data/
│   └── README.md              # Dataset documentation and split details
│
├── notebooks/
│   └── pix2pix_colab.ipynb    # Complete 12-cell Google Colab notebook
│
├── src/
│   ├── __init__.py            # Package initialization
│   ├── config.py              # Hyperparameters, seeds, and paths
│   ├── dataset.py             # PairedDataset class, transforms & auto-download
│   ├── models.py              # UNetGenerator, PatchGANDiscriminator & weight init
│   ├── utils.py               # Visualizer, checkpoint save/load, denormalization
│   └── train.py               # Full training loop with CLI arguments & logging
│
├── outputs/
│   ├── README.md              # Outputs directory explanation
│   ├── samples/               # Generated sample comparison plots (.png)
│   └── checkpoints/           # Model checkpoints (.pth)
│
├── requirements.txt           # Python dependencies
├── .gitignore                 # Excludes data archives, checkpoints & cache
└── README.md                  # Project documentation & theory
```

---

## How to Run Locally

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/PRODIGY_GA_04.git
cd PRODIGY_GA_04
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Verify Components / Run a Quick Test
```bash
# Run 1 epoch on CPU/GPU to verify pipeline functionality
python src/train.py --epochs 1 --batch_size 1
```

---

## How to Run in Google Colab (Recommended)

1. Open [Google Colab](https://colab.research.google.com/).
2. Click **Upload** and upload `notebooks/pix2pix_colab.ipynb`.
3. Set the runtime to GPU:
   - Navigate to `Runtime` $\rightarrow$ `Change runtime type`.
   - Select **T4 GPU** and click **Save**.
4. Run all cells sequentially (**Runtime $\rightarrow$ Run all**):
   - **Cell 1**: Imports libraries.
   - **Cell 2**: Verifies CUDA / GPU availability.
   - **Cell 3**: Automatically downloads & extracts the CMP Facades dataset (~30 MB).
   - **Cell 4**: Initializes `PairedDataset` and `DataLoader`.
   - **Cell 5 & 6**: Instantiates U-Net Generator and PatchGAN Discriminator.
   - **Cell 7**: Sets up BCEWithLogitsLoss, L1Loss, and Adam optimizers.
   - **Cell 8**: Runs the training loop (e.g. 100 epochs, ~15–20 minutes).
   - **Cells 9–10**: Generates and visualizes 3-column evaluation figures (`Input` | `Generated` | `Target`).
   - **Cells 11–12**: Saves model checkpoints and allows downloading results.

---

## Training & Hyperparameters

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| **Image Size** | $256 \times 256$ | Input & output resolution |
| **Load Size** | $286 \times 286$ | Pre-crop size for random jitter |
| **Batch Size** | `1` | Instance-level batch size standard in Pix2Pix |
| **Learning Rate** | `0.0002` | Adam optimizer initial learning rate |
| **Adam Betas** | $(\beta_1 = 0.5, \beta_2 = 0.999)$ | Momentum settings for stable GAN dynamics |
| **$\lambda_{L1}$** | `100.0` | Weight for L1 reconstruction loss |
| **Epochs** | `100` | Recommended for convergence on Facades |
| **Weight Init** | $\mathcal{N}(0, 0.02)$ | Gaussian distribution initialization |

---

## Visualizing Results

During evaluation on unseen test images, the model produces a side-by-side 3-column comparison:

| Input Image (x) | Generated Output G(x) | Ground Truth Target (y) |
| :---: | :---: | :---: |
| *Semantic label map (doors/windows)* | *Synthetic facade generated by U-Net* | *Real building photograph* |

---

## What I Learned

1. **cGAN vs Unconditional GAN**: How conditioning both the generator and discriminator enables targeted image synthesis rather than random generation.
2. **U-Net Skip Connections**: Why preserving spatial coordinates across encoder and decoder layers is critical to prevent blurry outputs.
3. **PatchGAN Mechanics**: How evaluating $70 \times 70$ local patches encourages fine-grained textural realism with fewer parameters than full-image discriminators.
4. **Loss Function Synergy**: How combining Adversarial Loss (for sharpness) with L1 Loss (for geometric fidelity) produces coherent translations.
5. **GAN Optimization Challenges**: Balancing generator and discriminator learning rates and avoiding mode collapse with Adam ($\beta_1 = 0.5$).

---

## Limitations

- **Requires Paired Data**: Pix2Pix cannot train on unpaired datasets (requires CycleGAN).
- **Resolution Limit**: Native $256 \times 256$ resolution; higher resolutions require multiscale architectures (e.g. Pix2PixHD).
- **Minor Artifacts**: On rare architectural shapes not well-represented in the 400 training images, slight texture warping can occur.

---

## Future Improvements

- Implement **Spectral Normalization** in the Discriminator for enhanced training stability.
- Add **Perceptual Loss (VGG Loss)** alongside L1 loss to improve semantic feature representation.
- Extend to unpaired translation using **Cycle-Consistent Adversarial Networks (CycleGAN)**.
- Build a lightweight **Gradio / Streamlit** web demo allowing users to draw semantic masks and see live facade generation.
