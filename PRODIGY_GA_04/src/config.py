"""
Configuration settings and hyperparameters for Pix2Pix cGAN (Task-04).
"""

import os
import torch

# -------------------------------------------------------------------------
# Reproducibility & Device
# -------------------------------------------------------------------------
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------------------------------------------------
# Training Hyperparameters (based on standard Pix2Pix paper)
# -------------------------------------------------------------------------
BATCH_SIZE = 1           # Batch size (1 or 4 is standard for Pix2Pix)
IMAGE_SIZE = 256         # Target image height & width for model input
LOAD_SIZE = 286          # Slightly larger size for random jitter (data augmentation)
LEARNING_RATE = 0.0002   # Initial learning rate for Adam
BETA1 = 0.5              # Beta 1 parameter for Adam optimizer
BETA2 = 0.999            # Beta 2 parameter for Adam optimizer
LAMBDA_L1 = 100.0        # Weight for L1 reconstruction loss in Generator
NUM_EPOCHS = 100         # Total training epochs
NUM_WORKERS = 0          # Number of DataLoader worker threads (0 for Windows compatibility)

# -------------------------------------------------------------------------
# Dataset Settings
# -------------------------------------------------------------------------
# CMP Facades paired dataset from Berkeley Pix2Pix repository
# A = Architectural semantic label segmentation, B = Real building photo facade
DATASET_URL = "http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/facades.tar.gz"
DATASET_NAME = "facades"

# Translation direction:
# 'BtoA' translates Real Photo -> Semantic Label
# 'AtoB' translates Semantic Label -> Real Photo (Default & most visual)
DIRECTION = "AtoB"

# -------------------------------------------------------------------------
# Directory Paths
# -------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
SAMPLES_DIR = os.path.join(OUTPUTS_DIR, "samples")
CHECKPOINTS_DIR = os.path.join(OUTPUTS_DIR, "checkpoints")

# Ensure required directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)
os.makedirs(SAMPLES_DIR, exist_ok=True)
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
