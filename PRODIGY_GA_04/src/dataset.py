"""
Dataset loader and preprocessing pipeline for paired image-to-image translation (Pix2Pix).
"""

import os
import tarfile
import random
import urllib.request
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF

from src.config import (
    IMAGE_SIZE,
    LOAD_SIZE,
    BATCH_SIZE,
    NUM_WORKERS,
    DATASET_URL,
    DATASET_NAME,
    DATA_DIR,
    DIRECTION,
)


def download_and_extract_facades(dest_dir: str = DATA_DIR) -> str:
    """
    Downloads and extracts the CMP Facades dataset if it does not already exist.

    Args:
        dest_dir: Directory where the dataset should be extracted.

    Returns:
        Path to the extracted dataset directory.
    """
    os.makedirs(dest_dir, exist_ok=True)
    dataset_folder = os.path.join(dest_dir, DATASET_NAME)
    archive_path = os.path.join(dest_dir, f"{DATASET_NAME}.tar.gz")

    if os.path.exists(dataset_folder) and os.path.isdir(dataset_folder):
        print(f"[Dataset] Found existing dataset at: {dataset_folder}")
        return dataset_folder

    if not os.path.exists(archive_path):
        print(f"[Dataset] Downloading {DATASET_NAME} dataset from {DATASET_URL} ...")
        urllib.request.urlretrieve(DATASET_URL, archive_path)
        print(f"[Dataset] Download completed: {archive_path}")

    print(f"[Dataset] Extracting {archive_path} to {dest_dir} ...")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=dest_dir)
    print(f"[Dataset] Extraction complete: {dataset_folder}")

    return dataset_folder


class PairedDataset(Dataset):
    """
    PyTorch Dataset for loading paired side-by-side images (e.g. CMP Facades).

    Each file in the dataset is a 512x256 image where:
      - Left half (0 to 256): Real Building Photo (Domain B)
      - Right half (256 to 512): Semantic Architecture Label (Domain A)

    In 'AtoB' mode:
      Input (x)  = Semantic Label (Right half)
      Target (y) = Real Photo     (Left half)

    In 'BtoA' mode:
      Input (x)  = Real Photo     (Left half)
      Target (y) = Semantic Label (Right half)
    """

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        direction: str = DIRECTION,
        image_size: int = IMAGE_SIZE,
        load_size: int = LOAD_SIZE,
        is_train: bool = True,
    ):
        """
        Args:
            root_dir: Path to dataset root (e.g. data/facades)
            split: 'train', 'val', or 'test'
            direction: 'AtoB' (Label -> Photo) or 'BtoA' (Photo -> Label)
            image_size: Final square crop size (e.g. 256)
            load_size: Pre-crop resize dimension for random jitter (e.g. 286)
            is_train: Whether to apply data augmentation (jitter + horizontal flip)
        """
        self.split_dir = os.path.join(root_dir, split)
        if not os.path.exists(self.split_dir):
            raise FileNotFoundError(f"Split directory not found: {self.split_dir}")

        self.image_files = sorted(
            [
                f
                for f in os.listdir(self.split_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
        )
        if len(self.image_files) == 0:
            raise ValueError(f"No image files found in {self.split_dir}")

        self.direction = direction
        self.image_size = image_size
        self.load_size = load_size
        self.is_train = is_train

        # Standard Normalization to [-1, 1] for Tanh generator output
        self.normalize = transforms.Normalize(
            mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]
        )

    def __len__(self) -> int:
        return len(self.image_files)

    def _transform(self, img_input: Image.Image, img_target: Image.Image):
        """
        Applies identical spatial transformations (jitter, crop, flip)
        to both input and target images to preserve pixel alignment.
        """
        if self.is_train:
            # 1. Resize to slightly larger load_size (Random Jitter step 1)
            img_input = TF.resize(
                img_input,
                [self.load_size, self.load_size],
                interpolation=transforms.InterpolationMode.BICUBIC,
            )
            img_target = TF.resize(
                img_target,
                [self.load_size, self.load_size],
                interpolation=transforms.InterpolationMode.BICUBIC,
            )

            # 2. Random crop back down to image_size (Random Jitter step 2)
            i, j, h, w = transforms.RandomCrop.get_params(
                img_input, output_size=(self.image_size, self.image_size)
            )
            img_input = TF.crop(img_input, i, j, h, w)
            img_target = TF.crop(img_target, i, j, h, w)

            # 3. Random horizontal flip with 50% probability
            if random.random() > 0.5:
                img_input = TF.hflip(img_input)
                img_target = TF.hflip(img_target)
        else:
            # Validation / Testing: direct deterministic resize
            img_input = TF.resize(
                img_input,
                [self.image_size, self.image_size],
                interpolation=transforms.InterpolationMode.BICUBIC,
            )
            img_target = TF.resize(
                img_target,
                [self.image_size, self.image_size],
                interpolation=transforms.InterpolationMode.BICUBIC,
            )

        # Convert PIL Images to PyTorch Tensors in range [0.0, 1.0]
        tensor_input = TF.to_tensor(img_input)
        tensor_target = TF.to_tensor(img_target)

        # Normalize to range [-1.0, 1.0]
        tensor_input = self.normalize(tensor_input)
        tensor_target = self.normalize(tensor_target)

        return tensor_input, tensor_target

    def __getitem__(self, idx: int):
        img_path = os.path.join(self.split_dir, self.image_files[idx])
        combined_img = Image.open(img_path).convert("RGB")

        # Split 512x256 image into left and right 256x256 halves
        w, h = combined_img.size
        w_half = w // 2

        img_left = combined_img.crop((0, 0, w_half, h))      # Domain B (Real Photo)
        img_right = combined_img.crop((w_half, 0, w, h))     # Domain A (Semantic Label)

        if self.direction == "AtoB":
            input_img = img_right
            target_img = img_left
        else:
            input_img = img_left
            target_img = img_right

        input_tensor, target_tensor = self._transform(input_img, target_img)
        return input_tensor, target_tensor


def get_dataloader(
    dataset_dir: str,
    split: str = "train",
    batch_size: int = BATCH_SIZE,
    direction: str = DIRECTION,
    is_train: bool = True,
    num_workers: int = NUM_WORKERS,
) -> DataLoader:
    """
    Creates and returns a PyTorch DataLoader for a given dataset split.
    """
    dataset = PairedDataset(
        root_dir=dataset_dir,
        split=split,
        direction=direction,
        is_train=is_train,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
