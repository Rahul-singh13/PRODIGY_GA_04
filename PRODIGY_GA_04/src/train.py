"""
Training script for Pix2Pix cGAN on paired image-to-image datasets.
"""

import os
import argparse
import time
import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm

from src.config import (
    SEED,
    DEVICE,
    BATCH_SIZE,
    IMAGE_SIZE,
    LOAD_SIZE,
    LEARNING_RATE,
    BETA1,
    BETA2,
    LAMBDA_L1,
    NUM_EPOCHS,
    DIRECTION,
    DATA_DIR,
    SAMPLES_DIR,
    CHECKPOINTS_DIR,
)
from src.dataset import download_and_extract_facades, get_dataloader
from src.models import UNetGenerator, PatchGANDiscriminator, weights_init_normal
from src.utils import set_seed, save_sample_images, save_checkpoint, load_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Pix2Pix cGAN for Image-to-Image Translation"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=NUM_EPOCHS,
        help="Number of training epochs (default: 100)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=BATCH_SIZE,
        help="Batch size for training (default: 1)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=LEARNING_RATE,
        help="Learning rate for Adam optimizer (default: 0.0002)",
    )
    parser.add_argument(
        "--lambda_l1",
        type=float,
        default=LAMBDA_L1,
        help="Weight for L1 reconstruction loss (default: 100.0)",
    )
    parser.add_argument(
        "--direction",
        type=str,
        default=DIRECTION,
        choices=["AtoB", "BtoA"],
        help="Translation direction: 'AtoB' (Label->Photo) or 'BtoA' (Photo->Label)",
    )
    parser.add_argument(
        "--sample_freq",
        type=int,
        default=5,
        help="Frequency (in epochs) to generate and save sample images",
    )
    parser.add_argument(
        "--checkpoint_freq",
        type=int,
        default=10,
        help="Frequency (in epochs) to save model checkpoints",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint .pth file to resume training from",
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default=None,
        help="Path to dataset directory (if None, downloads CMP Facades automatically)",
    )
    return parser.parse_args()


def train(args):
    # 1. Reproducibility
    set_seed(SEED)

    print("=" * 70)
    print("       PRODIGY_GA_04: Pix2Pix Image-to-Image Translation (cGAN)       ")
    print("=" * 70)
    print(f"Device               : {DEVICE}")
    if DEVICE.type == "cpu":
        print(
            "  [Notice] Running on CPU. Training will be slow. "
            "For full 100-200 epoch training, use Google Colab GPU (T4/V100)."
        )
    print(f"Epochs               : {args.epochs}")
    print(f"Batch Size           : {args.batch_size}")
    print(f"Learning Rate        : {args.lr}")
    print(f"Lambda L1            : {args.lambda_l1}")
    print(f"Translation Direction: {args.direction}")
    print("=" * 70)

    # 2. Dataset Preparation
    if args.dataset_dir is None:
        dataset_dir = download_and_extract_facades(DATA_DIR)
    else:
        dataset_dir = args.dataset_dir

    print(f"\n[Data] Loading training and validation sets from: {dataset_dir}")
    train_loader = get_dataloader(
        dataset_dir=dataset_dir,
        split="train",
        batch_size=args.batch_size,
        direction=args.direction,
        is_train=True,
    )
    val_loader = get_dataloader(
        dataset_dir=dataset_dir,
        split="val",
        batch_size=1,
        direction=args.direction,
        is_train=False,
    )
    print(f"[Data] Training pairs: {len(train_loader.dataset)} | Validation pairs: {len(val_loader.dataset)}")

    # 3. Model Initialization
    generator = UNetGenerator(in_channels=3, out_channels=3).to(DEVICE)
    discriminator = PatchGANDiscriminator(in_channels=6).to(DEVICE)

    generator.apply(weights_init_normal)
    discriminator.apply(weights_init_normal)

    # 4. Loss Functions & Optimizers
    criterion_GAN = nn.BCEWithLogitsLoss()
    criterion_L1 = nn.L1Loss()

    optimizer_G = Adam(generator.parameters(), lr=args.lr, betas=(BETA1, BETA2))
    optimizer_D = Adam(discriminator.parameters(), lr=args.lr, betas=(BETA1, BETA2))

    start_epoch = 1
    if args.resume:
        start_epoch = load_checkpoint(
            args.resume,
            generator,
            discriminator,
            optimizer_G,
            optimizer_D,
            device=DEVICE,
        ) + 1
        print(f"[Resume] Continuing from epoch {start_epoch}")

    # 5. Training Loop
    print("\n[Training] Starting Pix2Pix training loop ...\n")
    total_start_time = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start_time = time.time()
        running_loss_D = 0.0
        running_loss_G = 0.0
        running_loss_G_GAN = 0.0
        running_loss_G_L1 = 0.0

        generator.train()
        discriminator.train()

        pbar = tqdm(train_loader, desc=f"Epoch [{epoch:03d}/{args.epochs:03d}]", leave=True)

        for batch_idx, (real_x, real_y) in enumerate(pbar):
            real_x = real_x.to(DEVICE)
            real_y = real_y.to(DEVICE)

            # ----------------------------------------------------
            # Step 1: Train Discriminator D
            # ----------------------------------------------------
            optimizer_D.zero_grad()

            # Forward pass through Generator to get fake images
            fake_y = generator(real_x)

            # Real Pair: (Condition x, Real Target y)
            pred_real = discriminator(real_x, real_y)
            loss_D_real = criterion_GAN(pred_real, torch.ones_like(pred_real))

            # Fake Pair: (Condition x, Fake Generated y)
            # Use fake_y.detach() so gradients do NOT backprop into Generator here
            pred_fake = discriminator(real_x, fake_y.detach())
            loss_D_fake = criterion_GAN(pred_fake, torch.zeros_like(pred_fake))

            # Total Discriminator Loss (average of real and fake)
            loss_D = 0.5 * (loss_D_real + loss_D_fake)
            loss_D.backward()
            optimizer_D.step()

            # ----------------------------------------------------
            # Step 2: Train Generator G
            # ----------------------------------------------------
            optimizer_G.zero_grad()

            # Adversarial Loss: Fool Discriminator into classifying fake_y as real (all 1s)
            pred_fake_for_G = discriminator(real_x, fake_y)
            loss_G_GAN = criterion_GAN(pred_fake_for_G, torch.ones_like(pred_fake_for_G))

            # L1 Reconstruction Loss: Match target pixel-by-pixel
            loss_G_L1 = criterion_L1(fake_y, real_y)

            # Total Generator Loss
            loss_G = loss_G_GAN + (args.lambda_l1 * loss_G_L1)
            loss_G.backward()
            optimizer_G.step()

            # Accumulate statistics
            running_loss_D += loss_D.item()
            running_loss_G += loss_G.item()
            running_loss_G_GAN += loss_G_GAN.item()
            running_loss_G_L1 += loss_G_L1.item()

            # Update progress bar
            pbar.set_postfix(
                {
                    "D_Loss": f"{loss_D.item():.4f}",
                    "G_Loss": f"{loss_G.item():.4f}",
                    "G_GAN": f"{loss_G_GAN.item():.4f}",
                    "G_L1": f"{loss_G_L1.item():.4f}",
                }
            )

        num_batches = len(train_loader)
        avg_loss_D = running_loss_D / num_batches
        avg_loss_G = running_loss_G / num_batches
        avg_loss_G_GAN = running_loss_G_GAN / num_batches
        avg_loss_G_L1 = running_loss_G_L1 / num_batches
        epoch_time = time.time() - epoch_start_time

        print(
            f"Epoch [{epoch:03d}/{args.epochs:03d}] ({epoch_time:.1f}s) | "
            f"D_Loss: {avg_loss_D:.4f} | G_Loss: {avg_loss_G:.4f} "
            f"(GAN: {avg_loss_G_GAN:.4f}, L1: {avg_loss_G_L1:.4f})"
        )

        # 6. Save Sample Images
        if epoch % args.sample_freq == 0 or epoch == args.epochs:
            save_sample_images(
                generator=generator,
                dataloader=val_loader,
                epoch=epoch,
                device=DEVICE,
                output_dir=SAMPLES_DIR,
                num_samples=3,
                save_to_disk=True,
                show_plot=False,
            )

        # 7. Save Model Checkpoints
        if epoch % args.checkpoint_freq == 0 or epoch == args.epochs:
            checkpoint_path = os.path.join(
                CHECKPOINTS_DIR, f"pix2pix_epoch_{epoch:03d}.pth"
            )
            latest_path = os.path.join(CHECKPOINTS_DIR, "pix2pix_latest.pth")
            save_checkpoint(
                generator=generator,
                discriminator=discriminator,
                optimizer_g=optimizer_G,
                optimizer_d=optimizer_D,
                epoch=epoch,
                filepath=checkpoint_path,
            )
            save_checkpoint(
                generator=generator,
                discriminator=discriminator,
                optimizer_g=optimizer_G,
                optimizer_d=optimizer_D,
                epoch=epoch,
                filepath=latest_path,
            )

    total_time = time.time() - total_start_time
    print("\n" + "=" * 70)
    print(f"[Training Complete] Total time elapsed: {total_time / 60:.2f} minutes")
    print(f"Checkpoints saved to : {CHECKPOINTS_DIR}")
    print(f"Sample images saved to: {SAMPLES_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    args = parse_args()
    train(args)
