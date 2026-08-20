"""
Utility functions for visualization, checkpointing, and reproducibility in Pix2Pix.
"""

import os
import random
import numpy as np
import torch
import matplotlib.pyplot as plt


def set_seed(seed: int = 42):
    """
    Sets random seeds across Python, NumPy, and PyTorch for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    """
    Converts a normalized PyTorch image tensor in range [-1, 1]
    back to range [0, 1] for visualization.
    """
    return (tensor + 1.0) / 2.0


def save_sample_images(
    generator: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    epoch: int,
    device: torch.device,
    output_dir: str,
    num_samples: int = 3,
    save_to_disk: bool = True,
    show_plot: bool = False,
):
    """
    Generates and saves a side-by-side comparison figure:
    [Input Image | Generated Output | Ground Truth Target]

    Args:
        generator: Trained or in-training U-Net generator model
        dataloader: Validation or test DataLoader
        epoch: Current training epoch number
        device: 'cuda' or 'cpu'
        output_dir: Directory where sample images should be saved
        num_samples: Number of sample rows to display
        save_to_disk: Whether to save the figure as a PNG file
        show_plot: Whether to display the plot interactively (for notebooks)

    Returns:
        The matplotlib Figure object.
    """
    generator.eval()
    os.makedirs(output_dir, exist_ok=True)

    samples_collected = 0
    inputs_list = []
    fakes_list = []
    targets_list = []

    with torch.no_grad():
        for real_x, real_y in dataloader:
            real_x = real_x.to(device)
            real_y = real_y.to(device)
            fake_y = generator(real_x)

            for i in range(real_x.size(0)):
                if samples_collected >= num_samples:
                    break
                inputs_list.append(real_x[i].cpu())
                fakes_list.append(fake_y[i].cpu())
                targets_list.append(real_y[i].cpu())
                samples_collected += 1

            if samples_collected >= num_samples:
                break

    # Create Matplotlib comparison grid (num_samples rows x 3 columns)
    fig, axes = plt.subplots(num_samples, 3, figsize=(10, 3.5 * num_samples))
    if num_samples == 1:
        axes = np.expand_dims(axes, axis=0)

    for i in range(num_samples):
        # Denormalize tensors from [-1, 1] to [0, 1]
        inp_img = denormalize(inputs_list[i]).permute(1, 2, 0).clamp(0, 1).numpy()
        gen_img = denormalize(fakes_list[i]).permute(1, 2, 0).clamp(0, 1).numpy()
        tar_img = denormalize(targets_list[i]).permute(1, 2, 0).clamp(0, 1).numpy()

        # Input
        axes[i, 0].imshow(inp_img)
        axes[i, 0].set_title("Input Image (x)", fontsize=11, fontweight="bold")
        axes[i, 0].axis("off")

        # Generated
        axes[i, 1].imshow(gen_img)
        axes[i, 1].set_title("Generated Output G(x)", fontsize=11, fontweight="bold", color="darkgreen")
        axes[i, 1].axis("off")

        # Ground Truth
        axes[i, 2].imshow(tar_img)
        axes[i, 2].set_title("Ground Truth Target (y)", fontsize=11, fontweight="bold")
        axes[i, 2].axis("off")

    plt.suptitle(f"Pix2Pix Translation Results — Epoch {epoch}", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()

    if save_to_disk:
        save_path = os.path.join(output_dir, f"epoch_{epoch:03d}.png")
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Samples] Saved visual comparison to: {save_path}")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    generator.train()
    return fig


def save_checkpoint(
    generator: torch.nn.Module,
    discriminator: torch.nn.Module,
    optimizer_g: torch.optim.Optimizer,
    optimizer_d: torch.optim.Optimizer,
    epoch: int,
    filepath: str,
):
    """
    Saves model weights and optimizer states into a single checkpoint file.
    """
    checkpoint = {
        "epoch": epoch,
        "generator_state_dict": generator.state_dict(),
        "discriminator_state_dict": discriminator.state_dict(),
        "optimizer_g_state_dict": optimizer_g.state_dict(),
        "optimizer_d_state_dict": optimizer_d.state_dict(),
    }
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save(checkpoint, filepath)
    print(f"[Checkpoint] Saved checkpoint to: {filepath}")


def load_checkpoint(
    filepath: str,
    generator: torch.nn.Module,
    discriminator: torch.nn.Module = None,
    optimizer_g: torch.optim.Optimizer = None,
    optimizer_d: torch.optim.Optimizer = None,
    device: torch.device = torch.device("cpu"),
) -> int:
    """
    Loads model weights and optimizer states from a checkpoint file.

    Returns:
        The epoch at which the checkpoint was saved.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Checkpoint file not found: {filepath}")

    checkpoint = torch.load(filepath, map_location=device)
    generator.load_state_dict(checkpoint["generator_state_dict"])
    if discriminator is not None and "discriminator_state_dict" in checkpoint:
        discriminator.load_state_dict(checkpoint["discriminator_state_dict"])
    if optimizer_g is not None and "optimizer_g_state_dict" in checkpoint:
        optimizer_g.load_state_dict(checkpoint["optimizer_g_state_dict"])
    if optimizer_d is not None and "optimizer_d_state_dict" in checkpoint:
        optimizer_d.load_state_dict(checkpoint["optimizer_d_state_dict"])

    epoch = checkpoint.get("epoch", 0)
    print(f"[Checkpoint] Loaded checkpoint from: {filepath} (Epoch {epoch})")
    return epoch
