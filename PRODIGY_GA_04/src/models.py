"""
PyTorch implementations of U-Net Generator and PatchGAN Discriminator for Pix2Pix cGAN.
"""

import torch
import torch.nn as nn


def weights_init_normal(m):
    """
    Initializes convolutional and batch norm weights with a Gaussian
    distribution N(0, 0.02) as described in the original Pix2Pix paper.
    """
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
        if hasattr(m, "bias") and m.bias is not None:
            nn.init.constant_(m.bias.data, 0.0)
    elif classname.find("BatchNorm2d") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0.0)


# -------------------------------------------------------------------------
# Building Blocks for U-Net
# -------------------------------------------------------------------------
class UNetDownBlock(nn.Module):
    """
    Encoder Downsampling Block:
    Conv2d -> [BatchNorm2d] -> LeakyReLU(0.2)
    """

    def __init__(self, in_channels: int, out_channels: int, normalize: bool = True):
        super(UNetDownBlock, self).__init__()
        layers = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=not normalize,
            )
        ]
        if normalize:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetUpBlock(nn.Module):
    """
    Decoder Upsampling Block:
    ConvTranspose2d -> BatchNorm2d -> [Dropout(0.5)] -> ReLU
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: bool = False,
    ):
        super(UNetUpBlock, self).__init__()
        layers = [
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout(0.5))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, skip_input: torch.Tensor) -> torch.Tensor:
        x = self.block(x)
        # Skip connection: concatenate along channel dimension
        return torch.cat([x, skip_input], dim=1)


# -------------------------------------------------------------------------
# Generator: 256x256 U-Net Architecture
# -------------------------------------------------------------------------
class UNetGenerator(nn.Module):
    """
    U-Net 256 Generator:
    - 8 Encoder downsampling stages
    - 8 Decoder upsampling stages with skip connections
    - Tanh activation at output to map pixel values to [-1, 1]
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 3):
        super(UNetGenerator, self).__init__()

        # Encoder (Downsampling)
        self.down1 = UNetDownBlock(in_channels, 64, normalize=False)  # 256x256 -> 128x128
        self.down2 = UNetDownBlock(64, 128)                           # 128x128 -> 64x64
        self.down3 = UNetDownBlock(128, 256)                          # 64x64   -> 32x32
        self.down4 = UNetDownBlock(256, 512)                          # 32x32   -> 16x16
        self.down5 = UNetDownBlock(512, 512)                          # 16x16   -> 8x8
        self.down6 = UNetDownBlock(512, 512)                          # 8x8     -> 4x4
        self.down7 = UNetDownBlock(512, 512)                          # 4x4     -> 2x2
        self.down8 = nn.Sequential(                                   # 2x2     -> 1x1
            nn.Conv2d(512, 512, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )

        # Decoder (Upsampling with skip connections)
        self.up1 = UNetUpBlock(512, 512, dropout=True)                # 1x1   -> 2x2  (+down7 = 1024)
        self.up2 = UNetUpBlock(1024, 512, dropout=True)               # 2x2   -> 4x4  (+down6 = 1024)
        self.up3 = UNetUpBlock(1024, 512, dropout=True)               # 4x4   -> 8x8  (+down5 = 1024)
        self.up4 = UNetUpBlock(1024, 512, dropout=False)              # 8x8   -> 16x16 (+down4 = 1024)
        self.up5 = UNetUpBlock(1024, 256, dropout=False)              # 16x16 -> 32x32 (+down3 = 512)
        self.up6 = UNetUpBlock(512, 128, dropout=False)               # 32x32 -> 64x64 (+down2 = 256)
        self.up7 = UNetUpBlock(256, 64, dropout=False)                # 64x64 -> 128x128 (+down1 = 128)

        # Final Layer (128x128 -> 256x256)
        self.final = nn.Sequential(
            nn.ConvTranspose2d(
                128, out_channels, kernel_size=4, stride=2, padding=1
            ),
            nn.Tanh(),  # Output range [-1, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder forward pass
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        d7 = self.down7(d6)
        d8 = self.down8(d7)

        # Decoder forward pass with skip connections
        u1 = self.up1(d8, d7)
        u2 = self.up2(u1, d6)
        u3 = self.up3(u2, d5)
        u4 = self.up4(u3, d4)
        u5 = self.up5(u4, d3)
        u6 = self.up6(u5, d2)
        u7 = self.up7(u6, d1)

        return self.final(u7)


# -------------------------------------------------------------------------
# Discriminator: 70x70 PatchGAN Architecture
# -------------------------------------------------------------------------
class PatchGANDiscriminator(nn.Module):
    """
    70x70 PatchGAN Discriminator:
    - Input: Concatenation of conditioned input image (x) and target/generated image (y) -> 6 channels
    - Output: 30x30 patch grid logits (evaluated with BCEWithLogitsLoss)
    - Evaluates local patches rather than a single whole-image scalar
    """

    def __init__(self, in_channels: int = 6):
        super(PatchGANDiscriminator, self).__init__()

        def discriminator_block(
            in_feat: int, out_feat: int, stride: int = 2, normalize: bool = True
        ):
            layers = [
                nn.Conv2d(
                    in_feat,
                    out_feat,
                    kernel_size=4,
                    stride=stride,
                    padding=1,
                    bias=not normalize,
                )
            ]
            if normalize:
                layers.append(nn.BatchNorm2d(out_feat))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            # Input: (6, 256, 256) -> Output: (64, 128, 128)
            *discriminator_block(in_channels, 64, stride=2, normalize=False),
            # (64, 128, 128) -> (128, 64, 64)
            *discriminator_block(64, 128, stride=2, normalize=True),
            # (128, 64, 64) -> (256, 32, 32)
            *discriminator_block(128, 256, stride=2, normalize=True),
            # (256, 32, 32) -> (512, 31, 31) [stride 1]
            *discriminator_block(256, 512, stride=1, normalize=True),
            # (512, 31, 31) -> (1, 30, 30) [stride 1, 1-channel patch prediction]
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, img_x: torch.Tensor, img_y: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img_x: Condition image (input semantic label or photo)
            img_y: Real target image or Generated image

        Returns:
            Patch predictions grid (N, 1, 30, 30)
        """
        # Concatenate condition and target along channel dimension (3 + 3 = 6 channels)
        img_input = torch.cat([img_x, img_y], dim=1)
        return self.model(img_input)
