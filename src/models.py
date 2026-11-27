"""Model definitions for Q1 (MLPs), Q2 (Fair CNN & MLP), and Q3 (Convolutional Autoencoders)."""

from typing import Tuple

import torch
import torch.nn as nn


class MLPPlain(nn.Module):
    """Baseline unregularized shallow-wide MLP (~391.9K params): 3072 -> 122 -> 128 -> 10."""

    def __init__(self, in_dim: int = 3072, h1: int = 122, h2: int = 128, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, h1),
            nn.ReLU(inplace=True),
            nn.Linear(h1, h2),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Linear(h2, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class MLPReg(nn.Module):
    """Optimization- and regularization-improved MLP (~392.4K params): BN + GELU + Dropout(0.25)."""

    def __init__(
        self,
        in_dim: int = 3072,
        h1: int = 122,
        h2: int = 128,
        dropout: float = 0.25,
        num_classes: int = 10,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, h1),
            nn.BatchNorm1d(h1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(h2, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class _ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class MLPDeepRes(nn.Module):
    """Deeper residual MLP matched to the same ~391.7K parameter budget (5 linear layers)."""

    def __init__(
        self,
        in_dim: int = 3072,
        hidden: int = 114,
        num_blocks: int = 3,
        dropout: float = 0.25,
        num_classes: int = 10,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.Sequential(*[_ResidualMLPBlock(hidden, dropout) for _ in range(num_blocks)])
        self.head = nn.Linear(hidden, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.stem(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class MLPMem(nn.Module):
    """High-capacity unregularized MLP (~1.71M params) for Q1(b) memorisation vs structure study."""

    def __init__(self, in_dim: int = 3072, h1: int = 512, h2: int = 256, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, h1),
            nn.ReLU(inplace=True),
            nn.Linear(h1, h2),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Linear(h2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(x))


class CNNFair(nn.Module):
    """Compact parameter-matched 4-stage CNN (390,190 params, within 0.57% of MLPReg) with 96-d penultimate features."""

    def __init__(self, dropout: float = 0.25, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            # Stage 1: 32x32 -> 16x16
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(2),
            # Stage 2: 16x16 -> 8x8
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(2),
            # Stage 3: 8x8 -> 4x4
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.MaxPool2d(2),
            # Stage 4: 4x4 -> 1x1 -> 96-d semantic representation (reused in Q4)
            nn.Conv2d(128, 236, kernel_size=3, padding=1),
            nn.BatchNorm2d(236),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(236, 96),
            nn.BatchNorm1d(96),
            nn.GELU(),
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(96, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.forward_features(x)
        return self.head(self.dropout(feat))


class ConvAutoencoder(nn.Module):
    """Convolutional autoencoder where ONLY bottleneck_channels varies (latent_dim = 16 * bottleneck_channels)."""

    def __init__(self, bottleneck_channels: int):
        super().__init__()
        self.bottleneck_channels = bottleneck_channels
        self.latent_dim = 16 * bottleneck_channels

        self.encoder_backbone = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1),   # 16x16
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),  # 8x8
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),  # 4x4
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
        )
        self.to_bottleneck = nn.Sequential(
            nn.Conv2d(96, bottleneck_channels, kernel_size=1),
            nn.ReLU(inplace=True),
        )
        self.from_bottleneck = nn.Sequential(
            nn.Conv2d(bottleneck_channels, 96, kernel_size=1),
            nn.ReLU(inplace=True),
        )
        self.decoder_backbone = nn.Sequential(
            nn.ConvTranspose2d(96, 48, kernel_size=4, stride=2, padding=1),  # 8x8
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(48, 24, kernel_size=4, stride=2, padding=1),  # 16x16
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(24, 3, kernel_size=4, stride=2, padding=1),   # 32x32
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return flattened bottleneck representation of shape (N, 16 * bottleneck_channels)."""
        z_map = self.to_bottleneck(self.encoder_backbone(x))
        return z_map.flatten(1)

    def decode(self, z_map: torch.Tensor) -> torch.Tensor:
        return self.decoder_backbone(self.from_bottleneck(z_map))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_map = self.to_bottleneck(self.encoder_backbone(x))
        recon = self.decoder_backbone(self.from_bottleneck(z_map))
        return recon, z_map.flatten(1)
