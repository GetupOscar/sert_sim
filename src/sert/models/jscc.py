"""Simplified CNN-based DeepJSCC baseline."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class JSCCConfig:
    latent_channels: int
    img_channels: int = 3


class SimpleDeepJSCC(nn.Module):
    """Minimal CNN JSCC model."""

    def __init__(self, cfg: JSCCConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = nn.Sequential(
            nn.Conv2d(cfg.img_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, cfg.latent_channels, kernel_size=3, stride=1, padding=1),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(cfg.latent_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, cfg.img_channels, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, noise_std: float) -> torch.Tensor:
        z = self.encoder(x)
        z = z / (z.std(dim=(1, 2, 3), keepdim=True) + 1e-6)
        z = z + noise_std * torch.randn_like(z)
        x_hat = self.decoder(z)
        return x_hat

