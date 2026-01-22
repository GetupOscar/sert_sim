"""VQ-VAE tokenizer with patch-based quantization."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class VQConfig:
    K: int
    L: int
    img_size: int
    patch_size: int
    d_model: int = 256


class VectorQuantizer(nn.Module):
    """Vector quantizer with straight-through estimator."""

    def __init__(self, K: int, d_model: int) -> None:
        super().__init__()
        self.codebook = nn.Embedding(K, d_model)
        nn.init.uniform_(self.codebook.weight, -1.0 / K, 1.0 / K)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize z (B, L, D) to nearest codebook entries."""
        with torch.no_grad():
            z_flat = z.reshape(-1, z.shape[-1])
            dists = (
                z_flat.pow(2).sum(1, keepdim=True)
                - 2 * z_flat @ self.codebook.weight.t()
                + self.codebook.weight.pow(2).sum(1)
            )
            indices = torch.argmin(dists, dim=1)
        z_q = self.codebook(indices).view_as(z)
        z_st = z + (z_q - z).detach()
        return z_st, indices.view(z.shape[0], z.shape[1])


class VQTokenizer(nn.Module):
    """Patch-based VQ tokenizer."""

    def __init__(self, cfg: VQConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.unfold = nn.Unfold(kernel_size=cfg.patch_size, stride=cfg.patch_size)
        patch_dim = 3 * cfg.patch_size * cfg.patch_size
        self.enc = nn.Linear(patch_dim, cfg.d_model)
        self.dec = nn.Linear(cfg.d_model, patch_dim)
        self.vq = VectorQuantizer(cfg.K, cfg.d_model)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode images to token ids of shape [B, L]."""
        patches = self.unfold(x).transpose(1, 2)  # [B, L, patch_dim]
        z = self.enc(patches)
        _, indices = self.vq(z)
        return indices

    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        """Decode token ids back to images."""
        code = self.vq.codebook(tokens)
        patches = self.dec(code)
        B = tokens.shape[0]
        H = self.cfg.img_size
        p = self.cfg.patch_size
        fold = nn.Fold(output_size=(H, H), kernel_size=p, stride=p)
        img = fold(patches.transpose(1, 2))
        return img

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass for VQ-VAE training."""
        patches = self.unfold(x).transpose(1, 2)
        z = self.enc(patches)
        z_q, indices = self.vq(z)
        recon = self.dec(z_q)
        B = x.shape[0]
        H = self.cfg.img_size
        p = self.cfg.patch_size
        fold = nn.Fold(output_size=(H, H), kernel_size=p, stride=p)
        x_rec = fold(recon.transpose(1, 2))
        return x_rec, z, z_q, indices

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.state_dict(), "cfg": self.cfg.__dict__}, path)

    @staticmethod
    def load(path: str | Path, map_location: str | torch.device = "cpu") -> "VQTokenizer":
        ckpt = torch.load(path, map_location=map_location)
        cfg = VQConfig(**ckpt["cfg"])
        model = VQTokenizer(cfg)
        model.load_state_dict(ckpt["state_dict"])
        return model


def train_vqvae(
    model: VQTokenizer,
    dataloader: torch.utils.data.DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
    log_every: int = 50,
) -> None:
    """Train a small VQ-VAE tokenizer (fallback for CIFAR debug)."""
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()
    model.train()
    step = 0
    for epoch in range(epochs):
        for x, _ in dataloader:
            x = x.to(device)
            x_rec, z, z_q, _ = model(x)
            recon_loss = mse(x_rec, x)
            codebook_loss = mse(z_q, z.detach())
            commit_loss = mse(z, z_q.detach())
            loss = recon_loss + codebook_loss + 0.25 * commit_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % log_every == 0:
                print(f"[VQ] epoch={epoch} step={step} loss={loss.item():.4f}")
            step += 1
