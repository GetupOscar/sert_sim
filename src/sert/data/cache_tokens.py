"""Token caching utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from .datasets import DatasetConfig, get_dataset
from ..tokenizers.vq import VQTokenizer, VQConfig, train_vqvae


def cache_split(
    dataset_cfg: DatasetConfig,
    split: str,
    tokenizer: VQTokenizer,
    batch_size: int,
    device: torch.device,
    out_path: str | Path,
) -> None:
    """Cache tokens and labels for one split."""
    ds = get_dataset(dataset_cfg, split)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
    tokens_all = []
    labels_all = []
    tokenizer.to(device).eval()
    with torch.no_grad():
        for x, y in dl:
            x = x.to(device)
            tok = tokenizer.encode(x).cpu().numpy()
            tokens_all.append(tok)
            labels_all.append(y.numpy())
    tokens = np.concatenate(tokens_all, axis=0)
    labels = np.concatenate(labels_all, axis=0)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, tokens=tokens, labels=labels)


def ensure_tokenizer(
    cfg: Dict,
    dataset_cfg: DatasetConfig,
    device: torch.device,
    run_dir: Path,
) -> VQTokenizer:
    """Load or train tokenizer (fallback VQ-VAE)."""
    tok_cfg = cfg["model"]["tokenizer"]
    vq_cfg = VQConfig(
        K=int(tok_cfg["K"]),
        L=int(tok_cfg["L"]),
        img_size=int(tok_cfg["img_size"]),
        patch_size=int(tok_cfg["patch_size"]),
    )
    pretrained = tok_cfg.get("pretrained_path", "")
    if pretrained:
        model = VQTokenizer.load(pretrained, map_location=device)
        return model.to(device)

    # fallback: train a small tokenizer
    ckpt_path = run_dir / "artifacts" / "tokenizer" / "vqvae.pt"
    if ckpt_path.exists():
        model = VQTokenizer.load(ckpt_path, map_location=device)
        return model.to(device)

    model = VQTokenizer(vq_cfg)
    ds = get_dataset(dataset_cfg, "train")
    dl = DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=True, num_workers=2)
    train_vqvae(model, dl, epochs=5, lr=2.0e-4, device=device)
    model.save(ckpt_path)
    return model.to(device)
